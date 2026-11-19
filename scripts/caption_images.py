"""给图片补文字描述（VLM），让图片变成可检索内容。

用法：
    python scripts/caption_images.py --limit 20            # 补 20 张没描述的
    python scripts/caption_images.py --kb note --limit 50
    python scripts/caption_images.py --redo --limit 10     # 重跑已有描述
    python scripts/caption_images.py --mock --limit 5      # 只验证链路，不调模型

其实**通常不需要跑这个脚本**：
* 视觉开启（image.vision_mode = auto/on）时，新上传的文档会自动
  「落盘 → 补描述 → 刷新索引」，全程无需手动；
* 已入库的存量图在网页「设置 → 图片与视觉 → 一键补描述」点一下就行，
  进度在任务列表里看，效果和这个脚本完全一致（同一份执行逻辑）；
* 这个脚本保留给命令行 / 定时任务场景。

前置：
1. 在「设置」里配好 LLM（base_url / api_key）并启用；
2. 视觉识别设成 智能 或 开启（视觉模型留空 = 跟随主模型）；
3. 描述生成后会**自动刷进向量与全文索引**，不需要再手动重建。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings                                  # noqa: E402
from src.core import db                                      # noqa: E402
from src.core.settings_store import resolve_image_settings    # noqa: E402
from src.service.image_service import ImageService            # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="补图片描述（VLM）")
    ap.add_argument("--kb", default="", help="只处理某个知识库")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--redo", action="store_true", help="连已有描述的也重跑")
    ap.add_argument("--mock", action="store_true", help="不调模型，只写假的描述验证链路")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    settings.ensure_dirs()
    db.init_db()
    svc = ImageService()
    conf = resolve_image_settings(args.kb or None)

    if args.mock:
        # 链路验证：不走模型，写假描述。描述进库但不刷索引（毕竟不是真描述）
        items = svc.repo.pending_caption(args.limit, args.kb or None)
        done = 0
        for item in items:
            path, status = svc.open(int(item["id"]))
            if path is None:
                print(f"  #{item['id']} 取图失败({status})，跳过")
                continue
            svc.set_caption(int(item["id"]), f"[mock] {Path(path).name}")
            done += 1
            print(f"  #{item['id']} [mock] {Path(path).name}")
        print(f"\nmock 完成 {done}/{len(items)}（描述不参与索引，仅供验证链路）")
        return 0

    from src.service.image_service import run_captioning  # 延迟导入
    r = run_captioning(settings.default_tenant, kb_id=args.kb or None,
                       limit=args.limit, redo=args.redo)
    if r.get("skipped"):
        print(f"跳过：{r.get('reason')}")
        print("到「设置 → 图片与视觉」确认：视觉识别设为 智能/开启、"
              "LLM 已启用，或点「检测能力」看具体原因。")
        return 2
    summary = {"total": r.get("total", 0), "done": r["done"],
               "failed": r["failed"], "skipped": r["skipped"],
               "refreshed_chunks": r["refreshed_chunks"],
               "stats": svc.repo.stats()}
    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print(f"\n处理 {summary['total']} 张：成功 {summary['done']} / "
              f"失败 {summary['failed']} / 跳过 {summary['skipped']}")
        print(f"受影响块已刷新索引：{summary['refreshed_chunks']} 块"
              + ("（描述已可被检索）" if summary["refreshed_chunks"] else ""))
        print(f"图库状态：{summary['stats']}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
