"""图片引用体检：哪些能取到、哪些链接已经死了。

为什么需要这个脚本：MinerU 的 CDN 地址带日期目录，过了有效期整批 404。
懒缓存只有在**链接还活着**的时候才有意义，一旦过期，这些图就永久拿不回来了。
所以必须能一眼看出"这库里多少图是活的"，而不是等用户点开全是占位图。

用法：
    python scripts/image_audit.py --kb note --limit 50      # 抽查 50 张
    python scripts/image_audit.py --kb note --all           # 全查（并发 8）
    python scripts/image_audit.py --purge-orphan            # 顺手清孤儿行
    python scripts/image_audit.py --json

判定：
* 200 + image/*  → alive（顺便落盘，之后就走本地缓存了）
* 404/403/超时/非图片 → 标 gone，页面显示占位图，不再重试
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings                       # noqa: E402
from src.core import db                           # noqa: E402
from src.service.image_service import ImageService  # noqa: E402


def check_one(svc: ImageService, image_id: int, fetch: bool) -> str:
    path, status = svc.open(image_id)
    if fetch and path is not None:
        return "cached"
    return status


def main() -> int:
    ap = argparse.ArgumentParser(description="图片引用体检")
    ap.add_argument("--kb", default="")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--all", action="store_true", help="不抽样，全部检查")
    ap.add_argument("--no-fetch", action="store_true",
                    help="只验证可达性，不写缓存（省磁盘）")
    ap.add_argument("--purge-orphan", action="store_true",
                    help="删除 status=orphan 的历史行（重建前的残留）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    settings.ensure_dirs()
    db.init_db()
    svc = ImageService()

    if args.purge_orphan:
        n = db.query_one("SELECT count(*) AS n FROM images WHERE tenant_id=? "
                         "AND status='orphan'", (settings.default_tenant,))["n"]
        db.execute("DELETE FROM images WHERE tenant_id=? AND status='orphan'",
                   (settings.default_tenant,))
        print(f"已清理 orphan 行 {n} 条")

    sql = ("SELECT id FROM images WHERE tenant_id=? AND status IN ('remote','cached')")
    params = [settings.default_tenant]
    if args.kb:
        sql += " AND kb_id=?"
        params.append(args.kb)
    sql += " ORDER BY id"
    if not args.all:
        sql += " LIMIT ?"
        params.append(args.limit)
    ids = [int(r["id"]) for r in db.query(sql, tuple(params))]

    counts = {"cached": 0, "remote": 0, "gone": 0, "missing": 0}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for status in pool.map(lambda i: check_one(svc, i, not args.no_fetch), ids):
            counts[status] = counts.get(status, 0) + 1

    alive = counts.get("cached", 0) + counts.get("remote", 0)
    summary = {"checked": len(ids), "alive": alive,
               "dead": counts.get("gone", 0) + counts.get("missing", 0),
               "detail": counts, "stats": svc.repo.stats()}
    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print(f"检查 {len(ids)} 张：可取 {alive} / 失效 {summary['dead']}")
        print(f"明细：{counts}")
        print(f"图库：{summary['stats']}")
        if alive == 0 and ids:
            print("\n全部失效。说明这批 markdown 里的图片链接已经过期——"
                  "下次入库时要么用 images.cache_on_ingest 当场落盘，"
                  "要么在原始导出目录里保留 images/ 子目录用相对路径引用。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
