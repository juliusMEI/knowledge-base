"""运维命令（一次性/定期维护）。

这些动作不适合放进 HTTP 接口：要么会长时间占住 worker（衰减扫描），
要么属于数据修复（历史遗留格式），出问题时应该能单独重跑。

用法：
    python scripts/maintenance.py normalize-memory   # 修历史 QA 记忆格式
    python scripts/maintenance.py decay --days 90    # 记忆衰减
    python scripts/maintenance.py purge-traces --days 30
    python scripts/maintenance.py stats
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings  # noqa: E402
from src.core import db  # noqa: E402


def normalize_memory(apply: bool = True) -> int:
    """把 `{"question":..,"answer":..}` 形式的记忆内容改成可读文本。

    背景：早期迁移脚本把 QA 存成 JSON。这份 content 会进 prompt、也会显示在
    审核界面，JSON 结构对人和模型都是噪音。这里是幂等的修复。
    """
    db.init_db()
    rows = db.query(
        "SELECT mem_id, content FROM memories WHERE tenant_id=? "
        "AND mem_type='qa' AND content LIKE '{\"question\"%'",
        (settings.default_tenant,))
    print(f"待修复: {len(rows)} 条")
    fixed = 0
    for r in rows:
        try:
            d = json.loads(r["content"])
        except json.JSONDecodeError:
            continue
        q = (d.get("question") or "").strip()
        a = (d.get("answer") or "").strip()
        if not q or not a:
            continue
        if apply:
            db.execute(
                "UPDATE memories SET content=?, updated_at=? WHERE mem_id=?",
                (f"Q：{q}\nA：{a}", db.utcnow(), r["mem_id"]))
        fixed += 1
    print(("已修复: " if apply else "可修复: ") + str(fixed))
    return fixed


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("normalize-memory", help="修历史记忆内容格式")
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("decay", help="记忆衰减")
    p.add_argument("--days", type=int, default=None)

    p = sub.add_parser("purge-traces", help="清理旧 trace")
    p.add_argument("--days", type=int, default=30)

    sub.add_parser("stats", help="打印数据概览")

    p = sub.add_parser("trim-images", help="按预算清理图片缓存")
    p.add_argument("--kb", default="", help="只清某个库；留空=所有库")
    p.add_argument("--budget", type=int, default=200, help="每库预算(MB)")

    args = ap.parse_args()

    if args.cmd == "normalize-memory":
        normalize_memory(not args.dry_run)
        return 0

    if args.cmd == "decay":
        from src.memory.stable import MemoryRepo
        print(MemoryRepo().decay(args.days))
        return 0

    if args.cmd == "purge-traces":
        db.init_db()
        # 时间在 Python 侧算：`datetime('now', ...)` 是 SQLite 专用函数，
        # 换到 PG 会直接报 no such function。这里用统一的 utcnow 格式字符串比较。
        from datetime import datetime, timedelta, timezone
        cutoff = (datetime.now(timezone.utc) - timedelta(days=int(args.days))
                  ).strftime("%Y-%m-%d %H:%M:%S")
        before = db.query_one("SELECT count(*) n FROM traces")["n"]
        db.execute("DELETE FROM traces WHERE created_at < ?", (cutoff,))
        after = db.query_one("SELECT count(*) n FROM traces")["n"]
        print(f"traces {before} -> {after}（保留 {args.days} 天）")
        return 0

    if args.cmd == "trim-images":
        db.init_db()
        from src.service.image_service import ImageService
        svc = ImageService()
        kb_ids = ([args.kb] if args.kb else
                  [r["kb_id"] for r in db.query(
                      "SELECT kb_id FROM knowledge_bases WHERE deleted_at IS NULL")])
        total = {"removed": 0, "freed_mb": 0}
        for kb in kb_ids:
            r = svc.trim_cache(kb, args.budget)
            print(f"  {kb:12s} 删除 {r['removed']} 个，释放 {r['freed_mb']}MB，"
                  f"剩余 {r['total_mb']}MB")
            total["removed"] += r["removed"]
            total["freed_mb"] = round(total["freed_mb"] + r["freed_mb"], 1)
        print(f"合计：删除 {total['removed']} 个，释放 {total['freed_mb']}MB")
        return 0

    if args.cmd == "stats":
        db.init_db()
        for label, sql in (
            ("知识库", "SELECT count(*) n FROM knowledge_bases WHERE deleted_at IS NULL"),
            ("文档", "SELECT count(*) n FROM documents WHERE deleted_at IS NULL"),
            ("分块", "SELECT count(*) n FROM chunks WHERE deleted_at IS NULL"),
            ("FTS 行", "SELECT count(*) n FROM chunks_fts"),
            ("会话", "SELECT count(*) n FROM conversations WHERE deleted_at IS NULL"),
            ("轮次", "SELECT count(*) n FROM turns"),
            ("Trace", "SELECT count(*) n FROM traces"),
            ("记忆", "SELECT count(*) n FROM memories WHERE deleted_at IS NULL"),
            ("图片", "SELECT count(*) n FROM images WHERE status<>'gone'"),
            ("图片已描述", "SELECT count(*) n FROM images WHERE caption IS NOT NULL "
                         "AND caption<>''"),
            ("用量(今日)", "SELECT coalesce(sum(total_tokens),0) n FROM model_usage "
                          f"WHERE day='{db.utcnow()[:10]}'"),
        ):
            try:
                print(f"{label:12s} {db.query_one(sql)['n']}")
            except Exception as exc:
                print(f"{label:12s} 查询失败: {exc}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
