#!/usr/bin/env python
"""badcase 标注的命令行入口（Web「评估」页的等价物）。

什么时候用 CLI 而不是 Web：
* 想在 SSH 里标；
* 想把标注接到自己的流程里（比如从工单系统拉 badcase）；
* 想脚本化统计"还差多少条够用"。

用法：
  python scripts/label.py stats
  python scripts/label.py list --limit 20
  python scripts/label.py show --query "多实例应用怎么部署" --kb note
  python scripts/label.py save --query "多实例应用怎么部署" --gold 484,485
  python scripts/label.py save --query "公司年假有几天" --no-answer
  python scripts/label.py drop --query "标错了的那条"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core import db  # noqa: E402
from src.core import log  # noqa: E402


def _fmt(it: dict) -> str:
    src = it.get("reason", "")
    return f"[{src:9s}] {it['query'][:60]:60s}  {it.get('detail', '')}"


def main() -> int:
    ap = argparse.ArgumentParser(description="badcase 标注")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("stats", help="标注进度")

    p = sub.add_parser("list", help="待标注队列")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--sources", default="",
                   help="逗号分隔：feedback,grounded,lowscore,silver")

    p = sub.add_parser("show", help="看一条的候选块")
    p.add_argument("--query", required=True)
    p.add_argument("--kb", action="append", default=[], help="可多次指定")
    p.add_argument("--top-k", type=int, default=8)

    p = sub.add_parser("save", help="写入标注")
    p.add_argument("--query", required=True)
    p.add_argument("--gold", default="", help="逗号分隔的 chunk_id")
    p.add_argument("--no-answer", action="store_true",
                   help="库里确实没有这个答案")
    p.add_argument("--kb", action="append", default=[])
    p.add_argument("--trace", default="", help="来源 trace_id（可选）")
    p.add_argument("--tags", default="")

    p = sub.add_parser("drop", help="撤回一条标注")
    p.add_argument("--query", required=True)

    args = ap.parse_args()
    db.init_db()

    if args.cmd == "stats":
        from src.eval import label
        st = label.stats()
        print(f"已标注 {st['labeled']} 条（answer {st['answer']} / "
              f"no_answer {st['no_answer']}），目标 {st['target']}")
        print(f"待标注 {st['pending']} 条；反馈 有用 {st['feedback']['good']} / "
              f"没用 {st['feedback']['bad']}")
        if st["labeled"] < 30:
            print("\n提示：少于 30 条时 recall 的抖动会盖过参数差异，"
                  "此时跑出来的 A/B 结论不可信。")
        return 0

    if args.cmd == "list":
        from src.eval import label
        sources = tuple(s.strip() for s in args.sources.split(",") if s.strip())
        r = label.queue(limit=args.limit,
                        sources=sources or ("feedback", "grounded", "lowscore", "silver"),
                        include_silver=(not sources) or "silver" in sources)
        print(f"待标注 {r['total']} 条（已标 {r['skipped']['already_labeled']}）")
        for it in r["items"]:
            print("  " + _fmt(it))
        return 0

    if args.cmd == "show":
        from src.eval import label
        r = label.candidates(args.query, args.kb, args.top_k,
                             with_silver_gold=True)
        print(f"query: {r['query']}   耗时 {r['timings'].get('total_ms')}ms")
        if r.get("silver_gold"):
            print(f"自动标注的 gold: {r['silver_gold']}")
        if not r["hits"]:
            print("（没有召回任何块）")
        for h in r["hits"]:
            print(f"\n  #{h['rank']} chunk_id={h['chunk_id']}  "
                  f"rrf={h['score']} cos={h['cos']} bm25={h['bm25']}")
            print(f"  {h['title']} › {h['heading_path']}"
                  + (f"  (行 {h['start_line']}-{h['end_line']})"
                     if h.get("start_line") else ""))
            print(f"  {h['preview']}")
        print("\n勾选后：python scripts/label.py save --query \"...\" --gold 12,13")
        return 0

    if args.cmd == "save":
        from src.eval import label
        gold = [int(x) for x in args.gold.replace(" ", "").split(",") if x]
        try:
            r = label.save(args.query, gold,
                           expect="no_answer" if args.no_answer else "answer",
                           kb_ids=args.kb, trace_id=args.trace or None,
                           tags=args.tags or "cli")
        except ValueError as exc:
            print(f"失败：{exc}")
            return 1
        print(f"{r['action']}  qid={r['qid']}  expect={r['expect']}  "
              f"gold={r['gold']}")
        return 0

    if args.cmd == "drop":
        from src.eval import label
        label.remove(args.query)
        print("已撤回")
        return 0

    return 0


if __name__ == "__main__":
    log.setup()
    sys.exit(main())
