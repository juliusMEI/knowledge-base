#!/usr/bin/env python
"""造几条"模拟 badcase"，把 标注 → trace 快照 → 人工集 → A/B 这条链路跑通。

为什么需要它：真实 badcase 来自"用户点了没用 / 接地差 / 最高分低"，只有用起来
才会长出来。但刚部署完的库一条都没有，标注页的「当时返回的快照」就永远是空的，
没法验收、也没法演示。

**它不是造假数据**：每条都是拿真实检索跑出来的真实结果（真实分块、真实分数），
只是问题不是真人问的。所以 `top_score`、返回条数都是真值，可以当真数据看。

写入的 trace 用 `conv_id='demo'` 打标，`--clear` 一次清干净（连带清掉由它们
派生的人工标注，避免污染 manual 集）。

    python scripts/demo_badcase.py --seed          # 造 3 条
    python scripts/demo_badcase.py --seed -n 5 --kb note
    python scripts/demo_badcase.py --list
    python scripts/demo_badcase.py --clear
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 与 label.queue 里的判断共用同一个常量，避免两边写死字符串后走偏
from src.eval.label import DEMO_CONV  # noqa: E402

# 刻意选"库里大概率没有"和"太短、指向不明"的两类问题：
# 前者考的是"会不会硬答"，后者考的是"检索能不能收敛"。
DEFAULT_QUERIES = [
    "公司年假有几天，怎么申请",
    "Kubernetes 滚动更新怎么配置 maxSurge",
    "差旅费报销要哪些发票",
    "多实例应用",
    "上线审批的负责人是谁",
]


def _ready_kbs() -> list[str]:
    from src.core import db
    from config import settings
    rows = db.query(
        "SELECT DISTINCT kb_id FROM documents WHERE tenant_id=? "
        "AND status='ready' AND deleted_at IS NULL ORDER BY kb_id",
        (settings.default_tenant,))
    return [r["kb_id"] for r in rows]


def seed(n: int, kb_ids: list[str], top_k: int = 6) -> int:
    from src.eval.label import FALSE_HIT_SCORE
    from src.memory.procedural import TraceRepo
    from src.service.search_service import Searcher

    kbs = kb_ids or _ready_kbs()
    if not kbs:
        print("没有就绪的知识库，先导入文档")
        return 2
    searcher = Searcher()
    repo = TraceRepo()
    print(f"知识库: {','.join(kbs)}   top_k={top_k}\n")
    print(f"{'query':34s} {'top1 cos':>9s} {'条数':>4s}  判定")
    for q in DEFAULT_QUERIES[:n]:
        # per_doc_limit 放到 top_k：演示要看到"当时返回的一屏"，
        # 而默认 2 是防止同一份文档刷屏，单文档的库里就只剩 2 条了
        resp = searcher.search(q, kbs, top_k=top_k, per_doc_limit=top_k)
        results = resp.get("results") or []
        top = next((float(r["vector_score"]) for r in results
                    if r.get("vector_score") is not None), None)
        trace_id = repo.save(
            raw_query=q, conv_id=DEMO_CONV, kb_ids=",".join(kbs),
            results=results, model="demo",
            candidates=int((resp.get("trace") or {}).get("candidates") or 0),
            # 模拟"用户点了没用"：正是这个信号让条目进待标注队列
            grounded=None, answer_chars=0)
        # feedback 不在 save() 参数里，单独置；-1 = 用户说没用
        from src.core import db
        db.execute(
            "UPDATE traces SET feedback=-1 WHERE tenant_id=? AND trace_id=?",
            (repo.tenant_id, trace_id))
        hint = "库里可能没有（会硬答吗）" if (top or 0) < FALSE_HIT_SCORE \
            else "有相关但可能答偏"
        print(f"{q[:34]:34s} {(f'{top:.3f}' if top else '-'):>9s} "
              f"{len(results):>4d}  {hint}  ({trace_id})")
    print("\n已写入 3/5 条 demo trace（conv_id='demo'）。"
          "\n打开「评估」页 → 左侧队列会多出这几条（来源=用户反馈），"
          "\n点开即可看到「当时返回的 N 条」快照。")
    print("清掉：python scripts/demo_badcase.py --clear")
    return 0


def list_demo() -> int:
    from src.core import db
    from config import settings
    rows = db.query(
        "SELECT trace_id, raw_query, top_score, created_at FROM traces "
        "WHERE tenant_id=? AND conv_id=? ORDER BY id",
        (settings.default_tenant, DEMO_CONV))
    if not rows:
        print("没有 demo trace")
        return 0
    for r in rows:
        print(f"  {r['trace_id']}  top={r['top_score']}  {r['raw_query']}")
    print(f"共 {len(rows)} 条")
    return 0


def clear() -> int:
    from src.core import db
    from config import settings

    tenant = settings.default_tenant
    rows = db.query(
        "SELECT trace_id FROM traces WHERE tenant_id=? AND conv_id=?",
        (tenant, DEMO_CONV))
    ids = [r["trace_id"] for r in rows]
    if not ids:
        print("没有 demo trace，无需清理")
        return 0
    ph = ",".join("?" for _ in ids)
    # 由 demo 样本派生的人工标注也要删：留着会让 manual 集的召回率虚高，
    # 而这些"gold"来自一个没人真问过的问题。
    labeled = db.query(
        "SELECT qid, query FROM eval_queries WHERE tenant_id=? AND set_id='manual' "
        f"AND source_trace IN ({ph})", (tenant, *ids))
    db.execute(
        f"DELETE FROM eval_queries WHERE tenant_id=? AND set_id='manual' "
        f"AND source_trace IN ({ph})", (tenant, *ids))
    db.execute("DELETE FROM traces WHERE tenant_id=? AND conv_id=?", (tenant, DEMO_CONV))
    print(f"已删除 {len(ids)} 条 demo trace" +
          (f"，以及 {len(labeled)} 条由此派生的人工标注：" if labeled else ""))
    for r in labeled:
        print(f"  - {r['qid']}  {r['query']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="造/清模拟 badcase（真实检索结果）")
    ap.add_argument("--seed", action="store_true", help="写入模拟 badcase")
    ap.add_argument("--clear", action="store_true", help="删除全部 demo 数据")
    ap.add_argument("--list", action="store_true", help="列出现有 demo 数据")
    ap.add_argument("-n", type=int, default=3, help="造几条（默认 3）")
    ap.add_argument("--kb", default="", help="知识库，逗号分隔；默认全部就绪库")
    ap.add_argument("--top-k", type=int, default=6)
    args = ap.parse_args()

    from src.core import db, log  # noqa: F401
    db.init_db()
    kbs = [k.strip() for k in args.kb.split(",") if k.strip()]
    if args.clear:
        return clear()
    if args.list:
        return list_demo()
    if args.seed:
        return seed(max(1, min(args.n, len(DEFAULT_QUERIES))), kbs, args.top_k)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
