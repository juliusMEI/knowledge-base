#!/usr/bin/env python
"""检索质量回归：一条命令给出 recall@k / MRR / 延迟。

    # 1. 从文档结构生成 silver 评估集（第一次用）
    python scripts/eval.py --boot --kb note

    # 2. 跑一遍（默认 hybrid, top_k=5）
    python scripts/eval.py --set ev_12345678 --k 5

    # 3. 关掉某个通道做对照
    python scripts/eval.py --set ev_12345678 --mode bm25
    python scripts/eval.py --set ev_12345678 --mode vector

    # 4. 改完参数再跑一次，看相对变化
    python scripts/eval.py --set ev_12345678 --compare

    # 5. 指定两次运行并排对比（A 基准 → B 对比），能看出哪几条退步
    python scripts/eval.py --diff 7 6

调用的是**生产同一个 Searcher**（不是另写一套），避免"评估通过、线上下滑"。
需要加载嵌入模型，首次约 15s。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", action="store_true", help="用标题结构生成 silver 集")
    ap.add_argument("--kb", default="", help="--boot 时的知识库，逗号分隔")
    ap.add_argument("--name", default="silver", help="评估集名称")
    ap.add_argument("--max-queries", type=int, default=60)
    ap.add_argument("--set", dest="set_id", default="", help="评估集 ID")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "vector", "bm25"])
    ap.add_argument("--rerank", action="store_true", help="跑分时开重排（需本地 reranker）")
    ap.add_argument("--list", action="store_true", help="列出评估集与最近运行")
    ap.add_argument("--compare", action="store_true", help="对比该集最近两次运行")
    ap.add_argument("--diff", nargs=2, metavar=("A", "B"),
                    help="并排对比指定两次运行（运行 id 或 run_id），A 为基准")
    ap.add_argument("--details", action="store_true", help="打印每条 query 的结果")
    ap.add_argument("--json", action="store_true", help="输出 JSON（给 CI 用）")
    args = ap.parse_args()

    from src.core import db
    db.init_db()
    from src.eval import bench

    if args.list:
        sets = bench.list_sets()
        if args.json:
            print(json.dumps({"sets": sets, "runs": bench.recent_runs()},
                             ensure_ascii=False, indent=2, default=str))
            return 0
        print("评估集：")
        for s in sets:
            print(f"  {s['set_id']}  {s['name']:16s} {s['query_count']:3d} 条  "
                  f"origin={s['origin']}  kb={s['kb_ids']}  最近={s['last_run_at'] or '-'}")
        runs = bench.recent_runs(limit=8)
        print("\n最近运行：")
        for r in runs:
            print(f"  {r['created_at']}  {r['set_id']}  {r['mode']:6s} k={r['top_k']} "
                  f"recall={r['recall']:.3f} mrr={r['mrr']:.3f} p50={r['p50_ms']}ms")
        return 0

    if args.boot:
        kb_ids = [k.strip() for k in args.kb.split(",") if k.strip()]
        if not kb_ids:
            print("--boot 需要 --kb（知识库标识，逗号分隔）")
            return 2
        out = bench.build_silver_set(kb_ids, args.name, args.max_queries)
        print(json.dumps(out, ensure_ascii=False) if args.json
              else f"已生成评估集 {out['set_id']}（{out['count']} 条）")
        return 0

    if args.diff:
        try:
            out = bench.pairwise(args.diff[0], args.diff[1])
        except ValueError as exc:
            print(exc)
            return 2
        if args.json:
            print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
            return 0

        def f4(v):
            return "-" if v is None else f"{v:.4f}"

        def sgn(v, nd=4, unit=""):
            return "-" if v is None else f"{v:+.{nd}f}{unit}"

        def line(tag, r):
            tag = f"{tag} #{r['id']}"
            mode = r["mode"] + ("+rr" if r["rerank"] else "")
            return (f"{tag:9s} {str(r['created_at'])[:16]}  {mode:10s} k={r['top_k']}  "
                    f"recall {f4(r['recall'])}  mrr {f4(r['mrr'])}  "
                    f"p50 {r['p50_ms']}ms  {r['set_id']}")

        print(line("A", out["a"]))
        print(line("B", out["b"]))
        for w in out["warnings"]:
            print(f"  ! {w}")
        d = out["delta"]
        print(f"\n  Δ recall {sgn(d['recall'])}   Δ mrr {sgn(d['mrr'])}   "
              f"Δ p50 {sgn(d['p50_ms'], 0, 'ms')}")
        q = out["queries"]
        if q["common"]:
            print(f"  逐条 {q['common']} 条：改善 {q['gain']} / 退步 {q['loss']} / "
                  f"不变 {q['same']}")
            for title, items in (("退步", out["losses"]), ("改善", out["gains"])):
                if not items:
                    continue
                print(f"  {title}最明显：")
                for x in items:
                    ra = "未命中" if x["rank_a"] is None else f"#{x['rank_a']}"
                    rb = "未命中" if x["rank_b"] is None else f"#{x['rank_b']}"
                    print(f"    {ra:>6s} → {rb:<6s} {x['drr']:+.3f}  {x['query'][:40]}")
        return 0

    set_id = args.set_id
    if not set_id:
        sets = bench.list_sets()
        if not sets:
            print("还没有评估集，先跑：python scripts/eval.py --boot --kb <kb_id>")
            return 2
        set_id = sets[0]["set_id"]
        print(f"未指定 --set，使用最近的评估集 {set_id}")

    if args.compare:
        out = bench.compare(set_id)
        if args.json:
            print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
        elif out.get("ok"):
            d = out["delta"]
            print(f"当前 {out['current']['created_at']}  vs  上次 {out['previous']['created_at']}")
            print(f"  recall {out['previous']['recall']:.4f} → {out['current']['recall']:.4f}"
                  f"  ({d['recall']:+.4f})")
            print(f"  mrr    {out['previous']['mrr']:.4f} → {out['current']['mrr']:.4f}"
                  f"  ({d['mrr']:+.4f})")
            print(f"  p50    {out['previous']['p50_ms']}ms → {out['current']['p50_ms']}ms"
                  f"  ({d['p50_ms']:+d}ms)")
        else:
            print(out["reason"])
        return 0

    print(f"跑分：set={set_id} mode={args.mode} k={args.k} rerank={args.rerank}")
    run = bench.run_eval(set_id, top_k=args.k, mode=args.mode,
                         rerank=args.rerank or None)
    if args.json:
        print(json.dumps(run.as_dict(args.details), ensure_ascii=False, indent=2))
        return 0
    print(f"  recall@{args.k} = {run.recall:.4f}")
    print(f"  MRR@{args.k}    = {run.mrr:.4f}")
    print(f"  命中           = {run.hit_count}/{run.query_count}")
    if run.avg_cos is not None:
        print(f"  Top1 平均余弦  = {run.avg_cos:.4f}")
    print(f"  延迟 p50/p95   = {run.p50_ms}ms / {run.p95_ms}ms")
    if args.details:
        print("\n逐条：")
        for d in run.details:
            flag = "OK " if d.rr > 0 else "MISS"
            print(f"  [{flag}] {d.query[:28]:28s} recall={d.recall:.2f} "
                  f"rr={d.rr:.2f} {d.latency_ms:.0f}ms")
            if d.rr == 0:
                print(f"          gold={d.gold[:5]} got={d.got[:5]}")
    print(f"\n运行已记录：{run.run_id}（用 --compare 看与上次的差异）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
