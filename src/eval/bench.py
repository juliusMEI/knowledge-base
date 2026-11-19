"""检索质量评估（recall@k / MRR@k / 接地可用性）。

## 为什么必须有这个

没有它，任何"我调好了"都是错觉：改分块大小、改 RRF 参数、开重排、换模型，
你只能凭"搜出来的东西看着还行"来判断。有了它，改前改后各跑一次，两个数字
对比就是结论（这也是文档 §7 质量体系里唯一能落地的部分）。

## gold 从哪来

真实 gold 需要人工标注。当前语料只有一份笔记，所以提供 **silver 集**：
用文档自身的标题结构生成——"标题文字"当 query，该标题下的分块当 gold。
它的绝对分数偏乐观（query 与正文共享词面），**只适合做相对比较**，
不要拿 `recall=0.9` 去汇报"检索准确率 90%"。

将来接真实标注时，只要往 `eval_queries` 里插几行（`origin='manual'`），
评估逻辑完全不用改。
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from config import settings
from src.core import db, log

logger = log.get("eval")

# 这些标题当 query 没有区分度（"目录""小结"满篇都是），silver 集里剔除
_GENERIC = re.compile(
    r"^(目录|前言|简介|概述|小结|总结|附录|参考|后记|说明|注意|示例|例子|其他|"
    r"chapter\s*\d+|\d+[.、]?\d*)$", re.IGNORECASE)
# 标题末尾的冒号/顿号/句号不是内容的一部分，留着会让 query 变成"多实例应用："
_TAIL_PUNCT = "：:，,、.。;；!！?？ 　-—_"
# 纯符号、纯编号、单字：当 query 没有任何检索意义
_NOISE = re.compile(r"^[\W_]+$|^[\d.\s]+$")


def _last_segment(heading_path: str, doc_title: str = "") -> str:
    parts = [p for p in (heading_path or "").split(">") if p.strip()]
    if not parts:
        return ""
    tail = parts[-1].strip()
    if doc_title and tail == doc_title.strip() and len(parts) > 1:
        tail = parts[-2].strip()
    # 去掉首尾的 # 与标点：markdown 标题常写成 "## 多实例应用："
    tail = tail.lstrip("#").strip().strip(_TAIL_PUNCT)
    return tail


def build_silver_set(kb_ids: Sequence[str], name: str = "silver",
                    max_queries: int = 60, tenant: Optional[str] = None) -> Dict[str, Any]:
    """用文档标题结构生成 silver 评估集（幂等：同名 set 覆盖）。

    gold 规则：同一 heading_path 下的前 5 个 chunk。用"前 5"而不是"全部"，
    是因为评估的是**能不能把相关的一段捞出来**，不是能不能捞全整个章节。
    """
    tenant = tenant or settings.default_tenant
    if not kb_ids:
        raise ValueError("必须指定至少一个 kb_id")
    ph = ",".join("?" for _ in kb_ids)
    rows = db.query(
        "SELECT id, kb_id, doc_id, seq, heading_path FROM chunks "
        f"WHERE tenant_id=? AND kb_id IN ({ph}) AND deleted_at IS NULL "
        "ORDER BY kb_id, doc_id, seq", (tenant, *kb_ids))
    if not rows:
        raise ValueError("这些库里没有分块，先导入文档")

    groups: Dict[str, List[int]] = {}
    for r in rows:
        key = r["heading_path"] or ""
        groups.setdefault(key, []).append(int(r["id"]))

    items: List[Dict[str, Any]] = []
    seen_query = set()
    for hp, ids in groups.items():
        q = _last_segment(hp)
        if len(q) < 4 or len(q) > 40:
            continue
        if _GENERIC.match(q) or _NOISE.match(q):
            continue
        norm = re.sub(r"\s+", "", q).lower()
        if norm in seen_query:
            continue
        seen_query.add(norm)
        items.append({"query": q, "gold": ids[:5], "tags": f"silver:{hp[:80]}"})
    # 标题多的文档优先取前段（稳定的确定性抽样，不用 random 以免每次跑出来不一样）
    items = items[:max_queries]
    if not items:
        raise ValueError("没有可用的标题，silver 集为空")

    # set_id 取内容指纹：只有标题集合或范围变了才换集。
    # 用 hash() 会在每次重启进程时变（str hash 随机化），历史跑分就失联了。
    sig = hashlib.md5(
        ("|".join(sorted(kb_ids)) + "#" + name + "#"
         + "|".join(it["query"] for it in items)).encode("utf-8")).hexdigest()
    set_id = f"ev_{sig[:8]}"
    now = db.utcnow()
    db.execute(
        "INSERT INTO eval_sets (tenant_id, set_id, name, kb_ids, origin, description, "
        "created_at) VALUES (?,?,?,?,?,?,?) "
        "ON CONFLICT (tenant_id, set_id) DO UPDATE SET "
        "  name=EXCLUDED.name, kb_ids=EXCLUDED.kb_ids, origin=EXCLUDED.origin, "
        "  description=EXCLUDED.description",
        (tenant, set_id, name, ",".join(kb_ids), "silver",
         f"由标题结构自动生成，{len(items)} 条，仅用于相对比较", now))
    db.execute("DELETE FROM eval_queries WHERE tenant_id=? AND set_id=?",
               (tenant, set_id))
    for i, it in enumerate(items):
        db.execute(
            "INSERT INTO eval_queries (tenant_id, set_id, qid, query, gold_chunk_ids, "
            "tags, created_at) VALUES (?,?,?,?,?,?,?)",
            (tenant, set_id, f"q{i:03d}", it["query"],
             ",".join(str(x) for x in it["gold"]), it["tags"], now))
    logger.info("silver 评估集已生成: %s（%s 条）", set_id, len(items))
    return {"set_id": set_id, "count": len(items), "kb_ids": list(kb_ids)}


def list_sets(tenant: Optional[str] = None) -> List[Dict[str, Any]]:
    tenant = tenant or settings.default_tenant
    rows = db.query(
        "SELECT s.*, (SELECT count(*) FROM eval_queries q "
        "  WHERE q.tenant_id=s.tenant_id AND q.set_id=s.set_id) AS query_count, "
        " (SELECT max(created_at) FROM eval_runs r "
        "  WHERE r.tenant_id=s.tenant_id AND r.set_id=s.set_id) AS last_run_at "
        "FROM eval_sets s WHERE s.tenant_id=? ORDER BY s.created_at DESC", (tenant,))
    return rows


@dataclass
class QueryResult:
    qid: str
    query: str
    gold: List[int]
    got: List[int]
    recall: float
    rr: float
    latency_ms: float
    cos: Optional[float] = None
    # answer：库里有答案，看召回；no_answer：库里没有，看会不会硬答
    expect: str = "answer"
    false_hit: bool = False


@dataclass
class RunResult:
    run_id: str
    set_id: str
    mode: str
    top_k: int
    recall: float
    mrr: float
    avg_cos: Optional[float]
    p50_ms: int
    p95_ms: int
    hit_count: int
    query_count: int
    details: List[QueryResult] = field(default_factory=list)
    no_answer_count: int = 0
    false_hit_count: int = 0

    def as_dict(self, with_details: bool = False) -> Dict[str, Any]:
        d = {
            "run_id": self.run_id, "set_id": self.set_id, "mode": self.mode,
            "top_k": self.top_k, "recall": round(self.recall, 4),
            "mrr": round(self.mrr, 4),
            "avg_cos": round(self.avg_cos, 4) if self.avg_cos is not None else None,
            "p50_ms": self.p50_ms, "p95_ms": self.p95_ms,
            "hit_count": self.hit_count, "query_count": self.query_count,
        }
        # 误召率只对 no_answer 用例有意义：分母是 0 时给 None 而不是 0，
        # 否则"没有这类用例"会被读成"误召率为 0，很好"。
        d["no_answer_count"] = self.no_answer_count
        d["false_hit_rate"] = (round(self.false_hit_count / self.no_answer_count, 4)
                               if self.no_answer_count else None)
        if with_details:
            d["details"] = [
                {"qid": r.qid, "query": r.query, "recall": round(r.recall, 3),
                 "rr": round(r.rr, 3), "latency_ms": round(r.latency_ms, 1),
                 "gold": r.gold, "got": r.got}
                for r in self.details]
        return d


def run_eval(set_id: str, top_k: int = 5, mode: str = "hybrid",
             rerank: Optional[bool] = None, tenant: Optional[str] = None,
             persist: bool = True) -> RunResult:
    """跑一遍评估。

    mode: hybrid | vector | bm25
    注意 `per_doc_limit` 设为 top_k：生产检索页是 2（防一份文档刷屏），
    但评估要的是"系统能不能排到前面"，不是"同文档限量后的结果"。
    """
    tenant = tenant or settings.default_tenant
    srow = db.query_one(
        "SELECT * FROM eval_sets WHERE tenant_id=? AND set_id=?", (tenant, set_id))
    if not srow:
        raise ValueError(f"评估集不存在: {set_id}")
    kb_ids = [k for k in (srow["kb_ids"] or "").split(",") if k]
    qrows = db.query(
        "SELECT qid, query, gold_chunk_ids, expect FROM eval_queries "
        "WHERE tenant_id=? AND set_id=? ORDER BY qid", (tenant, set_id))
    if not qrows:
        raise ValueError("评估集里没有用例")

    from src.service.search_service import Searcher
    searcher = Searcher(tenant)
    use_vector = mode in ("hybrid", "vector")
    use_bm25 = mode in ("hybrid", "bm25")

    details: List[QueryResult] = []
    latencies: List[float] = []
    cosines: List[float] = []
    from src.eval.label import FALSE_HIT_SCORE
    for q in qrows:
        gold = [int(x) for x in (q["gold_chunk_ids"] or "").split(",") if x]
        expect = (q["expect"] or "answer")
        t0 = time.perf_counter()
        res = searcher.search(q["query"], kb_ids, top_k=top_k,
                              use_vector=use_vector, use_bm25=use_bm25,
                              rerank=bool(rerank), per_doc_limit=top_k)
        dt = (time.perf_counter() - t0) * 1000
        latencies.append(dt)
        got = [int(r["chunk_id"]) for r in res.get("results", [])]
        hit = [g for g in gold if g in got]
        recall = len(hit) / len(gold) if gold else 0.0
        rr = 0.0
        for rank, cid in enumerate(got, 1):
            if cid in gold:
                rr = 1.0 / rank
                break
        # no_answer 用例：不该返回高分块。这里用"有没有一个明显高分"判，
        # 而不是"返回非空"，因为正常检索总会返回东西，返回本身不是错误。
        false_hit = False
        if expect == "no_answer":
            tops = [r.get("vector_score") if r.get("vector_score") is not None
                    else r.get("cos") for r in (res.get("results") or [])[:1]]
            top = next((float(t) for t in tops if t is not None), None)
            false_hit = top is not None and top >= FALSE_HIT_SCORE
            # 这类样本没有 gold，recall/MRR 不参与统计，置 0 只为字段完整
            recall, rr = 0.0, 0.0
        # 归一化后向量内积即余弦，Searcher 里叫 vector_score（老接口叫 cos）
        cos = next((r.get("cos") if r.get("cos") is not None
                    else r.get("vector_score")
                    for r in res.get("results", [])
                    if (r.get("cos") is not None or r.get("vector_score") is not None)),
                   None)
        if cos is not None:
            cosines.append(float(cos))
        details.append(QueryResult(q["qid"], q["query"], gold, got,
                                   recall, rr, dt, cos, expect, false_hit))

    lat_sorted = sorted(latencies)
    p50 = int(_pct(lat_sorted, 50))
    p95 = int(_pct(lat_sorted, 95))
    # 极端情况：整集都是 no_answer 时没有可算的召回，退回全量（结果必为 0），
    # 至少不会崩，且 false_hit_rate 仍然有意义。
    answer_set = [d for d in details if d.expect == "answer"] or details
    noans = [d for d in details if d.expect == "no_answer"]
    run = RunResult(
        run_id=f"r_{int(time.time())}_{mode}",
        set_id=set_id, mode=mode, top_k=top_k,
        recall=sum(d.recall for d in answer_set) / len(answer_set),
        mrr=sum(d.rr for d in answer_set) / len(answer_set),
        avg_cos=(sum(cosines) / len(cosines)) if cosines else None,
        p50_ms=p50, p95_ms=p95,
        hit_count=sum(1 for d in answer_set if d.rr > 0),
        query_count=len(answer_set), details=details,
        no_answer_count=len(noans),
        false_hit_count=sum(1 for d in noans if d.false_hit))

    if persist:
        db.execute(
            "INSERT INTO eval_runs (tenant_id, set_id, run_id, mode, top_k, rerank, "
            "query_count, hit_count, recall, mrr, avg_cos, p50_ms, p95_ms, "
            "metrics_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (tenant, set_id, run.run_id, mode, top_k, 1 if rerank else 0,
             run.query_count, run.hit_count, run.recall, run.mrr, run.avg_cos,
             p50, p95,
             json.dumps({"per_query": run.as_dict(True)["details"],
                         "no_answer_count": run.no_answer_count,
                         "false_hit_count": run.false_hit_count},
                        ensure_ascii=False), db.utcnow()))
    return run


def _pct(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(p / 100 * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def recent_runs(set_id: Optional[str] = None, limit: int = 10,
                tenant: Optional[str] = None) -> List[Dict[str, Any]]:
    tenant = tenant or settings.default_tenant
    # 带上主键 id：run_id 形如 r_<秒级时间戳>_<mode>，同秒同模式会撞，
    # 而 A/B 对比必须有一个稳定唯一的引用。id 自增，永远不重复。
    cols = ("id, run_id, set_id, mode, top_k, rerank, recall, mrr, avg_cos, "
            "p50_ms, p95_ms, hit_count, query_count, metrics_json, created_at")
    if set_id:
        rows = db.query(
            f"SELECT {cols} FROM eval_runs "
            "WHERE tenant_id=? AND set_id=? ORDER BY id DESC LIMIT ?",
            (tenant, set_id, limit))
    else:
        rows = db.query(
            f"SELECT {cols} FROM eval_runs "
            "WHERE tenant_id=? ORDER BY id DESC LIMIT ?", (tenant, limit))
    out = []
    for r in rows:
        d = dict(r)
        # no_answer 统计在 metrics_json 里（表里没加列，避免为一个派生指标改 schema）
        try:
            m = json.loads(d.pop("metrics_json") or "{}")
        except json.JSONDecodeError:
            m = {}
        d["no_answer"] = m.get("no_answer_count")
        d["false_hit_rate"] = (round(m["false_hit_count"] / m["no_answer_count"], 4)
                               if m.get("no_answer_count") else None)
        d["rerank"] = bool(d.get("rerank"))
        out.append(d)
    return out


def compare(set_id: str, tenant: Optional[str] = None,
            mode: Optional[str] = None) -> Dict[str, Any]:
    """取最近两次**同模式**运行做对比。

    只比同模式：hybrid 和 bm25 的 recall 口径不同，混着比会得出
    "换模式后效果下降 40%" 这种没意义的结论。
    """
    tenant = tenant or settings.default_tenant
    newest = db.query_one(
        "SELECT mode FROM eval_runs WHERE tenant_id=? AND set_id=? "
        "ORDER BY id DESC LIMIT 1", (tenant, set_id))
    if newest:
        mode = mode or newest["mode"]
    sql = ("SELECT run_id, mode, top_k, recall, mrr, avg_cos, p50_ms, created_at "
           "FROM eval_runs WHERE tenant_id=? AND set_id=?")
    params: List[Any] = [tenant, set_id]
    if mode:
        sql += " AND mode=?"
        params.append(mode)
    rows = db.query(sql + " ORDER BY id DESC LIMIT 2", tuple(params))
    if len(rows) < 2:
        return {"ok": False,
                "reason": f"模式 {mode or '任意'} 至少需要两次运行才能对比", "runs": rows}
    cur, prev = rows[0], rows[1]
    return {
        "ok": True,
        "current": cur, "previous": prev,
        "delta": {
            "recall": round((cur["recall"] or 0) - (prev["recall"] or 0), 4),
            "mrr": round((cur["mrr"] or 0) - (prev["mrr"] or 0), 4),
            "p50_ms": (cur["p50_ms"] or 0) - (prev["p50_ms"] or 0),
        },
    }


_RUN_COLS = ("id, run_id, set_id, mode, top_k, rerank, recall, mrr, avg_cos, "
             "p50_ms, p95_ms, hit_count, query_count, metrics_json, created_at")


def _load_run(ref: Any, tenant: str) -> Optional[Dict[str, Any]]:
    """按主键 id 或 run_id 取一次运行。id 优先（唯一），run_id 兜底（老链接）。"""
    row = None
    if isinstance(ref, int) or (isinstance(ref, str) and ref.isdigit()):
        row = db.query_one(
            f"SELECT {_RUN_COLS} FROM eval_runs WHERE tenant_id=? AND id=?",
            (tenant, int(ref)))
    if not row and ref not in (None, ""):
        row = db.query_one(
            f"SELECT {_RUN_COLS} FROM eval_runs WHERE tenant_id=? AND run_id=?",
            (tenant, str(ref)))
    if not row:
        return None
    d = dict(row)
    try:
        metrics = json.loads(d.pop("metrics_json") or "{}")
    except json.JSONDecodeError:
        metrics = {}
    d["rerank"] = bool(d.get("rerank"))
    d["false_hit_rate"] = (round(metrics["false_hit_count"]
                                 / metrics["no_answer_count"], 4)
                           if metrics.get("no_answer_count") else None)
    d["no_answer"] = metrics.get("no_answer_count")
    d["details"] = metrics.get("per_query") or []
    return d


def _rank_of_first_gold(got: Sequence[int], gold: Sequence[int]) -> Optional[int]:
    gs = set(gold)
    for i, cid in enumerate(got, 1):
        if cid in gs:
            return i
    return None


def _brief(r: Dict[str, Any]) -> Dict[str, Any]:
    return {k: r.get(k) for k in
            ("id", "run_id", "set_id", "mode", "top_k", "rerank", "recall",
             "mrr", "avg_cos", "p50_ms", "p95_ms", "hit_count", "query_count",
             "no_answer", "false_hit_rate", "created_at")}


def pairwise(a_ref: Any, b_ref: Any, tenant: Optional[str] = None,
             top_diff: int = 8) -> Dict[str, Any]:
    """两次指定运行的并排对比（A 基准 / B 对比）。

    与 `compare()` 的区别：`compare()` 只会取"最近两次同模式"，用来做
    "刚改完有没有变差"的自检；这里接受任意两次指定运行，是人工归因用的——
    改完分块策略、换模型、开重排，都要能选出改动前那一次当基准。

    可比性判断（不做静默兜底，全部显式告知前端）：
      - `set_id` 不同 → `comparable=False`，只给聚合数字并写明"不可比"；
        不同集的 query 和 gold 都不一样，逐条差异算出来是噪声。
      - 模式不同 → 仍可比（同一套 query/gold），但给出警告：绝对分数口径不同。
      - 某一侧没有 per_query 明细（早期运行）→ 逐条对比跳过，仅聚合。
    """
    tenant = tenant or settings.default_tenant
    a = _load_run(a_ref, tenant)
    b = _load_run(b_ref, tenant)
    if not a:
        raise ValueError(f"运行不存在: {a_ref}")
    if not b:
        raise ValueError(f"运行不存在: {b_ref}")

    warnings: List[str] = []
    comparable = True
    if a["set_id"] != b["set_id"]:
        comparable = False
        warnings.append(
            f"两次运行用的不是同一个评估集（{a['set_id']} vs {b['set_id']}），"
            "用例与 gold 都不同，逐条差异和分数差值都不能当结论。")
    if a["mode"] != b["mode"]:
        warnings.append(
            f"检索模式不同（{a['mode']} vs {b['mode']}）：同一套用例仍可逐条对比，"
            "但绝对分数口径不同，p50/p95 差异也含模式本身的开销。")
    if a["rerank"] != b["rerank"]:
        warnings.append(
            f"重排开关不同（{a['rerank']} → {b['rerank']}）：延迟差值主要是重排开销，"
            "不要当成检索本身变慢。")
    if a["top_k"] != b["top_k"]:
        warnings.append(f"top_k 不同（{a['top_k']} vs {b['top_k']}）："
                        "recall 分母相同但可捞的坑位不同。")

    da = {d["qid"]: d for d in a["details"] if d.get("qid")}
    dbb = {d["qid"]: d for d in b["details"] if d.get("qid")}
    has_detail = bool(da) and bool(dbb)
    if not has_detail and comparable:
        warnings.append("至少一侧没有逐条明细（早期运行未存），只能比聚合指标。")

    diff: List[Dict[str, Any]] = []
    # 只有同集才逐条比：不同集里 qid 会重复（都是 q000、q001），
    # 但指向的是完全不同的 query，按 qid 对齐等于把噪声当结论。
    if has_detail and comparable:
        for qid in sorted(set(da) & set(dbb)):
            x, y = da[qid], dbb[qid]
            ra, rb = float(x.get("rr") or 0), float(y.get("rr") or 0)
            diff.append({
                "qid": qid,
                "query": y.get("query") or x.get("query") or "",
                "rr_a": ra, "rr_b": rb, "drr": round(rb - ra, 4),
                "recall_a": x.get("recall"), "recall_b": y.get("recall"),
                "rank_a": _rank_of_first_gold(x.get("got") or [],
                                              x.get("gold") or []),
                "rank_b": _rank_of_first_gold(y.get("got") or [],
                                              y.get("gold") or []),
                "gold": y.get("gold") or x.get("gold") or [],
                "ms_a": x.get("latency_ms"), "ms_b": y.get("latency_ms"),
            })
    gain = [d for d in diff if d["drr"] > 0]
    loss = [d for d in diff if d["drr"] < 0]
    gain.sort(key=lambda d: -d["drr"])
    loss.sort(key=lambda d: d["drr"])

    def _delta(k: str, nd: int = 4) -> Optional[float]:
        va, vb = a.get(k), b.get(k)
        if va is None or vb is None:
            return None
        return round(float(vb) - float(va), nd)

    return {
        "ok": True,
        "comparable": comparable,
        "warnings": warnings,
        "a": _brief(a), "b": _brief(b),
        "delta": {
            "recall": _delta("recall"), "mrr": _delta("mrr"),
            "avg_cos": _delta("avg_cos"),
            "p50_ms": _delta("p50_ms", 0), "p95_ms": _delta("p95_ms", 0),
            "hit_count": _delta("hit_count", 0),
            "false_hit_rate": _delta("false_hit_rate"),
        },
        "queries": {
            "common": len(diff),
            "only_a": len(set(da) - set(dbb)),
            "only_b": len(set(dbb) - set(da)),
            "gain": len(gain), "loss": len(loss),
            "same": len(diff) - len(gain) - len(loss),
        },
        "gains": gain[:top_diff],
        "losses": loss[:top_diff],
    }


__all__ = ["build_silver_set", "list_sets", "run_eval", "recent_runs",
           "compare", "pairwise", "RunResult", "QueryResult"]
