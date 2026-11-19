"""badcase 回流：把"用户觉得不对"的样本变成"有标准答案"的评估用例。

为什么必须有这一层：silver 集（§16.4）的 query 是从标题反推的，天然带着
"答案就在标题下面"的泄漏，只能用来做改前改后的相对比较。要判断"重排到底
值不值、分块改得好不好"，必须有一批**人看过、金标准是人挑的**用例。

四个信号源，按可靠度排序：

1. `feedback=-1`     用户明确点了"没用"。最贵，也最可信；
2. `grounded < 40`   对话答了但引用对不上，多半是召回跑偏；
3. `top_score < .45` 最高分都上不去，可能库里真没有，也可能是切块没切对；
4. silver 未命中     自动派生集里 recall<1 的那几条，需人工复核是"检索差"
                     还是"gold 标错"——这两种结论对下一步动作完全相反。

前三个来自 `traces`（真实使用产生），第四个是自检。去重后进队列，人工在
「评估」页逐个勾 gold；标完写进 `manual` 集，之后所有 A/B 都用它。
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

from config import settings
from src.core import db, log

logger = log.get("eval.label")

MANUAL_SET = "manual"
# 演示样本的会话标记（scripts/demo_badcase.py 写入）：真实检索结果 + 模拟的负反馈
DEMO_CONV = "demo"

# 低置信阈值。定得太高会把正常样本也捞进队列，人工成本翻倍；
# 太低则漏掉真 badcase。这两个数是按本库实测分布（top1 余弦 0.53~0.74）取的。
LOW_TOP_SCORE = 0.45
LOW_GROUNDED = 40
# 判定"误召"的分数线：no_answer 的 query 仍返回了高于此分的 top1
FALSE_HIT_SCORE = 0.55

_SPACE = re.compile(r"[\s\u3000]+")


def norm_query(q: str) -> str:
    """归一化后再做去重键。

    为什么不能直接拿原文做 key：检索页复制粘贴会带前后空格，对话里会带
    全角逗号，同一句话能产生三四个不同的 qid，标注队列里就会重复出现。
    """
    return _SPACE.sub("", (q or "").strip()).lower()


def qid_for(query: str) -> str:
    return "m_" + hashlib.sha1(norm_query(query).encode("utf-8")).hexdigest()[:10]


# ---------------------------------------------------------------- 待标注队列
def _labeled_qids(set_id: str, tenant: str) -> Dict[str, str]:
    rows = db.query(
        "SELECT qid, query FROM eval_queries WHERE tenant_id=? AND set_id=?",
        (tenant, set_id))
    return {norm_query(r["query"]): r["qid"] for r in rows}


def queue(limit: int = 50, tenant: Optional[str] = None,
          include_silver: bool = True,
          sources: Sequence[str] = ("feedback", "grounded", "lowscore",
                                    "silver")) -> Dict[str, Any]:
    """待标注队列。

    返回 `{"items": [...], "total": n, "skipped": {...}}`。
    去重按归一化后的 query 文本；已在 manual 集里的直接跳过。
    """
    tenant = tenant or settings.default_tenant
    done = _labeled_qids(MANUAL_SET, tenant)
    seen: Dict[str, Dict[str, Any]] = {}

    def _push(item: Dict[str, Any]) -> None:
        key = norm_query(item["query"])
        if not key or key in done:
            return
        old = seen.get(key)
        # 同一句话从多个信号冒出来时，保留更"贵"的那个来源
        if old is None or _rank(item["reason"]) < _rank(old["reason"]):
            seen[key] = item
        elif old is not None:
            old["also"].append(item["reason"])
            old["detail"] = f"{old['detail']}；{item['detail']}"

    if "feedback" in sources or "grounded" in sources or "lowscore" in sources:
        rows = db.query(
            "SELECT trace_id, raw_query, kb_ids, top_score, grounded, feedback, "
            "conv_id, created_at FROM traces WHERE tenant_id=? "
            "AND (feedback=-1 OR coalesce(grounded,100)<? OR "
            "     coalesce(top_score,1)<?) "
            "ORDER BY id DESC LIMIT 400",
            (tenant, LOW_GROUNDED, LOW_TOP_SCORE))
        for r in rows:
            tags, detail = [], []
            if r["feedback"] == -1 and "feedback" in sources:
                tags.append("feedback")
                detail.append("用户点了没用")
            if (r["grounded"] is not None and r["grounded"] < LOW_GROUNDED
                    and "grounded" in sources):
                tags.append("grounded")
                detail.append(f"接地 {r['grounded']}%")
            if (r["top_score"] is not None and r["top_score"] < LOW_TOP_SCORE
                    and "lowscore" in sources):
                tags.append("lowscore")
                detail.append(f"最高分 {round(float(r['top_score']), 2)}")
            if not tags:
                continue
            # 演示样本要自报家门：它是真实检索结果，但没人真问过这个问题，
            # 标进人工集会污染评估（由 demo_badcase.py 生成）
            if (r["conv_id"] or "") == DEMO_CONV:
                detail.append("演示数据")
            _push({
                "qid": qid_for(r["raw_query"]),
                "query": r["raw_query"],
                "reason": tags[0],
                "also": tags[1:],
                "detail": " / ".join(detail),
                "kb_ids": [k for k in (r["kb_ids"] or "").split(",") if k],
                "trace_id": r["trace_id"],
                "created_at": r["created_at"],
            })

    if include_silver and "silver" in sources:
        # silver 集整体进队列，作为"复核"而非"发现"。
        #
        # 为什么不只挑没命中的：silver 的 query 由标题派生、gold 取标题下前 5 块，
        # 这两个假设都可能是错的（标题不是用户会问的话；前 5 块未必覆盖答案）。
        # 只复核失败样本，等于承认了成功样本一定对——其实它们可能只是碰巧命中。
        # 所以全部过一遍，人工成本靠"一键接受"压下来：读一眼候选，对就接受。
        # 只复核"每个库范围下最新的那个 silver 集"：旧的已被取代，纳进来
        # 只是同一批问题重复出现（且旧集还带着当时没清洗的脏标题）。
        for r in db.query(
                "SELECT q.set_id, q.qid, q.query, q.gold_chunk_ids, s.kb_ids "
                "FROM eval_queries q JOIN eval_sets s "
                "  ON s.tenant_id=q.tenant_id AND s.set_id=q.set_id "
                "WHERE q.tenant_id=? AND s.origin='silver' "
                "  AND s.created_at = (SELECT max(t.created_at) FROM eval_sets t "
                "      WHERE t.tenant_id=s.tenant_id AND t.origin='silver' "
                "        AND t.kb_ids=s.kb_ids) "
                "ORDER BY q.qid",
                (tenant,)):
            gold = [int(x) for x in (r["gold_chunk_ids"] or "").split(",") if x]
            _push({
                "qid": qid_for(r["query"]),
                "query": r["query"],
                "reason": "silver",
                "also": [],
                "detail": f"silver 自动标注 {len(gold)} 块，待复核",
                "kb_ids": [k for k in (r["kb_ids"] or "").split(",") if k],
                "trace_id": None,
                "silver_gold": gold,
                "created_at": None,
            })

    items = sorted(seen.values(),
                   key=lambda x: (_rank(x["reason"]), -len(x.get("also") or [])))
    return {"items": items[:limit], "total": len(items),
            "skipped": {"already_labeled": len(done)}}


def _rank(reason: str) -> int:
    return {"feedback": 0, "grounded": 1, "lowscore": 2, "silver": 3}.get(reason, 9)


# ---------------------------------------------------------------- 候选与标注
def candidates(query: str, kb_ids: Optional[Sequence[str]] = None,
               top_k: int = 8, tenant: Optional[str] = None,
               with_silver_gold: bool = False) -> Dict[str, Any]:
    """给一条 query 拉候选块，供人工勾 gold。

    `with_silver_gold` 只在复核 silver 用例时为 True：此时把自动标注的块
    标出来（而不是预勾选），人能一眼看出"自动标的和我读到的差在哪"。
    默认 False —— 对真实 badcase 不该给任何暗示，否则等于没审。
    """
    tenant = tenant or settings.default_tenant
    from src.service.search_service import Searcher
    kb_ids = list(kb_ids or [])
    res = Searcher(tenant).search(query, kb_ids, top_k=top_k,
                                  per_doc_limit=max(top_k, 6))
    hits = []
    for i, r in enumerate(res.get("results") or [], 1):
        hits.append({
            "rank": i,
            "chunk_id": int(r["chunk_id"]),
            "doc_id": r.get("doc_id"),
            "kb_id": r.get("kb_id"),
            "title": r.get("title") or "",
            "heading_path": r.get("heading_path") or "",
            "start_line": (r.get("location") or {}).get("start_line"),
            "end_line": (r.get("location") or {}).get("end_line"),
            "score": round(float(r.get("score") or 0), 4),
            "cos": (round(float(r["vector_score"]), 4)
                    if r.get("vector_score") is not None else None),
            "bm25": (round(float(r["bm25_score"]), 3)
                     if r.get("bm25_score") is not None else None),
            "preview": _clip(r.get("content") or "", 260),
        })
    out = {"query": query, "hits": hits,
           "timings": {k: v for k, v in (res.get("timings") or {}).items()
                       if k != "vector_kbs"}}
    if with_silver_gold:
        out["silver_gold"] = _silver_gold(query, tenant)
    return out


def _silver_gold(query: str, tenant: str) -> List[int]:
    row = db.query_one(
        "SELECT q.gold_chunk_ids FROM eval_queries q JOIN eval_sets s "
        "  ON s.tenant_id=q.tenant_id AND s.set_id=q.set_id "
        "WHERE q.tenant_id=? AND s.origin='silver' AND q.query=? LIMIT 1",
        (tenant, query))
    return [int(x) for x in ((row["gold_chunk_ids"] if row else "") or "").split(",") if x]


def trace_snapshot(trace_id: str, tenant: Optional[str] = None,
                   preview_chars: int = 240) -> Optional[Dict[str, Any]]:
    """还原某次真实检索"当时返回了什么"。

    为什么必须有这一层：标注时界面上给的候选是**现在**重跑的结果。如果这中间
    改过分块、换过模型、重建过索引，候选就已经不是用户当时看到的那批了——
    人对着新结果勾 gold，标的是"现在的系统"，而不是那条 badcase 本身。

    `traces.result_json` 只存轻量字段（正文不进 trace，否则几天就能撑到 GB 级），
    所以正文按 chunk_id 现取；取不到说明重建后该块已被删，显式标 `missing`
    而不是静默少一条——那会让人以为"当时只返回了 7 条"。
    """
    tenant = tenant or settings.default_tenant
    row = db.query_one(
        "SELECT trace_id, conv_id, kb_ids, raw_query, rewritten_query, "
        "result_json, candidates_json, timings_json, top_score, grounded, "
        "feedback, model, prompt_version, answer_chars, created_at "
        "FROM traces WHERE tenant_id=? AND trace_id=?", (tenant, trace_id))
    if not row:
        return None
    try:
        items = json.loads(row["result_json"] or "[]")
    except json.JSONDecodeError:
        items = []
    try:
        meta_extra = json.loads(row["candidates_json"] or "{}")
    except json.JSONDecodeError:
        meta_extra = {}
    try:
        timings = json.loads(row["timings_json"] or "{}")
    except json.JSONDecodeError:
        timings = {}

    ids = []
    for it in items:
        try:
            ids.append(int(it.get("chunk_id")))
        except (TypeError, ValueError):
            continue
    chunks: Dict[int, Any] = {}
    if ids:
        ph = ",".join("?" for _ in ids)
        for c in db.query(
                "SELECT c.id, c.heading_path, c.content, c.start_line, "
                "  c.end_line, c.deleted_at, d.title "
                "FROM chunks c LEFT JOIN documents d "
                "  ON d.tenant_id=c.tenant_id AND d.kb_id=c.kb_id "
                " AND d.doc_id=c.doc_id "
                f"WHERE c.tenant_id=? AND c.id IN ({ph})", (tenant, *ids)):
            chunks[int(c["id"])] = c

    hits = []
    for i, it in enumerate(items, 1):
        try:
            cid = int(it.get("chunk_id"))
        except (TypeError, ValueError):
            continue
        c = chunks.get(cid)
        vs = it.get("vector_score")
        title = ((c["title"] if c else it.get("title")) or "").strip()
        hp = ((c["heading_path"] if c else it.get("heading_path")) or "").strip()
        # 文档名已经作为 title 显示，heading_path 里再带一遍「文档 > 章节」只是噪声
        if title and hp.startswith(title):
            from src.core.text import strip_doc_title
            hp = strip_doc_title(title, hp)
        hits.append({
            "rank": i,
            "chunk_id": cid,
            "doc_id": it.get("doc_id"),
            "kb_id": it.get("kb_id"),
            "title": title,
            "heading_path": hp,
            "start_line": (c["start_line"] if c else it.get("start_line")),
            "end_line": (c["end_line"] if c else it.get("end_line")),
            "score": round(float(it.get("score") or 0), 4),
            "cos": round(float(vs), 4) if vs is not None else None,
            "bm25": (round(float(it["bm25_score"]), 3)
                     if it.get("bm25_score") is not None else None),
            # 块还在但文档已删（重建/下线）：结构仍在，只是不再是可引用的证据
            "missing": c is None or c["deleted_at"] is not None,
            "preview": _clip((c["content"] if c else "") or "", preview_chars),
        })
    return {
        "trace_id": row["trace_id"],
        "query": row["raw_query"],
        "rewritten_query": row["rewritten_query"],
        "kb_ids": [k for k in (row["kb_ids"] or "").split(",") if k],
        "conv_id": row["conv_id"],
        "top_score": row["top_score"],
        "grounded": row["grounded"],
        "feedback": row["feedback"],
        "model": row["model"],
        "answer_chars": row["answer_chars"],
        "candidates": meta_extra.get("count"),
        "timings": {k: v for k, v in timings.items() if k != "vector_kbs"},
        "created_at": row["created_at"],
        "hits": hits,
        "missing_count": sum(1 for h in hits if h["missing"]),
    }


def _clip(text: str, n: int) -> str:
    text = _SPACE.sub(" ", text.replace("\n", " ")).strip()
    return text if len(text) <= n else text[:n] + "…"


def save(query: str, gold_chunk_ids: Iterable[int], *, expect: str = "answer",
         kb_ids: Optional[Sequence[str]] = None, trace_id: Optional[str] = None,
         tags: str = "", labeler: str = "human",
         tenant: Optional[str] = None) -> Dict[str, Any]:
    """写一条人工标注用例（同 query 重复标注走更新而非报错）。"""
    tenant = tenant or settings.default_tenant
    query = (query or "").strip()
    if not query:
        raise ValueError("query 不能为空")
    if expect not in ("answer", "no_answer"):
        raise ValueError(f"expect 只能是 answer / no_answer，收到 {expect}")
    gold = sorted({int(x) for x in gold_chunk_ids if str(x).strip()})
    if expect == "answer" and not gold:
        raise ValueError("标为 answer 时至少要选一个 gold 块；库里没有就选 no_answer")

    _ensure_set(kb_ids or [], tenant)
    qid = qid_for(query)
    now = db.utcnow()
    exist = db.query_one(
        "SELECT id FROM eval_queries WHERE tenant_id=? AND set_id=? AND qid=?",
        (tenant, MANUAL_SET, qid))
    if exist:
        db.execute(
            "UPDATE eval_queries SET query=?, gold_chunk_ids=?, tags=?, expect=?, "
            "source_trace=?, labeled_at=?, labeler=? WHERE id=?",
            (query, ",".join(str(g) for g in gold), tags, expect,
             trace_id or None, now, labeler, int(exist["id"])))
        action = "updated"
    else:
        db.execute(
            "INSERT INTO eval_queries (tenant_id, set_id, qid, query, "
            "gold_chunk_ids, tags, expect, source_trace, labeled_at, labeler, "
            "created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (tenant, MANUAL_SET, qid, query, ",".join(str(g) for g in gold),
             tags, expect, trace_id or None, now, labeler, now))
        action = "inserted"
    _sync_set_kbs(kb_ids or [], tenant)
    logger.info("标注写入 qid=%s expect=%s gold=%s (%s)",
                qid, expect, len(gold), action)
    return {"qid": qid, "action": action, "gold": gold, "expect": expect}


def _ensure_set(kb_ids: Sequence[str], tenant: str) -> None:
    row = db.query_one(
        "SELECT set_id, kb_ids, origin FROM eval_sets WHERE tenant_id=? AND set_id=?",
        (tenant, MANUAL_SET))
    now = db.utcnow()
    if not row:
        db.execute(
            "INSERT INTO eval_sets (tenant_id, set_id, name, kb_ids, origin, "
            "description, created_at) VALUES (?,?,?,?,?,?,?)",
            (tenant, MANUAL_SET, "人工标注集",
             ",".join(k for k in kb_ids if k), "manual",
             "badcase 回流：由「评估」页逐条勾选 gold。与 silver 集不同，"
             "这批 gold 是人看过的，可作为重排/分块 A/B 的判据。", now))


def _sync_set_kbs(kb_ids: Sequence[str], tenant: str) -> None:
    """把新出现的 kb 并进集合范围。

    不并进去会静默搜不到——bench 只按 `eval_sets.kb_ids` 检索，
    新增的用例若来自别的库，跑分时那些块根本不在候选里。
    """
    row = db.query_one(
        "SELECT kb_ids FROM eval_sets WHERE tenant_id=? AND set_id=?",
        (tenant, MANUAL_SET))
    if not row:
        return
    cur = [k for k in (row["kb_ids"] or "").split(",") if k]
    add = [k for k in kb_ids if k and k not in cur]
    if add:
        db.execute(
            "UPDATE eval_sets SET kb_ids=? WHERE tenant_id=? AND set_id=?",
            (",".join(cur + add), tenant, MANUAL_SET))


def remove(query: str, tenant: Optional[str] = None) -> int:
    """撤回一条标注（标错了要能改回来，否则人会不敢标）。"""
    tenant = tenant or settings.default_tenant
    db.execute(
        "DELETE FROM eval_queries WHERE tenant_id=? AND set_id=? AND qid=?",
        (tenant, MANUAL_SET, qid_for(query)))
    return 1


def get_label(query: str, tenant: Optional[str] = None) -> Optional[Dict[str, Any]]:
    tenant = tenant or settings.default_tenant
    row = db.query_one(
        "SELECT * FROM eval_queries WHERE tenant_id=? AND set_id=? AND qid=?",
        (tenant, MANUAL_SET, qid_for(query)))
    if not row:
        return None
    d = dict(row)
    d["gold"] = [int(x) for x in (d.get("gold_chunk_ids") or "").split(",") if x]
    return d


def stats(tenant: Optional[str] = None) -> Dict[str, Any]:
    tenant = tenant or settings.default_tenant
    q = db.query_one(
        "SELECT count(*) n, "
        "sum(case when expect='no_answer' then 1 else 0 end) noans "
        "FROM eval_queries WHERE tenant_id=? AND set_id=?",
        (tenant, MANUAL_SET))
    total = int(q["n"] or 0) if q else 0
    noans = int(q["noans"] or 0) if q else 0
    fb = db.query_one(
        "SELECT sum(case when feedback=1 then 1 else 0 end) good, "
        "sum(case when feedback=-1 then 1 else 0 end) bad, count(*) n "
        "FROM traces WHERE tenant_id=? AND feedback IS NOT NULL", (tenant,))
    pend = queue(limit=1, tenant=tenant)
    return {
        "labeled": total,
        "answer": total - noans,
        "no_answer": noans,
        "pending": pend["total"],
        "feedback": {"good": int((fb["good"] or 0) if fb else 0),
                     "bad": int((fb["bad"] or 0) if fb else 0)},
        "target": 50,
    }
