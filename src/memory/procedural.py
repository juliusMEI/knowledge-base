"""过程记忆：把每次检索/回答的链路完整落库。

为什么值得存全链路而不是只存"最后的 top_k"：
* 召回错了要能看出是向量分不够、BM25 没命中，还是融合后被截掉；
* 调参（RRF k、min_score、rerank）需要历史分布做对照，否则只能凭感觉；
* 稳定记忆必须有来源凭证（`source_trace`），否则一条错记忆无法追溯是谁、
  在什么时候、基于哪次检索产生的。

写入是**同步但不阻塞主流程**的：一条 insert，几十微秒，比开线程便宜。
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from src.core import db, log
from src.core.repo import Repo, new_id

logger = log.get("memory.procedural")


class TraceRepo(Repo):
    table = "traces"

    def save(self, *, raw_query: str, conv_id: str = "",
             kb_ids: str = "", rewritten_query: str = "",
             filters: Optional[Dict[str, Any]] = None,
             timings: Optional[Dict[str, Any]] = None,
             candidates: int = 0,
             results: Optional[List[Dict[str, Any]]] = None,
             prompt_version: str = "", model: str = "",
             answer_chars: int = 0, grounded: Optional[int] = None,
             trace_id: Optional[str] = None) -> str:
        trace_id = trace_id or new_id("t_")
        results = results or []
        top_score = None
        for r in results[:1]:
            top_score = r.get("vector_score") if r.get("vector_score") is not None \
                else r.get("score")
        # 只留轻量字段：正文不进 trace，否则 15 天就能撑到几个 GB
        slim = [{
            "chunk_id": r.get("chunk_id"), "doc_id": r.get("doc_id"),
            "kb_id": r.get("kb_id"), "title": r.get("title"),
            "heading_path": r.get("heading_path"),
            "score": r.get("score"), "vector_score": r.get("vector_score"),
            "bm25_score": r.get("bm25_score"), "sources": r.get("sources"),
            "start_line": (r.get("location") or {}).get("start_line"),
            "end_line": (r.get("location") or {}).get("end_line"),
        } for r in results]
        db.execute(
            "INSERT INTO traces (tenant_id, trace_id, conv_id, kb_ids, raw_query, "
            "rewritten_query, filters_json, timings_json, candidates_json, "
            "result_json, top_score, prompt_version, model, answer_chars, "
            "grounded, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (self.tenant_id, trace_id, conv_id or None, kb_ids, raw_query,
             rewritten_query or None,
             json.dumps(filters or {}, ensure_ascii=False),
             json.dumps(timings or {}, ensure_ascii=False),
             json.dumps({"count": candidates}, ensure_ascii=False),
             json.dumps(slim, ensure_ascii=False),
             float(top_score) if isinstance(top_score, (int, float)) else None,
             prompt_version or None, model or None, int(answer_chars or 0),
             grounded, db.utcnow()))
        return trace_id

    def get(self, trace_id: str) -> Optional[Dict[str, Any]]:
        row = db.query_one(
            "SELECT * FROM traces WHERE tenant_id=? AND trace_id=?",
            (self.tenant_id, trace_id))
        if not row:
            return None
        data = dict(row)
        for k in ("filters_json", "timings_json", "candidates_json",
                  "result_json"):
            try:
                data[k.replace("_json", "")] = json.loads(data.get(k) or "null")
            except json.JSONDecodeError:
                data[k.replace("_json", "")] = None
        return data

    def recent(self, limit: int = 30, conv_id: Optional[str] = None
               ) -> List[Dict[str, Any]]:
        sql = ("SELECT trace_id, conv_id, kb_ids, raw_query, rewritten_query, "
               "top_score, feedback, model, prompt_version, answer_chars, "
               "grounded, timings_json, created_at FROM traces WHERE tenant_id=?")
        params: List[Any] = [self.tenant_id]
        if conv_id:
            sql += " AND conv_id=?"
            params.append(conv_id)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        out = []
        for r in db.query(sql, params):
            d = dict(r)
            try:
                d["timings"] = json.loads(d.pop("timings_json") or "{}")
            except json.JSONDecodeError:
                d["timings"] = {}
            out.append(d)
        return out

    def feedback(self, trace_id: str, value: int) -> Dict[str, Any]:
        db.execute(
            "UPDATE traces SET feedback=? WHERE tenant_id=? AND trace_id=?",
            (int(value), self.tenant_id, trace_id))
        row = self.get(trace_id)
        if not row:
            return {}
        # 负反馈是重要信号：把来源标记出来，供记忆审核时参考
        if int(value) < 0 and row.get("conv_id"):
            logger.info("负反馈 trace=%s conv=%s", trace_id, row["conv_id"])
        return {"trace_id": trace_id, "feedback": int(value)}

    def stats(self, days: int = 7) -> Dict[str, Any]:
        row = db.query_one(
            "SELECT count(*) n, avg(top_score) avg_score, "
            "sum(case when feedback=1 then 1 else 0 end) good, "
            "sum(case when feedback=-1 then 1 else 0 end) bad, "
            "avg(case when grounded is not null then grounded end) avg_grounded "
            "FROM traces WHERE tenant_id=? AND created_at >= date('now', ?)",
            (self.tenant_id, f"-{int(days)} day"))
        d = dict(row) if row else {}
        for k in ("avg_score", "avg_grounded"):
            if d.get(k) is not None:
                d[k] = round(float(d[k]), 4)
        return {"window_days": days, **(d or {})}
