"""检索服务：向量 + BM25 双路召回，RRF 融合。

为什么不用"向量分数直接排序"：
* 向量分数只在同一模型内可比，跨库拼接后无意义；
* BM25 与余弦分数尺度完全不同，线性加权需要调参且不稳定。
RRF（Reciprocal Rank Fusion）只用排名不用分数，无需标定，工程上更稳。

返回结构里带 `trace`（各路候选数、耗时、命中来源），目的是让"为什么召回这条"
可解释——这是后续做记忆系统和效果分析的前提。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from config import settings
from src.core import ctx, db, log
from src.core.errors import InvalidArgument
from src.core.repo import ChunkRepo, KBRepo
from src.core.text import short_heading, strip_doc_title
from src.index import fts as fts_mod
from src.index.embedder import Embedder
from src.index.manager import IndexManager

logger = log.get("search")


@dataclass
class Candidate:
    chunk_id: int
    score: float = 0.0
    sources: List[str] = field(default_factory=list)
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rank_vector: Optional[int] = None
    rank_bm25: Optional[int] = None


class Searcher:
    def __init__(self, tenant_id: Optional[str] = None) -> None:
        self.tenant = tenant_id or ctx.tenant() or settings.default_tenant
        self.kb_repo = KBRepo(self.tenant)
        self.chunk_repo = ChunkRepo(self.tenant)
        self.index = IndexManager.instance()

    # ---------------- 权限收口 ----------------
    def allowed_kbs(self, requested: Optional[Sequence[str]] = None,
                    min_clearance: int = 1) -> List[str]:
        """唯一权限入口：任何检索都必须经过这里拿 kb 白名单。

        前端不显示无权限的库是"体验"，这里才是"安全"。缺了这层，
        改一下请求体的 kb_ids 就能拿到全公司文档。
        """
        all_kbs = {k["kb_id"]: k for k in self.kb_repo.list()}
        allowed = [
            kb_id for kb_id, k in all_kbs.items()
            if k["status"] == "active" and int(k["min_clearance"]) <= min_clearance
        ]
        if not requested:
            return allowed
        wanted = [k for k in requested if k]
        denied = [k for k in wanted if k not in allowed]
        if denied:
            logger.warning("拒绝越权知识库访问: %s", denied)
        return [k for k in wanted if k in allowed]

    # ---------------- 主入口 ----------------
    def search(self, query: str, kb_ids: Optional[Sequence[str]] = None,
               top_k: Optional[int] = None, min_score: Optional[float] = None,
               use_vector: Optional[bool] = None,
               use_bm25: Optional[bool] = None,
               doc_filter: Optional[str] = None,
               rerank: Optional[bool] = None,
               per_doc_limit: int = 2) -> Dict[str, Any]:
        t0 = time.perf_counter()
        query = (query or "").strip()
        if not query:
            raise InvalidArgument("查询不能为空")
        top_k = int(top_k or settings.default_top_k)
        top_k = max(1, min(top_k, 50))
        min_score = settings.min_score if min_score is None else float(min_score)
        use_vector = settings.enable_vector if use_vector is None else bool(use_vector)
        use_bm25 = settings.enable_bm25 if use_bm25 is None else bool(use_bm25)
        # KB_ENABLE_VECTOR / KB_ENABLE_BM25 表达的是"这个部署有没有该能力"，
        # 属于硬约束：请求级、库级、数据库设置都不能把它重新打开。
        # 收口放在 Searcher 而不是 web 层，评估脚本 / CLI 同样无法绕过。
        # 另一个作用是让 embedder 失败时提示的 "KB_ENABLE_VECTOR=0 走纯 BM25"
        # 真正生效——之前 web 层总会显式传值，环境变量被完全架空。
        if use_vector and not settings.enable_vector:
            logger.info("KB_ENABLE_VECTOR=0：向量召回已禁用，降级为纯 BM25")
            use_vector = False
        if use_bm25 and not settings.enable_bm25:
            logger.info("KB_ENABLE_BM25=0：BM25 召回已禁用")
            use_bm25 = False
        if not use_vector and not use_bm25:
            logger.warning("向量与 BM25 均被禁用，本次检索不会召回任何结果")

        kbs = self.allowed_kbs(kb_ids)
        if not kbs:
            return {"query": query, "results": [], "total": 0,
                    "trace": {"reason": "no_allowed_kb"}}

        timings: Dict[str, float] = {}
        candidates: Dict[int, Candidate] = {}
        idx = None

        # ---- 向量召回（跨库：逐库检索后合并，按分数重排名） ----
        if use_vector:
            ts = time.perf_counter()
            merged: List[tuple[int, float]] = []
            qvec = None
            usable = 0
            for kb_id in kbs:
                try:
                    idx = self.index.get(kb_id, create_if_missing=False)
                except Exception as exc:
                    logger.warning("知识库 %s 向量索引不可用，跳过: %s", kb_id, exc)
                    continue
                if idx.count == 0:
                    continue
                if qvec is None:
                    qvec = Embedder.instance().encode_one(query, normalize=True)
                usable += 1
                merged.extend(
                    (h.chunk_id, h.score)
                    for h in idx.search(qvec, top_k=max(settings.recall_k, top_k * 4))
                )
            if merged:
                merged.sort(key=lambda x: -x[1])
                for rank, (cid, score) in enumerate(
                        merged[: max(settings.recall_k, top_k * 4)], 1):
                    c = candidates.setdefault(cid, Candidate(cid))
                    c.vector_score = score
                    c.rank_vector = rank
                    if "vector" not in c.sources:
                        c.sources.append("vector")
            timings["vector_ms"] = round((time.perf_counter() - ts) * 1000, 2)
            timings["vector_kbs"] = usable

        # ---- BM25 召回 ----
        if use_bm25:
            ts = time.perf_counter()
            hits = fts_mod.search(query, kbs, limit=max(settings.recall_k, top_k * 4))
            for rank, h in enumerate(hits, 1):
                c = candidates.setdefault(h.chunk_id, Candidate(h.chunk_id))
                c.bm25_score = h.score
                c.rank_bm25 = rank
                if "bm25" not in c.sources:
                    c.sources.append("bm25")
            timings["bm25_ms"] = round((time.perf_counter() - ts) * 1000, 2)

        if not candidates:
            return {"query": query, "results": [], "total": 0,
                    "timings": timings,
                    "trace": {
                        "reason": ("all_recall_disabled"
                                   if not (use_vector or use_bm25) else "no_candidate"),
                        "kb_ids": kbs,
                        "recall": {"vector": use_vector, "bm25": use_bm25},
                    }}

        # ---- RRF 融合 ----
        rrf_k = settings.rrf_k
        for c in candidates.values():
            s = 0.0
            if c.rank_vector:
                s += 1.0 / (rrf_k + c.rank_vector)
            if c.rank_bm25:
                s += 1.0 / (rrf_k + c.rank_bm25)
            c.score = s

        # 向量分数过低且无 BM25 佐证的，视为噪音丢弃
        filtered: List[Candidate] = []
        for c in candidates.values():
            if c.rank_bm25 is None and c.vector_score is not None \
                    and c.vector_score < min_score:
                continue
            filtered.append(c)
        filtered.sort(key=lambda x: (-x.score, x.chunk_id))

        # ---- 回表取正文 ----
        # 重排必须在**截断之前**做。只对最终 top_k 条重排等于只换个顺序，
        # recall 永远不可能变好（这正是初版的问题：重排后 recall 一点没动）。
        # 所以先组 3×top_k 的候选池，池内同文档限量放宽，重排后再按正式限量收敛。
        # 重排候选数：CPU 上 CrossEncoder 每条约 0.3s，所以不能像 GPU 那样
        # 一次喂 50 条。10 条是"排序还有得挑"和"3 秒内返回"的折中。
        pool_size = (max(top_k, settings.rerank_candidates) if rerank
                     else top_k * 3)
        pool_limit = max(per_doc_limit, 4) if rerank else per_doc_limit
        pool: List[Dict[str, Any]] = []
        seen_doc: Dict[str, int] = {}
        rows: Dict[int, Dict[str, Any]] = {}
        # 分批回表：一次取 pool_size*4 条的正文，不够（同文档限量 / 已删除 /
        # doc_filter 把候选吃掉）就继续往后取。只取前 pool_size 条会让后面的
        # 候选永远拿不到 row，结果数少于 top_k。
        cursor, batch = 0, max(pool_size * 4, 32)
        while cursor < len(filtered) and len(pool) < pool_size:
            batch_slice = filtered[cursor:cursor + batch]
            cursor += batch
            need = [c.chunk_id for c in batch_slice if c.chunk_id not in rows]
            rows.update(self.chunk_repo.get_many(need))
            for c in batch_slice:
                if len(pool) >= pool_size:
                    break
                row = rows.get(c.chunk_id)
                if not row or row.get("deleted_at"):
                    continue
                if doc_filter and row.get("doc_id") != doc_filter:
                    continue
                # 同文档限量，避免一份文档刷屏。
                # 检索页用 2（要多看几个来源）；RAG 生成用 4（一个答案常需要
                # 同一节的连续几段），由调用方传参。
                n = seen_doc.get(row["doc_id"], 0)
                if n >= pool_limit:
                    continue
                seen_doc[row["doc_id"]] = n + 1
                pool.append(self._shape(row, c))

        timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        rerank_used = False
        if rerank:
            from src.service.rerank_service import maybe_rerank
            pool = maybe_rerank(query, pool, True, top_n=pool_size)
            rerank_used = any(r.get("rerank_score") is not None for r in pool)
            if rerank_used:
                timings["rerank_ms"] = round(
                    (time.perf_counter() - t0) * 1000 - timings["total_ms"], 2)

        # 收敛：按正式的同文档限量截断到 top_k。重排后也要限，否则
        # 排在前面的可能是同一份文档的连续 5 段，看起来像刷屏。
        results: List[Dict[str, Any]] = []
        seen_final: Dict[str, int] = {}
        for r in pool:
            d = r["doc_id"]
            n = seen_final.get(d, 0)
            if n >= per_doc_limit:
                continue
            seen_final[d] = n + 1
            results.append(r)
            if len(results) >= top_k:
                break

        timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        return {
            "query": query,
            "results": results,
            "total": len(results),
            "kb_ids": kbs,
            "timings": timings,
            "trace": {
                "candidates": len(candidates),
                "vector_candidates": sum(1 for c in candidates.values()
                                         if c.rank_vector),
                "bm25_candidates": sum(1 for c in candidates.values()
                                       if c.rank_bm25),
                "fused_kept": len(filtered),
                "kb_ids": kbs,
                "strategy": "rrf",
                "rerank": rerank_used,
                # 实际生效的召回模式（可能被部署级开关降级），便于归因
                "recall": {"vector": use_vector, "bm25": use_bm25},
            },
        }

    def _shape(self, row: Dict[str, Any], c: Candidate) -> Dict[str, Any]:
        content = row["content"]
        # 展示层收敛：去掉重复的文档标题，压缩超长 OCR 章节名
        heading = short_heading(strip_doc_title(row.get("doc_title") or "",
                                                row.get("heading_path") or ""))
        return {
            "chunk_id": int(row["id"]),
            "doc_id": row["doc_id"],
            "kb_id": row["kb_id"],
            "title": row.get("doc_title") or row.get("source_name") or "",
            "source_name": row.get("source_name"),
            "heading_path": heading,
            "content": content,
            # 兼容旧前端字段名
            "text": content,
            "score": round(c.score, 6),
            "vector_score": round(c.vector_score, 4) if c.vector_score is not None else None,
            "bm25_score": round(c.bm25_score, 4) if c.bm25_score is not None else None,
            "sources": c.sources,
            # 文档内序号：上下文邻块扩展要按它取前后文（不改用 id 相邻，
            # 因为 id 是全局自增，删过文档后会跳号）
            "seq": row.get("seq"),
            # 真实溯源：行号来自本次解析，可点回原文
            "location": {
                "start_line": row.get("start_line"),
                "end_line": row.get("end_line"),
                "page_num": row.get("page_num"),
                "heading_path": heading,
                "has_image": bool(row.get("has_image")),
            },
        }
