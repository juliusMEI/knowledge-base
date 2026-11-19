"""PostgreSQL 全文索引（tsvector + GIN）。

为什么不是 `to_tsvector('zhparser', ...)`：zhparser 是第三方扩展，很多托管 PG
（RDS/云原生）不允许装。这里沿用与 SQLite 完全相同的思路——**应用层 jieba 分词**，
入库的 tokens 用 `'simple'` 配置转 tsvector。好处是三端（SQLite / PG / 未来的
pgvector 一体机）分数口径一致，坏处是词形还原靠分词器，不靠数据库。

`chunks_fts.chunk_id` 显式存主键（PG 没有隐式 rowid），与 chunks.id 对应用。
"""
from __future__ import annotations

from typing import Iterable, List, Sequence

from src.core import db, log
from src.index.fts_base import FtsHit, build_plain_query, query_tokens
from src.ingest.chunker import tokenize_for_fts

logger = log.get("fts.pg")


def _tokens(content: str) -> str:
    return tokenize_for_fts(content)


def upsert(chunk_id: int, content: str) -> None:
    # tenant_id / kb_id 从 chunks 反查，避免调用方再传一遍（少一处不一致）
    db.execute(
        "INSERT INTO chunks_fts (chunk_id, tenant_id, kb_id, tokens, tsv) "
        "SELECT c.id, c.tenant_id, c.kb_id, ?, to_tsvector('simple', ?) "
        "FROM chunks c WHERE c.id = ? "
        "ON CONFLICT (chunk_id) DO UPDATE SET "
        "  tokens = EXCLUDED.tokens, tsv = EXCLUDED.tsv",
        (_tokens(content), _tokens(content), int(chunk_id)))


def bulk_upsert(rows: Iterable[tuple[int, str]]) -> None:
    for cid, content in rows:
        upsert(cid, content)


def delete(chunk_ids: Sequence[int]) -> None:
    if not chunk_ids:
        return
    ph = ",".join("?" for _ in chunk_ids)
    db.execute(f"DELETE FROM chunks_fts WHERE chunk_id IN ({ph})",
               tuple(int(i) for i in chunk_ids))


def drop_kb(tenant_id: str, kb_id: str) -> int:
    """整库清空 FTS 行（删库用）。"""
    res = db.execute("DELETE FROM chunks_fts WHERE tenant_id = ? AND kb_id = ?",
                     (tenant_id, kb_id))
    return int(getattr(res, "rowcount", 0) or 0)


def reset_kb(tenant_id: str, kb_id: str, rows: Sequence) -> int:
    db.execute("DELETE FROM chunks_fts WHERE tenant_id = ? AND kb_id = ?",
               (tenant_id, kb_id))
    n = 0
    for r in rows:
        upsert(int(r["id"]), r["content"])
        n += 1
    return n


def search(query: str, kb_ids: Sequence[str], limit: int = 40) -> List[FtsHit]:
    q = build_plain_query(query)
    if not q or not kb_ids:
        return []
    sql = (
        "SELECT f.chunk_id AS chunk_id, "
        "       ts_rank_cd(f.tsv, plainto_tsquery('simple', ?)) AS rank "
        "FROM chunks_fts f "
        "JOIN chunks c ON c.id = f.chunk_id "
        "WHERE f.tsv @@ plainto_tsquery('simple', ?) "
        "  AND c.kb_id = ANY(?) "
        "  AND c.deleted_at IS NULL "
        "ORDER BY rank DESC LIMIT ?"
    )
    try:
        rows = db.query(sql, (q, q, list(kb_ids), limit))
    except Exception as exc:
        logger.warning("PG FTS 查询失败: %s | q=%s", exc, q[:200])
        return []
    # ts_rank_cd 已经是"越大越相关"，口径与 sqlite 的 -bm25 一致
    return [FtsHit(int(r["chunk_id"]), float(r["rank"])) for r in rows]


def count() -> int:
    row = db.query_one("SELECT count(*) AS n FROM chunks_fts")
    return int(row["n"]) if row else 0
