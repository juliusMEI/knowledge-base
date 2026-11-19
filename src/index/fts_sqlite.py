"""SQLite FTS5 全文索引（BM25）。

中文没有空格，直接用 FTS5 的 unicode61 分词器会把整句当成一个 token，
所以写入与查询两端都先做 jieba 分词（见 chunker.tokenize_for_fts），
FTS 表里存的是空格连接的 token 串。

`chunks_fts` 用 rowid = chunks.id，避免额外映射表；删除 chunk 时必须同步删 FTS 行，
否则会检索到已删除内容（"幽灵命中"）。
"""
from __future__ import annotations

from typing import Iterable, List, Sequence

from src.core import db, log
from src.index.fts_base import FtsHit, build_match
from src.ingest.chunker import tokenize_for_fts

logger = log.get("fts")


def upsert(chunk_id: int, content: str) -> None:
    tokens = tokenize_for_fts(content)
    conn = db.connect()
    conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (chunk_id,))
    conn.execute("INSERT INTO chunks_fts(rowid, tokens) VALUES (?, ?)",
                 (chunk_id, tokens))


def bulk_upsert(rows: Iterable[tuple[int, str]]) -> None:
    conn = db.connect()
    for cid, content in rows:
        tokens = tokenize_for_fts(content)
        conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (cid,))
        conn.execute("INSERT INTO chunks_fts(rowid, tokens) VALUES (?, ?)",
                     (cid, tokens))


def delete(chunk_ids: Sequence[int]) -> None:
    if not chunk_ids:
        return
    conn = db.connect()
    conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?",
                     [(int(i),) for i in chunk_ids])


def drop_kb(tenant_id: str, kb_id: str) -> int:
    """整库清空 FTS 行（删库用），单条 SQL，不把 id 读进内存。"""
    conn = db.connect()
    cur = conn.execute(
        "DELETE FROM chunks_fts WHERE rowid IN "
        "(SELECT id FROM chunks WHERE tenant_id=? AND kb_id=?)",
        (tenant_id, kb_id))
    return int(cur.rowcount or 0)


def reset_kb(tenant_id: str, kb_id: str, rows: Sequence) -> int:
    """按库重建：先清本库（含已删除残留），再批量写入 rows。返回写入行数。"""
    ids = [int(r["id"]) for r in rows]
    conn = db.connect()
    if ids:
        conn.execute(
            f"DELETE FROM chunks_fts WHERE rowid IN ({','.join('?' for _ in ids)})",
            tuple(ids))
    conn.execute(
        "DELETE FROM chunks_fts WHERE rowid IN "
        "(SELECT id FROM chunks WHERE tenant_id=? AND kb_id=? "
        " AND deleted_at IS NOT NULL)", (tenant_id, kb_id))
    batch, n = [], 0
    for r in rows:
        batch.append((int(r["id"]), r["content"]))
        n += 1
        if len(batch) >= 200:
            bulk_upsert(batch)
            batch = []
    if batch:
        bulk_upsert(batch)
    return n


def search(query: str, kb_ids: Sequence[str], limit: int = 40) -> List[FtsHit]:
    """BM25 检索。返回分数已翻正（越大越相关）。"""
    match = build_match(query)
    if not match or not kb_ids:
        return []
    placeholders = ",".join("?" for _ in kb_ids)
    sql = (
        "SELECT f.rowid AS chunk_id, bm25(chunks_fts) AS rank "
        "FROM chunks_fts f "
        "JOIN chunks c ON c.id = f.rowid "
        "WHERE chunks_fts MATCH ? "
        f"  AND c.kb_id IN ({placeholders}) "
        "  AND c.deleted_at IS NULL "
        "ORDER BY rank LIMIT ?"
    )
    try:
        rows = db.query(sql, (match, *kb_ids, limit))
    except Exception as exc:
        logger.warning("FTS 查询失败: %s | match=%s", exc, match[:200])
        return []
    return [FtsHit(int(r["chunk_id"]), -float(r["rank"])) for r in rows]


def count() -> int:
    row = db.query_one("SELECT count(*) AS n FROM chunks_fts")
    return int(row["n"]) if row else 0
