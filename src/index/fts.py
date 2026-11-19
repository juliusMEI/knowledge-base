"""全文索引门面。

同一套 API，两个实现：
* SQLite → FTS5 虚表（`fts_sqlite.py`）
* PostgreSQL → tsvector + GIN（`fts_pg.py`）

调用方（manager / pipeline / search_service）只 import 本模块，按 `db.dialect()`
在首次调用时绑定实现。新增后端只需在这里加一个分支。
"""
from __future__ import annotations

from types import ModuleType
from typing import Iterable, List, Sequence

from src.core import db
from src.index.fts_base import FtsHit, build_match, query_tokens

_impl: ModuleType | None = None
_impl_dialect: str = ""


def _backend() -> ModuleType:
    global _impl, _impl_dialect
    cur = db.dialect()
    if _impl is not None and _impl_dialect == cur:
        return _impl
    if cur == "postgres":
        from src.index import fts_pg as mod
    else:
        from src.index import fts_sqlite as mod
    _impl, _impl_dialect = mod, cur
    return mod


def upsert(chunk_id: int, content: str) -> None:
    _backend().upsert(chunk_id, content)


def bulk_upsert(rows: Iterable[tuple[int, str]]) -> None:
    _backend().bulk_upsert(rows)


def delete(chunk_ids: Sequence[int]) -> None:
    _backend().delete(chunk_ids)


def drop_kb(tenant_id: str, kb_id: str) -> int:
    """整库清空全文索引（删库专用）。单条 SQL，不占内存。"""
    return _backend().drop_kb(tenant_id, kb_id)


def reset_kb(tenant_id: str, kb_id: str, rows: Sequence) -> int:
    """按库重建 FTS。重建索引时唯一该调的入口（内部含幽灵行清理）。"""
    return _backend().reset_kb(tenant_id, kb_id, rows)


def search(query: str, kb_ids: Sequence[str], limit: int = 40) -> List[FtsHit]:
    return _backend().search(query, kb_ids, limit)


def count() -> int:
    return _backend().count()


__all__ = ["FtsHit", "build_match", "query_tokens",
           "upsert", "bulk_upsert", "delete", "drop_kb", "reset_kb",
           "search", "count"]
