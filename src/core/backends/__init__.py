"""存储后端实现包。

只有两个实现，切换点唯一：`src/core/db.py` 的 `_resolve()`。
"""
from __future__ import annotations

from src.core.backends.base import BackendUnavailable, Result, StorageBackend, utcnow
from src.core.backends.postgres import PostgresBackend
from src.core.backends.sqlite import SqliteBackend

__all__ = ["BackendUnavailable", "Result", "StorageBackend", "utcnow",
           "PostgresBackend", "SqliteBackend"]
