"""存储门面：业务代码只认这个模块，不认具体数据库。

## 语义

`KB_STORE` 三档：

| 值 | 行为 | 适用 |
|---|---|---|
| `auto`（默认） | 配了 `KB_PG_DSN` 且连得上 → PostgreSQL；否则 **回落到本地磁盘 SQLite** | 现在（没有 PG 也能跑） |
| `sqlite` | 强制本地磁盘 | 单机、离线、演示 |
| `postgres` | 强制 PG，连不上直接抛错 | 生产，避免"以为上了 PG 其实还在写本地文件" |

回落不是静默的：`backend_info()` 会给出 `fallback_reason`，健康接口与
`scripts/doctor.py` 都会显示，日志同时 WARNING 一条。

## 方言纪律

* 上层统一写 `?` 占位符与命名列（`row["col"]`），不写 `row[0]`；
* 自增主键只能通过 `insert_id()` 拿，禁止 `cursor.lastrowid`；
* `PRAGMA`、`strftime`、`AUTOINCREMENT` 只允许出现在 `backends/sqlite.py`
  与 `schema.sql`；PG 对应物在 `backends/postgres.py` 与 `schema_pg.sql`；
* FTS 差异由 `src/index/fts.py` 按 `dialect` 分派，业务层不感知。
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from config import settings
from src.core.backends import BackendUnavailable, PostgresBackend, Result, SqliteBackend
from src.core.backends import postgres as _pg_impl
from src.core.backends import sqlite as _sqlite_impl
from src.core.backends.base import StorageBackend, utcnow

#: 两个后端的 schema 版本必须同步推进，否则"本地跑通的库换 PG 就少列"
CURRENT_VERSION = max(_sqlite_impl.CURRENT_VERSION, _pg_impl.CURRENT_VERSION)

logger = logging.getLogger("kb.store")

_state = threading.local()
_resolve_lock = threading.Lock()
_resolved: Optional[StorageBackend] = None
_fallback_reason: str = ""


def _resolve() -> StorageBackend:
    """决定用哪个后端。整个进程只决定一次（线程安全）。"""
    global _resolved, _fallback_reason
    if _resolved is not None:
        return _resolved
    with _resolve_lock:
        if _resolved is not None:
            return _resolved
        mode = (getattr(settings, "store", "auto") or "auto").strip().lower()
        if mode == "sqlite":
            _resolved, _fallback_reason = SqliteBackend(), ""
            logger.info("存储后端: sqlite（本地磁盘 %s，强制）", settings.db_path)
            return _resolved
        if mode == "postgres":
            if not getattr(settings, "pg_dsn", ""):
                raise BackendUnavailable(
                    "KB_STORE=postgres 但未配置 KB_PG_DSN；"
                    "不改配置的话请用 KB_STORE=sqlite 或 auto")
            _resolved = PostgresBackend()
            logger.info("存储后端: postgres（强制）")
            return _resolved

        # auto：有 DSN 才尝试，失败回落本地磁盘
        dsn = getattr(settings, "pg_dsn", "")
        if dsn:
            try:
                pg = PostgresBackend()
                if pg.ping():
                    _resolved = pg
                    logger.info("存储后端: postgres（自动探测成功）")
                    return pg
                _fallback_reason = "PostgreSQL 连通性探测失败（ping 无响应）"
            except BackendUnavailable as exc:
                _fallback_reason = str(exc)
            except Exception as exc:  # 驱动内部错误、DNS、认证失败……
                _fallback_reason = f"{type(exc).__name__}: {exc}"
            logger.warning("PostgreSQL 不可用，回落到本地磁盘 SQLite。原因：%s",
                           _fallback_reason)
        _resolved = SqliteBackend()
        return _resolved


def backend() -> StorageBackend:
    return _resolve()


def backend_name() -> str:
    return backend().name


def dialect() -> str:
    return backend().dialect


def backend_info() -> Dict[str, Any]:
    """给健康检查/诊断用：当前后端、位置、版本、回落原因。"""
    be = backend()
    info: Dict[str, Any] = {
        "configured": (getattr(settings, "store", "auto") or "auto"),
        "fallback_reason": _fallback_reason,
        "fell_back_to_local": bool(_fallback_reason),
    }
    try:
        info.update(be.info())
    except Exception as exc:
        info.update({"backend": be.name, "error": f"{type(exc).__name__}: {exc}"})
    return info


def reset() -> None:
    """测试与运维用：丢弃已解析后端，下次访问重新探测。"""
    global _resolved, _fallback_reason
    with _resolve_lock:
        try:
            if _resolved is not None:
                _resolved.close()
        finally:
            _resolved = None
            _fallback_reason = ""


# ---------- 连接 ----------
def connect(db_path: Optional[Path] = None) -> Any:
    if db_path is not None:
        return SqliteBackend(db_path).connect()
    return backend().connect()


def close() -> None:
    backend().close()


def init_db(db_path: Optional[Path] = None) -> Any:
    """建库/迁移到最新版本。幂等。"""
    be = SqliteBackend(db_path) if db_path is not None else backend()
    be.init_schema()
    return be.connect()


def get_schema_version() -> int:
    return backend().schema_version()


def tables() -> List[str]:
    """已存在的表名。替代 `SELECT ... FROM sqlite_master`（PG 无此表）。"""
    return backend().tables()


# ---------- 执行 ----------
def query(sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
    return backend().query(sql, params)


def query_one(sql: str, params: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
    return backend().query_one(sql, params)


def execute(sql: str, params: Sequence[Any] = ()) -> Result:
    return backend().execute(sql, params)


def executemany(sql: str, seq: Iterable[Sequence[Any]]) -> Result:
    return backend().executemany(sql, seq)


def insert_id(sql: str, params: Sequence[Any] = ()) -> int:
    """插入并返回自增主键。SQLite 走 lastrowid，PG 走 `RETURNING id`。"""
    return backend().insert_id(sql, params)


# ---------- 事务 ----------
class transaction:
    """显式事务。嵌套调用复用外层事务（不重复 BEGIN）。

    两个后端都用显式 `BEGIN/COMMIT/ROLLBACK`（连接层 autocommit=True），
    这样事务语义只有一份实现，不依赖驱动默认行为。
    """

    def __init__(self) -> None:
        self._depth = 0

    def __enter__(self) -> Any:
        be = backend()
        depth = getattr(_state, "tx_depth", 0)
        if depth == 0:
            be.execute(be.begin_sql)
        _state.tx_depth = depth + 1
        self._depth = depth
        return be.connect()

    def __exit__(self, exc_type, exc, tb) -> bool:
        be = backend()
        depth = getattr(_state, "tx_depth", 1) - 1
        _state.tx_depth = depth
        if self._depth == 0:
            be.execute("COMMIT" if exc_type is None else "ROLLBACK")
        return False


__all__ = [
    "BackendUnavailable", "Result", "StorageBackend",
    "backend", "backend_name", "backend_info", "dialect", "reset",
    "connect", "close", "init_db", "get_schema_version", "tables",
    "query", "query_one", "execute", "executemany", "insert_id",
    "transaction", "utcnow",
]
