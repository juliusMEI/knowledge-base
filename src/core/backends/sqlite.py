"""SQLite 后端（本地磁盘，默认）。

单机场景的唯一真相源：一个文件、WAL 并发读、外键开启。
所有 SQLite 方言（PRAGMA / strftime / AUTOINCREMENT）只允许出现在本文件与 schema.sql。
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union

from config import settings
from src.core.backends.base import BackendUnavailable, Result, utcnow

_SCHEMA_FILE = Path(__file__).resolve().parent.parent / "schema.sql"
_local = threading.local()

CURRENT_VERSION = 7


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(r[1] == column for r in rows)


def _migrate_v3(conn: sqlite3.Connection) -> None:
    """v3：会话增加焦点实体列（L2 工作记忆）。

    为什么"检查后再 ALTER"而不是直接写 ALTER：
    新库由 schema.sql 一次建好已含该列，直接 ALTER 会报 duplicate column，
    而 SQLite 没有 `ADD COLUMN IF NOT EXISTS`。所以迁移动作做成可调用对象。
    """
    if not _has_column(conn, "conversations", "focus_json"):
        conn.execute("ALTER TABLE conversations ADD COLUMN focus_json TEXT "
                     "NOT NULL DEFAULT '{}'")
    for col, ddl in (
        ("prompt_version", "TEXT"),
        ("model", "TEXT"),
        ("answer_chars", "INTEGER NOT NULL DEFAULT 0"),
        ("grounded", "INTEGER"),
    ):
        if not _has_column(conn, "traces", col):
            conn.execute(f"ALTER TABLE traces ADD COLUMN {col} {ddl}")


def _migrate_v6(conn: sqlite3.Connection) -> None:
    """v6：users 增加 password_hash（登录鉴权）。
    
    老库的 users 表没有该列，用检查后再 ALTER 的方式补，避免
    "duplicate column name"（新库由 schema.sql 建好已含该列）。
    """
    if not _has_column(conn, "users", "password_hash"):
        conn.execute("ALTER TABLE users ADD COLUMN password_hash TEXT "
                     "NOT NULL DEFAULT ''")


def _migrate_v7(conn: sqlite3.Connection) -> None:
    """v7：memories 增加跨会话重复升格所需的计数与证据列。

    * source_count：独立会话来源数。老库统一从 1 起算（至少有一个来源）。
    * evidence_json：累积的 {conv_id, trace_id} 证据，供"是否新会话来源"
      判定与事后追溯。老库为 NULL，语义等同"来源未知"，见 stable.py 的
      合并规则（未知来源的首次出现不计数，宁紧勿松）。
    """
    if not _has_column(conn, "memories", "source_count"):
        conn.execute("ALTER TABLE memories ADD COLUMN source_count INTEGER "
                     "NOT NULL DEFAULT 1")
    if not _has_column(conn, "memories", "evidence_json"):
        conn.execute("ALTER TABLE memories ADD COLUMN evidence_json TEXT")


def _migrate_v5(conn: sqlite3.Connection) -> None:
    """v5：评估集支持人工标注。

    为什么需要 `expect`：badcase 里有一类是"库里真的没有"，把它算成召回失败
    会让 recall 永远上不去，也无法区分"检索差"和"知识缺口"——这两件事的
    处理方式完全不同（前者调参，后者补文档）。
    """
    for col, ddl in (
        ("expect", "TEXT NOT NULL DEFAULT 'answer'"),   # answer | no_answer
        ("source_trace", "TEXT"),                       # 从哪条 trace 挑来的
        ("labeled_at", "TEXT"),
        ("labeler", "TEXT"),
    ):
        if not _has_column(conn, "eval_queries", col):
            conn.execute(f"ALTER TABLE eval_queries ADD COLUMN {col} {ddl}")


Migration = Union[str, Callable[[sqlite3.Connection], None]]

# 版本号 -> 迁移动作。新库直接执行 schema.sql（已是最新版），老库按顺序补差量。
MIGRATIONS: Dict[int, List[Migration]] = {
    # v2: images 去掉指向 documents(doc_id) 的外键。
    # 原因：documents 的唯一键是 (tenant_id, kb_id, doc_id)，单列引用会触发
    # SQLite 的 "foreign key mismatch"，导致任何图片插入直接失败。
    2: [
        "DROP TABLE IF EXISTS images",
        """CREATE TABLE images (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            tenant_id     TEXT NOT NULL,
            kb_id         TEXT NOT NULL,
            doc_id        TEXT NOT NULL,
            chunk_id      INTEGER,
            src_url       TEXT NOT NULL,
            local_path    TEXT,
            caption       TEXT,
            status        TEXT NOT NULL DEFAULT 'remote',
            created_at    TEXT NOT NULL
        )""",
        "CREATE INDEX IF NOT EXISTS idx_img_doc ON images(tenant_id, kb_id, doc_id)",
    ],
    3: [_migrate_v3],
    # v4: 评估三表（评估集 / 用例 / 运行结果）。CREATE ... IF NOT EXISTS 本身幂等，
    # 所以新库重复执行也无害，不需要条件判断。
    4: [stmt.strip() for stmt in """

CREATE TABLE IF NOT EXISTS eval_sets (
    tenant_id     TEXT NOT NULL,
    set_id        TEXT NOT NULL,
    name          TEXT NOT NULL,
    kb_ids        TEXT NOT NULL DEFAULT '',
    origin        TEXT NOT NULL DEFAULT 'manual',
    description   TEXT,
    created_at    TEXT NOT NULL,
    PRIMARY KEY (tenant_id, set_id)
);
CREATE TABLE IF NOT EXISTS eval_queries (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    set_id        TEXT NOT NULL,
    qid           TEXT NOT NULL,
    query         TEXT NOT NULL,
    gold_chunk_ids TEXT NOT NULL DEFAULT '',
    tags          TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL,
    UNIQUE (tenant_id, set_id, qid)
);
CREATE INDEX IF NOT EXISTS idx_eval_q_set ON eval_queries(tenant_id, set_id);
CREATE TABLE IF NOT EXISTS eval_runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    set_id        TEXT NOT NULL,
    run_id        TEXT NOT NULL,
    mode          TEXT NOT NULL DEFAULT 'hybrid',
    top_k         INTEGER NOT NULL DEFAULT 5,
    rerank        INTEGER NOT NULL DEFAULT 0,
    query_count   INTEGER NOT NULL DEFAULT 0,
    hit_count     INTEGER NOT NULL DEFAULT 0,
    recall        REAL,
    mrr           REAL,
    avg_cos       REAL,
    p50_ms        INTEGER NOT NULL DEFAULT 0,
    p95_ms        INTEGER NOT NULL DEFAULT 0,
    metrics_json  TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL,
    UNIQUE (tenant_id, run_id)
);
CREATE INDEX IF NOT EXISTS idx_eval_run_set ON eval_runs(tenant_id, set_id, created_at);
""".split(";\n") if stmt.strip()],
    # v5: 人工标注列（expect=no_answer / 来源 trace）
    5: [_migrate_v5],
    # v6: 登录鉴权 —— users.password_hash
    6: [_migrate_v6],
    # v7: 稳定记忆跨会话重复升格 —— memories.source_count / evidence_json
    7: [_migrate_v7],
}


def _configure(conn: sqlite3.Connection) -> None:
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=8000")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")


class SqliteBackend:
    name = "sqlite"
    dialect = "sqlite"
    begin_sql = "BEGIN IMMEDIATE"

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._path_override = Path(db_path) if db_path else None

    # ---------- 连接 ----------
    @property
    def path(self) -> Path:
        return self._path_override or Path(settings.db_path)

    def connect(self) -> sqlite3.Connection:
        path = self.path
        conn = getattr(_local, "conn", None)
        if conn is not None and getattr(_local, "path", None) == str(path):
            return conn
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=30, isolation_level=None,
                               check_same_thread=False)
        _configure(conn)
        _local.conn, _local.path = conn, str(path)
        return conn

    def close(self) -> None:
        conn = getattr(_local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            finally:
                _local.conn = None
                _local.path = None

    # ---------- 通用执行 ----------
    def execute(self, sql: str, params: Sequence[Any] = ()) -> Result:
        cur = self.connect().execute(sql, tuple(params))
        return Result(rowcount=cur.rowcount if cur.rowcount is not None else -1)

    def executemany(self, sql: str, seq: Iterable[Sequence[Any]]) -> Result:
        cur = self.connect().executemany(sql, [tuple(r) for r in seq])
        return Result(rowcount=cur.rowcount if cur.rowcount is not None else -1)

    def query(self, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        rows = self.connect().execute(sql, tuple(params)).fetchall()
        return [dict(r) for r in rows]

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
        row = self.connect().execute(sql, tuple(params)).fetchone()
        return dict(row) if row is not None else None

    def insert_id(self, sql: str, params: Sequence[Any] = ()) -> int:
        cur = self.connect().execute(sql, tuple(params))
        return int(cur.lastrowid or 0)

    # ---------- 结构 ----------
    def schema_version(self) -> int:
        row = self.connect().execute("PRAGMA user_version").fetchone()
        return int(row[0]) if row else 0

    def init_schema(self) -> None:
        conn = self.connect()
        current = self.schema_version()
        if current >= CURRENT_VERSION:
            return
        conn.executescript(_SCHEMA_FILE.read_text(encoding="utf-8"))
        for ver in range(current + 1, CURRENT_VERSION + 1):
            for stmt in MIGRATIONS.get(ver, []):
                if callable(stmt):
                    stmt(conn)
                else:
                    conn.execute(stmt)
        # user_version 不能参数化，版本号是内部常量，安全
        conn.execute(f"PRAGMA user_version={CURRENT_VERSION}")
        self._seed()

    def _seed(self) -> None:
        now = utcnow()
        conn = self.connect()
        conn.execute(
            "INSERT INTO tenants (id, name, status, created_at) VALUES (?,?,?,?) "
            "ON CONFLICT(id) DO NOTHING",
            (settings.default_tenant, "默认租户", "active", now))
        conn.execute(
            "INSERT INTO users (tenant_id, public_id, username, display_name, role, "
            "clearance, status, created_at) VALUES (?,?,?,?,?,?,?,?) "
            "ON CONFLICT(tenant_id, username) DO NOTHING",
            (settings.default_tenant, "u_local", "local", "本机用户", "owner", 4,
             "active", now))

    def tables(self) -> List[str]:
        rows = self.connect().execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        return sorted(r[0] for r in rows)

    # ---------- 诊断 ----------
    def info(self) -> Dict[str, Any]:
        size = 0
        try:
            size = self.path.stat().st_size
        except OSError:
            pass
        wal = self.path.with_suffix(self.path.suffix + "-wal")
        return {
            "backend": self.name,
            "location": str(self.path),
            "schema_version": self.schema_version() if self.path.exists() else 0,
            "sqlite_version": sqlite3.sqlite_version,
            "db_size_bytes": size,
            "wal_size_bytes": wal.stat().st_size if wal.exists() else 0,
        }


__all__ = ["SqliteBackend", "CURRENT_VERSION", "MIGRATIONS"]
