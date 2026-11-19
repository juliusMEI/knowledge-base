"""存储后端契约。

为什么要这一层：v3 文档里"换库只改一个文件"是硬承诺，但真正决定能否换库的
不是连接串，而是**业务代码里有没有方言泄漏**。本文件把方言差异收敛成 6 个动作：

    connect / close / init_schema / schema_version
    execute / executemany / query / query_one / insert_id / begin / commit / rollback

后端只允许实现这组方法；上层（Repo、Service、Web）一律通过 `src.core.db` 门面访问。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Protocol, Sequence, runtime_checkable


def utcnow() -> str:
    """统一落库时间：UTC、秒级、可字符串排序（换库也不用改函数名）。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class Result:
    """execute() 的返回值。

    故意不暴露真实游标：SQLite 的 cursor 与 psycopg 的 cursor 接口不同，
    而且 `lastrowid` 在 PG 里根本不存在（需要 RETURNING）。要自增主键请用
    `db.insert_id()`，不要从这里取。
    """

    rowcount: int = -1
    rows: List[Dict[str, Any]] = field(default_factory=list)


@runtime_checkable
class StorageBackend(Protocol):
    #: 'sqlite' | 'postgres'
    name: str
    #: 方言标记，供 FTS 等无法统一的模块分支
    dialect: str
    #: 事务开始语句（SQLite 要 IMMEDIATE 才算写锁）
    begin_sql: str

    def connect(self) -> Any: ...
    def close(self) -> None: ...
    def init_schema(self) -> None: ...
    def schema_version(self) -> int: ...
    def execute(self, sql: str, params: Sequence[Any] = ()) -> Result: ...
    def executemany(self, sql: str, seq: Sequence[Sequence[Any]]) -> Result: ...
    def query(self, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]: ...
    def query_one(self, sql: str, params: Sequence[Any] = ()) -> Optional[Dict[str, Any]]: ...
    def insert_id(self, sql: str, params: Sequence[Any] = ()) -> int: ...
    def tables(self) -> List[str]: ...
    def info(self) -> Dict[str, Any]: ...


class BackendUnavailable(RuntimeError):
    """后端不可用（驱动缺失 / 连不上 / 版本不符）。"""


__all__ = ["Result", "StorageBackend", "BackendUnavailable", "utcnow"]
