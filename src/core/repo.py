"""数据访问层（Repo）。

规则：
* 业务代码**不写 SQL**，只调 Repo 方法；
* `tenant_id` 由 Repo 统一注入，业务层不接受、也不传递 tenant_id；
* 只在本层出现 SQLite 方言（`INSERT ... ON CONFLICT`、`PRAGMA` 等），
  切换 PostgreSQL 时替换实现即可，业务代码不动。
"""
from __future__ import annotations

import json
import secrets
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

from config import settings
from src.core import ctx, db
from src.core.errors import Conflict, NotFound


def new_id(prefix: str = "") -> str:
    return f"{prefix}{secrets.token_hex(6)}"


class Repo:
    """所有 Repo 的基类：持有 tenant，提供通用工具。"""

    table = ""

    def __init__(self, tenant_id: Optional[str] = None) -> None:
        # 显式传入优先；Web 请求内自动绑定当前请求的租户，CLI/脚本回落默认租户。
        # 有了这层兜底，新增路由即使忘了传 tenant_id 也不会串租户。
        self.tenant_id = tenant_id or ctx.tenant() or settings.default_tenant

    # ---- 通用 ----
    def _row(self, row) -> Optional[Dict[str, Any]]:
        return dict(row) if row is not None else None

    def _rows(self, rows) -> List[Dict[str, Any]]:
        return [dict(r) for r in rows]

    def _count(self, sql: str, params: Sequence[Any]) -> int:
        r = db.query_one(sql, params)
        return int(r["n"]) if r else 0


# =====================================================================
# 知识库
# =====================================================================
class KBRepo(Repo):
    table = "knowledge_bases"

    def list(self, include_deleted: bool = False) -> List[Dict[str, Any]]:
        sql = ("SELECT * FROM knowledge_bases WHERE tenant_id = ?"
               + ("" if include_deleted else " AND deleted_at IS NULL")
               + " ORDER BY created_at")
        return self._rows(db.query(sql, (self.tenant_id,)))

    def get(self, kb_id: str, include_deleted: bool = False) -> Optional[Dict[str, Any]]:
        sql = "SELECT * FROM knowledge_bases WHERE tenant_id = ? AND kb_id = ?"
        if not include_deleted:
            sql += " AND deleted_at IS NULL"
        return self._row(db.query_one(sql, (self.tenant_id, kb_id)))

    def get_or_raise(self, kb_id: str) -> Dict[str, Any]:
        kb = self.get(kb_id)
        if not kb:
            raise NotFound(f"知识库不存在: {kb_id}")
        return kb

    def exists(self, kb_id: str) -> bool:
        return self.get(kb_id) is not None

    def create(self, kb_id: str, name: str, description: str = "",
               visibility: str = "tenant", settings_json: str = "{}") -> Dict[str, Any]:
        now = db.utcnow()
        try:
            db.execute(
                "INSERT INTO knowledge_bases (tenant_id, kb_id, name, description, "
                "settings_json, visibility, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (self.tenant_id, kb_id, name, description, settings_json,
                 visibility, now, now),
            )
        except Exception as exc:
            if "UNIQUE" in str(exc).upper():
                raise Conflict(f"知识库标识已存在: {kb_id}") from exc
            raise
        return self.get_or_raise(kb_id)

    def update(self, kb_id: str, **fields: Any) -> Dict[str, Any]:
        allowed = {"name", "description", "settings_json", "visibility",
                   "min_clearance", "status", "doc_count", "chunk_count"}
        sets, params = [], []
        for k, v in fields.items():
            if k in allowed:
                sets.append(f"{k} = ?")
                params.append(v)
        if sets:
            sets.append("updated_at = ?")
            params.extend([db.utcnow(), self.tenant_id, kb_id])
            db.execute(
                f"UPDATE knowledge_bases SET {', '.join(sets)} "
                "WHERE tenant_id = ? AND kb_id = ?", params)
        return self.get_or_raise(kb_id)

    def refresh_counts(self, kb_id: str) -> Dict[str, Any]:
        doc_n = self._count(
            "SELECT count(*) AS n FROM documents WHERE tenant_id=? AND kb_id=? "
            "AND deleted_at IS NULL AND status='ready'", (self.tenant_id, kb_id))
        chunk_n = self._count(
            "SELECT count(*) AS n FROM chunks WHERE tenant_id=? AND kb_id=? "
            "AND deleted_at IS NULL", (self.tenant_id, kb_id))
        db.execute(
            "UPDATE knowledge_bases SET doc_count=?, chunk_count=?, updated_at=? "
            "WHERE tenant_id=? AND kb_id=?",
            (doc_n, chunk_n, db.utcnow(), self.tenant_id, kb_id))
        return {"doc_count": doc_n, "chunk_count": chunk_n}

    def soft_delete(self, kb_id: str) -> None:
        now = db.utcnow()
        db.execute(
            "UPDATE knowledge_bases SET deleted_at=?, status='archived', updated_at=? "
            "WHERE tenant_id=? AND kb_id=?", (now, now, self.tenant_id, kb_id))
        db.execute(
            "UPDATE documents SET deleted_at=?, status='removed', updated_at=? "
            "WHERE tenant_id=? AND kb_id=? AND deleted_at IS NULL",
            (now, now, self.tenant_id, kb_id))
        db.execute(
            "UPDATE chunks SET deleted_at=? WHERE tenant_id=? AND kb_id=? "
            "AND deleted_at IS NULL", (now, self.tenant_id, kb_id))


# =====================================================================
# 文档
# =====================================================================
class DocRepo(Repo):
    table = "documents"

    def list(self, kb_id: str, include_deleted: bool = False) -> List[Dict[str, Any]]:
        sql = ("SELECT * FROM documents WHERE tenant_id=? AND kb_id=?"
               + ("" if include_deleted else " AND deleted_at IS NULL")
               + " ORDER BY created_at DESC")
        return self._rows(db.query(sql, (self.tenant_id, kb_id)))

    def get(self, kb_id: str, doc_id: str) -> Optional[Dict[str, Any]]:
        return self._row(db.query_one(
            "SELECT * FROM documents WHERE tenant_id=? AND kb_id=? AND doc_id=?",
            (self.tenant_id, kb_id, doc_id)))

    def get_or_raise(self, kb_id: str, doc_id: str) -> Dict[str, Any]:
        d = self.get(kb_id, doc_id)
        if not d or d.get("deleted_at"):
            raise NotFound(f"文档不存在: {doc_id}")
        return d

    def find_by_hash(self, kb_id: str, content_hash: str) -> Optional[Dict[str, Any]]:
        """按内容哈希查重。

        只把"有效"文档算作重复：status='error' 的记录是上次失败留下的，
        必须允许重新导入，否则一个文件一次失败就永远进不来。
        """
        return self._row(db.query_one(
            "SELECT * FROM documents WHERE tenant_id=? AND kb_id=? AND content_hash=? "
            "AND deleted_at IS NULL AND status != 'error'",
            (self.tenant_id, kb_id, content_hash)))

    def find_by_name(self, kb_id: str, source_name: str) -> List[Dict[str, Any]]:
        """按文件名找有效文档（用于"同名覆盖上传"）。

        与 `find_by_hash` 互补：hash 判的是"内容一样"，名字判的是"同一个文件"。
        内容改过的文档 hash 必然变，只有按名字才能认出它是同一份东西的新版本。
        """
        return self._rows(db.query(
            "SELECT * FROM documents WHERE tenant_id=? AND kb_id=? AND source_name=? "
            "AND deleted_at IS NULL AND status != 'error' "
            "ORDER BY created_at DESC",
            (self.tenant_id, kb_id, source_name)))

    def purge_failed(self, kb_id: str, content_hash: str) -> int:
        """清掉同哈希的失败记录（无 chunk，直接物理删除，避免列表里堆积）。"""
        rows = db.query(
            "SELECT doc_id FROM documents WHERE tenant_id=? AND kb_id=? "
            "AND content_hash=? AND status='error'",
            (self.tenant_id, kb_id, content_hash))
        n = 0
        for r in rows:
            db.execute(
                "DELETE FROM images WHERE tenant_id=? AND kb_id=? AND doc_id=?",
                (self.tenant_id, kb_id, r["doc_id"]))
            db.execute(
                "DELETE FROM documents WHERE tenant_id=? AND kb_id=? AND doc_id=?",
                (self.tenant_id, kb_id, r["doc_id"]))
            n += 1
        return n

    def create(self, kb_id: str, *, title: str, source_name: str, rel_path: str,
               content_hash: str, size_bytes: int = 0, char_count: int = 0,
               source_type: str = "md", meta: Dict[str, Any] | None = None,
               doc_id: str | None = None) -> Dict[str, Any]:
        now = db.utcnow()
        doc_id = doc_id or new_id("d_")
        db.execute(
            "INSERT INTO documents (tenant_id, kb_id, doc_id, title, source_name, "
            "source_type, rel_path, content_hash, size_bytes, char_count, status, "
            "meta_json, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (self.tenant_id, kb_id, doc_id, title, source_name, source_type,
             rel_path, content_hash, size_bytes, char_count, "pending",
             json.dumps(meta or {}, ensure_ascii=False), now, now),
        )
        return self.get(kb_id, doc_id) or {}

    def set_status(self, kb_id: str, doc_id: str, status: str,
                   error: str | None = None, chunk_count: int | None = None,
                   indexed: bool = False) -> None:
        sets = ["status=?", "error_msg=?", "updated_at=?"]
        params: List[Any] = [status, error, db.utcnow()]
        if chunk_count is not None:
            sets.append("chunk_count=?")
            params.append(chunk_count)
        if indexed:
            sets.append("indexed_at=?")
            params.append(db.utcnow())
        params += [self.tenant_id, kb_id, doc_id]
        db.execute(
            f"UPDATE documents SET {', '.join(sets)} "
            "WHERE tenant_id=? AND kb_id=? AND doc_id=?", params)

    def soft_delete(self, kb_id: str, doc_id: str) -> None:
        now = db.utcnow()
        db.execute(
            "UPDATE documents SET deleted_at=?, status='removed', updated_at=? "
            "WHERE tenant_id=? AND kb_id=? AND doc_id=?",
            (now, now, self.tenant_id, kb_id, doc_id))
        db.execute(
            "UPDATE chunks SET deleted_at=? WHERE tenant_id=? AND kb_id=? AND doc_id=?",
            (now, self.tenant_id, kb_id, doc_id))


# =====================================================================
# 分块
# =====================================================================
class ChunkRepo(Repo):
    table = "chunks"

    def insert_many(self, kb_id: str, doc_id: str,
                    chunks: Iterable[Dict[str, Any]]) -> List[int]:
        """批量插入分块并返回主键。

        每行单独 `insert_id` 而不是 `executemany`：需要真实 chunk id 去写向量索引，
        而 executemany 在两个后端都拿不到稳定的自增主键。
        """
        now = db.utcnow()
        ids: List[int] = []
        sql = ("INSERT INTO chunks (tenant_id, kb_id, doc_id, seq, content, "
               "char_len, heading_path, start_line, end_line, page_num, "
               "has_image, meta_json, created_at) "
               "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)")
        for c in chunks:
            ids.append(db.insert_id(sql, (
                self.tenant_id, kb_id, doc_id, c["seq"], c["content"],
                c.get("char_len", len(c["content"])), c.get("heading_path", ""),
                c.get("start_line"), c.get("end_line"), c.get("page_num"),
                1 if c.get("has_image") else 0,
                json.dumps(c.get("meta", {}), ensure_ascii=False), now)))
        return ids

    def ids_by_doc(self, kb_id: str, doc_id: str) -> List[int]:
        rows = db.query(
            "SELECT id FROM chunks WHERE tenant_id=? AND kb_id=? AND doc_id=?",
            (self.tenant_id, kb_id, doc_id))
        return [int(r["id"]) for r in rows]

    def get_many(self, chunk_ids: Sequence[int]) -> Dict[int, Dict[str, Any]]:
        if not chunk_ids:
            return {}
        ph = ",".join("?" for _ in chunk_ids)
        rows = db.query(
            f"SELECT c.*, d.title AS doc_title, d.source_name "
            f"FROM chunks c LEFT JOIN documents d "
            f"ON d.tenant_id=c.tenant_id AND d.kb_id=c.kb_id AND d.doc_id=c.doc_id "
            f"WHERE c.id IN ({ph})", tuple(int(i) for i in chunk_ids))
        return {int(r["id"]): dict(r) for r in rows}

    def count_by_kb(self, kb_id: str) -> int:
        return self._count(
            "SELECT count(*) AS n FROM chunks WHERE tenant_id=? AND kb_id=? "
            "AND deleted_at IS NULL", (self.tenant_id, kb_id))

    def hard_delete_by_doc(self, kb_id: str, doc_id: str) -> List[int]:
        ids = self.ids_by_doc(kb_id, doc_id)
        if ids:
            db.execute(
                f"DELETE FROM chunks WHERE id IN ({','.join('?' for _ in ids)})",
                tuple(ids))
        return ids


# =====================================================================
# 索引版本
# =====================================================================
class IndexVersionRepo(Repo):
    table = "index_versions"

    def next_version(self, kb_id: str) -> int:
        r = db.query_one(
            "SELECT max(version) AS v FROM index_versions WHERE tenant_id=? AND kb_id=?",
            (self.tenant_id, kb_id))
        return int((r["v"] or 0) + 1) if r else 1

    def create(self, kb_id: str, *, version: int, model: str, dim: int,
               path: str, status: str = "building") -> int:
        return db.insert_id(
            "INSERT INTO index_versions (tenant_id, kb_id, version, model, dim, "
            "path, status, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (self.tenant_id, kb_id, version, model, dim, path, status, db.utcnow()))

    def activate(self, kb_id: str, version: int, vector_count: int) -> None:
        db.execute(
            "UPDATE index_versions SET status='retired' "
            "WHERE tenant_id=? AND kb_id=? AND status='active'",
            (self.tenant_id, kb_id))
        db.execute(
            "UPDATE index_versions SET status='active', vector_count=?, built_at=? "
            "WHERE tenant_id=? AND kb_id=? AND version=?",
            (vector_count, db.utcnow(), self.tenant_id, kb_id, version))

    def active(self, kb_id: str) -> Optional[Dict[str, Any]]:
        return self._row(db.query_one(
            "SELECT * FROM index_versions WHERE tenant_id=? AND kb_id=? "
            "AND status='active' ORDER BY version DESC LIMIT 1",
            (self.tenant_id, kb_id)))

    def history(self, kb_id: str) -> List[Dict[str, Any]]:
        return self._rows(db.query(
            "SELECT * FROM index_versions WHERE tenant_id=? AND kb_id=? "
            "ORDER BY version DESC", (self.tenant_id, kb_id)))


# =====================================================================
# 任务
# =====================================================================
class JobRepo(Repo):
    table = "jobs"

    def create(self, job_type: str, kb_id: str | None = None,
               payload: Dict[str, Any] | None = None) -> int:
        return db.insert_id(
            "INSERT INTO jobs (tenant_id, kb_id, job_type, payload_json, status, "
            "created_at) VALUES (?,?,?,?,?,?)",
            (self.tenant_id, kb_id, job_type,
             json.dumps(payload or {}, ensure_ascii=False), "queued", db.utcnow()))

    def update(self, job_id: int, **fields: Any) -> None:
        allowed = {"status", "progress", "message", "started_at", "finished_at",
                   "retry_count"}
        sets, params = [], []
        for k, v in fields.items():
            if k in allowed:
                sets.append(f"{k} = ?")
                params.append(v)
        if not sets:
            return
        params += [self.tenant_id, job_id]
        db.execute(
            f"UPDATE jobs SET {', '.join(sets)} WHERE tenant_id=? AND id=?", params)

    def get(self, job_id: int) -> Optional[Dict[str, Any]]:
        return self._row(db.query_one(
            "SELECT * FROM jobs WHERE tenant_id=? AND id=?",
            (self.tenant_id, job_id)))

    def recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self._rows(db.query(
            "SELECT * FROM jobs WHERE tenant_id=? ORDER BY id DESC LIMIT ?",
            (self.tenant_id, limit)))

    def by_kb(self, kb_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """某个库最近的任务（含排队/进行中），前端据此画进度条。"""
        return self._rows(db.query(
            "SELECT * FROM jobs WHERE tenant_id=? AND kb_id=? "
            "ORDER BY id DESC LIMIT ?",
            (self.tenant_id, kb_id, max(1, int(limit)))))

    def active_by_kb(self, kb_id: str) -> List[Dict[str, Any]]:
        return self._rows(db.query(
            "SELECT * FROM jobs WHERE tenant_id=? AND kb_id=? "
            "AND status IN ('queued','running') ORDER BY id ASC",
            (self.tenant_id, kb_id)))


# =====================================================================
# 审计
# =====================================================================
class AuditRepo(Repo):
    def write(self, action: str, target_type: str = "", target_id: str = "",
              detail: Dict[str, Any] | None = None, ip: str = "",
              user_id: Optional[int] = None) -> None:
        """写一条审计。

        `user_id` / `ip` 缺省时从 Flask 请求上下文兜底补齐——这样 20 多个
        调用点不用逐个改参数，也不会出现"漏传就丢操作人"的情况。CLI 与
        脚本没有请求上下文，取不到就保持原样（NULL / 空串）。
        """
        if user_id is None or not ip:
            user_id = ctx.user_id() if user_id is None else user_id
            ip = ip or ctx.client_ip()
        db.execute(
            "INSERT INTO audit_log (tenant_id, user_id, action, target_type, "
            "target_id, detail_json, ip, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (self.tenant_id, user_id, action, target_type, target_id,
             json.dumps(detail or {}, ensure_ascii=False), ip, db.utcnow()))


# =====================================================================
# 图片（按引用登记，不存原图）
# =====================================================================
class ImageRepo(Repo):
    """图片只登记**引用**，原文里保留 markdown 链接。

    这样做的原因：一篇 MinerU 出来的文档动辄 100+ 张截图，全量下载会
    把仓库撑成几个 G，而 90% 的图永远不会被打开。所以默认状态是
    `remote`，只有真的被请求过才落盘变 `cached`。
    """

    table = "images"

    def for_chunk_ids(self, chunk_ids: Sequence[int]) -> Dict[int, List[Dict[str, Any]]]:
        """一次取回多个 chunk 的图片，按 chunk_id 分组（避免 N+1 查询）。"""
        if not chunk_ids:
            return {}
        marks = ",".join("?" for _ in chunk_ids)
        rows = db.query(
            f"SELECT * FROM images WHERE tenant_id=? AND chunk_id IN ({marks}) "
            f"ORDER BY id",
            (self.tenant_id, *[int(c) for c in chunk_ids]))
        out: Dict[int, List[Dict[str, Any]]] = {}
        for r in rows:
            if r["status"] == "gone":
                continue
            out.setdefault(int(r["chunk_id"]), []).append(dict(r))
        return out

    def for_doc(self, kb_id: str, doc_id: str) -> List[Dict[str, Any]]:
        return self._rows(db.query(
            "SELECT * FROM images WHERE tenant_id=? AND kb_id=? AND doc_id=? "
            "AND status<>'gone' ORDER BY id", (self.tenant_id, kb_id, doc_id)))

    def get(self, image_id: int) -> Optional[Dict[str, Any]]:
        return self._row(db.query_one(
            "SELECT * FROM images WHERE tenant_id=? AND id=?",
            (self.tenant_id, image_id)))

    def mark(self, image_id: int, status: str,
             local_path: Optional[str] = None,
             caption: Optional[str] = None) -> None:
        sets = ["status=?"]
        params: List[Any] = [status]
        if local_path is not None:
            sets.append("local_path=?")
            params.append(local_path)
        if caption is not None:
            sets.append("caption=?")
            params.append(caption)
        params.extend([self.tenant_id, image_id])
        db.execute(f"UPDATE images SET {', '.join(sets)} "
                   f"WHERE tenant_id=? AND id=?", tuple(params))

    def pending_caption(self, limit: int = 20,
                        kb_id: Optional[str] = None) -> List[Dict[str, Any]]:
        sql = ("SELECT * FROM images WHERE tenant_id=? AND status IN ('remote','cached') "
               "AND (caption IS NULL OR caption='')")
        params: List[Any] = [self.tenant_id]
        if kb_id:
            sql += " AND kb_id=?"
            params.append(kb_id)
        sql += " ORDER BY id LIMIT ?"
        params.append(limit)
        return self._rows(db.query(sql, tuple(params)))

    def stats(self) -> Dict[str, int]:
        rows = db.query(
            "SELECT status, count(*) AS n FROM images WHERE tenant_id=? "
            "GROUP BY status", (self.tenant_id,))
        out = {r["status"]: int(r["n"]) for r in rows}
        # total 只算"活着的引用"：orphan 是重建前的残留，算进去会让人误判图库规模
        out["total"] = sum(out.get(k, 0) for k in ("cached", "remote", "gone"))
        out["captioned"] = self._count(
            "SELECT count(*) AS n FROM images WHERE tenant_id=? "
            "AND caption IS NOT NULL AND caption<>''", (self.tenant_id,))
        return out

    def stat_by_kb(self, kb_id: str) -> Dict[str, int]:
        rows = db.query(
            "SELECT status, count(*) AS n FROM images WHERE tenant_id=? AND kb_id=? "
            "GROUP BY status", (self.tenant_id, kb_id))
        return {r["status"]: int(r["n"]) for r in rows}
