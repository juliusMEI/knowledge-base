"""索引管理器：按知识库维护向量索引的生命周期。

关键设计：
* **一个知识库一份向量索引**（不是每文档一份，避免文件爆炸）；库内用 kb_id 过滤。
* **重建 = 写新版本 + 原子切换**：`v{n+1}.faiss` 写完并 fsync 后，用 `os.replace`
  覆盖 `active.json`。读者要么读到旧版本，要么读到新版本，不会读到半个索引。
* **增量 = 原地更新后原子替换文件**：L1 单写者，`add/remove` 后保存到 `.tmp`
  再 `os.replace`，崩溃只会留下临时文件，不会损坏当前索引。
* **模型强校验**：加载时比对 `model` 与 `dim`，不一致抛 ModelMismatch，
  绝不允许 1024 维索引被 768 维模型查询。
"""
from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import settings
from src.core import db, log
from src.core.errors import ModelMismatch, NotReady
from src.core.repo import ChunkRepo, IndexVersionRepo
from src.index.embedder import Embedder
from src.index.fts import bulk_upsert as fts_bulk_upsert
from src.index.fts import delete as fts_delete
from src.index.vector_store import VectorIndex

logger = log.get("index")


class IndexManager:
    _inst: Optional["IndexManager"] = None
    _inst_lock = threading.Lock()

    def __init__(self, cache_size: int = 8) -> None:
        self._cache: "OrderedDict[str, VectorIndex]" = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.RLock()

    @classmethod
    def instance(cls) -> "IndexManager":
        if cls._inst is None:
            with cls._inst_lock:
                if cls._inst is None:
                    cls._inst = cls()
        return cls._inst

    # ------------------------------------------------------------------
    # 路径与版本
    # ------------------------------------------------------------------
    @staticmethod
    def _dir(kb_id: str) -> Path:
        return settings.kb_index_dir(kb_id)

    @staticmethod
    def _active_pointer(kb_id: str) -> Path:
        return IndexManager._dir(kb_id) / "active.json"

    def read_pointer(self, kb_id: str) -> Optional[dict]:
        p = self._active_pointer(kb_id)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("active.json 解析失败，视为无索引: %s", p)
            return None

    def _write_pointer(self, kb_id: str, data: dict) -> None:
        p = self._active_pointer(kb_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, p)  # 原子切换

    def _index_path(self, kb_id: str, version: int) -> Path:
        return self._dir(kb_id) / f"v{version}.faiss"

    # ------------------------------------------------------------------
    # 获取索引
    # ------------------------------------------------------------------
    def get(self, kb_id: str, create_if_missing: bool = True) -> VectorIndex:
        """返回该库当前活跃索引（内存缓存）。"""
        emb = Embedder.instance()
        with self._lock:
            cached = self._cache.get(kb_id)
            if cached is not None:
                self._cache.move_to_end(kb_id)
                return cached

        pointer = self.read_pointer(kb_id)
        if pointer:
            path = self._dir(kb_id) / pointer["file"]
            # 强校验：模型或维度不符直接拒绝，绝不静默返回噪音
            idx = VectorIndex.load(
                path,
                expect_model=pointer.get("model"),
                expect_dim=pointer.get("dim"),
            )
            if pointer.get("model") != emb.model_id and emb.is_loaded():
                raise ModelMismatch(
                    f"知识库 {kb_id} 的索引由 {pointer.get('model')} 构建，"
                    f"当前模型为 {emb.model_id}",
                    detail={"kb_id": kb_id, "index_model": pointer.get("model"),
                            "current": emb.model_id},
                )
        elif create_if_missing:
            dim = emb.dim if settings.enable_vector else settings.embedding_dim
            idx = VectorIndex(dim=dim, model_id=emb.model_id)
        else:
            raise NotReady(f"知识库 {kb_id} 尚未建立索引")

        with self._lock:
            self._cache[kb_id] = idx
            self._cache.move_to_end(kb_id)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return idx

    def invalidate(self, kb_id: Optional[str] = None) -> None:
        with self._lock:
            if kb_id:
                self._cache.pop(kb_id, None)
            else:
                self._cache.clear()

    # ------------------------------------------------------------------
    # 增量写入
    # ------------------------------------------------------------------
    def add_chunks(self, kb_id: str, chunk_ids: Sequence[int],
                   contents: Sequence[str], version: int,
                   on_progress=None) -> int:
        """增量写入。`on_progress(done, total)` 供前端显示"编码 120/374 块"。

        编码是入库里最慢的一段（CPU 上每块约 0.1~0.2 秒），一次 encode 整个
        列表虽然少几次调用开销，但中间没有任何反馈——几百块的文档在前端看来
        就是"卡住了"。按 embedding_batch_size 分批，代价可以忽略。
        """
        if not chunk_ids:
            return 0
        emb = Embedder.instance()
        idx = self.get(kb_id, create_if_missing=True)
        total = len(chunk_ids)
        step = max(1, settings.embedding_batch_size)
        done = 0
        for i in range(0, total, step):
            sl_ids = list(chunk_ids[i:i + step])
            sl_txt = list(contents[i:i + step])
            vecs = emb.encode(sl_txt, normalize=True)
            if idx.dim != vecs.shape[1]:
                raise ModelMismatch(
                    f"索引维度 {idx.dim} 与本次向量维度 {vecs.shape[1]} 不一致")
            idx.add(sl_ids, vecs)
            done += len(sl_ids)
            if on_progress:
                try:
                    on_progress(done, total)
                except Exception:       # 进度回调失败不该中断入库
                    logger.debug("进度回调异常", exc_info=True)
        self._persist(kb_id, idx, version)
        fts_bulk_upsert(zip(chunk_ids, contents))
        return total

    def remove_chunks(self, kb_id: str, chunk_ids: Sequence[int],
                      version: int) -> int:
        if not chunk_ids:
            return 0
        idx = self.get(kb_id, create_if_missing=True)
        n = idx.remove(chunk_ids)
        self._persist(kb_id, idx, version)
        fts_delete(chunk_ids)
        return n

    def _persist(self, kb_id: str, idx: VectorIndex, version: int) -> None:
        path = self._index_path(kb_id, version)
        idx.save(path, extra={"kb_id": kb_id, "version": version})
        self._write_pointer(kb_id, {
            "kb_id": kb_id,
            "version": version,
            "file": path.name,
            "model": idx.model_id,
            "dim": idx.dim,
            "count": idx.count,
            "updated_at": db.utcnow(),
        })

    # ------------------------------------------------------------------
    # 全量重建
    # ------------------------------------------------------------------
    def rebuild(self, kb_id: str, tenant_id: Optional[str] = None,
                progress=None) -> dict:
        """从 chunks 表全量重建该库向量索引，写新版本后原子切换。

        不在事务中做大块编码：先读快照、编码、落盘，最后写 pointer。
        失败时旧 active 索引保持可用（只是少了新数据），不会整体不可用。
        """
        chunk_repo = ChunkRepo(tenant_id)
        ver_repo = IndexVersionRepo(tenant_id)
        emb = Embedder.instance()

        rows = [dict(r) for r in db.query(
            "SELECT id, content, heading_path FROM chunks "
            "WHERE tenant_id=? AND kb_id=? AND deleted_at IS NULL ORDER BY doc_id, seq",
            (tenant_id or settings.default_tenant, kb_id),
        )]
        # 图片描述拼进文本：这是"补描述后重建索引，图片就变得可检索"的落点。
        # 放在重建时做而不是改写 chunks.content，是为了原始切块保持与原文一致，
        # 随时能重建出不同版本（描述了 / 没描述）。
        caps = self._caption_map(kb_id, tenant_id)
        if caps:
            for r in rows:
                cap = caps.get(int(r["id"]))
                if cap:
                    r["content"] = f"{r['content']}\n[图: {cap}]"
        total = len(rows)
        new_version = ver_repo.next_version(kb_id)
        dim = emb.dim if settings.enable_vector else settings.embedding_dim
        ver_repo.create(kb_id, version=new_version, model=emb.model_id, dim=dim,
                        path=f"v{new_version}.faiss")

        idx = VectorIndex(dim=dim, model_id=emb.model_id)
        batch = max(1, settings.embedding_batch_size * 4)
        done = 0
        try:
            for i in range(0, total, batch):
                sl = rows[i:i + batch]
                ids = [int(r["id"]) for r in sl]
                texts = [self._embed_text(r["heading_path"], r["content"])
                         for r in sl]
                vecs = emb.encode(texts, normalize=True)
                idx.add(ids, vecs)
                done += len(ids)
                if progress:
                    progress(done, total)
                if done == total or done % max(batch * 4, 128) == 0:
                    logger.info("重建 %s: %s/%s 块", kb_id, done, total)
        except Exception:
            logger.exception("重建索引失败 kb=%s", kb_id)
            db.execute("UPDATE index_versions SET status='failed' "
                       "WHERE tenant_id=? AND kb_id=? AND version=?",
                       (tenant_id or settings.default_tenant, kb_id, new_version))
            raise

        self._persist(kb_id, idx, new_version)
        ver_repo.activate(kb_id, new_version, idx.count)
        self.invalidate(kb_id)

        # FTS 全量重置：重建是"重新描述这个库"的唯一时机，
        # 必须把 chunks_fts 与 chunks 对齐，否则会出现
        # "向量里有、关键词搜不到" 或 "已删除但仍命中" 的幽灵。
        self._rebuild_fts(chunk_repo, tenant_id, kb_id, rows)
        logger.info("索引重建完成 kb=%s v%s 向量数=%s", kb_id, new_version, idx.count)
        return {"version": new_version, "vectors": idx.count, "chunks": total}

    @staticmethod
    def _rebuild_fts(chunk_repo, tenant_id: Optional[str], kb_id: str,
                     rows) -> None:
        """重建是"重新描述这个库"的唯一时机，必须把 FTS 与 chunks 对齐，
        否则会出现"向量里有、关键词搜不到"或"已删除但仍命中"的幽灵行。

        具体的方言实现（FTS5 / tsvector）全部由 fts 门面按库处理，这里只给数据。
        """
        from src.index import fts
        fts.reset_kb(tenant_id or settings.default_tenant, kb_id, rows)

    @staticmethod
    def _caption_map(kb_id: str, tenant_id: Optional[str] = None) -> Dict[int, str]:
        """chunk_id -> 图片描述（同一块的图合并成一句）。"""
        rows = db.query(
            "SELECT chunk_id, caption FROM images WHERE tenant_id=? AND kb_id=? "
            "AND chunk_id IS NOT NULL AND caption IS NOT NULL AND caption<>'' "
            "ORDER BY id",
            (tenant_id or settings.default_tenant, kb_id))
        out: Dict[int, str] = {}
        for r in rows:
            cid = int(r["chunk_id"])
            cap = (r["caption"] or "").strip()
            if not cap:
                continue
            out[cid] = f"{out[cid]}；{cap}" if cid in out else cap
        return out

    def refresh_chunk_texts(self, kb_id: str, chunk_ids: Sequence[int],
                            tenant_id: Optional[str] = None) -> int:
        """把指定 chunk 的最新文本（拼上图片描述）刷进索引。返回刷新块数。

        为什么存在：描述是入库**之后**才生成的。如果只能等全量重建才可搜，
        "自动补描述"就名不副实——用户上传完还得再点一次"重建索引"。
        这里做增量版：只重编受影响的块，向量摘旧写新，FTS 随 add_chunks
        一起 upsert。耗时与块数成正比，几十块的代价是秒级。

        纪律：**不改 chunks.content**（保持与原文一致，随时可整库重建出
        任意版本），描述只在编码/检索时临时拼接——与 rebuild() 的做法一致。
        """
        ids = [int(i) for i in chunk_ids or [] if i]
        if not ids:
            return 0
        caps = self._caption_map(kb_id, tenant_id)
        rows = [dict(r) for r in db.query(
            "SELECT id, content, heading_path FROM chunks "
            "WHERE tenant_id=? AND kb_id=? AND deleted_at IS NULL "
            "AND id IN (%s)" % ",".join("?" * len(ids)),
            (tenant_id or settings.default_tenant, kb_id, *ids))]
        if not rows:
            return 0
        changed = []
        for r in rows:
            cap = caps.get(int(r["id"]))
            # 有描述拼描述；没有就回写原文——清掉历史遗留的过期描述，
            # 否则删掉 caption 后 FTS 里还留着旧描述当"幽灵"
            r["content"] = (f"{r['content']}\n[图: {cap}]" if cap
                            else r["content"])
            changed.append(r)
        if not changed:
            return 0

        from src.index import fts
        if settings.enable_vector:
            ptr = self.read_pointer(kb_id)
            version = int(ptr["version"]) if ptr else None
            if version is not None:
                # remove_chunks 会顺带删 FTS 旧行，add_chunks 再写入新文本
                self.remove_chunks(kb_id, [int(r["id"]) for r in changed],
                                   version)
                self.add_chunks(kb_id, [int(r["id"]) for r in changed],
                                [self._embed_text(r["heading_path"],
                                                  r["content"])
                                 for r in changed], version)
            else:
                # 还没有向量索引：等入库流程自己的 rebuild 兜底
                fts.bulk_upsert([(int(r["id"]), r["content"]) for r in changed])
        else:
            fts.bulk_upsert([(int(r["id"]), r["content"]) for r in changed])
        self.invalidate(kb_id)
        logger.info("图片描述已刷进索引 kb=%s chunks=%s", kb_id, len(changed))
        return len(changed)

    @staticmethod
    def _embed_text(heading_path: str, content: str) -> str:
        """编码时拼接标题路径，让片段的上下文进入向量（BM25 侧不拼）。"""
        hp = (heading_path or "").strip()
        if hp and not content.startswith(hp):
            return f"{hp}\n{content}"
        return content

    def stats(self, kb_id: str) -> dict:
        pointer = self.read_pointer(kb_id)
        if not pointer:
            return {"kb_id": kb_id, "indexed": False}
        try:
            idx = self.get(kb_id, create_if_missing=False)
            in_mem = idx.count
        except Exception as exc:
            return {"kb_id": kb_id, "indexed": False, "error": str(exc),
                    "pointer": pointer}
        return {"kb_id": kb_id, "indexed": True, "vectors": in_mem,
                "pointer": pointer}
