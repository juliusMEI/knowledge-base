"""向量索引。

用 `IndexIDMap2` 而非 `IndexFlatIP` 的原因只有一个：**能删**。
`IndexFlatIP` 不支持删除向量，删一条知识就得整库重编码；
`IndexIDMap2` 把 chunk_id 绑到向量上，`remove_ids` 是 <1s 的操作。
这是"更新/移除知识文件"能做到秒级的前提。

文件布局（每知识库一份）：
  <kb>/index/
      v3.faiss          向量
      v3.meta.json      model/dim/count/ids 校验信息
      active.json       指向当前版本（原子替换，见 manager.py）
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.core import log

logger = log.get("vector")

try:
    import faiss  # type: ignore
    HAS_FAISS = True
except Exception:  # pragma: no cover
    faiss = None
    HAS_FAISS = False


@dataclass
class SearchHit:
    chunk_id: int
    score: float


class VectorIndex:
    """单个知识库的向量索引（内存态 + 落盘）。"""

    def __init__(self, dim: int, model_id: str, path: Path | None = None) -> None:
        self.dim = int(dim)
        self.model_id = model_id
        self.path = Path(path) if path else None
        self._lock = threading.RLock()
        self._ids: np.ndarray = np.zeros((0,), dtype=np.int64)
        if HAS_FAISS:
            base = faiss.IndexFlatIP(self.dim)
            self._index = faiss.IndexIDMap2(base)
        else:
            self._index = None
            self._vecs: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)

    # ---------------- 属性 ----------------
    @property
    def count(self) -> int:
        return int(self._index.ntotal) if HAS_FAISS else int(self._vecs.shape[0])

    @property
    def backend(self) -> str:
        return "faiss" if HAS_FAISS else "numpy"

    # ---------------- 写入 ----------------
    def add(self, ids: Sequence[int], vectors: np.ndarray) -> None:
        if len(ids) == 0:
            return
        vecs = np.ascontiguousarray(vectors, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise ValueError(f"向量维度不符: got {vecs.shape}, expect (*,{self.dim})")
        id_arr = np.asarray(ids, dtype=np.int64)
        with self._lock:
            if HAS_FAISS:
                self._index.add_with_ids(vecs, id_arr)
            else:
                self._vecs = np.vstack([self._vecs, vecs]) if self._vecs.size else vecs
                self._ids = np.concatenate([self._ids, id_arr]) if self._ids.size else id_arr

    def remove(self, ids: Sequence[int]) -> int:
        """按 chunk_id 删除，返回实际删除数。O(1) 量级，不用重建。"""
        if not len(ids):
            return 0
        id_arr = np.asarray(ids, dtype=np.int64)
        with self._lock:
            if HAS_FAISS:
                before = self._index.ntotal
                self._index.remove_ids(id_arr)
                return int(before - self._index.ntotal)
            keep = ~np.isin(self._ids, id_arr)
            removed = int((~keep).sum())
            self._vecs = self._vecs[keep]
            self._ids = self._ids[keep]
            return removed

    # ---------------- 检索 ----------------
    def search(self, vector: np.ndarray, top_k: int = 10) -> List[SearchHit]:
        if self.count == 0:
            return []
        q = np.ascontiguousarray(np.asarray([vector], dtype=np.float32))
        top_k = min(top_k, self.count)
        with self._lock:
            if HAS_FAISS:
                scores, ids = self._index.search(q, top_k)
                return [
                    SearchHit(int(i), float(s))
                    for i, s in zip(ids[0], scores[0]) if int(i) != -1
                ]
            sims = self._vecs @ q[0]
            order = np.argsort(-sims)[:top_k]
            return [SearchHit(int(self._ids[i]), float(sims[i])) for i in order]

    def all_ids(self) -> np.ndarray:
        if HAS_FAISS:
            # IndexIDMap2 的 id_map 是顺序数组
            try:
                return faiss.vector_to_array(self._index.id_map).astype(np.int64)
            except Exception:
                return np.zeros((0,), dtype=np.int64)
        return self._ids.copy()

    # ---------------- 持久化 ----------------
    def save(self, path: Path, extra: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with self._lock:
            if HAS_FAISS:
                faiss.write_index(self._index, str(tmp))
            else:
                np.save(str(tmp) + ".npy", self._vecs)
                np.save(str(tmp) + ".ids.npy", self._ids)
        if tmp.exists():
            os.replace(tmp, path)
        elif Path(str(tmp) + ".npy").exists():
            os.replace(Path(str(tmp) + ".npy"), Path(str(path) + ".npy"))
            os.replace(Path(str(tmp) + ".ids.npy"), Path(str(path) + ".ids.npy"))

        meta = {
            "model": self.model_id,
            "dim": self.dim,
            "count": self.count,
            "backend": self.backend,
            "extra": extra or {},
        }
        meta_path = path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        self.path = path
        return path

    @classmethod
    def load(cls, path: Path, expect_model: Optional[str] = None,
             expect_dim: Optional[int] = None) -> "VectorIndex":
        path = Path(path)
        meta_path = path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"索引元信息缺失: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        from src.core.errors import ModelMismatch
        if expect_model and meta.get("model") != expect_model:
            raise ModelMismatch(
                f"索引由模型 {meta.get('model')} 构建，当前配置为 {expect_model}；"
                "请重建该知识库索引",
                detail={"index_model": meta.get("model"), "current": expect_model},
            )
        if expect_dim and int(meta.get("dim", 0)) != int(expect_dim):
            raise ModelMismatch(
                f"索引维度 {meta.get('dim')} 与当前模型维度 {expect_dim} 不一致",
                detail={"index_dim": meta.get("dim"), "current": expect_dim},
            )

        obj = cls(dim=int(meta["dim"]), model_id=str(meta["model"]), path=path)
        if HAS_FAISS:
            if not path.exists():
                raise FileNotFoundError(f"索引文件缺失: {path}")
            obj._index = faiss.read_index(str(path))
        else:
            npy = Path(str(path) + ".npy")
            ids = Path(str(path) + ".ids.npy")
            if not npy.exists():
                raise FileNotFoundError(f"索引文件缺失: {npy}")
            obj._vecs = np.load(npy)
            obj._ids = np.load(ids)
        return obj
