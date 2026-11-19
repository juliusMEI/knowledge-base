"""嵌入模型封装。

两条铁律：
1. **必须 L2 归一化**。`IndexFlatIP` 算的是内积，只有向量归一化后内积才等于余弦。
   旧代码没做这一步，分数可能 >1，前端按 0.5 上色毫无意义。
2. **模型标识要落库**。索引文件记录 model+dim，加载时强校验；1024 维与 768 维
   混查要么抛异常，要么静默返回噪音——后者更致命。
"""
from __future__ import annotations

import hashlib
import os
import threading
from typing import List, Optional

from config import settings
from src.core import log

logger = log.get("embedder")

# 离线优先：本地有模型就不要联网校验
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _model_dim(model) -> int | None:
    """兼容 ST 5.x（get_sentence_embedding_dimension）与 6.x（get_embedding_dimension）。"""
    for name in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
        fn = getattr(model, name, None)
        if callable(fn):
            try:
                d = fn()
                if d:
                    return int(d)
            except Exception:
                continue
    return None


class Embedder:
    """懒加载的句向量编码器。线程安全。"""

    _inst: Optional["Embedder"] = None
    _inst_lock = threading.Lock()

    def __init__(self, model_path: str | None = None, dim: int | None = None) -> None:
        self.model_path = model_path or settings.embedding_model
        self._declared_dim = dim or settings.embedding_dim
        self._model = None
        self._load_lock = threading.Lock()
        self._dim: Optional[int] = None
        self._backend = "unloaded"

    # ---------- 单例 ----------
    @classmethod
    def instance(cls) -> "Embedder":
        if cls._inst is None:
            with cls._inst_lock:
                if cls._inst is None:
                    cls._inst = cls()
        return cls._inst

    # ---------- 模型标识 ----------
    @property
    def model_id(self) -> str:
        """写入 index_versions.model 的标识。用目录名 + 短哈希，避免路径泄露。"""
        base = os.path.basename(os.path.normpath(self.model_path))
        h = hashlib.sha1(self.model_path.encode("utf-8")).hexdigest()[:6]
        return f"{base}@{h}"

    @property
    def dim(self) -> int:
        if self._dim is None:
            self.load()
        return int(self._dim or self._declared_dim)

    def is_loaded(self) -> bool:
        return self._model is not None

    # ---------- 加载 ----------
    def load(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            if not os.path.isdir(self.model_path):
                raise FileNotFoundError(
                    f"嵌入模型目录不存在: {self.model_path}（可用 KB_EMBEDDING_MODEL 覆盖）"
                )
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
            except Exception as exc:  # pragma: no cover
                raise RuntimeError(
                    f"sentence-transformers 不可用: {exc}. "
                    "可先用 KB_ENABLE_VECTOR=0 走纯 BM25 模式。"
                ) from exc

            device = "cuda" if settings.use_gpu else "cpu"
            # CPU 上线程数不是越多越好：物理核数超过后反而因调度抖动变慢，
            # 默认按物理核数（os.cpu_count() 通常已剔除超线程）封顶。
            threads = int(os.environ.get("KB_TORCH_THREADS", "0") or 0)
            if device == "cpu" and threads > 0:
                try:
                    import torch
                    torch.set_num_threads(threads)
                    logger.info("torch 线程数设为 %s", threads)
                except Exception:
                    pass
            logger.info("加载嵌入模型 %s (device=%s)", self.model_path, device)
            model = SentenceTransformer(self.model_path, device=device)
            model.max_seq_length = settings.embedding_max_seq
            dim = _model_dim(model)
            if dim and self._declared_dim and int(dim) != int(self._declared_dim):
                logger.warning(
                    "模型实际维度 %s 与配置 KB_EMBEDDING_DIM=%s 不一致，以实际为准",
                    dim, self._declared_dim,
                )
            self._model = model
            self._dim = int(dim or self._declared_dim)
            self._backend = "sentence-transformers"
            logger.info("嵌入模型就绪 dim=%s", self._dim)

    # ---------- 编码 ----------
    def encode(self, texts: List[str], batch_size: int | None = None,
               normalize: bool = True) -> "list":
        self.load()
        assert self._model is not None
        vecs = self._model.encode(
            texts,
            batch_size=batch_size or settings.embedding_batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vecs

    def encode_one(self, text: str, normalize: bool = True):
        return self.encode([text], normalize=normalize)[0]

    # ---------- 自检 ----------
    def self_check(self) -> dict:
        info = {"model_path": self.model_path, "model_id": self.model_id,
                "backend": self._backend, "ok": False}
        try:
            import numpy as np
            v = self.encode_one("知识库自检探针 vector probe")
            norm = float(np.linalg.norm(v))
            info.update({
                "ok": abs(norm - 1.0) < 1e-3,
                "dim": int(len(v)),
                "l2_norm": round(norm, 6),
            })
        except Exception as exc:
            info["error"] = f"{type(exc).__name__}: {exc}"
        return info
