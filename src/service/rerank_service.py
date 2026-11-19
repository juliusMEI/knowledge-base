"""重排（可选）。

默认关闭。开启后走本地 CrossEncoder（bge-reranker-v2-m3）。
模型目录不存在时**不报错，只记警告并跳过**——重排是增强项，
不能因为它没配好就让整个检索 500。

放在 RRF 之后、截断 top_k 之前：先把召回候选压到 top_n 再重排，
避免对几十条做重排把响应时间拉到秒级。
"""
from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

from config import settings
from src.core import log

logger = log.get("rerank")


class Reranker:
    _inst: Optional["Reranker"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._model = None
        self._failed = False
        self._load_lock = threading.Lock()

    @classmethod
    def instance(cls) -> "Reranker":
        if cls._inst is None:
            with cls._lock:
                if cls._inst is None:
                    cls._inst = cls()
        return cls._inst

    def _model_path(self) -> str:
        """优先配置/环境变量，其次项目内 models/ 目录（离线交付时一起打包）。"""
        env = os.environ.get("KB_RERANK_MODEL")
        if env:
            return env
        if getattr(settings, "rerank_model", ""):
            return str(settings.rerank_model)
        return str(settings.base_dir / "models" / "bge-reranker-v2-m3")

    def available(self) -> bool:
        if self._failed:
            return False
        if self._model is not None:
            return True
        path = self._model_path()
        if not os.path.isdir(path):
            return False
        return True

    def _load(self):
        if self._model is not None or self._failed:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            path = self._model_path()
            try:
                from sentence_transformers import CrossEncoder  # type: ignore
                logger.info("加载重排模型 %s", path)
                self._model = CrossEncoder(path, max_length=512)
            except Exception as exc:
                logger.warning("重排模型不可用，跳过重排: %s", exc)
                self._failed = True
                self._model = None
            return self._model

    # 送进 CrossEncoder 的正文上限。CPU 上耗时几乎与 token 数成正比，
    # 而中文片段 400~500 字已经足够判断相关性；整段 1200 字送进去
    # 只会让 p50 从 1 秒变 6 秒，排序质量却不涨。
    DOC_CHARS = 480

    def _pair_text(self, it: Dict[str, Any]) -> str:
        """标题路径 + 正文：只给正文会把"这一节讲什么"丢掉。"""
        hp = (it.get("heading_path") or "").strip()
        body = (it.get("content") or it.get("text") or "")[:self.DOC_CHARS]
        return f"{hp}\n{body}" if hp else body

    def rerank(self, query: str, items: List[Dict[str, Any]],
               top_n: int = 12) -> List[Dict[str, Any]]:
        if not items:
            return items
        if not self.available():
            return items
        model = self._load()
        if model is None:
            return items
        head, tail = items[:top_n], items[top_n:]
        try:
            pairs = [(query, self._pair_text(it)) for it in head]
            scores = model.predict(pairs, batch_size=8)
            for it, s in zip(head, scores):
                it["rerank_score"] = float(s)
            head.sort(key=lambda x: -x.get("rerank_score", 0.0))
        except Exception as exc:
            logger.warning("重排执行失败，保留原序: %s", exc)
            return items
        return head + tail


def maybe_rerank(query: str, items: List[Dict[str, Any]], enabled: bool,
                 top_n: int = 12) -> List[Dict[str, Any]]:
    if not enabled:
        return items
    return Reranker.instance().rerank(query, items, top_n=top_n)
