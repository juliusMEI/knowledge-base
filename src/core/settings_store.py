"""配置存储（LLM 供应商、重排开关、检索默认值）。

密钥处理：
* 有 `cryptography` 时用 Fernet 加密，密钥来自 `KB_SECRET_KEY` 或
  `data/.secret_key`（首次生成，权限 600）；
* 无 `cryptography` 时退化为明文存储，并在接口层返回 `encrypted: false` 警告，
  **不自己造加密算法**——自制异或"加密"比明文更危险，因为它给人虚假的安全感。

读取接口永远只返回脱敏后的 key（`sk-****3f2a`），原文不出服务端。
"""
from __future__ import annotations

import json
import os
import secrets
from functools import lru_cache
from typing import Any, Dict, Optional

from config import settings
from src.core import ctx, db, log

logger = log.get("settings")

DEFAULTS: Dict[str, Any] = {
    # LLM
    "llm.provider": "dashscope",
    "llm.base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "llm.model": "qwen-plus",
    "llm.api_key": "",
    "llm.temperature": 0.2,
    "llm.max_tokens": 1024,
    "llm.timeout": 60,
    "llm.enabled": False,
    # 降级链：主模型失败时依次尝试（逗号分隔模型名，沿用同一 base_url/key）
    "llm.fallback_models": "",
    "llm.max_retries": 2,
    # 0 表示不限；超出后不报错，直接降级为纯检索
    "llm.daily_token_quota": 0,
    "llm.condense_enabled": True,
    "llm.history_turns": 5,
    # 重排
    "rerank.enabled": False,
    "rerank.provider": "local",
    "rerank.model": "BAAI/bge-reranker-v2-m3",
    "rerank.top_n": 12,
    # 检索
    "search.top_k": 8,
    "search.min_score": 0.30,
    "search.use_vector": True,
    "search.use_bm25": True,
    "search.rrf_k": 60,
    # RAG 生成
    "rag.top_k": 6,
    "rag.context_max_chars": 6000,
    # 上下文邻块扩展：命中块的左右各补几块再送模型（0=关闭）。
    # 治的是"检索到半句话"——答案不对，往往不是没搜到，而是只搜到半段。
    # 只影响送模型的上下文，引用列表仍是原始命中。
    "rag.neighbor_span": 1,
    # 图片
    # 默认不进库：MinerU 出来的笔记一篇上百张截图，全量下载会撑爆仓库
    "image.vlm_enabled": False,
    # 空则沿用 llm.model；对 DashScope 建议 qwen-vl-plus，别用纯文本模型
    "image.vlm_model": "",
    # 视觉模式（唯一开关，三档）：
    #   off  = 不用图（默认）。纯文本检索，图只在"来源"里展示缩略图。
    #   auto = 智能。探测主模型/指定模型是否支持图像输入，支持就自动用，
    #          不支持就静默退回纯文本（并在设置页说明原因），不需要人判断。
    #   on   = 强制开启。管理员自己确认模型能读图，跳过探测直接跑。
    # 探测结果缓存在下面四个键里，由 src.llm.vision.capability 写入。
    "image.vision_mode": "off",
    # 对话时最多附几张原图（不是所有命中图都发，token 很贵）
    "image.vision_max_images": 2,
    # 单张图的体积上限（KB）。超了不发原图，只留文字描述
    "image.vision_max_kb": 800,
    # 入库后自动补描述的图片数上限（每篇文档）。0 = 不自动，只手动跑。
    # 设上限是账单保护：MinerU 笔记一篇上百张图，无上限就是几十万 token。
    "image.auto_caption_limit": 50,
    "image.vlm_support": "",
    "image.vlm_support_model": "",
    "image.vlm_support_at": "",
    "image.vlm_support_note": "",
    # 入库时就把图抓下来。MinerU 的 CDN 链接会过期，懒缓存来不及用，
    # 所以对"链接有时效"的来源必须当场落盘；代价是入库变慢一点点。
    "image.cache_on_ingest": False,
    "image.ingest_cache_limit": 20,
    "image.cache_budget_mb": 200,
    "image.max_bytes_mb": 8,
    # 记忆
    "memory.enabled": True,
    "memory.extract_enabled": True,
    # >= 该置信度自动通过审核；低于则进 pending 人工确认
    "memory.auto_approve_threshold": 0.85,
    # 跨会话重复升格：pending 记忆出现第 2 个独立会话来源时自动转 approved
    "memory.promote_on_repeat": True,
    # 心跳线程（定时兜底：衰减 + 方法卡抽取）。改周期/开关不用重启
    "memory.heartbeat_enabled": True,
    "memory.heartbeat_minutes": 30,
    "memory.inject_top": 6,
    "memory.decay_days": 90,
}

PROVIDER_PRESETS: Dict[str, Dict[str, str]] = {
    "dashscope": {
        "label": "阿里云 DashScope（通义千问）",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
    },
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
    },
    "moonshot": {
        "label": "Moonshot（Kimi）",
        "base_url": "https://api.moonshot.cn/v1",
        "model": "moonshot-v1-8k",
    },
    "zhipu": {
        "label": "智谱 GLM",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4-flash",
    },
    "ollama": {
        "label": "本地 Ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5:7b",
    },
    "custom": {
        "label": "自定义（OpenAI 兼容）",
        "base_url": "",
        "model": "",
    },
}


@lru_cache(maxsize=1)
def _fernet():
    """进程内单例。

    密钥来自 `KB_SECRET_KEY` 或 `data/.secret_key`，进程生命周期内不变，
    所以缓存安全；否则每读一个 secret 键都要 open+read+构造对象一次。
    若将来支持运行期换密钥，记得在变更处调用 `_fernet.cache_clear()`。
    """
    try:
        from cryptography.fernet import Fernet  # type: ignore
    except Exception:
        return None
    key = settings.secret_key
    if not key:
        kp = settings.data_dir / ".secret_key"
        if kp.exists():
            key = kp.read_text(encoding="utf-8").strip()
        else:
            key = Fernet.generate_key().decode()
            kp.parent.mkdir(parents=True, exist_ok=True)
            kp.write_text(key, encoding="utf-8")
            try:
                os.chmod(kp, 0o600)
            except OSError:
                pass
    try:
        return Fernet(key.encode() if isinstance(key, str) else key)
    except Exception as exc:
        logger.warning("Fernet 初始化失败，密钥将明文存储: %s", exc)
        return None


class SettingsStore:
    def __init__(self, tenant_id: Optional[str] = None) -> None:
        self.tenant = tenant_id or ctx.tenant() or settings.default_tenant

    # ---------- 写 ----------
    def set(self, key: str, value: Any, scope: str = "global",
            scope_id: str = "", secret: bool = False) -> None:
        raw = json.dumps(value, ensure_ascii=False)
        is_secret = 0
        if secret and value:
            f = _fernet()
            if f is not None:
                raw = f.encrypt(raw.encode()).decode()
                is_secret = 1
            else:
                logger.warning("cryptography 未安装，%s 以明文存储", key)
        db.execute(
            "INSERT INTO app_settings (tenant_id, scope, scope_id, key, value, "
            "is_secret, updated_at) VALUES (?,?,?,?,?,?,?) "
            "ON CONFLICT(tenant_id, scope, scope_id, key) DO UPDATE SET "
            "value=excluded.value, is_secret=excluded.is_secret, "
            "updated_at=excluded.updated_at",
            (self.tenant, scope, scope_id, key, raw, is_secret, db.utcnow()))

    def set_many(self, values: Dict[str, Any], scope: str = "global",
                 scope_id: str = "") -> None:
        for k, v in values.items():
            self.set(k, v, scope, scope_id, secret=k.endswith("api_key"))

    # ---------- 读 ----------
    def get(self, key: str, default: Any = None, scope: str = "global",
            scope_id: str = "") -> Any:
        row = db.query_one(
            "SELECT value, is_secret FROM app_settings WHERE tenant_id=? "
            "AND scope=? AND scope_id=? AND key=?",
            (self.tenant, scope, scope_id, key))
        if not row:
            return DEFAULTS.get(key, default)
        raw = row["value"]
        if row["is_secret"]:
            f = _fernet()
            if f is None:
                return raw
            try:
                raw = f.decrypt(raw.encode()).decode()
            except Exception:
                logger.warning("密钥解密失败: %s", key)
                return ""
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw

    def all(self, scope: str = "global", scope_id: str = "") -> Dict[str, Any]:
        out = dict(DEFAULTS)
        rows = db.query(
            "SELECT key, value, is_secret FROM app_settings WHERE tenant_id=? "
            "AND scope=? AND scope_id=?", (self.tenant, scope, scope_id))
        for r in rows:
            out[r["key"]] = self.get(r["key"], scope=scope, scope_id=scope_id)
        return out

    # ---------- 对外展示（脱敏） ----------
    def public(self) -> Dict[str, Any]:
        data = self.all()
        key = data.get("llm.api_key") or ""
        data["llm.api_key"] = mask_key(key)
        data["llm.has_api_key"] = bool(key)
        data["_encryption"] = "fernet" if _fernet() is not None else "plaintext"
        data["_providers"] = PROVIDER_PRESETS
        return data


def mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "****"
    return f"{key[:3]}****{key[-4:]}"


def resolve_search_settings(kb_id: Optional[str] = None,
                            tenant_id: Optional[str] = None) -> Dict[str, Any]:
    """四层开关合并：部署环境 → 全局 → 库级 → 请求级（请求级在 service 内处理）。

    优先级：库级 settings_json > 全局 app_settings > 代码默认值。
    `KB_ENABLE_VECTOR` / `KB_ENABLE_BM25` 是部署级的**能力开关**（例如这台机器
    没有可用的嵌入模型），表达的是"能不能"而不是"想不想"，所以任何一层都
    不能把它重新打开，用 and 收口。`Searcher.search()` 还会再做一次最终裁决，
    让评估脚本 / CLI 等不经过这里的调用方也无法绕过。

    `tenant_id` 决定读哪个租户的全局设置与库级 override；不传则回落默认租户
    （CLI/脚本的既有行为）。
    """
    store = SettingsStore(tenant_id or ctx.tenant())
    merged = {
        "top_k": store.get("search.top_k") or settings.default_top_k,
        "min_score": store.get("search.min_score", settings.min_score),
        "use_vector": bool(store.get("search.use_vector", True)) and settings.enable_vector,
        "use_bm25": bool(store.get("search.use_bm25", True)) and settings.enable_bm25,
        "rerank": bool(store.get("rerank.enabled", False)),
    }
    if kb_id:
        from src.core.repo import KBRepo
        kb = KBRepo(tenant_id or ctx.tenant()).get(kb_id)
        if kb:
            try:
                ov = json.loads(kb.get("settings_json") or "{}")
            except json.JSONDecodeError:
                ov = {}
            for k in ("top_k", "min_score", "rerank"):
                if k in ov:
                    merged[k] = ov[k]
            if "use_vector" in ov:
                merged["use_vector"] = bool(ov["use_vector"]) and settings.enable_vector
            if "use_bm25" in ov:
                merged["use_bm25"] = bool(ov["use_bm25"]) and settings.enable_bm25
    return merged


VISION_MODES = ("off", "auto", "on")


def resolve_image_settings(kb_id: Optional[str] = None,
                           tenant_id: Optional[str] = None) -> Dict[str, Any]:
    """图片策略。库级可单独关闭（演示库不想要图，正式库要）。

    `vision_mode` 是**唯一**的视觉开关，`vlm_enabled` 只是它的派生值，
    保留是为了兼容旧调用方（脚本、入库判断）不炸。
    """
    store = SettingsStore(tenant_id or ctx.tenant())
    mode = str(store.get("image.vision_mode") or "off").strip().lower()
    # 兼容旧配置：老版本只有布尔开关 image.vlm_enabled，它等价于"强制开启"。
    # UI 保存时会把两者写成一致，所以这条只对历史数据生效一次。
    if mode not in VISION_MODES:
        mode = "off"
    if mode == "off" and bool(store.get("image.vlm_enabled", False)):
        mode = "on"

    merged = {
        "vision_mode": mode,
        "vlm_enabled": mode != "off",           # 兼容旧字段：派生值
        "vlm_model": (store.get("image.vlm_model") or "").strip(),
        "vision_max_images": int(store.get("image.vision_max_images") or 2),
        "vision_max_kb": int(store.get("image.vision_max_kb") or 800),
        "auto_caption_limit": int(store.get("image.auto_caption_limit") or 0),
        # 上次探测结论（不在这里重新探测，纯读取，避免设置页/入库被网络卡住）
        "vision_support": str(store.get("image.vlm_support") or ""),
        "vision_support_model": str(store.get("image.vlm_support_model") or ""),
        "vision_support_at": str(store.get("image.vlm_support_at") or ""),
        "vision_support_note": str(store.get("image.vlm_support_note") or ""),
        "cache_on_ingest": bool(store.get("image.cache_on_ingest", False)),
        "ingest_cache_limit": int(store.get("image.ingest_cache_limit") or 20),
        "cache_budget_mb": int(store.get("image.cache_budget_mb") or 200),
        "max_bytes_mb": int(store.get("image.max_bytes_mb") or 8),
    }
    if kb_id:
        from src.core.repo import KBRepo
        kb = KBRepo(tenant_id or ctx.tenant()).get(kb_id)
        if kb:
            try:
                ov = json.loads(kb.get("settings_json") or "{}")
            except json.JSONDecodeError:
                ov = {}
            if ov.get("vision_mode") in VISION_MODES:
                merged["vision_mode"] = ov["vision_mode"]
                merged["vlm_enabled"] = ov["vision_mode"] != "off"
            elif "vlm_enabled" in ov:
                # 库级老字段：true 视作强制开启
                merged["vlm_enabled"] = bool(ov["vlm_enabled"])
                merged["vision_mode"] = "on" if merged["vlm_enabled"] else "off"
            for k in ("vlm_model", "cache_budget_mb", "max_bytes_mb",
                      "cache_on_ingest", "ingest_cache_limit",
                      "vision_max_images", "vision_max_kb", "auto_caption_limit"):
                if k in ov:
                    merged[k] = ov[k]
    return merged
