"""图片描述与视觉能力探测。

为什么要有这一步：纯文本检索对图片是瞎的。一张"放量长上影线"的 K 线截图
在索引里只是 `![](https://cdn...)`，搜"上影线"永远命中不了它。用视觉模型把图
转成一句话描述，图片就变成了可检索、可被引用的文字。

模型怎么选（这一版的取舍）：
* **默认单模型**。`image.vlm_model` 留空就沿用 `llm.model`——主模型本身支持
  视觉时，不需要再配第二个模型，`describe()` 直接拿它读图；
* **能力不靠猜**。模型名不能证明能不能读图（同一家的文本型号发图会 400），
  所以用一张 96×96 的纯色图真发一次，结论按模型名缓存进 `app_settings`；
* **三档模式**（`image.vision_mode`）：off 不用 / auto 探测后自动决定 /
  on 管理员强制开启。auto 是"支持就自动用"，on 是"我知道它能，别探测"；
* 失败一律返回空串 + 记日志，**不让一张图挂掉整个入库/巡检**；
* 用量计入 `model_usage`（scene=vlm），否则图描述会变成看不见的成本。
"""
from __future__ import annotations

import base64
import mimetypes
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src.core import db, log
from src.llm.client import OpenAICompatClient
from src.llm.router import ModelRouter

logger = log.get("vision")

DEFAULT_PROMPT = (
    "这张图来自一份中文技术/交易笔记。请用一句不超过 60 字的中文描述它的内容，"
    "写清图中出现的对象与关键文字（例如图表类型、指标名、数值、步骤编号）。"
    "不要猜测，不要评价，不要以\"这张图\"开头。"
)

# 探测用的极小 PNG。不能用 1×1：多数视觉模型有最小尺寸限制
# （Qwen 直接回 400 "height:1 or width:1 must be larger than 10"），
# 那会把"支持读图"误判成"不支持"——这正是必须真探测、不能靠猜的原因。
# 96×96 纯色在协议层完全合法，体积也就几百字节。
def _make_probe_png(size: int = 96) -> bytes:
    import struct
    import zlib

    rows = b"".join(b"\x00" + b"\x80\x80\x80" * size for _ in range(size))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


_PROBE_PNG = _make_probe_png()

# unknown 的缓存有效期：网络抖动导致的"探测失败"不应该永久钉死，
# 但也不能每个请求都去试一次（那就是把故障放大成延迟）。
_UNKNOWN_TTL = 600.0


def _tool(tenant: Optional[str]):
    """(router, cfg, use_model)：三处都要用，抽出来避免重复解析。"""
    router = ModelRouter(tenant)
    cfg = router.config()
    conf = _conf(tenant)
    use_model = (conf.get("vlm_model") or "").strip() or cfg.model
    return router, cfg, use_model


def _conf(tenant: Optional[str]) -> Dict[str, Any]:
    from src.core.settings_store import resolve_image_settings
    try:
        return resolve_image_settings(tenant_id=tenant)
    except Exception:
        return {}


def available(tenant: Optional[str] = None) -> bool:
    """LLM 配置本身是否可用（不代表能读图，那要看 capability）。"""
    try:
        return ModelRouter(tenant).config().ready()
    except Exception:
        return False


def _probe_messages() -> list:
    b64 = base64.b64encode(_PROBE_PNG).decode("ascii")
    return [{
        "role": "user",
        "content": [
            {"type": "text", "text": "只回复两个字：可用"},
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ],
    }]


_TXT_PROBE = [{"role": "user", "content": "只回复两个字：可用"}]


def _classify(exc: Exception) -> Tuple[str, str]:
    """把异常翻译成 (support, note)。

    这里必须分清三件事，否则用户会被误导：
    * 模型明确拒绝图像输入（400/415/422 且文案指向类型不支持）→ no；
    * 4xx 但说不清原因 → unknown，让用户可以在"开启"里强制试，
      而不是被一个可能误判的 no 挡住；
    * 密钥/权限/模型名错误、网络问题 → unknown，过一会儿还能再试。
    """
    msg = str(exc)
    upper = msg.upper()
    low = msg.lower()
    if "HTTP 400" in msg or "HTTP 415" in msg or "HTTP 422" in msg:
        # 明确的"不支持"文案才算 no
        if any(k in low for k in ("does not support", "not support",
                                  "unsupported", "invalid content",
                                  "content type", "不支持")):
            return "no", msg[:200]
        # 其他 4xx（尺寸/格式/参数）说明它其实读到了图，只是这张不合规，
        # 归 unknown 更诚实：auto 不用它，但用户可以在"开启"里强制
        return "unknown", "请求被拒（可能只是探测图不合规）：" + msg[:180]
    if "HTTP 404" in msg:
        return "unknown", "模型不存在或该网关不支持多模态：" + msg[:160]
    if "HTTP 401" in msg or "HTTP 403" in msg:
        return "unknown", "密钥无权限（先确认文本调用可用）：" + msg[:160]
    if "连接失败" in msg or "TIMEOUT" in upper or "TIMED OUT" in upper:
        return "unknown", "网络不可达：" + msg[:160]
    return "unknown", msg[:200]


def capability(tenant: Optional[str] = None, *,
               force: bool = False) -> Dict[str, Any]:
    """当前（或指定的）视觉模型能不能读图：yes / no / unknown。

    结果写进 app_settings 缓存，键带模型名——换模型后自动失效重探。
    """
    from src.core.settings_store import SettingsStore
    store = SettingsStore(tenant or "")
    router, cfg, use_model = _tool(tenant)
    if not cfg.ready():
        return {"support": "unknown", "model": use_model,
                "note": "LLM 未启用或未配置", "cached": False, "checked_at": ""}

    cached_model = str(store.get("image.vlm_support_model") or "")
    cached = str(store.get("image.vlm_support") or "")
    cached_at = str(store.get("image.vlm_support_at") or "")
    cached_note = str(store.get("image.vlm_support_note") or "")

    if (not force and cached in ("yes", "no") and cached_model == use_model):
        return {"support": cached, "model": use_model, "note": cached_note,
                "cached": True, "checked_at": cached_at}

    if not force and cached == "unknown" and cached_model == use_model:
        # 只有"不久前刚失败过"才复用 unknown，避免每次请求都去试
        age = _age_seconds(cached_at)
        if age is not None and age < _UNKNOWN_TTL:
            return {"support": "unknown", "model": use_model, "note": cached_note,
                    "cached": True, "checked_at": cached_at}

    support, note = _probe(cfg, use_model)
    now = db.utcnow()
    try:
        store.set("image.vlm_support", support)
        store.set("image.vlm_support_model", use_model)
        store.set("image.vlm_support_at", now)
        store.set("image.vlm_support_note", note)
    except Exception as exc:  # 缓存写不进去不影响结论
        logger.warning("视觉能力缓存写入失败: %s", exc)
    return {"support": support, "model": use_model, "note": note,
            "cached": False, "checked_at": now}


def _age_seconds(ts: str) -> Optional[float]:
    if not ts:
        return None
    try:
        from datetime import datetime
        t = datetime.strptime(ts.replace("Z", ""), "%Y-%m-%d %H:%M:%S")
        return max(0.0, time.time() - t.timestamp())
    except Exception:
        return None


def _probe(cfg, model: str) -> Tuple[str, str]:
    """先发图，再（必要时）发文本，以便把失败原因说清楚。

    顺序是有意的：成功的路径只花一次调用；失败时多花一次，但能区分
    "模型不行" 和 "配置不行"——后者如果被报成"不支持视觉"，用户会去换模型，
    换完还是不通。
    """
    client = OpenAICompatClient(cfg.base_url, cfg.api_key, model,
                                timeout=min(max(cfg.timeout, 15), 30),
                                max_retries=0)
    try:
        client.chat(_probe_messages(), temperature=0.0, max_tokens=8)
        return "yes", ""
    except Exception as exc:
        support, note = _classify(exc)
        if support == "no":
            return "no", note
        # 图像调用非确定性失败：用一次文本调用确认模型/密钥本身是好的
        try:
            client.chat(_TXT_PROBE, temperature=0.0, max_tokens=8)
        except Exception as exc2:
            return "unknown", "模型配置或网络异常：" + str(exc2)[:180]
        return "unknown", note or str(exc)[:200]


def should_use(tenant: Optional[str] = None,
               kb_id: Optional[str] = None,
               conf: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
    """综合模式与能力，回答"这一次到底要不要用图"。返回 (用不用, 原因)。

    auto 模式下首次调用会触发一次探测（约 1 秒），之后走缓存。
    """
    conf = conf or _conf(tenant)
    mode = str(conf.get("vision_mode") or "off")
    if mode == "off":
        return False, "视觉识别已关闭"
    if not available(tenant):
        return False, "LLM 未启用或未配置"
    if mode == "on":
        # 强制模式不探测：管理员已断言模型能读图，探测失败也不该反过来拦住他
        return True, "已开启（强制）"
    cap = capability(tenant)
    if cap["support"] == "yes":
        return True, "智能：%s 支持图像输入" % (cap.get("model") or "")
    if cap["support"] == "no":
        return False, "智能：%s 不支持图像输入（%s）" % (
            cap.get("model") or "", (cap.get("note") or "")[:120])
    return False, "智能：无法确认图像能力（%s）" % (cap.get("note") or "")[:120]


def describe(image_path: Path, prompt: str = DEFAULT_PROMPT,
             tenant: Optional[str] = None,
             model: str = "") -> str:
    """返回一句描述；任何失败都返回空串。"""
    router, cfg, use_model = _tool(tenant)
    if not cfg.ready():
        return ""
    use_model = model or use_model
    try:
        raw = Path(image_path).read_bytes()
    except Exception as exc:
        logger.info("读图失败 %s: %s", image_path, exc)
        return ""

    mime = mimetypes.guess_type(str(image_path))[0] or "image/png"
    if mime == "image/svg+xml":
        # SVG 是文本，直接喂给模型没意义，先当空处理
        return ""
    b64 = base64.b64encode(raw).decode("ascii")
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url",
             "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ],
    }]
    client = OpenAICompatClient(cfg.base_url, cfg.api_key, use_model,
                               timeout=max(cfg.timeout, 30))
    try:
        res = client.chat(messages, temperature=0.1, max_tokens=200)
        text = (res.text or "").strip().strip('"').replace("\n", " ")
        router.record_usage(cfg.provider, res, scene="vlm", ok=True)
        return text[:500]
    except Exception as exc:
        logger.warning("VLM 描述失败（忽略）: %s", exc)
        try:
            router.record_usage(cfg.provider, None, scene="vlm", ok=False,
                                error=str(exc)[:200], model=use_model)
        except Exception:
            pass
        return ""
