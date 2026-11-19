"""OpenAI 兼容客户端（一套代码覆盖 DashScope / OpenAI / DeepSeek / Moonshot /
智谱 / Ollama / 自建网关）。

为什么只做一个适配器：这些服务全部实现 `/chat/completions` 协议，差异只在
base_url + api_key + model 三件事。为每家单独写一个 client 只会产生一堆
"某个字段没对齐"的 bug，而且新增供应商又要再写一遍。

三个工程细节：
1. **超时必须分连接/读取两段**：只设一个总超时，流式响应会在生成到一半时
   被误杀；
2. **重试只对可恢复错误**：429/5xx 重试，401/400 立即失败——重试一个
   api_key 错误除了浪费时间，还会把上游的限流计数打满；
3. **usage 可能缺失**：很多兼容网关不返回 usage，此时按字符数估算并标记
   `estimated=1`，宁可标注不准也不要假装精确。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Optional

from src.core import log
from src.core.errors import UpstreamError

logger = log.get("llm.client")

try:  # requests 是 huggingface_hub 的依赖，正常情况下一定存在
    import requests
except Exception:  # pragma: no cover
    requests = None  # type: ignore

# 这些状态码重试有意义；4xx 里的鉴权/参数错误重试无意义
_RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def _as_text(content) -> str:
    """多模态消息的 content 是 list（text + image_url），估算 token 时只取文字部分。

    不处理这个会直接 TypeError —— 而图片描述失败不该把整条链路带崩。
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content
                       if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _estimate_tokens(text: str) -> int:
    """粗略估算 token：中文约 1.6 字/token，英文约 4 字符/token。

    只在网关不返回 usage 时使用，误差 ±20% 可接受（用途是成本观感，
    不是计费依据）。
    """
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return int(cjk / 1.6 + other / 4) + 1


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False
    model: str = ""
    finish_reason: str = ""
    latency_ms: int = 0


class OpenAICompatClient:
    def __init__(self, base_url: str, api_key: str = "", model: str = "",
                 timeout: int = 60, max_retries: int = 2) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model or ""
        self.timeout = max(5, int(timeout or 60))
        self.max_retries = max(0, min(int(max_retries or 0), 4))

    # ---------------- 内部 ----------------
    def _endpoint(self) -> str:
        if not self.base_url:
            raise UpstreamError("未配置 base_url（设置 → 模型配置）")
        base = self.base_url
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _payload(self, messages: List[Dict[str, str]], temperature: float,
                 max_tokens: int, stream: bool) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "stream": stream,
        }
        # 部分网关（如某些 Ollama 代理）不接受 max_tokens，但主流兼容层都支持；
        # 传 0 表示让服务端自决。
        if max_tokens and int(max_tokens) > 0:
            body["max_tokens"] = int(max_tokens)
        return body

    # ---------------- 非流式 ----------------
    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.2,
             max_tokens: int = 1024) -> LLMResult:
        if requests is None:
            raise UpstreamError("缺少 requests 依赖，无法调用模型")
        url = self._endpoint()
        body = self._payload(messages, temperature, max_tokens, stream=False)
        last_err = ""
        t0 = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(url, headers=self._headers(),
                                     json=body, timeout=(10, self.timeout))
            except Exception as exc:
                last_err = f"连接失败: {type(exc).__name__} {exc}"
                if attempt < self.max_retries:
                    time.sleep(0.6 * (attempt + 1))
                    continue
                raise UpstreamError(last_err) from exc

            if resp.status_code == 200:
                return self._parse(resp.json(), t0, messages, "")

            detail = _short(resp.text)
            last_err = f"HTTP {resp.status_code}: {detail}"
            if resp.status_code in _RETRY_STATUS and attempt < self.max_retries:
                time.sleep(0.6 * (attempt + 1))
                continue
            raise UpstreamError(last_err)

        raise UpstreamError(last_err or "未知错误")

    def _parse(self, data: Dict[str, Any], t0: float,
               messages: List[Dict[str, str]], model_hint: str) -> LLMResult:
        try:
            choice = (data.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
        except Exception as exc:
            raise UpstreamError(f"响应体不合规: {_short(json.dumps(data))}") from exc
        usage = data.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        estimated = False
        if not (pt or ct):
            pt = _estimate_tokens("".join(_as_text(m.get("content", "")) for m in messages))
            ct = _estimate_tokens(text)
            estimated = True
        return LLMResult(
            text=text, prompt_tokens=pt, completion_tokens=ct,
            total_tokens=int(usage.get("total_tokens") or (pt + ct)),
            estimated=estimated,
            model=data.get("model") or model_hint or self.model,
            finish_reason=choice.get("finish_reason") or "",
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    # ---------------- 流式 ----------------
    def stream(self, messages: List[Dict[str, str]], temperature: float = 0.2,
               max_tokens: int = 1024) -> Iterator[Dict[str, Any]]:
        """产出事件：{"type":"delta","text":...} / {"type":"done", ...}。

        流式不重试：已经吐出部分 token 再重试会导致前端出现重复内容，
        比直接报错更糟。是否重试由上层决定（重新发起整轮）。
        """
        if requests is None:
            raise UpstreamError("缺少 requests 依赖，无法调用模型")
        url = self._endpoint()
        body = self._payload(messages, temperature, max_tokens, stream=True)
        t0 = time.perf_counter()
        try:
            resp = requests.post(url, headers=self._headers(), json=body,
                                 timeout=(10, self.timeout), stream=True)
        except Exception as exc:
            raise UpstreamError(f"连接失败: {type(exc).__name__} {exc}") from exc

        if resp.status_code != 200:
            detail = _short(resp.text)
            raise UpstreamError(f"HTTP {resp.status_code}: {detail}")

        parts: List[str] = []
        usage: Dict[str, Any] = {}
        finish = ""
        try:
            for raw in resp.iter_lines(decode_unicode=True):
                if not raw:
                    continue
                line = raw.strip()
                if not line.startswith("data:"):
                    # 有些网关会先发注释行 ": keep-alive" 或 event: 行
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        parts.append(piece)
                        yield {"type": "delta", "text": piece}
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
        finally:
            resp.close()

        text = "".join(parts)
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        estimated = False
        if not (pt or ct):
            pt = _estimate_tokens("".join(_as_text(m.get("content", "")) for m in messages))
            ct = _estimate_tokens(text)
            estimated = True
        yield {
            "type": "done", "text": text,
            "prompt_tokens": pt, "completion_tokens": ct,
            "total_tokens": int(usage.get("total_tokens") or (pt + ct)),
            "estimated": estimated, "model": self.model,
            "finish_reason": finish,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
        }

    # ---------------- 连通性 ----------------
    def test(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        res = self.chat([{"role": "user", "content": "回复两个字：可用"}],
                        temperature=0.0, max_tokens=16)
        return {
            "ok": True,
            "reply": (res.text or "").strip()[:40],
            "model": res.model,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "estimated_tokens": res.estimated,
        }


def _short(text: str, limit: int = 300) -> str:
    text = (text or "").replace("\n", " ").strip()
    return text[:limit]
