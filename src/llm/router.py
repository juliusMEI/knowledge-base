"""模型路由：配置热加载 + 降级链 + 熔断 + 用量记账 + 配额。

为什么需要这一层（而不是在业务里直接 new 一个 client）：

* **热加载**：改了设置不应该重启服务。这里用 `app_settings.updated_at` 的
  最大值当版本号，版本变了就重建客户端；否则每秒读库。缓存 TTL 2 秒，
  所以改完配置最多 2 秒生效，代价是每 2 秒一次极轻的查询。
* **降级链**：主模型 429/超时的时候，直接让用户看到 500 是最差的选择。
  按 `llm.fallback_models` 依次尝试，全部失败才抛错。
* **熔断**：持续失败的模型不再每次都去试（否则每个请求都白等 60 秒）。
  连续 3 次失败打开 60 秒，期间直接跳过。
* **配额**：没有上限的 LLM 调用在企业里等于账单事故。按天统计 token，
  超限后**不报错**，而是让上层降级为"只给检索结果"。
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

from config import settings
from src.core import ctx, db, log
from src.core.errors import QuotaExceeded, UpstreamError
from src.llm.client import LLMResult, OpenAICompatClient

logger = log.get("llm.router")

# 熔断参数（写死在代码里而不是配置里：这两个值调错的收益远小于理解成本）
_BREAKER_THRESHOLD = 3
_BREAKER_OPEN_SEC = 60.0
_CONFIG_TTL = 2.0


@dataclass
class LLMConfig:
    provider: str = "dashscope"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 0.2
    max_tokens: int = 1024
    timeout: int = 60
    enabled: bool = False
    max_retries: int = 2
    fallback_models: List[str] = field(default_factory=list)
    daily_token_quota: int = 0
    condense_enabled: bool = True
    history_turns: int = 5

    def ready(self) -> bool:
        return bool(self.enabled and self.base_url and self.model)


@dataclass
class _Breaker:
    fails: int = 0
    open_until: float = 0.0


class ModelRouter:
    _inst: Optional["ModelRouter"] = None
    _lock = threading.Lock()

    def __init__(self, tenant_id: Optional[str] = None) -> None:
        self.tenant = tenant_id or ctx.tenant() or settings.default_tenant
        self._cache: Optional[LLMConfig] = None
        self._cache_ver: str = ""
        self._cache_at: float = 0.0
        self._cache_lock = threading.Lock()
        self._breakers: Dict[str, _Breaker] = {}
        self._b_lock = threading.Lock()

    @classmethod
    def instance(cls) -> "ModelRouter":
        if cls._inst is None:
            with cls._lock:
                if cls._inst is None:
                    cls._inst = cls()
        return cls._inst

    # ---------------- 配置读取（热加载） ----------------
    def _version(self) -> str:
        try:
            row = db.query_one(
                "SELECT max(updated_at) AS v FROM app_settings WHERE tenant_id=?",
                (self.tenant,))
            return (row["v"] if row else "") or ""
        except Exception:
            return ""

    def config(self, force: bool = False) -> LLMConfig:
        now = time.time()
        with self._cache_lock:
            if (not force and self._cache is not None
                    and now - self._cache_at < _CONFIG_TTL):
                return self._cache
            ver = self._version()
            if not force and self._cache is not None and ver == self._cache_ver:
                self._cache_at = now
                return self._cache
            from src.core.settings_store import SettingsStore
            s = SettingsStore(self.tenant).all()
            fb_raw = s.get("llm.fallback_models") or ""
            if isinstance(fb_raw, str):
                fallbacks = [x.strip() for x in fb_raw.split(",") if x.strip()]
            else:
                fallbacks = list(fb_raw or [])
            cfg = LLMConfig(
                provider=str(s.get("llm.provider") or "dashscope"),
                base_url=str(s.get("llm.base_url") or "").strip(),
                api_key=str(s.get("llm.api_key") or ""),
                model=str(s.get("llm.model") or "").strip(),
                temperature=float(s.get("llm.temperature") or 0.2),
                max_tokens=int(s.get("llm.max_tokens") or 1024),
                timeout=int(s.get("llm.timeout") or 60),
                enabled=bool(s.get("llm.enabled")),
                max_retries=int(s.get("llm.max_retries") or 2),
                fallback_models=fallbacks,
                daily_token_quota=int(s.get("llm.daily_token_quota") or 0),
                condense_enabled=bool(s.get("llm.condense_enabled", True)),
                history_turns=int(s.get("llm.history_turns") or 5),
            )
            self._cache = cfg
            self._cache_ver = ver
            self._cache_at = now
            logger.info("模型配置已加载 provider=%s model=%s enabled=%s",
                        cfg.provider, cfg.model, cfg.enabled)
            return cfg

    def invalidate(self) -> None:
        with self._cache_lock:
            self._cache = None
            self._cache_ver = ""
            self._cache_at = 0.0

    # ---------------- 熔断 ----------------
    def _key(self, base_url: str, model: str) -> str:
        return f"{base_url}|{model}"

    def _is_open(self, base_url: str, model: str) -> bool:
        with self._b_lock:
            b = self._breakers.get(self._key(base_url, model))
            if not b:
                return False
            if b.open_until and time.time() < b.open_until:
                return True
            if b.open_until and time.time() >= b.open_until:
                # 半开：允许一次试探
                b.open_until = 0.0
                b.fails = _BREAKER_THRESHOLD - 1
            return False

    def _record_fail(self, base_url: str, model: str) -> None:
        with self._b_lock:
            b = self._breakers.setdefault(self._key(base_url, model), _Breaker())
            b.fails += 1
            if b.fails >= _BREAKER_THRESHOLD:
                b.open_until = time.time() + _BREAKER_OPEN_SEC
                logger.warning("模型 %s 连续失败 %s 次，熔断 %.0fs",
                               model, b.fails, _BREAKER_OPEN_SEC)

    def _record_ok(self, base_url: str, model: str) -> None:
        with self._b_lock:
            b = self._breakers.get(self._key(base_url, model))
            if b:
                b.fails = 0
                b.open_until = 0.0

    def breaker_state(self) -> List[Dict[str, Any]]:
        now = time.time()
        with self._b_lock:
            return [{"key": k, "fails": v.fails,
                     "open_sec_left": round(max(0.0, v.open_until - now), 1)}
                    for k, v in self._breakers.items() if v.fails]

    # ---------------- 候选链 ----------------
    def candidates(self, cfg: Optional[LLMConfig] = None
                   ) -> List[Tuple[str, str, str, str]]:
        """返回 [(provider, base_url, api_key, model)]，按优先级。"""
        cfg = cfg or self.config()
        out: List[Tuple[str, str, str, str]] = []
        if cfg.base_url and cfg.model:
            out.append((cfg.provider, cfg.base_url, cfg.api_key, cfg.model))
        # 降级模型：沿用同一 base_url 与 key（绝大多数场景就是换个小模型）
        for m in cfg.fallback_models:
            if m and m != cfg.model:
                out.append((cfg.provider, cfg.base_url, cfg.api_key, m))
        return out

    def _client(self, cand: Tuple[str, str, str, str], cfg: LLMConfig
                ) -> OpenAICompatClient:
        _, base_url, key, model = cand
        return OpenAICompatClient(base_url, key, model,
                                  timeout=cfg.timeout,
                                  max_retries=cfg.max_retries)

    # ---------------- 调用 ----------------
    def require_ready(self) -> LLMConfig:
        cfg = self.config()
        if not cfg.ready():
            raise UpstreamError("未启用或未配置 LLM（设置 → 模型配置 → 启用 LLM 生成）")
        self.check_quota(cfg)
        return cfg

    def complete(self, messages: List[Dict[str, str]], *, scene: str = "chat",
                 temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None,
                 trace_id: str = "") -> LLMResult:
        cfg = self.require_ready()
        temp = cfg.temperature if temperature is None else temperature
        mt = cfg.max_tokens if max_tokens is None else max_tokens
        errors: List[str] = []

        for cand in self.candidates(cfg):
            _, base_url, _, model = cand
            if self._is_open(base_url, model):
                errors.append(f"{model}: 熔断中")
                continue
            try:
                res = self._client(cand, cfg).chat(messages, temp, mt)
                self._record_ok(base_url, model)
                self.record_usage(cfg.provider, res, scene=scene, ok=True,
                                  trace_id=trace_id)
                return res
            except Exception as exc:
                self._record_fail(base_url, model)
                errors.append(f"{model}: {exc}")
                self.record_usage(cfg.provider, None, scene=scene, ok=False,
                                  error=str(exc)[:300], trace_id=trace_id,
                                  model=model)
                logger.warning("模型调用失败 model=%s: %s", model, exc)

        raise UpstreamError("所有模型均不可用：" + " | ".join(errors[-3:]))

    def stream(self, messages: List[Dict[str, str]], *, scene: str = "chat",
               temperature: Optional[float] = None,
               max_tokens: Optional[int] = None,
               trace_id: str = "") -> Iterator[Dict[str, Any]]:
        """流式调用，带候选降级。

        降级只在**还没吐出任何 token 时**发生：已经输出一半再换模型，
        前端会出现两段拼接的答案。
        """
        cfg = self.require_ready()
        temp = cfg.temperature if temperature is None else temperature
        mt = cfg.max_tokens if max_tokens is None else max_tokens
        errors: List[str] = []

        for cand in self.candidates(cfg):
            _, base_url, _, model = cand
            if self._is_open(base_url, model):
                errors.append(f"{model}: 熔断中")
                continue
            gen = self._client(cand, cfg).stream(messages, temp, mt)
            emitted = False
            try:
                for ev in gen:
                    if ev["type"] == "delta":
                        emitted = True
                        yield ev
                    elif ev["type"] == "done":
                        self._record_ok(base_url, model)
                        res = LLMResult(
                            text=ev.get("text", ""),
                            prompt_tokens=ev.get("prompt_tokens", 0),
                            completion_tokens=ev.get("completion_tokens", 0),
                            total_tokens=ev.get("total_tokens", 0),
                            estimated=bool(ev.get("estimated")),
                            model=ev.get("model") or model,
                            finish_reason=ev.get("finish_reason", ""),
                            latency_ms=ev.get("latency_ms", 0),
                        )
                        self.record_usage(cfg.provider, res, scene=scene,
                                          ok=True, trace_id=trace_id)
                        yield ev
                        return
            except Exception as exc:
                self._record_fail(base_url, model)
                errors.append(f"{model}: {exc}")
                logger.warning("流式调用失败 model=%s: %s", model, exc)
                if emitted:
                    # 已经输出内容，不再换模型，让上层收尾
                    yield {"type": "error", "message": str(exc), "partial": True}
                    return
                continue

        yield {"type": "error",
               "message": "所有模型均不可用：" + " | ".join(errors[-3:]),
               "partial": False}

    # ---------------- 用量 ----------------
    def record_usage(self, provider: str, res: Optional[LLMResult], *,
                     scene: str, ok: bool, error: str = "",
                     trace_id: str = "", model: str = "") -> None:
        try:
            now = db.utcnow()
            db.execute(
                "INSERT INTO model_usage (tenant_id, day, provider, model, scene, "
                "prompt_tokens, completion_tokens, total_tokens, estimated, "
                "latency_ms, ok, error_msg, trace_id, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (self.tenant, now[:10], provider,
                 (res.model if res else model) or "unknown", scene,
                 res.prompt_tokens if res else 0,
                 res.completion_tokens if res else 0,
                 res.total_tokens if res else 0,
                 1 if (res and res.estimated) else 0,
                 res.latency_ms if res else 0,
                 1 if ok else 0, error or None, trace_id or None, now))
        except Exception as exc:  # 记账失败不能影响主流程
            logger.warning("用量记录失败: %s", exc)

    def usage_today(self) -> Dict[str, Any]:
        day = db.utcnow()[:10]
        rows = db.query(
            "SELECT model, scene, count(*) calls, sum(total_tokens) tokens, "
            "sum(case when ok=0 then 1 else 0 end) fails, "
            "avg(latency_ms) avg_ms FROM model_usage "
            "WHERE tenant_id=? AND day=? GROUP BY model, scene",
            (self.tenant, day))
        total_tokens = sum(int(r["tokens"] or 0) for r in rows)
        total_calls = sum(int(r["calls"] or 0) for r in rows)
        cfg = self.config()
        return {
            "day": day,
            "calls": total_calls,
            "tokens": total_tokens,
            "quota": cfg.daily_token_quota,
            "quota_used_pct": (round(total_tokens / cfg.daily_token_quota * 100, 1)
                               if cfg.daily_token_quota else None),
            "by_model": [dict(r) for r in rows],
            "breakers": self.breaker_state(),
        }

    def check_quota(self, cfg: Optional[LLMConfig] = None) -> None:
        cfg = cfg or self.config()
        if not cfg.daily_token_quota:
            return
        used = self.usage_today()
        if int(used["tokens"]) >= cfg.daily_token_quota:
            raise QuotaExceeded(
                f"今日 token 用量 {used['tokens']} 已超配额 "
                f"{cfg.daily_token_quota}，已降级为纯检索")

    # ---------------- 连通性测试 ----------------
    def test(self, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """测试当前配置（或传入的临时覆盖值，用于"保存前先试一下"）。"""
        cfg = self.config(force=True)
        if overrides:
            for k, v in overrides.items():
                attr = k.split(".", 1)[-1]
                if hasattr(cfg, attr) and v not in (None, ""):
                    setattr(cfg, attr, v)
        if not cfg.base_url or not cfg.model:
            raise UpstreamError("base_url 与 model 必填")
        cand = (cfg.provider, cfg.base_url, cfg.api_key, cfg.model)
        return self._client(cand, cfg).test()
