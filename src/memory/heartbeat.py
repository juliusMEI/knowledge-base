"""记忆心跳：定时兜底，补对话钩子覆盖不到的整理动作。

为什么需要它（两条触发线缺一不可）：
* 对话钩子（consolidate/needs_summary）抓即时信号，但只在有人对话时跑；
* 衰减（decay）原本只有手动 HTTP 接口，没人点就永远不发生；
* 方法卡抽取（skills.scan_skill_cards）证据来自负反馈，同样没有对话
  钩子可挂——低频动作放定时任务最合适。

工程模式照抄 JobRunner：单例 + 惰性启动 daemon 线程 + 单动作串行。
不引 crontab/APScheduler——单机单进程，进程内线程更贴合现有惯例，
崩溃恢复也简单（每个动作幂等，重跑无害）。

安全设计（对应 HEARTBEAT 式"自动整理变自动污染"的教训）：
* 所有写都有来源（source_trace 链回 trace）与可回滚（审核可拒绝）；
* 单轮失败只记日志，绝不影响下一轮，更不影响主服务；
* 开关与周期实时读设置（memory.heartbeat_enabled / heartbeat_minutes），
  改设置不用重启。
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

from config import settings
from src.core import log
from src.core.settings_store import SettingsStore

logger = log.get("memory.heartbeat")

#: 默认心跳间隔（分钟）；每轮实时读设置，改设置立即生效
DEFAULT_INTERVAL_MINUTES = 30


class MemoryHeartbeat:
    """单例。create_app 时惰性启动 daemon 线程，不阻塞启动。"""

    _inst: Optional["MemoryHeartbeat"] = None
    _inst_lock = threading.Lock()

    def __init__(self) -> None:
        self._thread: Optional[threading.Thread] = None
        self._start_lock = threading.Lock()
        self._last_result: Dict[str, Any] = {}
        self._last_tick_at: float = 0.0

    @classmethod
    def instance(cls) -> "MemoryHeartbeat":
        if cls._inst is None:
            with cls._inst_lock:
                if cls._inst is None:
                    cls._inst = cls()
        return cls._inst

    # ------------------------------------------------------------------
    # 对外
    # ------------------------------------------------------------------
    def start(self) -> None:
        with self._start_lock:
            if self._thread and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._loop, name="kb-memory-heartbeat", daemon=True)
            self._thread.start()
            logger.info("记忆心跳已启动（默认每 %s 分钟一轮）",
                        DEFAULT_INTERVAL_MINUTES)

    def last_result(self) -> Dict[str, Any]:
        """给诊断用：上一轮心跳做了什么。"""
        return {"last_tick_at": self._last_tick_at, **self._last_result}

    # ------------------------------------------------------------------
    # 工作线程
    # ------------------------------------------------------------------
    def _loop(self) -> None:
        while True:
            interval = self._interval_seconds()
            time.sleep(interval)
            try:
                self.tick()
            except Exception:
                # tick 内部已逐项兜底，这里是最后防线：任何漏网异常
                # 只记日志，绝不让线程死掉
                logger.exception("记忆心跳单轮失败（忽略，下轮继续）")

    def _interval_seconds(self) -> float:
        try:
            minutes = int(SettingsStore(settings.default_tenant).get(
                "memory.heartbeat_minutes", DEFAULT_INTERVAL_MINUTES))
        except Exception:
            minutes = DEFAULT_INTERVAL_MINUTES
        return max(1.0, float(minutes)) * 60.0

    # ------------------------------------------------------------------
    # 单轮动作（可直调：测试 / 手动触发 / 未来接 HTTP）
    # ------------------------------------------------------------------
    def tick(self, tenant_id: Optional[str] = None) -> Dict[str, Any]:
        """一轮心跳：衰减 + 方法卡扫描。返回本轮摘要。"""
        tenant = tenant_id or settings.default_tenant
        store = SettingsStore(tenant)
        if not bool(store.get("memory.heartbeat_enabled", True)):
            self._last_result = {"skipped": "disabled"}
            self._last_tick_at = time.time()
            return self._last_result

        out: Dict[str, Any] = {"tenant": tenant}

        # 1) 衰减（幂等 SQL，失败只降级）
        try:
            from src.memory.stable import MemoryRepo
            out["decay"] = MemoryRepo(tenant).decay()
        except Exception as exc:
            logger.warning("心跳：记忆衰减失败（忽略）: %s", exc)
            out["decay"] = {"error": str(exc)[:200]}

        # 2) 方法卡扫描（LLM 不可用时自动延迟，不推进 checkpoint）
        try:
            from src.memory.skills import scan_skill_cards
            out["skills"] = scan_skill_cards(tenant)
        except Exception as exc:
            logger.warning("心跳：方法卡扫描失败（忽略）: %s", exc)
            out["skills"] = {"error": str(exc)[:200]}

        self._last_result = out
        self._last_tick_at = time.time()
        return out
