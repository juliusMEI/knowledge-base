"""请求上下文辅助。

L2 阶段身份仍来自请求头（未接 SSO），但**整条调用链按"有租户、有用户"设计**：
业务代码不显式传 `tenant_id` / `user_id` 时，由本模块从 `flask.g` 取；
没有请求上下文（CLI、脚本、后台线程）返回 `None`，调用方回落默认值。

这样新增路由或 Repo 实例即使忘了传租户，也不会串到别的租户去。
"""
from __future__ import annotations

from typing import Any, Optional


def _attr(name: str, default: Any = None) -> Any:
    try:
        from flask import g
        return getattr(g, name, default)
    except Exception:          # 无请求上下文 / 未安装 flask
        return default


def tenant() -> Optional[str]:
    return _attr("tenant_id")


def user_id() -> Optional[int]:
    return _attr("user_id")


def client_ip() -> str:
    return _attr("client_ip") or ""
