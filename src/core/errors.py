"""领域异常。HTTP 层统一捕获并转成 {"error": {code, message}}。"""
from __future__ import annotations


class KBError(Exception):
    """业务异常基类。"""

    code = "internal_error"
    http_status = 500

    def __init__(self, message: str, *, detail: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail or {}

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "detail": self.detail}


class NotFound(KBError):
    code = "not_found"
    http_status = 404


class InvalidArgument(KBError):
    code = "invalid_argument"
    http_status = 400


class Conflict(KBError):
    code = "conflict"
    http_status = 409


class ModelMismatch(KBError):
    """索引模型维度/标识与当前配置不一致，拒绝加载。"""

    code = "model_mismatch"
    http_status = 409


class NotReady(KBError):
    """索引尚未就绪。"""

    code = "not_ready"
    http_status = 503


class UpstreamError(KBError):
    """上游模型服务异常（超时、5xx、返回体不合规）。"""

    code = "upstream_error"
    http_status = 502


class QuotaExceeded(KBError):
    """超出当天的 token 配额或调用次数上限。"""

    code = "quota_exceeded"
    http_status = 429
