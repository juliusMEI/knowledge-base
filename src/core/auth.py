"""登录鉴权：密码校验 + Token 签发/校验 + 路由守卫。

设计要点（为什么这么做）：
* 无状态 token：itsdangerous 签名，服务端不存会话表。前端迁移到 Vue3 后，
  只要把 token 放进 `Authorization: Bearer <token>` 即可，后端不用改。
* token 里**只放 user_id**，每次请求都回库查用户最新的 role/status/clearance。
  这样管理员改了角色或禁用账号后，旧 token 立即失效，不用等它过期。
* 密码用 werkzeug 的 scrypt 哈希（项目自带依赖，无需新增 requirements）。
* 签名密钥复用 `data/.secret_key`（与 settings_store 加密 API Key 同一把），
  进程生命周期内稳定，重启后已签发的 token 仍然有效。

游客不入库：未登录/无 token 的请求由 web 层降级为匿名身份（role=guest），
只能访问只读接口；所有写操作用 @require_auth 守卫。
"""
from __future__ import annotations

import logging
import os
from functools import wraps
from typing import Any, Callable, Dict, Optional

from itsdangerous import (BadSignature, SignatureExpired,
                          URLSafeTimedSerializer)
from werkzeug.security import check_password_hash, generate_password_hash

from config import settings
from src.core import db
from src.core.errors import KBError

_TOKEN_SALT = "kb-auth-v1"


class Unauthorized(KBError):
    """未登录或 token 无效/过期。"""
    code = "unauthorized"
    http_status = 401


class Forbidden(KBError):
    """已登录但权限不足。"""
    code = "forbidden"
    http_status = 403


# ---------- 签名密钥 ----------
def _signing_key() -> str:
    """与 settings_store 同源：优先 KB_SECRET_KEY，否则 data/.secret_key。"""
    key = settings.secret_key
    if key:
        return key
    kp = settings.data_dir / ".secret_key"
    if kp.exists():
        return kp.read_text(encoding="utf-8").strip()
    # 兜底：生成一个稳定保存到磁盘（理论上 create_app 里 settings_store
    # 已经生成过，这里只是防止单独 import 本模块时Missing）
    import secrets
    key = secrets.token_urlsafe(48)
    kp.parent.mkdir(parents=True, exist_ok=True)
    kp.write_text(key, encoding="utf-8")
    try:
        os.chmod(kp, 0o600)
    except OSError:
        pass
    return key


def _serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(_signing_key(), salt=_TOKEN_SALT)


# ---------- 密码 ----------
def hash_password(raw: str) -> str:
    return generate_password_hash(raw)


def verify_password(raw: str, hashed: str) -> bool:
    if not hashed:
        return False
    try:
        return check_password_hash(hashed, raw)
    except (ValueError, TypeError):
        return False


# ---------- 用户查询 ----------
def find_user(username: str, tenant_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    tenant = tenant_id or settings.default_tenant
    return db.query_one(
        "SELECT * FROM users WHERE tenant_id=? AND username=? AND status='active'",
        (tenant, username))


def user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    return db.query_one(
        "SELECT * FROM users WHERE id=? AND status='active'", (user_id,))


def authenticate(username: str, password: str,
                 tenant_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """校验账号密码，成功返回用户行（含 role/clearance），失败返回 None。"""
    user = find_user(username, tenant_id)
    if not user:
        return None
    if not verify_password(password, user.get("password_hash") or ""):
        return None
    return user


# ---------- Token ----------
def issue_token(user: Dict[str, Any]) -> str:
    """签发 token，payload 只放 uid。有效期由配置决定。"""
    return _serializer().dumps({"uid": user["id"], "u": user["username"]})


def parse_token(token: str) -> Optional[Dict[str, Any]]:
    """校验签名与过期时间，成功后回库取最新用户状态。失败返回 None。"""
    if not token:
        return None
    try:
        data = _serializer().loads(
            token, max_age=max(1, settings.token_ttl_hours) * 3600)
    except (BadSignature, SignatureExpired):
        return None
    uid = data.get("uid") if isinstance(data, dict) else None
    if not uid:
        return None
    return user_by_id(int(uid))


def user_from_header(auth_header: Optional[str]) -> Optional[Dict[str, Any]]:
    """从 `Authorization: Bearer <token>` 解析用户；不合法返回 None。"""
    if not auth_header:
        return None
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parse_token(parts[1].strip())


def public_user(user: Dict[str, Any]) -> Dict[str, Any]:
    """对外暴露的用户视图，绝不带 password_hash。"""
    return {
        "id": user.get("id"),
        "username": user.get("username"),
        "display_name": user.get("display_name") or user.get("username"),
        "role": user.get("role"),
        "clearance": int(user.get("clearance") or 1),
    }


# ---------- 初始化默认管理员 ----------
logger = logging.getLogger("kb.auth")


def _resolve_initial_password() -> str:
    """初始管理员密码：优先 KB_ADMIN_PASSWORD；未配置则随机生成并打印到日志。

    随机密码只在两种时机生成：admin 不存在需要创建、或 admin 存在但密码
    哈希为空（老库升级）。之后 admin 已有哈希就不再动，不会每次重启重置。
    公开仓库不能内置默认密码——任何人都能看到的"初始密码"等于没有密码。
    """
    pw = (settings.admin_password or "").strip()
    if pw:
        return pw
    import secrets
    pw = secrets.token_urlsafe(9)
    logger.warning(
        "未配置 KB_ADMIN_PASSWORD，已为管理员 %s 随机生成初始密码：%s "
        "（请尽快登录修改；本提示只在创建/重置时打印一次）",
        settings.admin_username, pw)
    return pw


def ensure_admin() -> None:
    """幂等创建/修复默认管理员账号。每次 create_app 都会调用。

    * admin 不存在 → 创建并写入配置里的密码哈希（未配置密码则随机生成）；
    * admin 已存在但密码哈希为空（老库升级场景）→ 补写初始密码；
    * 已存在且有哈希 → 不动，避免每次重启都把用户改过的密码重置掉。
      想强制重置请用脚本改 KB_ADMIN_PASSWORD 后手动更新，或删库重建。
    """
    username = settings.admin_username
    tenant = settings.default_tenant
    existing = find_user(username, tenant)
    now = _utcnow()
    if existing is None:
        db.execute(
            "INSERT INTO users (tenant_id, public_id, username, display_name, "
            "role, clearance, password_hash, status, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (tenant, "u_admin", username, "管理员", "admin", 4,
             hash_password(_resolve_initial_password()), "active", now))
        return
    if not (existing.get("password_hash") or ""):
        db.execute(
            "UPDATE users SET password_hash=? WHERE id=?",
            (hash_password(_resolve_initial_password()), existing["id"]))


def _utcnow() -> str:
    from src.core.backends.base import utcnow
    return utcnow()


# ---------- 路由守卫 ----------
def require_auth(fn: Callable) -> Callable:
    """要求已登录。把解析出的用户放进 flask.g.auth_user。

    `g.user` 仍由 web 层的 _bind_context 维护（业务代码/审计在用），
    这里只是额外放一份 `g.auth_user` 表示"已通过鉴权的真人用户"。
    """
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        from flask import g
        user = getattr(g, "auth_user", None)
        if not user:
            raise Unauthorized("请先登录")
        return fn(*args, **kwargs)
    return wrapper


def require_role(*roles: str) -> Callable:
    """要求登录且角色在给定集合内，如 @require_role('admin', 'owner')。"""
    def deco(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            from flask import g
            user = getattr(g, "auth_user", None)
            if not user:
                raise Unauthorized("请先登录")
            if user.get("role") not in roles:
                raise Forbidden("当前账号无权执行此操作")
            return fn(*args, **kwargs)
        return wrapper
    return deco
