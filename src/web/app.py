"""HTTP 层（Flask）。

约定：
* 所有接口返回 JSON：成功 `{ok: true, data: ...}`，失败 `{ok: false, error:{code,message}}`；
* 业务异常统一在 `handle_kb_error` 转成对应 HTTP 状态码，不泄漏堆栈；
* 上传走 multipart，也支持传服务端路径（本地批量导入更快）。
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

from flask import (Flask, Response, g, jsonify, request, render_template,
                   send_file, stream_with_context)

from config import settings
from src.core import auth, db, log
from src.core.auth import Forbidden, Unauthorized, require_auth, require_role
from src.core.errors import KBError, InvalidArgument, NotFound
from src.core.repo import AuditRepo, DocRepo, JobRepo, KBRepo
from src.core.settings_store import SettingsStore, resolve_search_settings
from src.ingest.pipeline import Ingestor
from src.llm import prompts as prompt_mod
from src.llm.router import ModelRouter
from src.memory.procedural import TraceRepo
from src.memory.stable import MemoryRepo, VALID_TYPES
from src.memory.working import ConversationRepo
from src.service.chat_service import ChatService
from src.service.image_service import ImageService, guess_mime, placeholder
from src.service.job_runner import JobRunner, sweep_stale
from src.service.rerank_service import Reranker
from src.service.rerank_service import maybe_rerank
from src.service.search_service import Searcher

logger = log.get("web")


def _ok(data: Any = None, **extra) -> Any:
    payload = {"ok": True}
    if data is not None:
        payload["data"] = data
    payload.update(extra)
    return jsonify(payload)


def _job_view(job: Dict[str, Any]) -> Dict[str, Any]:
    """任务的对外视图。

    `elapsed` 在后端算：前端拿到 started_at/finished_at 还得处理时区，
    而这两个值都是 UTC 字符串，浏览器会当本地时间解析，差 8 小时。
    """
    from datetime import datetime, timezone

    try:
        payload = json.loads(job.get("payload_json") or "{}")
    except json.JSONDecodeError:
        payload = {}

    elapsed = None
    fmt = "%Y-%m-%d %H:%M:%S"
    if job.get("started_at"):
        try:
            start = datetime.strptime(str(job["started_at"])[:19], fmt)
            end_str = job.get("finished_at") or datetime.now(
                timezone.utc).strftime(fmt)
            end = datetime.strptime(str(end_str)[:19], fmt)
            elapsed = max(0, int((end - start).total_seconds()))
        except (ValueError, TypeError):
            elapsed = None

    return {
        "job_id": job["id"],
        "job_type": job["job_type"],
        "kb_id": job["kb_id"],
        "status": job["status"],
        "progress": int(job.get("progress") or 0),
        "message": job.get("message") or "",
        "name": payload.get("name") or "",
        "replace": bool(payload.get("replace")),
        "bytes": payload.get("bytes"),
        "elapsed": elapsed,
        "created_at": job.get("created_at"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
    }


def _fail(message: str, code: str = "error", status: int = 400) -> Any:
    return jsonify({"ok": False, "error": {"code": code, "message": message}}), status


_PAGE_MARK = re.compile(r"^\s*<!--\s*page\s+(\d+)\s*-->\s*$", re.IGNORECASE)


def _pdf_pages_text(path: Path, page: Optional[int] = None,
                    start: Optional[int] = None,
                    end: Optional[int] = None):
    """从 PDF 原件里取文本，返回 `(text, total_pages, page_used)`。

    这是溯源的第二级降级：`converted/` 没有转换稿时（文档是 pypdf 直读进来的），
    至少也要能把用户送到正确的那一页去核对，而不是甩一句"无法预览"。

    行号→页码不是瞎猜：`_pdf_via_pypdf` 当初就是按「每页前插
    `<!-- page N -->`」拼出一份文本再切块的，这里用同样的方式重建一遍，
    数一下 start 之前有几个标记，就是那一页。
    """
    try:
        from pypdf import PdfReader  # type: ignore
    except Exception as exc:
        raise InvalidArgument("缺少 pypdf，无法读取 PDF 页文本") from exc

    reader = PdfReader(str(path))
    total = len(reader.pages)

    if page:
        p = max(1, min(total, int(page)))
        return (f"<!-- page {p} -->\n" + (reader.pages[p - 1].extract_text() or ""),
                total, p)

    lines: list[str] = []
    for i, pg in enumerate(reader.pages, 1):
        lines.extend(f"\n\n<!-- page {i} -->\n\n{(pg.extract_text() or '')}".split("\n"))

    lo = max(0, (start or 1) - 1)
    hi = end if end and end > lo else len(lines)
    p = 1
    for ln in lines[:lo + 1]:
        m = _PAGE_MARK.match(ln)
        if m:
            p = int(m.group(1))
    return "\n".join(lines[lo:hi]), total, p



def _strip_title(title: Optional[str], path: Optional[str]) -> str:
    """展示层去掉 heading_path 开头重复的文档标题，并压缩超长章节名。"""
    from src.core.text import short_heading, strip_doc_title
    return short_heading(strip_doc_title(title, path))


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(settings.base_dir / "templates"),
        static_folder=str(settings.base_dir / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024
    # 模板改动即时生效：本地工具需要频繁调界面，重启一次十几秒太浪费
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.jinja_env.auto_reload = True
    app.secret_key = settings.secret_key or "kb-local-dev"

    settings.ensure_dirs()
    db.init_db()
    # 幂等初始化默认管理员（老库升级后补密码哈希、新库直接建）
    if settings.auth_enabled:
        try:
            auth.ensure_admin()
        except Exception:
            logger.exception("初始化管理员账号失败（登录功能可能不可用）")
    store = db.backend_info()
    if store.get("fallback_reason"):
        logger.warning("存储后端=%s（本地磁盘回落）：%s",
                       store.get("backend"), store["fallback_reason"])
    else:
        logger.info("存储后端=%s → %s", store.get("backend"),
                    store.get("location") or store.get("dsn"))

    # 后台预热嵌入模型：否则第一次检索要等 15~20s 加载模型，
    # 用户会以为系统卡死。预热失败不阻塞启动，检索时会给出明确报错。
    def _warmup() -> None:
        try:
            from src.index.embedder import Embedder
            Embedder.instance().load()
            logger.info("嵌入模型预热完成")
        except Exception as exc:
            logger.warning("嵌入模型预热失败（检索将退化或报错）: %s", exc)

    import threading
    threading.Thread(target=_warmup, name="warmup", daemon=True).start()

    # 上次进程留下的 queued/running 任务和卡在 parsing/indexing 的文档都已经是
    # 僵尸了（没有活着的执行者）。不清掉的话，界面上会永远显示"索引中 0 块"。
    try:
        sweep_stale()
    except Exception:
        logger.exception("启动清理僵尸任务失败（不影响启动）")

    # 记忆心跳：定时兜底做衰减与方法卡抽取（对话钩子覆盖不到的低频动作）。
    # daemon 线程 + 单轮异常隔离，挂了也不影响主服务；开关/周期实时读设置。
    try:
        from src.memory.heartbeat import MemoryHeartbeat
        MemoryHeartbeat.instance().start()
    except Exception:
        logger.exception("记忆心跳启动失败（不影响启动）")

    # ---------------- 错误处理 ----------------
    @app.errorhandler(KBError)
    def handle_kb_error(exc: KBError):
        logger.warning("%s: %s", exc.code, exc.message)
        return jsonify({"ok": False, "error": exc.to_dict()}), exc.http_status

    @app.errorhandler(413)
    def handle_too_large(_):
        return _fail(f"文件超过 {settings.max_upload_mb}MB 限制", "too_large", 413)

    @app.errorhandler(Exception)
    def handle_unexpected(exc: Exception):
        logger.exception("未处理异常: %s", exc)
        return _fail(str(exc), "internal_error", 500)

    # ---------------- 请求上下文（租户/用户） ----------------
    @app.before_request
    def _bind_context():
        """解析身份放进 g。

        开启鉴权后（默认）：身份**只认 token**，不再信任 `X-KB-User` 头——
        否则任何人伪造一个头就能冒充 owner 删库，正是要防的那个漏洞。
        无 token / token 无效 → 匿名游客（role=guest, clearance=0），
        只能走只读接口；写接口由 @require_auth 守卫。

        关闭鉴权（KB_AUTH_ENABLED=0，仅本地调试）时保留旧的头覆盖行为。
        """
        g.client_ip = request.remote_addr or ""  # 反代场景应由网关注入并白名单
        g.auth_user = None                        # 已通过鉴权的真人用户

        if settings.auth_enabled:
            user = auth.user_from_header(request.headers.get("Authorization"))
            if user:
                g.auth_user = user
                g.tenant_id = user.get("tenant_id") or settings.default_tenant
                g.user = dict(user)
            else:
                # 游客：匿名身份，绝不给 owner
                g.tenant_id = settings.default_tenant
                g.user = {"id": None, "username": "guest",
                          "role": "guest", "clearance": 0}
        else:
            # 兼容旧行为：仅供关闭鉴权的本地调试用
            tenant = (request.headers.get("X-KB-Tenant")
                      or settings.default_tenant)
            username = request.headers.get("X-KB-User") or "local"
            row = db.query_one(
                "SELECT * FROM users WHERE tenant_id=? AND username=? "
                "AND status='active'", (tenant, username))
            if not row:
                row = db.query_one(
                    "SELECT * FROM users WHERE tenant_id=? ORDER BY id LIMIT 1",
                    (tenant,))
            g.tenant_id = tenant
            g.auth_user = dict(row) if row else None
            g.user = dict(row) if row else {"id": None, "username": "local",
                                            "role": "owner", "clearance": 4}

        g.user_id = g.user.get("id")
        g.clearance = int(g.user.get("clearance") or 0)

    # ---------------- 页面 ----------------
    @app.get("/")
    def index():
        return render_template("index.html")

    # ---------------- 登录鉴权 ----------------
    @app.post("/api/auth/login")
    def login():
        """账号密码登录，成功返回 token + 用户视图。"""
        if not settings.auth_enabled:
            return _ok({"token": "", "user": {"username": "local",
                                              "role": "owner", "display_name": "本机用户"}})
        body = request.get_json(silent=True) or {}
        username = (body.get("username") or "").strip()
        password = body.get("password") or ""
        if not username or not password:
            raise Unauthorized("请输入账号和密码")
        user = auth.authenticate(username, password)
        if not user:
            logger.warning("登录失败: username=%s ip=%s", username, g.client_ip)
            raise Unauthorized("账号或密码错误")
        token = auth.issue_token(user)
        logger.info("登录成功: username=%s ip=%s", username, g.client_ip)
        return _ok({"token": token, "user": auth.public_user(user)})

    @app.get("/api/auth/me")
    def me():
        """当前登录用户；游客返回 authenticated=false，前端据此控制按钮。"""
        user = getattr(g, "auth_user", None)
        if not settings.auth_enabled:
            user = user or {"id": None, "username": "local", "role": "owner",
                            "display_name": "本机用户", "clearance": 4}
        if not user:
            return _ok({"authenticated": False, "user": None,
                        "auth_enabled": True})
        return _ok({"authenticated": True,
                    "user": auth.public_user(user),
                    "auth_enabled": bool(settings.auth_enabled)})

    @app.post("/api/auth/logout")
    def logout():
        """无状态 token 无法服务端作废，前端清掉即可；这里仅记录审计。"""
        user = getattr(g, "auth_user", None)
        if user:
            AuditRepo(g.tenant_id).write(
                "auth.logout", "user", str(user.get("id") or ""), {},
                g.client_ip, user_id=g.user_id)
        return _ok({"ok": True})

    # ---------------- 健康检查 ----------------
    @app.get("/api/health")
    def health():
        from src.index.embedder import Embedder
        from src.index.manager import IndexManager
        emb = Embedder.instance()
        info = {
            "store": db.backend_info(),
            "db": {"path": str(settings.db_path), "schema_version": db.get_schema_version()},
            "embedding": {
                "model_path": settings.embedding_model,
                "model_id": emb.model_id,
                "loaded": emb.is_loaded(),
                "dim_configured": settings.embedding_dim,
            },
            "vector_backend": "faiss" if __import__(
                "src.index.vector_store", fromlist=["HAS_FAISS"]).HAS_FAISS else "numpy",
            # 部署级能力开关：模型不可用时这两项能直接解释"为什么只走 BM25"
            "recall": {"vector_enabled": settings.enable_vector,
                       "bm25_enabled": settings.enable_bm25},
            "kbs": [],
            # 重排是否真的可用（模型在不在），光看开关会误判
            "rerank": {"enabled": bool(SettingsStore().get("rerank.enabled", False)),
                       "available": Reranker.instance().available(),
                       "model": settings.rerank_model,
                       "candidates": settings.rerank_candidates},
        }
        cfg = ModelRouter.instance().config()
        info["llm"] = {
            "provider": cfg.provider, "model": cfg.model,
            "enabled": cfg.enabled, "ready": cfg.ready(),
            "fallbacks": cfg.fallback_models,
            "has_api_key": bool(cfg.api_key),
            "prompt_version": prompt_mod.PROMPT_VERSION,
        }
        try:
            info["images"] = ImageService(g.tenant_id).repo.stats()
        except Exception as exc:
            info["images"] = {"error": str(exc)}
        try:
            from src.memory.stable import MemoryRepo
            info["memories"] = MemoryRepo(g.tenant_id).counts()
        except Exception:
            info["memories"] = {}
        for kb in KBRepo().list():
            st = IndexManager.instance().read_pointer(kb["kb_id"]) or {}
            info["kbs"].append({
                "kb_id": kb["kb_id"], "name": kb["name"],
                "docs": kb["doc_count"], "chunks": kb["chunk_count"],
                "index_version": st.get("version"), "vectors": st.get("count"),
            })
        return _ok(info)

    # ---------------- 知识库 ----------------
    @app.get("/api/kbs")
    def list_kbs():
        repo = KBRepo()
        items = []
        for kb in repo.list():
            item = dict(kb)
            try:
                item["settings"] = json.loads(kb.get("settings_json") or "{}")
            except json.JSONDecodeError:
                item["settings"] = {}
            items.append(item)
        return _ok(items)

    @app.post("/api/kbs")
    @require_role("admin", "owner")
    def create_kb():
        body = request.get_json(silent=True) or {}
        kb_id = (body.get("kb_id") or "").strip()
        name = (body.get("name") or "").strip()
        if not kb_id or not name:
            raise InvalidArgument("kb_id 与 name 必填")
        if not kb_id.replace("-", "").replace("_", "").isalnum():
            raise InvalidArgument("kb_id 只能包含字母、数字、下划线、连字符")
        repo = KBRepo()
        kb = repo.create(
            kb_id, name,
            description=body.get("description", ""),
            visibility=body.get("visibility", "tenant"),
            settings_json=json.dumps(body.get("settings") or {}, ensure_ascii=False),
        )
        settings.kb_raw_dir(kb_id).mkdir(parents=True, exist_ok=True)
        settings.kb_index_dir(kb_id).mkdir(parents=True, exist_ok=True)
        AuditRepo().write("kb.create", "kb", kb_id, {"name": name},
                          request.remote_addr or "")
        return _ok(kb), 201

    @app.patch("/api/kbs/<kb_id>")
    @require_role("admin", "owner")
    def update_kb(kb_id: str):
        body = request.get_json(silent=True) or {}
        fields: Dict[str, Any] = {}
        for k in ("name", "description", "visibility", "min_clearance", "status"):
            if k in body:
                fields[k] = body[k]
        if "settings" in body:
            fields["settings_json"] = json.dumps(body["settings"], ensure_ascii=False)
        kb = KBRepo().update(kb_id, **fields)
        return _ok(kb)

    @app.delete("/api/kbs/<kb_id>")
    @require_role("admin", "owner")
    def delete_kb(kb_id: str):
        repo = KBRepo()
        kb = repo.get_or_raise(kb_id)
        # 先摘掉全文索引行，避免"库已删但仍能命中"的幽灵结果。
        # 按库一条 SQL 清理，不把 chunk id 读进内存（百万级库会 OOM）。
        from src.index import fts as fts_mod
        removed = fts_mod.drop_kb(repo.tenant_id, kb_id)
        repo.soft_delete(kb_id)
        # 知识库按目录管理，数据与索引文件都留在磁盘上，可从 _archive 恢复
        from src.index.manager import IndexManager
        IndexManager.instance().invalidate(kb_id)
        AuditRepo().write("kb.delete", "kb", kb_id,
                          {"name": kb["name"], "fts_rows": removed},
                          request.remote_addr or "")
        return _ok({"kb_id": kb_id, "deleted": True})

    # ---------------- 文档 ----------------
    @app.get("/api/kbs/<kb_id>/documents")
    def list_documents(kb_id: str):
        KBRepo().get_or_raise(kb_id)
        return _ok(DocRepo().list(kb_id))

    @app.post("/api/kbs/<kb_id>/documents")
    @require_role("admin", "owner")
    def upload_document(kb_id: str):
        KBRepo().get_or_raise(kb_id)
        replace = str(request.form.get("replace", "")).lower() in ("1", "true", "yes")
        # 默认异步：PDF 走 MinerU 要几分钟，同步请求只能一直挂着，用户既看不到
        # 进度也不知道是死是活。交给 JobRunner 后台跑，前端轮询 /jobs 画进度条。
        # `?wait=1` 保留同步语义给脚本/CLI（返回体里直接带 chunks）。
        wait = str(request.args.get("wait", "")).lower() in ("1", "true", "yes")

        title: Optional[str] = None
        if "file" in request.files:
            f = request.files["file"]
            if not f.filename:
                raise InvalidArgument("文件名为空")
            filename, data = f.filename, f.read()
            title = request.form.get("title") or None
        else:
            body = request.get_json(silent=True) or {}
            path_str = body.get("path")
            if not path_str:
                raise InvalidArgument("需要上传 file 或提供服务器端 path")
            src = Path(path_str)
            if not src.exists() or not src.is_file():
                raise NotFound(f"文件不存在: {path_str}")
            filename, data = src.name, src.read_bytes()
            title = body.get("title")

        tenant = g.tenant_id
        if wait:
            result = Ingestor(tenant).ingest_bytes(
                kb_id, filename, data, title=title, replace=replace)
            AuditRepo(tenant).write("doc.ingest", "doc",
                                    (result.get("doc") or {}).get("doc_id", ""),
                                    {"kb_id": kb_id, "sync": True},
                                    request.remote_addr or "")
            return _ok(result), 201

        job_id = JobRepo(tenant).create("ingest", kb_id, {
            "name": filename, "bytes": len(data), "replace": replace})
        runner = JobRunner.instance()
        reporter = runner.reporter(job_id, tenant)

        def _work() -> Dict[str, Any]:
            return Ingestor(tenant).ingest_bytes(
                kb_id, filename, data, title=title, replace=replace,
                progress=reporter)

        position = runner.submit(job_id, _work, tenant, kb_id)
        AuditRepo(tenant).write("doc.ingest", "doc", f"job:{job_id}",
                                {"kb_id": kb_id, "name": filename,
                                 "async": True},
                                request.remote_addr or "")
        return _ok({"job_id": job_id, "queued": True, "name": filename,
                    "position": position}), 202

    # ---------------- 任务（入库进度） ----------------
    @app.get("/api/jobs/<int:job_id>")
    def get_job(job_id: int):
        job = JobRepo().get(job_id)
        if not job:
            raise NotFound(f"任务不存在: {job_id}")
        return _ok(_job_view(job))

    @app.get("/api/kbs/<kb_id>/jobs")
    def list_kb_jobs(kb_id: str):
        """该库最近的任务。前端一次拿走，按 doc/文件名合并进文档列表。"""
        KBRepo().get_or_raise(kb_id)
        limit = request.args.get("limit", 20, type=int) or 20
        return _ok([_job_view(j) for j in JobRepo().by_kb(kb_id, limit)])

    @app.delete("/api/kbs/<kb_id>/documents/<doc_id>")
    @require_role("admin", "owner")
    def delete_document(kb_id: str, doc_id: str):
        result = Ingestor().remove_document(kb_id, doc_id)
        AuditRepo().write("doc.delete", "doc", doc_id, {"kb_id": kb_id},
                          request.remote_addr or "")
        return _ok(result)

    @app.post("/api/kbs/<kb_id>/documents/<doc_id>/reindex")
    @require_role("admin", "owner")
    def reindex_document(kb_id: str, doc_id: str):
        """重新解析单篇文档，改为**异步任务**（2026-11-18）。

        之前是同步接口：MinerU 一跑十几分钟，浏览器只能干等，超时了还不知道
        是死是活。与上传同一套方案——交给 JobRunner 后台跑，进度写 jobs 表，
        前端轮询 /jobs 画进度条（复用上传那套组件，零新增 UI）。
        """
        tenant = g.tenant_id          # 线程里读不到 flask.g，先捕获
        doc = DocRepo(tenant).get_or_raise(kb_id, doc_id)
        job_id = JobRepo(tenant).create("reindex", kb_id,
                                        {"name": doc["title"], "doc_id": doc_id})
        reporter = JobRunner.instance().reporter(job_id, tenant)

        def _work() -> Dict[str, Any]:
            return Ingestor(tenant).reindex_document(kb_id, doc_id,
                                                     progress=reporter)

        position = JobRunner.instance().submit(job_id, _work, tenant, kb_id)
        AuditRepo(tenant).write("doc.reindex", "doc", doc_id,
                                {"kb_id": kb_id, "async": True},
                                request.remote_addr or "", user_id=g.user_id)
        return _ok({"job_id": job_id, "queued": True, "name": doc["title"],
                    "position": position}), 202

    @app.post("/api/kbs/<kb_id>/rebuild")
    @require_role("admin", "owner")
    def rebuild_kb(kb_id: str):
        """全量重建该库索引，改为**异步任务**（2026-11-18）。

        873 块的库 CPU 编码也要一两分钟，原来同步返回只能弹个
        "重建中，请稍候…" 然后用户盯着屏幕猜。任务化后进度条自动出现。
        """
        tenant = g.tenant_id
        kb = KBRepo(tenant).get_or_raise(kb_id)
        name = f"重建索引 · {kb['name']}"
        job_id = JobRepo(tenant).create("rebuild", kb_id, {"name": name})
        reporter = JobRunner.instance().reporter(job_id, tenant)

        def _work() -> Dict[str, Any]:
            # index.rebuild 的进度契约是裸 (done, total) 计数回调，
            # 不是 emit(pct, msg)，这里做一次换算。
            def _prog(done: int, total: int) -> None:
                reporter(int(done / total * 100) if total else 0,
                         f"重编码 {done}/{total} 块")
            result = Ingestor(tenant).rebuild(kb_id, progress=_prog)
            reporter(100, f"完成 v{result.get('version')} · "
                          f"向量 {result.get('vectors')}")
            return result

        position = JobRunner.instance().submit(job_id, _work, tenant, kb_id)
        AuditRepo(tenant).write("kb.rebuild", "kb", kb_id, {"async": True},
                                request.remote_addr or "", user_id=g.user_id)
        return _ok({"job_id": job_id, "queued": True, "name": name,
                    "position": position}), 202

    def _doc_original(kb_id: str, doc_id: str):
        """定位文档的原始文件（raw/ 优先，其次归档）。找不到返回 None。

        溯源要能"翻到原件那一页"——MinerU 转出来的 Markdown 再干净，
        也只是二手证据；合规场景必须能对照原始 PDF。
        """
        doc = DocRepo().get_or_raise(kb_id, doc_id)
        rel = doc.get("rel_path") or ""
        path = (settings.kb_raw_dir(kb_id) / rel) if rel else None
        if path and path.exists():
            return doc, path
        archived = settings.archive_dir / kb_id
        cands = sorted(archived.glob(f"{doc_id}_*")) if archived.exists() else []
        if cands:
            return doc, cands[0]
        return doc, None

    @app.get("/api/kbs/<kb_id>/documents/<doc_id>/source")
    def document_source(kb_id: str, doc_id: str):
        """返回原文片段（真实溯源要看得到原文，而不是我们编的行号）。

        三级降级，任何一级可用就返回，都不行才报错：
        ① MinerU 转换稿（`converted/*.md`）——chunk 的行号指向它；
        ② 原始 PDF 的指定页文本（pypdf 直读）——用户能从页码对回原件；
        ③ 归档里的原文（文档删过又找回）。

        同时返回 `original_url`，前端据此提供"打开原件第 N 页"。
        """
        doc, path = _doc_original(kb_id, doc_id)
        try:
            meta = json.loads(doc.get("meta_json") or "{}")
        except json.JSONDecodeError:
            meta = {}
        start = request.args.get("start", type=int)
        end = request.args.get("end", type=int)
        page = request.args.get("page", type=int)

        payload: Dict[str, Any] = {
            "doc_id": doc_id,
            "source_name": doc.get("source_name"),
            "parser": meta.get("parser"),
            "page_num": page,
            "original_url": f"/api/kbs/{kb_id}/documents/{doc_id}/file",
        }

        # ① 转换稿优先：行号与 chunk 完全对得上
        converted = meta.get("converted")
        if converted:
            cand = settings.kb_dir(kb_id) / converted
            if cand.exists():
                lines = cand.read_text(encoding="utf-8", errors="replace").split("\n")
                seg = lines[max(0, (start or 1) - 1): end] if start and end else lines[:400]
                payload.update({"text": "\n".join(seg), "total_lines": len(lines),
                                "start_line": start, "end_line": end,
                                "preview_kind": "converted"})
                return _ok(payload)

        if not path or not path.exists():
            raise InvalidArgument("原文不存在或已归档")

        # ② 二进制 PDF：按页取文本，至少能让人核对那一页写了什么
        if path.suffix.lower() == ".pdf":
            text, total, from_page = _pdf_pages_text(path, page, start, end)
            if text.strip():
                payload.update({"text": text, "total_pages": total,
                                "page_num": from_page,
                                "preview_kind": "pdf_page"})
                return _ok(payload)
            raise InvalidArgument(
                "这份 PDF 没有可提取的文字层（扫描件），且没有 MinerU 转换稿。"
                "把 KB_PDF_PARSER 设为 mineru 后重导，或直接打开原件查看图片内容")

        # ③ 纯文本 / Markdown 源文件
        lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
        seg = lines[max(0, (start or 1) - 1): end] if start and end else lines[:400]
        payload.update({"text": "\n".join(seg), "total_lines": len(lines),
                        "start_line": start, "end_line": end,
                        "preview_kind": "raw"})
        return _ok(payload)

    @app.get("/api/kbs/<kb_id>/documents/<doc_id>/file")
    def document_file(kb_id: str, doc_id: str):
        """原始文件本体（只读、inline）。前端"打开原件第 N 页"用的就是它。

        浏览器自带的 PDF 阅读器认 `#page=N` 锚点，所以不用引 PDF.js，
        代价只是没有行内高亮——对企业验收来说"能翻到那一页"就够了。
        """
        doc, path = _doc_original(kb_id, doc_id)
        if not path or not path.exists():
            raise NotFound("原件不存在或已归档")
        return send_file(path, conditional=True, as_attachment=False,
                         download_name=doc.get("source_name") or path.name)

    @app.get("/api/kbs/<kb_id>/assets/<path:name>")
    def kb_asset(kb_id: str, name: str):
        """MinerU 转换稿里的本地图片。

        这些图是从解析结果包里取出来的，不在对象存储上，所以只能由本站
        直接吃磁盘文件。只允许 `converted/images/` 下的文件，防目录穿越。
        """
        KBRepo().get_or_raise(kb_id)
        base = (settings.kb_converted_dir(kb_id) / "images").resolve()
        target = (base / name).resolve()
        if base not in target.parents and target != base:
            raise InvalidArgument("非法的图片路径")
        if not target.is_file():
            raise NotFound(f"图片不存在: {name}")
        resp = send_file(target, conditional=True)
        # 目录名来自 doc_id，内容不会变，可长期缓存
        resp.headers["Cache-Control"] = "public, max-age=604800"
        return resp

    # ---------------- 图片 ----------------
    @app.get("/api/images/<int:image_id>")
    def get_image(image_id: int):
        """取图：本地缓存命中就直接读，否则懒拉远端；都失败给占位图。

        永远返回 200 + 图片：图片挂掉不该让页面报错，占位图更诚实。
        """
        svc = ImageService(g.tenant_id)
        path, status = svc.open(image_id)
        if path is None:
            resp = Response(placeholder(), mimetype="image/svg+xml")
            # 失败只缓存 1 分钟：链接可能只是临时超时，别把"一次抖动"钉死一整天
            resp.headers["Cache-Control"] = "public, max-age=60"
        else:
            resp = send_file(path, mimetype=guess_mime(path), conditional=True)
            resp.headers["Cache-Control"] = "public, max-age=86400"
        resp.headers["X-Image-Status"] = status
        return resp

    @app.get("/api/images")
    def list_images():
        kb_id = request.args.get("kb_id")
        doc_id = request.args.get("doc_id")
        svc = ImageService(g.tenant_id)
        if doc_id:
            if not kb_id:
                raise InvalidArgument("按文档查图片必须带 kb_id")
            DocRepo().get_or_raise(kb_id, doc_id)
            items = svc.repo.for_doc(kb_id, doc_id)
        else:
            rows = db.query(
                "SELECT * FROM images WHERE tenant_id=?"
                + (" AND kb_id=?" if kb_id else "")
                + " ORDER BY id DESC LIMIT ?",
                ((g.tenant_id, kb_id, 200) if kb_id else (g.tenant_id, 200)))
            items = [dict(r) for r in rows]
        return _ok({
            "total": len(items),
            "stats": svc.repo.stats(),
            "items": [svc.public(i) for i in items],
        })

    @app.put("/api/images/<int:image_id>/caption")
    @require_role("admin", "owner")
    def put_image_caption(image_id: int):
        """手工补描述。VLM 没配时，靠它也能把关键图变成可检索的文字。"""
        svc = ImageService(g.tenant_id)
        if not svc.repo.get(image_id):
            raise NotFound("图片不存在")
        body = request.get_json(silent=True) or {}
        caption = (body.get("caption") or "").strip()
        if len(caption) > 500:
            raise InvalidArgument("描述最多 500 字")
        svc.set_caption(image_id, caption)
        AuditRepo(g.tenant_id).write("image.caption", "image", str(image_id),
                                     {"len": len(caption)})
        return _ok({"id": image_id, "caption": caption})

    # ---------------- 视觉能力 ----------------
    @app.get("/api/vision/status")
    def vision_status():
        """只读状态：当前模式、缓存的探测结论、图片落盘/描述统计。

        不主动探测——页面一打开就发一次模型请求太贵，也容易被误当成"在计费"。
        """
        from src.core.settings_store import resolve_image_settings
        from src.llm import vision
        conf = resolve_image_settings(tenant_id=g.tenant_id)
        use, reason = vision.should_use(g.tenant_id, conf=conf)
        return _ok({
            "mode": conf["vision_mode"],
            "model": conf["vlm_model"] or "",
            "support": conf["vision_support"],
            "support_model": conf["vision_support_model"],
            "support_at": conf["vision_support_at"],
            "support_note": conf["vision_support_note"],
            "use": use,
            "reason": reason,
            "max_images": conf["vision_max_images"],
            "max_kb": conf["vision_max_kb"],
            "stats": ImageService(g.tenant_id).repo.stats(),
        })

    @app.post("/api/vision/probe")
    @require_role("admin", "owner")
    def vision_probe():
        """真发一张 1×1 的图，确认模型到底能不能读图，并缓存结论。"""
        from src.llm import vision
        body = request.get_json(silent=True) or {}
        if "model" in body:
            # 允许"先试后存"：用输入框里还没保存的模型名探测
            SettingsStore(g.tenant_id).set(
                "image.vlm_model", (body.get("model") or "").strip())
            ModelRouter.instance().invalidate()
        cap = vision.capability(g.tenant_id, force=True)
        from src.core.settings_store import resolve_image_settings
        conf = resolve_image_settings(tenant_id=g.tenant_id)
        use, reason = vision.should_use(g.tenant_id, conf=conf)
        AuditRepo(g.tenant_id).write("vision.probe", "settings", "",
                                     {"support": cap["support"],
                                      "model": cap["model"]},
                                     request.remote_addr or "", user_id=g.user_id)
        return _ok({**cap, "use": use, "reason": reason,
                    "mode": conf["vision_mode"],
                    "stats": ImageService(g.tenant_id).repo.stats()})

    @app.post("/api/images/caption/run")
    @require_role("admin", "owner")
    def run_caption_job():
        """给存量文档的图补描述（后台任务，进度走 /api/jobs）。

        新上传的文档在视觉开启时会自动补；这个入口是给"开视觉之前就
        入过库"的存量图用的，不用删文档也不用跑命令行。
        """
        from src.core.settings_store import resolve_image_settings
        from src.service.image_service import run_captioning
        body = request.get_json(silent=True) or {}
        kb_id = (body.get("kb_id") or "").strip() or None
        if kb_id:
            KBRepo().get_or_raise(kb_id)
        conf = resolve_image_settings(kb_id, g.tenant_id)
        cap_limit = int(body.get("limit") or 0) or \
            int(conf.get("auto_caption_limit") or 50)

        tenant = g.tenant_id        # 线程里读不到 flask.g，必须先捕获
        job_id = JobRepo(tenant).create("caption", kb_id,
                                        {"limit": cap_limit})
        reporter = JobRunner.instance().reporter(job_id, tenant)

        def _work() -> Dict[str, Any]:
            def _prog(done: int, total: int) -> None:
                pct = int(done / total * 100) if total else 0
                reporter(pct, f"补描述 {done}/{total} 张")
            return run_captioning(tenant, kb_id=kb_id, limit=cap_limit,
                                  progress=_prog)

        position = JobRunner.instance().submit(job_id, _work, tenant, kb_id)
        AuditRepo(g.tenant_id).write("image.caption.run", "kb", kb_id or "",
                                     {"limit": cap_limit},
                                     request.remote_addr or "",
                                     user_id=g.user_id)
        return _ok({"job_id": job_id, "queued": True, "position": position,
                    "limit": cap_limit}), 202

    # ---------------- 检索 ----------------
    def _do_search(payload: Dict[str, Any]):
        query = payload.get("q") or payload.get("query") or ""
        kb_ids = payload.get("kb_ids") or payload.get("kb_id")
        if isinstance(kb_ids, str):
            kb_ids = [kb_ids]
        effective = resolve_search_settings((kb_ids or [None])[0])
        searcher = Searcher(g.tenant_id)
        # 请求级重排开关 > 库级/全局
        rerank_on = payload.get("rerank")
        if rerank_on is None:
            rerank_on = effective["rerank"]
        resp = searcher.search(
            query,
            kb_ids=kb_ids,
            top_k=payload.get("top_k") or effective["top_k"],
            min_score=payload.get("min_score", effective["min_score"]),
            use_vector=payload.get("use_vector", effective["use_vector"]),
            use_bm25=payload.get("use_bm25", effective["use_bm25"]),
            doc_filter=payload.get("doc_id"),
            rerank=bool(rerank_on),
        )
        if rerank_on:
            resp.setdefault("trace", {})["rerank"] = True

        # 图片挂到命中上。放在 web 层而不是 Searcher 里：评估脚本要的是纯检索
        # 结果，不该被额外的图片查询污染耗时统计。
        try:
            ImageService(g.tenant_id).attach(resp.get("results") or [])
        except Exception as exc:
            logger.warning("图片信息挂载失败（忽略）: %s", exc)

        # 检索页的点击也是"过程记忆"的一部分：调参和复盘都靠它。
        # 正文不进 trace，只留定位信息（见 TraceRepo.save）。
        if payload.get("persist", True):
            try:
                tid = TraceRepo(g.tenant_id).save(
                    raw_query=query,
                    kb_ids=",".join(resp.get("kb_ids") or []),
                    filters={"kb_ids": list(kb_ids or []),
                             "top_k": payload.get("top_k"),
                             "rerank": bool(rerank_on),
                             "source": "search_api"},
                    timings=resp.get("timings") or {},
                    candidates=(resp.get("trace") or {}).get("candidates", 0),
                    results=resp.get("results") or [],
                    prompt_version="",
                )
                resp["trace_id"] = tid
            except Exception as exc:
                logger.warning("检索 trace 落库失败（忽略）: %s", exc)
        return resp

    @app.post("/api/search")
    def search_post():
        return _ok(_do_search(request.get_json(silent=True) or {}))

    @app.get("/api/search")
    def search_get():
        payload = {
            "q": request.args.get("q", ""),
            "kb_ids": request.args.getlist("kb_ids") or None,
            "top_k": request.args.get("top_k", type=int),
            "rerank": request.args.get("rerank"),
            "persist": request.args.get("persist", "1") not in ("0", "false"),
        }
        if payload["rerank"] is not None:
            payload["rerank"] = payload["rerank"].lower() in ("1", "true", "yes")
        return _ok(_do_search(payload))

    # ---------------- 设置 ----------------
    @app.get("/api/settings")
    def get_settings():
        return _ok(SettingsStore().public())

    @app.put("/api/settings")
    @require_role("admin", "owner")
    def put_settings():
        body = request.get_json(silent=True) or {}
        values = body.get("values") or body
        store = SettingsStore(g.tenant_id)
        store.set_many(values)
        # 立即失效配置缓存：否则用户点完"保存"最多要等 2 秒才生效，
        # 会让人以为没保存上而重复点。
        ModelRouter.instance().invalidate()
        AuditRepo(g.tenant_id).write("settings.update", "settings", "",
                                     {"keys": list(values.keys())},
                                     request.remote_addr or "", user_id=g.user_id)
        return _ok(store.public())

    # ---------------- 对话（RAG 生成 + 三层记忆） ----------------
    def _sse(events) -> Response:
        """把事件流包成 SSE。

        为什么用 SSE 而不是 WebSocket：只需要单向推送，SSE 走普通 HTTP，
        不用额外的握手/心跳/代理配置；出错时前端能拿到标准 HTTP 状态码。
        """
        def gen():
            try:
                for ev in events:
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            except KBError as exc:
                yield f"data: {json.dumps({'type': 'error', 'message': exc.message}, ensure_ascii=False)}\n\n"
            except GeneratorExit:  # 客户端断开
                raise
            except Exception as exc:
                logger.exception("对话流异常: %s", exc)
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"

        return Response(stream_with_context(gen()), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache",
                                 "X-Accel-Buffering": "no",
                                 "Connection": "keep-alive"})

    @app.post("/api/chat/stream")
    def chat_stream():
        body = request.get_json(silent=True) or {}
        kb_ids = body.get("kb_ids") or None
        if isinstance(kb_ids, str):
            kb_ids = [kb_ids]
        svc = ChatService(g.tenant_id)
        events = svc.ask_stream(
            body.get("q") or body.get("question") or "",
            conv_id=body.get("conv_id"),
            kb_ids=kb_ids,
            top_k=body.get("top_k"),
            rerank=body.get("rerank"),
            use_memory=body.get("use_memory", True),
        )
        AuditRepo(g.tenant_id).write(
            "chat.ask", "conversation", body.get("conv_id") or "",
            {"q": (body.get("q") or "")[:200], "kb_ids": list(kb_ids or [])},
            request.remote_addr or "", user_id=g.user_id)
        return _sse(events)

    @app.post("/api/chat")
    def chat_once():
        """一次性返回完整答案（给脚本/第三方调用，不流式）。"""
        body = request.get_json(silent=True) or {}
        kb_ids = body.get("kb_ids") or None
        if isinstance(kb_ids, str):
            kb_ids = [kb_ids]
        svc = ChatService(g.tenant_id)
        final: Dict[str, Any] = {}
        for ev in svc.ask_stream(
                body.get("q") or "", conv_id=body.get("conv_id"),
                kb_ids=kb_ids, top_k=body.get("top_k"),
                rerank=body.get("rerank"),
                use_memory=body.get("use_memory", True)):
            if ev["type"] in ("done", "error"):
                final = ev
        if final.get("type") == "error":
            return _fail(final.get("message", "生成失败"), "chat_failed", 502)
        return _ok(final)

    @app.get("/api/conversations")
    def list_conversations():
        return _ok(ConversationRepo(g.tenant_id).list(
            limit=request.args.get("limit", 30, type=int)))

    @app.get("/api/conversations/<conv_id>")
    def get_conversation(conv_id: str):
        repo = ConversationRepo(g.tenant_id)
        conv = repo.get(conv_id)
        if not conv:
            raise NotFound(f"会话不存在: {conv_id}")
        turns = repo.recent_turns(conv_id, limit=200)

        # 历史消息也要能点回来源：否则"重新打开会话"就只剩下文字，
        # 溯源信息（行号、章节）全丢，问答就退化成聊天记录。
        cites: Dict[str, Any] = {}
        try:
            rows = db.query(
                "SELECT trace_id, result_json FROM traces WHERE tenant_id=? "
                "AND conv_id=?", (g.tenant_id, conv_id))
            for r in rows:
                try:
                    items = json.loads(r["result_json"] or "[]")
                except json.JSONDecodeError:
                    continue
                cites[r["trace_id"]] = [{
                    "n": i, "chunk_id": it.get("chunk_id"),
                    "doc_id": it.get("doc_id"), "kb_id": it.get("kb_id"),
                    "title": it.get("title"),
                    "heading_path": _strip_title(it.get("title"),
                                                 it.get("heading_path")),
                    "start_line": it.get("start_line"),
                    "end_line": it.get("end_line"),
                    "score": it.get("score"),
                    "snippet": "",
                } for i, it in enumerate(items, 1)]
        except Exception as exc:
            logger.warning("历史引用加载失败（忽略）: %s", exc)

        for t in turns:
            t["citations"] = cites.get(t.get("trace_id") or "", [])
        conv["turns"] = turns
        conv["focus"] = repo.focus(conv_id)
        return _ok(conv)

    @app.delete("/api/conversations/<conv_id>")
    @require_role("admin", "owner")
    def delete_conversation(conv_id: str):
        ConversationRepo(g.tenant_id).soft_delete(conv_id)
        return _ok({"conv_id": conv_id, "deleted": True})

    # ---------------- 过程记忆（trace / 反馈） ----------------
    @app.get("/api/traces")
    def list_traces():
        repo = TraceRepo(g.tenant_id)
        return _ok({
            "items": repo.recent(limit=request.args.get("limit", 30, type=int),
                                 conv_id=request.args.get("conv_id")),
            "stats": repo.stats(days=request.args.get("days", 7, type=int)),
        })

    @app.get("/api/traces/<trace_id>")
    def get_trace(trace_id: str):
        row = TraceRepo(g.tenant_id).get(trace_id)
        if not row:
            raise NotFound(f"trace 不存在: {trace_id}")
        return _ok(row)

    @app.post("/api/traces/<trace_id>/feedback")
    def trace_feedback(trace_id: str):
        body = request.get_json(silent=True) or {}
        value = int(body.get("value", 0))
        if value not in (-1, 0, 1):
            raise InvalidArgument("value 只能是 -1 / 0 / 1")
        return _ok(TraceRepo(g.tenant_id).feedback(trace_id, value))

    # ---------------- 稳定记忆（审核） ----------------
    @app.get("/api/memories")
    def list_memories():
        repo = MemoryRepo(g.tenant_id)
        return _ok({
            "items": repo.list(
                status=request.args.get("status") or None,
                mem_type=request.args.get("type") or None,
                limit=request.args.get("limit", 100, type=int),
                offset=request.args.get("offset", 0, type=int)),
            "counts": repo.counts(),
        })

    @app.post("/api/memories")
    @require_role("admin", "owner")
    def create_memory():
        body = request.get_json(silent=True) or {}
        mem_type = (body.get("type") or "fact").strip()
        if mem_type not in VALID_TYPES:
            raise InvalidArgument(f"type 必须是 {sorted(VALID_TYPES)}")
        content = (body.get("content") or "").strip()
        if len(content) < 2:
            raise InvalidArgument("content 太短")
        # 手动添加视为"用户明确要求记住"，直接 approved
        mem = MemoryRepo(g.tenant_id).upsert(
            mem_type=mem_type, content=content, key=body.get("key") or "",
            confidence=float(body.get("confidence", 0.95)),
            kb_scope=body.get("kb_scope") or "",
            review_status=body.get("review_status") or "approved")
        AuditRepo(g.tenant_id).write("memory.create", "memory",
                                     mem.get("mem_id", ""), {"type": mem_type},
                                     request.remote_addr or "", user_id=g.user_id)
        return _ok(mem), 201

    @app.post("/api/memories/<mem_id>/review")
    @require_role("admin", "owner")
    def review_memory(mem_id: str):
        body = request.get_json(silent=True) or {}
        action = (body.get("action") or "").strip()
        if action not in ("approve", "reject", "stale", "pending"):
            raise InvalidArgument("action 只能是 approve/reject/stale/pending")
        mem = MemoryRepo(g.tenant_id).review(mem_id, action)
        AuditRepo(g.tenant_id).write(f"memory.{action}", "memory", mem_id, {},
                                     request.remote_addr or "", user_id=g.user_id)
        return _ok(mem)

    @app.delete("/api/memories/<mem_id>")
    @require_role("admin", "owner")
    def delete_memory(mem_id: str):
        MemoryRepo(g.tenant_id).delete(mem_id)
        AuditRepo(g.tenant_id).write("memory.delete", "memory", mem_id, {},
                                     request.remote_addr or "", user_id=g.user_id)
        return _ok({"mem_id": mem_id, "deleted": True})

    @app.post("/api/memories/decay")
    @require_role("admin", "owner")
    def decay_memories():
        days = request.get_json(silent=True) or {}
        return _ok(MemoryRepo(g.tenant_id).decay(days.get("days")))

    # ---------------- 模型：用量、测试、提示词 ----------------
    @app.get("/api/usage")
    def usage():
        router = ModelRouter.instance()
        cfg = router.config()
        return _ok({**router.usage_today(),
                    "config": {"provider": cfg.provider, "model": cfg.model,
                               "enabled": cfg.enabled,
                               "ready": cfg.ready(),
                               "fallbacks": cfg.fallback_models,
                               "daily_token_quota": cfg.daily_token_quota}})

    @app.post("/api/llm/test")
    @require_role("admin", "owner")
    def test_llm():
        body = request.get_json(silent=True) or {}
        overrides = {}
        if body.get("base_url"):
            overrides["llm.base_url"] = body["base_url"]
        if body.get("model"):
            overrides["llm.model"] = body["model"]
        if body.get("api_key"):
            overrides["llm.api_key"] = body["api_key"]
        res = ModelRouter.instance().test(overrides or None)
        return _ok(res)

    @app.get("/api/prompts")
    def list_prompts():
        return _ok(prompt_mod.describe(g.tenant_id))

    @app.put("/api/prompts/<name>")
    @require_role("admin", "owner")
    def update_prompt(name: str):
        body = request.get_json(silent=True) or {}
        content = (body.get("content") or "").strip()
        if not content:
            raise InvalidArgument("content 不能为空")
        try:
            prompt_mod.set_override(name, content, g.tenant_id)
        except KeyError as exc:
            raise InvalidArgument(str(exc)) from exc
        AuditRepo(g.tenant_id).write("prompt.update", "prompt", name,
                                     {"chars": len(content)},
                                     request.remote_addr or "", user_id=g.user_id)
        return _ok(prompt_mod.describe(g.tenant_id)[name])

    @app.delete("/api/prompts/<name>")
    @require_role("admin", "owner")
    def reset_prompt(name: str):
        prompt_mod.reset_override(name, g.tenant_id)
        return _ok(prompt_mod.describe(g.tenant_id)[name])

    @app.get("/api/audit")
    def list_audit():
        # 带上 user_id 与 username：审计的价值在于"谁做了什么"，
        # 只给 IP 的话单机场景全是 127.0.0.1，等于无法追责。
        rows = db.query(
            "SELECT a.id, a.action, a.target_type, a.target_id, a.detail_json, "
            "       a.ip, a.user_id, a.created_at, u.username "
            "FROM audit_log a LEFT JOIN users u ON u.id = a.user_id "
            "WHERE a.tenant_id=? ORDER BY a.id DESC LIMIT ?",
            (g.tenant_id, request.args.get("limit", 50, type=int)))
        return _ok([dict(r) for r in rows])

    @app.get("/api/stats")
    def stats():
        kb_all = KBRepo().list()
        total_chunks = sum(int(k["chunk_count"] or 0) for k in kb_all)
        total_docs = sum(int(k["doc_count"] or 0) for k in kb_all)
        return _ok({
            "kb_count": len(kb_all),
            "doc_count": total_docs,
            "chunk_count": total_chunks,
            "fts_rows": __import__("src.index.fts", fromlist=["count"]).count(),
            "jobs": JobRepo().recent(10),
        })

    @app.get("/api/jobs")
    def jobs():
        return _ok(JobRepo().recent(20))

    # ---------------- 评估（检索质量回归） ----------------
    @app.get("/api/evals")
    def evals():
        from src.eval import bench
        return _ok({"sets": bench.list_sets(), "runs": bench.recent_runs(limit=10)})

    @app.post("/api/evals/boot")
    @require_role("admin", "owner")
    def evals_boot():
        """按标题结构生成 silver 评估集（幂等，同名覆盖）。"""
        from src.eval import bench
        body = request.get_json(silent=True) or {}
        kb_ids = body.get("kb_ids") or [k["kb_id"] for k in KBRepo().list()]
        return _ok(bench.build_silver_set(
            kb_ids, body.get("name") or "silver",
            int(body.get("max_queries") or 60)))

    @app.post("/api/evals/run")
    @require_role("admin", "owner")
    def evals_run():
        """跑一次评估。会占住请求几十秒（要编码 60 条 query），前端需长超时。"""
        from src.eval import bench
        body = request.get_json(silent=True) or {}
        set_id = body.get("set_id")
        if not set_id:
            sets = bench.list_sets()
            if not sets:
                raise InvalidArgument("还没有评估集，先调用 /api/evals/boot")
            set_id = sets[0]["set_id"]
        run = bench.run_eval(
            set_id, top_k=int(body.get("top_k") or 5),
            mode=body.get("mode") or "hybrid",
            rerank=bool(body.get("rerank")))
        return _ok(run.as_dict(with_details=bool(body.get("details"))))

    @app.get("/api/evals/compare")
    def evals_compare():
        """两种用法：
        - `?a=<id>&b=<id>`：任意两次运行的并排对比（A 基准 → B 对比），用于归因；
        - 只给 `set_id`：回退到"最近两次同模式"的快速自检。
        """
        from src.eval import bench
        a, b = request.args.get("a"), request.args.get("b")
        if a and b:
            try:
                return _ok(bench.pairwise(a, b))
            except ValueError as exc:
                raise InvalidArgument(str(exc))
        set_id = request.args.get("set_id") or ""
        if not set_id:
            sets = bench.list_sets()
            if not sets:
                raise InvalidArgument("还没有评估集")
            set_id = sets[0]["set_id"]
        return _ok(bench.compare(set_id, mode=request.args.get("mode") or None))

    # ---------------- 标注（badcase 回流） ----------------
    @app.get("/api/evals/label/queue")
    def label_queue():
        """待标注队列。`sources` 可用逗号裁剪来源，默认四路全开。"""
        from src.eval import label
        srcs = request.args.get("sources")
        sources = tuple(s.strip() for s in srcs.split(",") if s.strip()) \
            if srcs else ("feedback", "grounded", "lowscore", "silver")
        return _ok(label.queue(limit=int(request.args.get("limit") or 60),
                               sources=sources,
                               include_silver="silver" in sources))

    @app.get("/api/evals/label/stats")
    def label_stats():
        from src.eval import label
        return _ok(label.stats())

    @app.get("/api/evals/label/trace/<trace_id>")
    def label_trace(trace_id: str):
        """还原这条 badcase 当时返回的块（不是现在重跑的结果）。"""
        from src.eval import label
        snap = label.trace_snapshot(trace_id)
        if not snap:
            raise NotFound(f"trace 不存在: {trace_id}")
        return _ok(snap)

    @app.post("/api/evals/label/candidates")
    @require_role("admin", "owner")
    def label_candidates():
        """给一条 query 拉候选块。会跑一次真实检索（首次约 1~3 秒）。"""
        from src.eval import label
        body = request.get_json(silent=True) or {}
        query = (body.get("query") or "").strip()
        if not query:
            raise InvalidArgument("query 不能为空")
        return _ok(label.candidates(
            query, body.get("kb_ids") or [], int(body.get("top_k") or 8),
            with_silver_gold=bool(body.get("with_silver_gold"))))

    @app.post("/api/evals/label")
    @require_role("admin", "owner")
    def label_save():
        from src.eval import label
        body = request.get_json(silent=True) or {}
        try:
            return _ok(label.save(
                body.get("query") or "", body.get("gold") or [],
                expect=body.get("expect") or "answer",
                kb_ids=body.get("kb_ids") or [],
                trace_id=body.get("trace_id") or None,
                tags=body.get("tags") or "",
                labeler=body.get("labeler") or "human"))
        except ValueError as exc:
            raise InvalidArgument(str(exc))

    @app.delete("/api/evals/label")
    @require_role("admin", "owner")
    def label_remove():
        from src.eval import label
        body = request.get_json(silent=True) or {}
        return _ok({"removed": label.remove(body.get("query") or "")})

    return app
