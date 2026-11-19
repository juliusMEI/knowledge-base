"""环境与数据自检。

一条命令回答"这个系统现在能不能用、哪里坏了"：
    python scripts/doctor.py            # 快速（不加载模型）
    python scripts/doctor.py --full     # 含模型加载与编码探针

检查项与判定：
  PASS  正常
  WARN  能用但有隐患（例如某知识库索引缺失、FTS 与 chunks 行数不一致）
  FAIL  必须修，否则检索结果不可信

退出码：0 全部通过；1 有 WARN；2 有 FAIL。便于 CI 或 bat 脚本判断。
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings  # noqa: E402

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
ICON = {PASS: "[ OK ]", WARN: "[WARN]", FAIL: "[FAIL]"}
results: list[tuple[str, str, str]] = []


def add(level: str, name: str, msg: str) -> None:
    results.append((level, name, msg))
    print(f"{ICON[level]} {name:28s} {msg}")


# ---------------------------------------------------------------- 环境
def check_python() -> None:
    v = sys.version_info
    ver = f"{v.major}.{v.minor}.{v.micro}"
    if v < (3, 9):
        add(FAIL, "python", f"{ver} 版本过低，需要 >=3.9")
    else:
        add(PASS, "python", f"{ver} ({sys.executable})")


def _probe(mod: str):
    """探测一个包：OK / MISS（真没装）/ BROKEN（装了但导入崩溃）。

    区分这两者很重要——上一轮排查 `company-rag` 环境时，sentence-transformers
    实际是 tokenizers 版本冲突导致的 `ImportError: cannot import name
    'DecodeStream'`，却被报成"未安装"，于是 34 项 0 FAIL 的假绿。
    """
    import importlib
    try:
        m = importlib.import_module(mod)
        return "OK", str(getattr(m, "__version__", "ok"))
    except ModuleNotFoundError as exc:
        top = (exc.name or "").split(".")[0]
        if top and top != mod.split(".")[0]:
            return "BROKEN", f"已安装但缺少依赖 {top}"
        return "MISS", "未安装"
    except Exception as exc:
        return "BROKEN", f"已安装但导入失败：{type(exc).__name__}: {exc}"


def check_deps() -> None:
    need = {"flask": "Web 层", "numpy": "向量运算", "jieba": "中文分词"}
    optional = {"faiss": "向量索引（缺失则退化 numpy，性能下降）",
                "sentence_transformers": "嵌入模型（缺失只能 BM25）",
                "cryptography": "API Key 加密（缺失则明文）",
                "requests": "LLM 调用（缺失则只能检索不能生成）"}
    for mod, desc in need.items():
        status, detail = _probe(mod)
        if status == "OK":
            add(PASS, f"dep:{mod}", detail)
        elif status == "MISS":
            add(FAIL, f"dep:{mod}", f"未安装 — {desc}")
        else:
            add(FAIL, f"dep:{mod}", f"{detail} — 版本冲突/安装损坏，先跑 pip check")
    for mod, desc in optional.items():
        status, detail = _probe(mod)
        if status == "OK":
            add(PASS, f"dep:{mod}", detail)
        elif status == "MISS":
            add(WARN, f"dep:{mod}", f"未安装 — {desc}")
        else:
            # "装了但加载不了"比"没装"更危险：功能会静默降级，必须修
            add(FAIL, f"dep:{mod}", f"{detail} — 版本冲突/安装损坏，先跑 pip check")


def check_pdf_parser() -> None:
    """PDF 解析链路：本地 pypdf 是否可用、MinerU 配置是否自洽、token 是否过期。"""
    mode = (settings.pdf_parser or "pypdf").lower()
    if mode not in ("pypdf", "mineru", "auto"):
        add(WARN, "pdf_parser", f"未知取值 {mode!r}，按 pypdf 处理")
        mode = "pypdf"

    try:
        import pypdf  # noqa: F401
        has_pypdf, ver = True, getattr(pypdf, "__version__", "?")
    except Exception:
        has_pypdf, ver = False, ""

    if mode == "pypdf":
        add(PASS if has_pypdf else FAIL, "pdf_parser",
            f"pypdf {ver}（本地直读，版式信息有限）"
            if has_pypdf else "pypdf 未安装，PDF 无法解析")
        return

    if has_pypdf:
        add(PASS, "pdf_parser", f"{mode}，兜底 pypdf {ver} 可用")
    elif mode == "mineru":
        add(PASS, "pdf_parser", "mineru（无 pypdf 兜底，失败即报错）")
    else:
        add(FAIL, "pdf_parser", f"{mode} 且无 pypdf，解析失败后无路可退")

    token = (settings.mineru_token or "").strip()
    if not token:
        add(WARN, "mineru_token",
            f"未配置：只能走免 token 通道（≤{settings.mineru_agent_max_mb}MB 且 "
            f"≤{settings.mineru_agent_max_pages} 页）")
        return

    exp = _jwt_exp(token)
    if exp is None:
        kind = "sk- 新版 token" if token.startswith("sk-") else "非 JWT 形式"
        add(PASS, "mineru_token", f"已配置（{kind}，有效期由服务端判定，过期会报 401）")
        return
    import datetime
    dt = datetime.datetime.fromtimestamp(exp)
    if dt < datetime.datetime.now():
        add(WARN, "mineru_token",
            f"已于 {dt:%Y-%m-%d} 过期，精准通道会 401（去 mineru.net 重新申请）")
    else:
        add(PASS, "mineru_token", f"已配置，{dt:%Y-%m-%d} 到期")


def _jwt_exp(token: str) -> int | None:
    """从 JWT 里取 exp，用于提示 token 是否过期（取不到就返回 None）。"""
    try:
        import base64
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        return json.loads(base64.urlsafe_b64decode(payload)).get("exp")
    except Exception:
        return None


def check_sqlite() -> None:
    ver = sqlite3.sqlite_version
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(x, tokenize='unicode61')")
        add(PASS, "sqlite/fts5", f"{ver} FTS5 可用")
    except Exception as exc:
        add(FAIL, "sqlite/fts5", f"{ver} FTS5 不可用: {exc}")
    finally:
        conn.close()


# ---------------------------------------------------------------- 模型
def check_model(full: bool) -> None:
    path = Path(settings.embedding_model)
    if not path.is_dir():
        add(FAIL, "embedding_model", f"目录不存在: {path}")
        return
    files = {p.name for p in path.iterdir()}
    missing = {"config.json", "model.safetensors"} - files
    if missing and "pytorch_model.bin" not in files:
        add(WARN, "embedding_model", f"目录存在但缺少 {sorted(missing)}")
    else:
        size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        add(PASS, "embedding_model", f"{path.name} ({size / 1e9:.2f} GB)")
    if not full:
        add(WARN, "embedding_probe", "跳过（加 --full 做真实编码探针）")
        return
    try:
        from src.index.embedder import Embedder
        info = Embedder.instance().self_check()
        if info.get("ok"):
            add(PASS, "embedding_probe",
                f"dim={info['dim']} L2={info['l2_norm']} model={info['model_id']}")
        else:
            add(FAIL, "embedding_probe", json.dumps(info, ensure_ascii=False)[:200])
    except Exception as exc:
        add(FAIL, "embedding_probe", f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------- 数据库
EXPECTED_TABLES = {
    "tenants", "users", "knowledge_bases", "documents", "chunks", "images",
    "index_versions", "jobs", "app_settings", "audit_log", "conversations",
    "turns", "traces", "memories", "model_usage", "prompt_overrides",
    "eval_sets", "eval_queries", "eval_runs",
}


def check_db() -> None:
    from src.core import db
    try:
        info = db.backend_info()
    except Exception as exc:
        add(FAIL, "database", f"存储后端不可用: {type(exc).__name__}: {exc}")
        return
    name = info.get("backend", "?")
    where = info.get("location") or info.get("dsn", "")
    if info.get("fallback_reason"):
        add(WARN, "store", f"{name}（回落到本地磁盘：{info['fallback_reason']}）")
    else:
        add(PASS, "store", f"{name} → {where}")

    try:
        db.init_db()
    except Exception as exc:
        add(FAIL, "database", f"初始化失败: {exc}")
        return
    ver = db.get_schema_version()
    latest = db.CURRENT_VERSION
    add(PASS if ver >= latest else WARN, "database",
        f"{where} schema_version={ver}"
        + ("" if ver >= latest else f"（代码期望 {latest}）"))

    have = set(db.tables())
    missing = EXPECTED_TABLES - have
    if missing:
        add(FAIL, "db_tables", f"缺少表: {sorted(missing)}")
    else:
        add(PASS, "db_tables", f"{len(EXPECTED_TABLES)} 张业务表齐全")

    has_fts = "chunks_fts" in have
    add(PASS if has_fts else FAIL, "db_fts",
        "chunks_fts 存在" if has_fts else "chunks_fts 缺失，BM25 不可用")


def check_counts() -> None:
    from src.core import db
    try:
        chunks = db.query_one(
            "SELECT count(*) AS n FROM chunks WHERE deleted_at IS NULL")["n"]
        fts = db.query_one("SELECT count(*) AS n FROM chunks_fts")["n"]
        docs = db.query_one(
            "SELECT count(*) AS n FROM documents WHERE deleted_at IS NULL")["n"]
        kbs = db.query_one(
            "SELECT count(*) AS n FROM knowledge_bases WHERE deleted_at IS NULL")["n"]
        add(PASS, "data_summary", f"知识库 {kbs} / 文档 {docs} / 分块 {chunks}")
        if chunks == 0:
            add(WARN, "data_empty", "还没有任何分块，请先导入文档")
        elif fts == chunks:
            add(PASS, "fts_consistency", f"FTS 行数 = 分块数 = {fts}")
        else:
            add(WARN, "fts_consistency",
                f"FTS {fts} 行 ≠ 分块 {chunks} 行，建议重建索引（会残留幽灵命中）")

        # 脏数据抽查
        bad = db.query_one(
            "SELECT count(*) AS n FROM chunks WHERE content IS NULL OR length(content) < 10"
        )["n"]
        add(PASS if bad == 0 else WARN, "chunk_quality",
            "无空/超短分块" if bad == 0 else f"{bad} 条空或超短分块")
        noanchor = db.query_one(
            "SELECT count(*) AS n FROM chunks WHERE start_line IS NULL")["n"]
        add(PASS if noanchor == 0 else WARN, "provenance",
            "全部 chunk 有行号锚点" if noanchor == 0 else f"{noanchor} 条缺少行号锚点")
    except Exception as exc:
        add(FAIL, "data_summary", f"统计失败: {exc}")


def check_indexes() -> None:
    """核心一致性检查：DB 里的 chunk 数 vs 向量索引里的向量数。"""
    from src.core import db
    from src.index.manager import IndexManager
    mgr = IndexManager.instance()
    try:
        kbs = db.query(
            "SELECT kb_id, name FROM knowledge_bases WHERE deleted_at IS NULL")
    except Exception as exc:
        add(FAIL, "index_scan", f"读取知识库失败: {exc}")
        return
    if not kbs:
        add(WARN, "index_scan", "没有知识库")
        return
    for kb in kbs:
        kb_id = kb["kb_id"]
        n_chunks = db.query_one(
            "SELECT count(*) AS n FROM chunks WHERE kb_id=? AND deleted_at IS NULL",
            (kb_id,))["n"]
        ptr = mgr.read_pointer(kb_id)
        if not ptr:
            level = PASS if n_chunks == 0 else FAIL
            add(level, f"index:{kb_id}",
                "空库，无索引" if n_chunks == 0 else f"{n_chunks} 个分块但没有索引")
            continue
        try:
            idx = mgr.get(kb_id, create_if_missing=False)
            n_vec = idx.count
        except Exception as exc:
            add(FAIL, f"index:{kb_id}", f"加载失败: {type(exc).__name__}: {exc}")
            continue
        if n_vec == n_chunks:
            add(PASS, f"index:{kb_id}",
                f"v{ptr.get('version')} 向量 {n_vec} = 分块 {n_chunks}")
        else:
            add(WARN, f"index:{kb_id}",
                f"v{ptr.get('version')} 向量 {n_vec} ≠ 分块 {n_chunks}（建议 rebuild）")


def check_dirs() -> None:
    try:
        settings.ensure_dirs()
        add(PASS, "dirs", f"data/kb 就绪: {settings.kb_root}")
    except Exception as exc:
        add(FAIL, "dirs", str(exc))


def check_eval() -> None:
    """评估集与人工标注进度。

    为什么要把这个做成体检项：没有人工 gold 时，所有"调参后 MRR 涨了"的结论
    都只在 silver 集上成立，而 silver 的 query 就是标题本身（标签泄漏）。
    这不是技术问题，是"看起来在优化其实在自欺"的问题，必须显式提醒。
    """
    try:
        from src.eval import bench, label
    except Exception as exc:
        add(WARN, "eval", f"评估模块不可用: {exc}")
        return
    try:
        sets = bench.list_sets()
        st = label.stats()
    except Exception as exc:
        add(WARN, "eval", f"读取评估集失败: {exc}")
        return
    silver = [x for x in sets if x.get("origin") == "silver"]
    add(PASS if sets else WARN, "eval_sets",
        f"{len(sets)} 个评估集（silver {len(silver)}）" if sets
        else "还没有评估集，跑 scripts/eval.py --boot")

    n = st["labeled"]
    msg = (f"人工标注 {n} 条（answer {st['answer']} / no_answer {st['no_answer']}），"
           f"待标 {st['pending']}，目标 {st['target']}")
    if n == 0:
        add(WARN, "eval_label", msg + "；没有人工 gold 时 A/B 结论不可信")
    elif n < 30:
        add(WARN, "eval_label", msg + f"；少于 30 条时 recall 抖动会盖过参数差异")
    else:
        add(PASS, "eval_label", msg)


def check_images() -> None:
    """图片引用：只查账，不发网络请求（体检要能离线跑）。"""
    try:
        from src.core.repo import ImageRepo
        st = ImageRepo().stats()
    except Exception as exc:
        add(WARN, "images", f"读取失败: {exc}")
        return
    total = int(st.get("total") or 0)
    if not total:
        add(PASS, "images", "无图片引用（纯文本库）")
        return
    msg = (f"{total} 张：缓存 {st.get('cached', 0)} / 远端 {st.get('remote', 0)} / "
           f"失效 {st.get('gone', 0)} / 已描述 {st.get('captioned', 0)}")
    dead = int(st.get("gone") or 0)
    if dead and dead >= total * 0.5:
        add(WARN, "images", msg + "（过半失效，跑 scripts/image_audit.py 看原因）")
    else:
        add(PASS, "images", msg)


def check_memory() -> None:
    """记忆层：审核积压、脏格式、过期未清。"""
    from src.core import db
    try:
        rows = db.query(
            "SELECT review_status, count(*) n FROM memories "
            "WHERE deleted_at IS NULL GROUP BY review_status")
        counts = {r["review_status"]: int(r["n"]) for r in rows}
        total = sum(counts.values())
        pending = counts.get("pending", 0)
        approved = counts.get("approved", 0)
        add(PASS, "memory_summary",
            f"稳定记忆 {total}（通过 {approved} / 待审 {pending} / "
            f"拒绝 {counts.get('rejected', 0)} / 过期 {counts.get('stale', 0)}）")
        if total and pending / total > 0.9 and pending > 50:
            add(WARN, "memory_review_backlog",
                f"{pending} 条待审核（{pending * 100 // total}%），"
                "审核积压期间记忆功能实际不生效")
        bad = db.query_one(
            "SELECT count(*) n FROM memories WHERE content LIKE '{\"question\"%'")["n"]
        add(PASS if bad == 0 else WARN, "memory_format",
            "记忆内容均为可读文本" if bad == 0
            else f"{bad} 条为 JSON 格式，建议跑 scripts/maintenance.py normalize-memory")
        weak = db.query_one(
            "SELECT count(*) n FROM memories WHERE review_status='approved' "
            "AND confidence < 0.3")["n"]
        add(PASS if weak == 0 else WARN, "memory_lowconf",
            "无低置信度已通过项" if weak == 0
            else f"{weak} 条已通过但置信度 <0.3，建议过期处理")
        conv = db.query_one(
            "SELECT count(*) n FROM conversations WHERE deleted_at IS NULL")["n"]
        turns = db.query_one("SELECT count(*) n FROM turns")["n"]
        traces = db.query_one("SELECT count(*) n FROM traces")["n"]
        add(PASS, "memory_volume", f"会话 {conv} / 轮次 {turns} / trace {traces}")
    except Exception as exc:
        add(FAIL, "memory_summary", f"查询失败: {exc}")


def check_llm() -> None:
    """模型接入：配置完整性、提示词版本、今日用量。"""
    from src.core import db
    try:
        from src.llm import prompts
        from src.llm.router import ModelRouter
        cfg = ModelRouter.instance().config(force=True)
        if not cfg.enabled:
            add(WARN, "llm_config",
                "未启用 LLM 生成（对话会降级为资料摘录，检索不受影响）")
        elif not cfg.base_url or not cfg.model:
            add(FAIL, "llm_config", "已启用但 base_url / model 为空")
        elif not cfg.api_key and "127.0.0.1" not in cfg.base_url \
                and "localhost" not in cfg.base_url:
            add(WARN, "llm_config", f"已启用 {cfg.model} 但未配置 API Key")
        else:
            add(PASS, "llm_config",
                f"{cfg.provider} / {cfg.model} 就绪"
                + (f"，降级链 {len(cfg.fallback_models)} 个" if cfg.fallback_models else ""))
        add(PASS, "prompt_version", f"提示词版本 {prompts.PROMPT_VERSION}")

        usage = ModelRouter.instance().usage_today()
        add(PASS, "llm_usage",
            f"今日调用 {usage['calls']} 次 / {usage['tokens']} tokens"
            + (f"（配额 {usage['quota']}）" if usage["quota"] else ""))
        breaks = usage.get("breakers") or []
        add(PASS if not breaks else WARN, "llm_breaker",
            "无熔断" if not breaks
            else f"{len(breaks)} 个模型熔断中: " + ", ".join(b["key"] for b in breaks))
        fails = db.query_one(
            "SELECT count(*) n FROM model_usage WHERE day=? AND ok=0",
            (db.utcnow()[:10],))["n"]
        add(PASS if fails == 0 else WARN, "llm_errors",
            "今日无调用失败" if fails == 0 else f"今日 {fails} 次调用失败")
    except Exception as exc:
        add(FAIL, "llm_config", f"检查失败: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="加载模型做真实编码探针")
    args = ap.parse_args()

    print("=" * 74)
    print("知识库系统自检")
    print("=" * 74)
    check_python()
    check_deps()
    check_pdf_parser()
    check_sqlite()
    check_dirs()
    check_db()
    check_counts()
    check_indexes()
    check_images()
    check_eval()
    check_memory()
    check_llm()
    check_model(args.full)

    n_fail = sum(1 for lv, _, _ in results if lv == FAIL)
    n_warn = sum(1 for lv, _, _ in results if lv == WARN)
    print("-" * 74)
    print(f"合计 {len(results)} 项：PASS {len(results) - n_fail - n_warn} / "
          f"WARN {n_warn} / FAIL {n_fail}")
    print("=" * 74)
    return 2 if n_fail else (1 if n_warn else 0)


if __name__ == "__main__":
    raise SystemExit(main())
