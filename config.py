"""全局配置。

设计原则：
1. import 时**没有副作用**（不创建目录、不打印、不加载模型），避免测试与被引用时出怪事；
2. 所有值都可被环境变量覆盖（前缀 KB_），方便部署；
3. 路径统一 Path 对象，避免 Windows 反斜杠转义问题。

旧的常量名（DATA_DIR / EMBEDDING_MODEL / FAISS_INDEX_PATH ...）保留为只读别名，
让 scripts/ 下的老脚本不至于 import 就崩。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

BASE_DIR = Path(__file__).resolve().parent


def _env(key: str, default: str) -> str:
    v = os.environ.get(key)
    return default if v is None or v == "" else v


def _env_int(key: str, default: int) -> int:
    try:
        return int(_env(key, str(default)))
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    v = os.environ.get(key)
    if v is None or v == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on", "y")


def _env_list(key: str, default: List[str]) -> List[str]:
    v = os.environ.get(key)
    if not v:
        return list(default)
    return [x.strip() for x in v.split(",") if x.strip()]


def _load_dotenv(path: Path) -> None:
    """极简 `.env` 加载，只补环境里没有的键（真实环境变量优先）。

    为什么需要：`KB_MINERU_TOKEN` 这类密钥不该写进源码（源码会被分享、
    打包、贴给别人看）。放同级 `.env` 里，改完重启即生效，不用改代码。
    不引第三方库，只认 `KEY=VALUE` / `#` 注释 / 值两侧的引号。
    """
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


@dataclass
class Settings:
    # ---------- 路径 ----------
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    # 知识库根目录：每个库一个子目录，内含 raw/ 与 index/
    kb_root: Path = BASE_DIR / "data" / "kb"
    db_path: Path = BASE_DIR / "data" / "app.db"
    archive_dir: Path = BASE_DIR / "data" / "_archive"
    log_dir: Path = BASE_DIR / "logs"

    # ---------- 存储后端 ----------
    # auto: 配了 pg_dsn 且连得上就用 PG，否则回落到本地磁盘 SQLite
    # sqlite: 强制本地磁盘   postgres: 强制 PG（连不上直接报错）
    store: str = "auto"
    pg_dsn: str = ""
    pg_connect_timeout: int = 3

    # ---------- 多租户 ----------
    # L1 实际只用 default，但字段与中间件全链路铺好，事后不用迁表
    default_tenant: str = "default"

    # ---------- 嵌入模型 ----------
    embedding_model: str = "D:/models/bge-m3"
    embedding_dim: int = 1024
    embedding_batch_size: int = 8
    embedding_max_seq: int = 512
    use_gpu: bool = False
    # 重排模型（CrossEncoder）。不存在时重排自动跳过，不报错
    rerank_model: str = "D:/models/bge-reranker-v2-m3"
    # 重排候选数：CPU 上每条约 0.3s，10 条 ≈ 3s。调大更准但更慢
    rerank_candidates: int = 10
    # 首次使用才加载模型；测试时可关闭
    lazy_model_load: bool = True

    # ---------- 分块 ----------
    chunk_target_chars: int = 700
    chunk_max_chars: int = 1200
    chunk_min_chars: int = 60
    chunk_overlap_chars: int = 80

    # ---------- 检索 ----------
    default_top_k: int = 8
    # 向量召回与 BM25 召回的候选数（融合前）
    recall_k: int = 40
    rrf_k: int = 60
    # 低于此余弦分数的结果丢弃（归一化后 IP == cos，范围 [-1,1]）
    min_score: float = 0.30
    # 混合检索开关
    enable_vector: bool = True
    enable_bm25: bool = True

    # ---------- PDF 解析 ----------
    # pypdf : 本地直读文本层（快、零依赖外网，但丢标题层级/表格/阅读顺序）
    # mineru: 调 mineru.net 云端把 PDF 转成 Markdown 再入库（慢 1~5 分钟，版式好）
    # auto  : 有 token 或文件满足 Agent 通道限制时走 mineru，其余回落 pypdf
    # 默认 auto：配了 token 就走 MinerU（质量最好），失败回落 pypdf。
    # 想强制只用云端（失败即报错、不偷偷降级）设 KB_PDF_PARSER=mineru；
    # 想完全离线设 KB_PDF_PARSER=pypdf。
    pdf_parser: str = "auto"
    # mineru.net 的 API Token。不填也能用「Agent 轻量通道」（≤10MB 且 ≤20 页）
    mineru_token: str = ""
    mineru_base: str = "https://mineru.net"
    # 单份文件的云端解析等待上限（秒）。大 PDF（几百页）可能要十几分钟，
    # 调小了会在还没解析完时就超时、被 auto 模式回落成 pypdf。
    mineru_timeout: int = 900
    mineru_poll_interval: int = 5
    # Agent 通道的硬限制（超了必须用带 token 的精准 API）
    mineru_agent_max_mb: int = 10
    mineru_agent_max_pages: int = 20

    # ---------- 服务 ----------
    host: str = "127.0.0.1"
    port: int = 5000
    debug: bool = False
    secret_key: str = ""
    max_upload_mb: int = 50
    # ---------- 鉴权（token + 单管理员/游客） ----------
    # 生产部署务必用 KB_ADMIN_PASSWORD / KB_SECRET_KEY 覆盖默认值。
    auth_enabled: bool = True            # 关掉后所有接口裸奔，仅本地调试用
    admin_username: str = "admin"
    admin_password: str = ""             # 留空则首次创建 admin 时随机生成并打印到启动日志
    token_ttl_hours: int = 12            # token 有效期（小时）
    allowed_ext: List[str] = field(
        default_factory=lambda: [".md", ".markdown", ".txt", ".json", ".pdf"]
    )

    @classmethod
    def from_env(cls) -> "Settings":
        # 先读同级 .env（若存在），让下面所有 KB_* 都能被它填充
        _load_dotenv(BASE_DIR / ".env")
        s = cls()
        s.data_dir = Path(_env("KB_DATA_DIR", str(s.data_dir)))
        s.kb_root = Path(_env("KB_KB_ROOT", str(s.data_dir / "kb")))
        s.db_path = Path(_env("KB_DB_PATH", str(s.data_dir / "app.db")))
        s.archive_dir = Path(_env("KB_ARCHIVE_DIR", str(s.data_dir / "_archive")))
        s.log_dir = Path(_env("KB_LOG_DIR", str(s.log_dir)))

        s.default_tenant = _env("KB_TENANT", s.default_tenant)

        s.rerank_model = _env("KB_RERANK_MODEL", s.rerank_model)
        s.rerank_candidates = _env_int("KB_RERANK_CANDIDATES", s.rerank_candidates)
        s.store = _env("KB_STORE", s.store).strip().lower()
        s.pg_dsn = _env("KB_PG_DSN", s.pg_dsn)
        s.pg_connect_timeout = _env_int("KB_PG_CONNECT_TIMEOUT", s.pg_connect_timeout)

        s.embedding_model = _env("KB_EMBEDDING_MODEL", s.embedding_model)
        s.embedding_dim = _env_int("KB_EMBEDDING_DIM", s.embedding_dim)
        s.embedding_batch_size = _env_int("KB_EMBEDDING_BATCH", s.embedding_batch_size)
        s.embedding_max_seq = _env_int("KB_EMBEDDING_MAX_SEQ", s.embedding_max_seq)
        s.use_gpu = _env_bool("KB_USE_GPU", s.use_gpu)
        s.lazy_model_load = _env_bool("KB_LAZY_MODEL", s.lazy_model_load)

        s.chunk_target_chars = _env_int("KB_CHUNK_TARGET", s.chunk_target_chars)
        s.chunk_max_chars = _env_int("KB_CHUNK_MAX", s.chunk_max_chars)
        s.chunk_min_chars = _env_int("KB_CHUNK_MIN", s.chunk_min_chars)
        s.chunk_overlap_chars = _env_int("KB_CHUNK_OVERLAP", s.chunk_overlap_chars)

        s.default_top_k = _env_int("KB_TOP_K", s.default_top_k)
        s.recall_k = _env_int("KB_RECALL_K", s.recall_k)
        s.min_score = float(_env("KB_MIN_SCORE", str(s.min_score)))
        s.enable_vector = _env_bool("KB_ENABLE_VECTOR", s.enable_vector)
        s.enable_bm25 = _env_bool("KB_ENABLE_BM25", s.enable_bm25)

        s.pdf_parser = _env("KB_PDF_PARSER", s.pdf_parser).strip().lower()
        s.mineru_token = _env("KB_MINERU_TOKEN", s.mineru_token)
        s.mineru_base = _env("KB_MINERU_BASE", s.mineru_base).rstrip("/")
        s.mineru_timeout = _env_int("KB_MINERU_TIMEOUT", s.mineru_timeout)
        s.mineru_poll_interval = _env_int("KB_MINERU_POLL_INTERVAL", s.mineru_poll_interval)
        s.mineru_agent_max_mb = _env_int("KB_MINERU_AGENT_MAX_MB", s.mineru_agent_max_mb)
        s.mineru_agent_max_pages = _env_int("KB_MINERU_AGENT_MAX_PAGES",
                                            s.mineru_agent_max_pages)

        s.host = _env("KB_HOST", s.host)
        s.port = _env_int("KB_PORT", s.port)
        s.debug = _env_bool("KB_DEBUG", s.debug)
        s.secret_key = _env("KB_SECRET_KEY", s.secret_key)
        s.max_upload_mb = _env_int("KB_MAX_UPLOAD_MB", s.max_upload_mb)
        s.auth_enabled = _env_bool("KB_AUTH_ENABLED", s.auth_enabled)
        s.admin_username = _env("KB_ADMIN_USERNAME", s.admin_username)
        s.admin_password = _env("KB_ADMIN_PASSWORD", s.admin_password)
        s.token_ttl_hours = _env_int("KB_TOKEN_TTL_HOURS", s.token_ttl_hours)
        s.allowed_ext = _env_list("KB_ALLOWED_EXT", s.allowed_ext)
        return s

    # ---------- 派生路径 ----------
    def kb_dir(self, kb_id: str) -> Path:
        return self.kb_root / kb_id

    def kb_raw_dir(self, kb_id: str) -> Path:
        return self.kb_dir(kb_id) / "raw"

    def kb_index_dir(self, kb_id: str) -> Path:
        return self.kb_dir(kb_id) / "index"

    def kb_converted_dir(self, kb_id: str) -> Path:
        """PDF 经 MinerU 转换后的 Markdown。溯源指向这里，不指向原始 PDF 二进制。"""
        return self.kb_dir(kb_id) / "converted"

    def ensure_dirs(self) -> None:
        for p in (
            self.data_dir,
            self.kb_root,
            self.archive_dir,
            self.log_dir,
            self.db_path.parent,
        ):
            p.mkdir(parents=True, exist_ok=True)


settings = Settings.from_env()


# ---------- 向后兼容别名（老脚本用） ----------
DATA_DIR = settings.data_dir
INDEX_DIR = settings.kb_root
MODEL_DIR = Path(_env("KB_MODEL_DIR", str(BASE_DIR / "models" / "cache")))
EMBEDDING_MODEL = settings.embedding_model
USE_GPU = settings.use_gpu
BATCH_SIZE = settings.embedding_batch_size
DEFAULT_K = settings.default_top_k
SIMILARITY_THRESHOLD = settings.min_score
JSON_PATH = DATA_DIR / "merged_knowledge_base.json"
FAISS_INDEX_PATH = INDEX_DIR / "master_index.faiss"
METADATA_PATH = INDEX_DIR / "master_metadata.pkl"
VERSION_FILE = INDEX_DIR / "version.txt"
