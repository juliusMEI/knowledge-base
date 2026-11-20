-- =============================================================
-- 知识库系统 schema (SQLite)
-- 版本: 1
--
-- 约定（务必遵守，否则迁移 PostgreSQL 时要改一堆 SQL）：
--   * 时间统一 TEXT，ISO-8601 UTC，写 'YYYY-MM-DD HH:MM:SS'，由应用层生成
--   * 布尔统一 INTEGER 0/1
--   * 主键：业务表用 INTEGER 自增；对外暴露用 public_id (TEXT, uuid 短码)
--   * 所有业务表必带 tenant_id 与 kb_id，便于后续隔离/迁移
--   * 软删除统一 deleted_at TEXT NULL
-- =============================================================

PRAGMA foreign_keys = ON;

-- ---------- 租户 ----------
CREATE TABLE IF NOT EXISTS tenants (
    id            TEXT PRIMARY KEY,              -- 'default'
    name          TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'active',-- active|suspended
    created_at    TEXT NOT NULL
);

-- ---------- 用户（L1 只用 default 用户，L2 接鉴权） ----------
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    public_id     TEXT NOT NULL UNIQUE,
    username      TEXT NOT NULL,
    display_name  TEXT,
    role          TEXT NOT NULL DEFAULT 'member', -- owner|admin|member|reader|guest
    clearance     INTEGER NOT NULL DEFAULT 1,     -- 密级 1..4
    -- 登录密码哈希（werkzeug pbkdf2/scrypt）；空串表示该账号不可登录
    -- （如内部 local 用户）。游客不入库，由鉴权层用匿名身份表示。
    password_hash TEXT NOT NULL DEFAULT '',
    status        TEXT NOT NULL DEFAULT 'active',
    created_at    TEXT NOT NULL,
    UNIQUE (tenant_id, username)
);

-- ---------- 知识库 ----------
CREATE TABLE IF NOT EXISTS knowledge_bases (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    kb_id         TEXT NOT NULL,                  -- 对外标识，同时是目录名
    name          TEXT NOT NULL,
    description   TEXT,
    -- 库级检索配置（覆盖全局）：JSON，如 {"rerank": true, "top_k": 8}
    settings_json TEXT NOT NULL DEFAULT '{}',
    -- 可见范围：private|tenant|public
    visibility    TEXT NOT NULL DEFAULT 'tenant',
    min_clearance INTEGER NOT NULL DEFAULT 1,
    doc_count     INTEGER NOT NULL DEFAULT 0,
    chunk_count   INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'active', -- active|indexing|error
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    deleted_at    TEXT,
    UNIQUE (tenant_id, kb_id)
);
CREATE INDEX IF NOT EXISTS idx_kb_tenant ON knowledge_bases(tenant_id, status);

-- ---------- 文档 ----------
CREATE TABLE IF NOT EXISTS documents (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    kb_id         TEXT NOT NULL,
    doc_id        TEXT NOT NULL,                  -- uuid 短码
    title         TEXT NOT NULL,
    source_name   TEXT NOT NULL,                  -- 原始文件名
    source_type   TEXT NOT NULL DEFAULT 'md',     -- md|txt|json|pdf
    rel_path      TEXT,                           -- 相对 kb/raw 的路径
    content_hash  TEXT NOT NULL,                  -- sha256，用于去重与增量
    size_bytes    INTEGER NOT NULL DEFAULT 0,
    char_count    INTEGER NOT NULL DEFAULT 0,
    chunk_count   INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'pending',-- pending|parsing|indexing|ready|error|removed
    error_msg     TEXT,
    version       INTEGER NOT NULL DEFAULT 1,
    tags          TEXT NOT NULL DEFAULT '',       -- 逗号分隔
    meta_json     TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    indexed_at    TEXT,
    deleted_at    TEXT,
    UNIQUE (tenant_id, kb_id, doc_id)
);
CREATE INDEX IF NOT EXISTS idx_doc_kb ON documents(tenant_id, kb_id, status, deleted_at);
CREATE INDEX IF NOT EXISTS idx_doc_hash ON documents(tenant_id, kb_id, content_hash);

-- ---------- 分块 ----------
CREATE TABLE IF NOT EXISTS chunks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    kb_id         TEXT NOT NULL,
    doc_id        TEXT NOT NULL,
    seq           INTEGER NOT NULL,               -- 文档内顺序，从 0 起，严格递增
    content       TEXT NOT NULL,
    char_len      INTEGER NOT NULL DEFAULT 0,
    heading_path  TEXT NOT NULL DEFAULT '',       -- 'H1 > H2 > H3'
    -- 真实溯源：不做页码时用 heading + 行号 + 片段锚点，全部来自真实解析
    start_line    INTEGER,
    end_line      INTEGER,
    page_num      INTEGER,                        -- 仅 PDF 解析时存在
    has_image     INTEGER NOT NULL DEFAULT 0,
    meta_json     TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL,
    deleted_at    TEXT,
    UNIQUE (tenant_id, kb_id, doc_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_chunk_doc ON chunks(tenant_id, kb_id, doc_id, seq);
CREATE INDEX IF NOT EXISTS idx_chunk_kb ON chunks(tenant_id, kb_id, deleted_at);

-- ---------- 图片引用（懒缓存） ----------
-- 注意：这里**不加外键**。SQLite 要求外键指向的列必须有唯一索引，
-- 而 documents 的唯一键是 (tenant_id, kb_id, doc_id) 复合键，
-- 单列 doc_id 引用会直接报 "foreign key mismatch"。
-- 级联清理由应用层在 remove_document 中完成（images.status='orphan'）。
CREATE TABLE IF NOT EXISTS images (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    kb_id         TEXT NOT NULL,
    doc_id        TEXT NOT NULL,
    chunk_id      INTEGER,
    src_url       TEXT NOT NULL,
    local_path    TEXT,                           -- 懒缓存落盘后填写
    caption       TEXT,                           -- VLM 描述（开关，默认关）
    status        TEXT NOT NULL DEFAULT 'remote', -- remote|cached|orphan|gone
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_img_doc ON images(tenant_id, kb_id, doc_id);

-- ---------- 全文索引（jieba 预分词后写入 tokens 列，unicode61 分词器） ----------
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    tokens,
    tokenize = 'unicode61 remove_diacritics 2'
);

-- ---------- 索引版本（每个知识库一份向量索引） ----------
CREATE TABLE IF NOT EXISTS index_versions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    kb_id         TEXT NOT NULL,
    version       INTEGER NOT NULL,
    model         TEXT NOT NULL,                  -- 嵌入模型标识，必须与当前配置一致
    dim           INTEGER NOT NULL,
    vector_count  INTEGER NOT NULL DEFAULT 0,
    path          TEXT NOT NULL,                  -- 相对 kb/index
    status        TEXT NOT NULL DEFAULT 'building',-- building|active|retired|failed
    built_at      TEXT,
    created_at    TEXT NOT NULL,
    UNIQUE (tenant_id, kb_id, version)
);
CREATE INDEX IF NOT EXISTS idx_idxver_kb ON index_versions(tenant_id, kb_id, status);

-- ---------- 任务队列（L1 单进程线程执行；L2 换外部队列只改实现） ----------
CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    kb_id         TEXT,
    job_type      TEXT NOT NULL,                  -- ingest|rebuild|remove|reindex
    payload_json  TEXT NOT NULL DEFAULT '{}',
    status        TEXT NOT NULL DEFAULT 'queued', -- queued|running|done|failed|canceled
    progress      INTEGER NOT NULL DEFAULT 0,
    message       TEXT,
    retry_count   INTEGER NOT NULL DEFAULT 0,
    idempotency_key TEXT,
    created_at    TEXT NOT NULL,
    started_at    TEXT,
    finished_at   TEXT
);
CREATE INDEX IF NOT EXISTS idx_job_status ON jobs(tenant_id, status, created_at);
CREATE UNIQUE INDEX IF NOT EXISTS uq_job_idem ON jobs(idempotency_key) WHERE idempotency_key IS NOT NULL;

-- ---------- 键值配置（LLM 供应商、重排开关等） ----------
CREATE TABLE IF NOT EXISTS app_settings (
    tenant_id     TEXT NOT NULL,
    scope         TEXT NOT NULL DEFAULT 'global', -- global|kb
    scope_id      TEXT NOT NULL DEFAULT '',
    key           TEXT NOT NULL,
    value         TEXT NOT NULL,
    is_secret     INTEGER NOT NULL DEFAULT 0,     -- 1 表示 value 已加密
    updated_at    TEXT NOT NULL,
    PRIMARY KEY (tenant_id, scope, scope_id, key)
);

-- ---------- 审计 ----------
CREATE TABLE IF NOT EXISTS audit_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    user_id       INTEGER,
    action        TEXT NOT NULL,
    target_type   TEXT,
    target_id     TEXT,
    detail_json   TEXT NOT NULL DEFAULT '{}',
    ip            TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_time ON audit_log(tenant_id, created_at);

-- =============================================================
-- 以下为 L2 记忆系统预置表：L1 不写入，但 schema 先建好，
-- 避免 L2 上线时对已有库做 ALTER 迁移（SQLite 的 ALTER 限制多）。
-- =============================================================

-- 会话与轮次（工作记忆持久化）
CREATE TABLE IF NOT EXISTS conversations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    conv_id       TEXT NOT NULL,
    user_id       INTEGER,
    title         TEXT,
    kb_scope      TEXT NOT NULL DEFAULT '',       -- 逗号分隔的 kb_id
    summary       TEXT,                           -- 滚动摘要
    focus_json    TEXT NOT NULL DEFAULT '{}',     -- 焦点实体 {"terms":[...],"kb_ids":[...]}
    turn_count    INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    deleted_at    TEXT,
    UNIQUE (tenant_id, conv_id)
);

CREATE TABLE IF NOT EXISTS turns (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    conv_id       TEXT NOT NULL,
    seq           INTEGER NOT NULL,
    role          TEXT NOT NULL,                  -- user|assistant
    content       TEXT NOT NULL,
    trace_id      TEXT,
    cited_chunk_ids TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL,
    UNIQUE (tenant_id, conv_id, seq)
);

-- 过程记忆：完整检索链路
CREATE TABLE IF NOT EXISTS traces (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    trace_id      TEXT NOT NULL,
    conv_id       TEXT,
    kb_ids        TEXT NOT NULL DEFAULT '',
    raw_query     TEXT NOT NULL,
    rewritten_query TEXT,
    filters_json  TEXT NOT NULL DEFAULT '{}',
    timings_json  TEXT NOT NULL DEFAULT '{}',
    candidates_json TEXT NOT NULL DEFAULT '[]',
    result_json   TEXT NOT NULL DEFAULT '[]',
    top_score     REAL,
    -- L2：可观测性（哪版提示词、哪个模型产生的这条结果）
    prompt_version TEXT,
    model         TEXT,
    answer_chars  INTEGER NOT NULL DEFAULT 0,
    grounded      INTEGER,                        -- 引用接地：命中数/引用数
    feedback      INTEGER,                        -- -1|0|1
    created_at    TEXT NOT NULL,
    UNIQUE (tenant_id, trace_id)
);
CREATE INDEX IF NOT EXISTS idx_trace_time ON traces(tenant_id, created_at);

-- 稳定记忆
CREATE TABLE IF NOT EXISTS memories (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    mem_id        TEXT NOT NULL,
    mem_type      TEXT NOT NULL,                  -- fact|pref|term|qa
    content       TEXT NOT NULL,
    key_norm      TEXT,                           -- 归一化后的键，用于去重
    kb_scope      TEXT NOT NULL DEFAULT '',
    confidence    REAL NOT NULL DEFAULT 0.5,
    review_status TEXT NOT NULL DEFAULT 'pending',-- pending|approved|rejected|stale
    source_trace  TEXT,
    source_count  INTEGER NOT NULL DEFAULT 1,  -- 独立会话来源数（跨会话重复升格）
    evidence_json TEXT,                        -- [{"conv_id","trace_id"}] 累积证据，封顶 30 条
    use_count     INTEGER NOT NULL DEFAULT 1,
    last_used_at  TEXT,
    expires_at    TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    deleted_at    TEXT,
    UNIQUE (tenant_id, mem_id)
);
CREATE INDEX IF NOT EXISTS idx_mem_review ON memories(tenant_id, review_status, mem_type);
CREATE INDEX IF NOT EXISTS idx_mem_key ON memories(tenant_id, mem_type, key_norm);

-- =============================================================
-- L2 配置中心：模型用量与提示词覆盖
-- =============================================================

-- 每次 LLM 调用的用量与成本（按天聚合查询）
CREATE TABLE IF NOT EXISTS model_usage (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    day           TEXT NOT NULL,                  -- YYYY-MM-DD (UTC)
    provider      TEXT NOT NULL,
    model         TEXT NOT NULL,
    scene         TEXT NOT NULL DEFAULT 'chat',   -- chat|condense|memory|test
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens  INTEGER NOT NULL DEFAULT 0,
    estimated     INTEGER NOT NULL DEFAULT 0,     -- 1 表示 token 是按字符估算的
    latency_ms    INTEGER NOT NULL DEFAULT 0,
    ok            INTEGER NOT NULL DEFAULT 1,
    error_msg     TEXT,
    trace_id      TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_usage_day ON model_usage(tenant_id, day, model);

-- 提示词覆盖：库里没有就用代码默认值（见 src/llm/prompts.py）
CREATE TABLE IF NOT EXISTS prompt_overrides (
    tenant_id     TEXT NOT NULL,
    name          TEXT NOT NULL,
    content       TEXT NOT NULL,
    version       TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    PRIMARY KEY (tenant_id, name)
);

-- =============================================================
-- 评估三表（v4）：评估集 / 用例 / 运行结果
-- silver 集由文档结构自动生成，只用于"改前改后"的相对比较，
-- 不能当成真实 query 分布（见 scripts/eval.py --boot 的说明）。
-- =============================================================
CREATE TABLE IF NOT EXISTS eval_sets (
    tenant_id     TEXT NOT NULL,
    set_id        TEXT NOT NULL,
    name          TEXT NOT NULL,
    kb_ids        TEXT NOT NULL DEFAULT '',
    origin        TEXT NOT NULL DEFAULT 'manual',
    description   TEXT,
    created_at    TEXT NOT NULL,
    PRIMARY KEY (tenant_id, set_id)
);
CREATE TABLE IF NOT EXISTS eval_queries (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    set_id        TEXT NOT NULL,
    qid           TEXT NOT NULL,
    query         TEXT NOT NULL,
    gold_chunk_ids TEXT NOT NULL DEFAULT '',
    tags          TEXT NOT NULL DEFAULT '',
    -- answer | no_answer。后者不参与 recall 统计，单独算"误召率"：
    -- 库里没有的内容被硬答出来，比召回不到更危险。
    expect        TEXT NOT NULL DEFAULT 'answer',
    source_trace  TEXT,
    labeled_at    TEXT,
    labeler       TEXT,
    created_at    TEXT NOT NULL,
    UNIQUE (tenant_id, set_id, qid)
);
CREATE INDEX IF NOT EXISTS idx_eval_q_set ON eval_queries(tenant_id, set_id);
CREATE TABLE IF NOT EXISTS eval_runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    set_id        TEXT NOT NULL,
    run_id        TEXT NOT NULL,
    mode          TEXT NOT NULL DEFAULT 'hybrid',
    top_k         INTEGER NOT NULL DEFAULT 5,
    rerank        INTEGER NOT NULL DEFAULT 0,
    query_count   INTEGER NOT NULL DEFAULT 0,
    hit_count     INTEGER NOT NULL DEFAULT 0,
    recall        REAL,
    mrr           REAL,
    avg_cos       REAL,
    p50_ms        INTEGER NOT NULL DEFAULT 0,
    p95_ms        INTEGER NOT NULL DEFAULT 0,
    metrics_json  TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL,
    UNIQUE (tenant_id, run_id)
);
CREATE INDEX IF NOT EXISTS idx_eval_run_set ON eval_runs(tenant_id, set_id, created_at);
