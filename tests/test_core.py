"""核心逻辑单元测试（不依赖模型与网络）。

    python -m pytest tests -q
    python tests/test_core.py     # 不装 pytest 也能跑

重点覆盖三处曾经出过错的地方：
1. 代码块里的 `#` 不能被当成标题（否则文档被切碎）；
2. chunk 的行号必须单调、可回溯；
3. FTS 的 MATCH 表达式必须对特殊字符免疫。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingest.chunker import chunk_markdown, parse_blocks, tokenize_for_fts  # noqa: E402
from src.index.fts import build_match  # noqa: E402

SAMPLE = """# 总标题

## 一、K线基础

阳线表示收盘价高于开盘价。阴线表示收盘价低于开盘价。

```dockerfile
# 这是 Dockerfile 注释，不是标题
FROM python:3.10
RUN echo hi
```

### 1.1 多方力量

多方力量 = 收盘价 - 最低价。

| 指标 | 公式 |
| --- | --- |
| 多方 | close - low |
| 空方 | high - close |

## 二、交易策略

放量顶点出现长上影线时应该卖出。
"""


def test_fence_heading_not_split():
    """代码块内的 # 不产生新章节，且代码块完整保留在一个 chunk 内。"""
    chunks = chunk_markdown(SAMPLE, doc_title="总标题")
    paths = [c.heading_path for c in chunks]
    assert not any("Dockerfile 注释" in p for p in paths), paths
    joined = "\n".join(c.content for c in chunks)
    assert "FROM python:3.10" in joined
    assert "RUN echo hi" in joined
    # 代码块不能跨 chunk 断开
    code_chunks = [c for c in chunks if "FROM python:3.10" in c.content]
    assert len(code_chunks) == 1
    assert "```dockerfile" in code_chunks[0].content
    assert code_chunks[0].content.count("```") == 2


def test_heading_path():
    chunks = chunk_markdown(SAMPLE, doc_title="总标题")
    # 小节的正文可能被合并进上一块（碎片合并），但路径必须能追溯到所在章节
    target = [c for c in chunks if "多方力量" in c.content]
    assert target, "多方力量 正文丢失"
    assert any(("1.1 多方力量" in c.heading_path)
               or ("一、K线基础" in c.heading_path) for c in target)
    # 标题去重：文档标题 == H1 时不应出现 "总标题 > 总标题"
    for c in chunks:
        parts = c.heading_path.split(" > ")
        assert all(parts[i] != parts[i + 1] for i in range(len(parts) - 1))


def test_line_anchors_monotonic():
    chunks = chunk_markdown(SAMPLE, doc_title="总标题")
    starts = [c.start_line for c in chunks]
    assert starts == sorted(starts), starts
    for c in chunks:
        assert 1 <= c.start_line <= c.end_line
    # 覆盖到最后一节
    assert chunks[-1].end_line >= 20


def test_table_kept_together():
    chunks = chunk_markdown(SAMPLE, doc_title="总标题")
    with_table = [c for c in chunks if "| 多方 |" in c.content]
    assert len(with_table) == 1
    assert "| 空方 |" in with_table[0].content


def test_long_text_split_with_overlap():
    body = "这是第%d句话，用来测试超长段落的切分行为。" * 1
    text = "\n".join(body % i for i in range(200))
    chunks = chunk_markdown(text, target_chars=300, max_chars=400, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.content) <= 460 for c in chunks), [len(c.content) for c in chunks]


def test_tokenize_and_match():
    toks = tokenize_for_fts("多方力量 = 收盘价 - 最低价")
    assert "收盘价" in toks or "收盘" in toks
    m = build_match("多方力量 怎么算?")
    assert m and " OR " in m or '"' in m
    # 特殊字符不应产生非法 FTS 语法
    for q in ['a"b', "a-b", "C++", "()", "NOT AND OR", "'"]:
        build_match(q)  # 不抛异常即可


def test_empty_input():
    assert chunk_markdown("   \n\n  ") == []


# =====================================================================
# L2：生成与记忆
# =====================================================================
def _temp_db():
    """把数据库指到临时文件，避免测试污染真实数据。"""
    import tempfile
    from config import settings
    from src.core import db
    tmp = Path(tempfile.mkdtemp(prefix="kb_test_")) / "t.db"
    settings.db_path = tmp
    db.close()
    db.init_db()
    return tmp


def test_clean_heading():
    from src.core.text import short_heading, strip_doc_title
    assert strip_doc_title("笔记本", "笔记本 > 多实例应用") == "多实例应用"
    assert strip_doc_title("笔记本", "别的文档 > 小节") == "别的文档 > 小节"
    assert strip_doc_title("", "A > B") == "A > B"
    assert strip_doc_title("X", "") == ""
    # 超长 OCR 标题要被压缩，但保留可辨识的头尾
    long_seg = "JAVA.LANG.INCOMPATIBLECLASSCHANGEERROR: FOUND INTERFACE ORG.COMMON"
    out = short_heading(f"文档 > {long_seg}")
    assert len(out) <= 72 and "…" in out
    assert out.startswith("文档 > JAVA")


def test_heuristic_condense():
    """没有模型时，短追问必须带上焦点词；新问题不能被污染。"""
    from src.service.chat_service import _heuristic_condense
    focus = {"terms": ["多实例", "定时任务"]}
    assert "多实例" in _heuristic_condense("那它的风险呢", focus)
    # 长且无指代的新问题不加料
    q = "docker 拉取 elasticsearch 镜像失败怎么办呀"
    assert _heuristic_condense(q, focus) == q
    # 没有焦点词时原样返回
    assert _heuristic_condense("那它的风险呢", {"terms": []}) == "那它的风险呢"


def test_grounding():
    """引用接地：越界的 [n] 要拉低分数。"""
    from src.service.chat_service import ChatService
    assert ChatService._grounding("结论 [1] 和 [2]", 2) == 100
    assert ChatService._grounding("结论 [1] 和 [9]", 2) == 50
    assert ChatService._grounding("没有任何引用", 3) == 0


def test_working_focus():
    from src.memory.working import extract_focus
    terms = extract_focus("`IndexIDMap2` 和 \"多租户\" 在 SpringBoot 里怎么配")
    joined = " ".join(terms)
    assert "IndexIDMap2" in joined
    assert any(t in joined for t in ("多租户", "SpringBoot", "怎么"))


def test_llm_parse_usage():
    """网关返回 usage 时信任它，缺失时按字符估算并标记。"""
    from src.llm.client import OpenAICompatClient
    c = OpenAICompatClient("http://x/v1", "", "m")
    msgs = [{"role": "user", "content": "你好"}]
    r1 = c._parse({"choices": [{"message": {"content": "hi"},
                                "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 10, "completion_tokens": 2,
                             "total_tokens": 12}}, 0.0, msgs, "m")
    assert (r1.prompt_tokens, r1.completion_tokens, r1.estimated) == (10, 2, False)
    r2 = c._parse({"choices": [{"message": {"content": "hi"}}]}, 0.0, msgs, "m")
    assert r2.prompt_tokens > 0 and r2.estimated is True


def test_memory_dedupe_and_review():
    """同 key 的重复抽取不能新增条目；pending 不参与检索。"""
    _temp_db()
    from src.memory.stable import MemoryRepo
    repo = MemoryRepo()
    a = repo.upsert(mem_type="pref", content="以后回答都用中文",
                    confidence=0.6)
    b = repo.upsert(mem_type="pref", content="以后回答都用中文！",
                    confidence=0.8)
    assert a["mem_id"] == b["mem_id"], "同义内容被重复写入"
    assert repo.counts()["pending"] == 1
    assert repo.relevant("回答语言", limit=5) == [], "pending 不应参与检索"
    repo.review(a["mem_id"], "approve")
    hits = repo.relevant("以后回答用什么语言", limit=5)
    assert hits and hits[0]["mem_id"] == a["mem_id"]
    # 否决后再次抽取不能自动复活
    repo.review(a["mem_id"], "reject")
    repo.upsert(mem_type="pref", content="以后回答都用中文", confidence=0.9)
    assert repo.get(a["mem_id"])["review_status"] == "rejected"


def test_memory_auto_approve_threshold():
    _temp_db()
    from src.memory.stable import MemoryRepo
    repo = MemoryRepo()
    high = repo.upsert(mem_type="fact", content="我们用的是 PostgreSQL 15",
                       confidence=0.95)
    low = repo.upsert(mem_type="fact", content="可能在用 MySQL 8",
                      confidence=0.55)
    assert high["review_status"] == "approved"
    assert low["review_status"] == "pending"


def test_memory_decay():
    _temp_db()
    from src.core import db
    from src.memory.stable import MemoryRepo
    repo = MemoryRepo()
    m = repo.upsert(mem_type="fact", content="旧事实内容用于衰减测试",
                    confidence=0.9)
    db.execute("UPDATE memories SET updated_at=datetime('now','-200 day'), "
               "last_used_at=NULL WHERE mem_id=?", (m["mem_id"],))
    r = repo.decay(90)
    assert r["decayed"] >= 1
    assert repo.get(m["mem_id"])["confidence"] < 0.9


def test_memory_cross_session_promotion():
    """跨会话重复升格：第 2 个独立会话来源触发 pending→approved。"""
    _temp_db()
    import json as _json
    from src.memory.stable import MemoryRepo
    repo = MemoryRepo()

    # 会话 A 首次抽取：pending，来源数 1
    a = repo.upsert(mem_type="pref", content="回答要附上检查结论",
                    confidence=0.6, conv_id="c_aaa", source_trace="t_1")
    assert a["review_status"] == "pending"
    assert a["source_count"] == 1

    # 同一会话 A 再次抽取：不计数、不升格
    b = repo.upsert(mem_type="pref", content="回答要附上检查结论",
                    confidence=0.6, conv_id="c_aaa", source_trace="t_2")
    assert b["source_count"] == 1
    assert b["review_status"] == "pending"

    # 不同会话 B：来源数 2 → 自动升格，置信度提升
    c = repo.upsert(mem_type="pref", content="回答要附上检查结论",
                    confidence=0.6, conv_id="c_bbb", source_trace="t_3")
    assert c["source_count"] == 2
    assert c["review_status"] == "approved"
    assert c["confidence"] > 0.6
    ev = _json.loads(c["evidence_json"])
    assert [e["conv_id"] for e in ev] == ["c_aaa", "c_bbb"], \
        "创建会话插入时记录，合并时追加新会话"

    # 升格后参与检索
    hits = repo.relevant("回答要附上什么", limit=5)
    assert hits and hits[0]["mem_id"] == a["mem_id"]


def test_memory_promotion_conservative_paths():
    """保守路径：老库未知来源首次出现不计数；否决不复活；开关可关。"""
    _temp_db()
    from src.memory.stable import MemoryRepo
    repo = MemoryRepo()

    # 模拟老库行：创建时不带会话信息（evidence 为 NULL）
    m = repo.upsert(mem_type="fact", content="我们在用 MySQL 8",
                    confidence=0.6)
    assert m["evidence_json"] is None
    # 未知来源的首次出现（会话 A）：不计数——它可能就是当初的来源
    m2 = repo.upsert(mem_type="fact", content="我们在用 MySQL 8",
                     confidence=0.6, conv_id="c_legacy_a", source_trace="t_1")
    assert m2["source_count"] == 1
    assert m2["review_status"] == "pending"
    # 第二个会话 B：计数 → 2 → 升格
    m3 = repo.upsert(mem_type="fact", content="我们在用 MySQL 8",
                     confidence=0.6, conv_id="c_legacy_b", source_trace="t_2")
    assert m3["source_count"] == 2
    assert m3["review_status"] == "approved"

    # 否决后即使新会话来源再次出现也不复活
    repo.review(m["mem_id"], "reject")
    m4 = repo.upsert(mem_type="fact", content="我们在用 MySQL 8",
                     confidence=0.9, conv_id="c_new_c", source_trace="t_3")
    assert m4["review_status"] == "rejected"

    # 开关关闭时不升格
    m5 = repo.upsert(mem_type="fact", content="部署统一用 Docker",
                     confidence=0.6, conv_id="c_x1")
    repo._setting = lambda key, default: (
        False if key == "memory.promote_on_repeat" else default)
    m6 = repo.upsert(mem_type="fact", content="部署统一用 Docker",
                     confidence=0.6, conv_id="c_x2")
    assert m6["source_count"] == 2
    assert m6["review_status"] == "pending", "升格开关关闭时应保持 pending"


def test_skill_memory_type():
    """skill 方法卡：默认 pending；relevant 要求词面重合，不常驻。"""
    _temp_db()
    from src.memory.stable import MemoryRepo
    repo = MemoryRepo()
    m = repo.upsert(mem_type="skill", confidence=0.6, key="empty-result-check",
                    content="【方法】检索为空先查文档状态\n适用：混合检索返回 0 条但文档存在\n"
                            "步骤：先查文档状态是否就绪；再查分词命中\n验证：复检后能召回到该文档\n"
                            "失效信号：文档确实缺失")
    assert m["review_status"] == "pending"

    # 无词面重合 → 不注入（skill 不常驻上下文）
    assert repo.relevant("Redis 持久化配置", limit=5) == []
    # 有词面重合 → 进入候选（仍需 approved 才可见，relevant 只取 approved）
    repo.review(m["mem_id"], "approve")
    hits = repo.relevant("检索返回0条 文档状态 怎么办", limit=5)
    assert hits and hits[0]["mem_type"] == "skill"


class _FakeRouter:
    """测试用假 router：只实现 extract_skill_cards 用到的两个方法。"""

    def __init__(self, payload=None, exc=None):
        self._payload = payload
        self._exc = exc
        self.calls = 0

    def config(self):
        class _C:
            @staticmethod
            def ready():
                return True
        return _C()

    def complete(self, msgs, scene=None, **kw):
        self.calls += 1
        if self._exc:
            raise self._exc
        class _R:
            text = json.dumps(self._payload, ensure_ascii=False)
        return _R()


def test_find_retry_pairs():
    """负反馈→修正证据对检测：同会话有后续才算对；checkpoint 过滤。"""
    _temp_db()
    from src.memory.procedural import TraceRepo
    from src.memory.skills import find_retry_pairs
    repo = TraceRepo()

    t1 = repo.save(raw_query="怎么配置多实例", conv_id="c_skill1", kb_ids="kb1")
    repo.feedback(t1, -1)
    t2 = repo.save(raw_query="多实例 定时任务 怎么配置", conv_id="c_skill1", kb_ids="kb1")
    # c_skill1：t1 负反馈 + t2 无反馈 → 一组证据对
    t3 = repo.save(raw_query="无人后续的问题", conv_id="c_skill2", kb_ids="kb1")
    repo.feedback(t3, -1)
    # c_skill2：负反馈后无后续 → 不构成证据对

    pairs, max_id = find_retry_pairs(checkpoint=0)
    assert len(pairs) == 1
    assert pairs[0]["failed"]["trace_id"] == t1
    assert pairs[0]["retry"]["trace_id"] == t2
    assert pairs[0]["conv_id"] == "c_skill1"
    assert max_id > 0

    # checkpoint 推进后不再重复扫描
    pairs2, _ = find_retry_pairs(checkpoint=max_id)
    assert pairs2 == []


def test_scan_skill_cards_lifecycle():
    """方法卡完整链路：抽取写入 pending → checkpoint 推进 → 幂等；LLM 失败不推进。"""
    _temp_db()
    from src.core.settings_store import SettingsStore
    from src.memory.procedural import TraceRepo
    from src.memory.skills import CHECKPOINT_KEY, scan_skill_cards
    from src.memory.stable import MemoryRepo

    repo = TraceRepo()
    t1 = repo.save(raw_query="怎么配置多实例", conv_id="c_scan1", kb_ids="kb1")
    repo.feedback(t1, -1)
    repo.save(raw_query="多实例 定时任务 怎么配置", conv_id="c_scan1", kb_ids="kb1")

    payload = [{"title": "检索空结果先查文档状态", "applies_when": "检索返回 0 条",
                "method": ["查文档状态", "查分词命中"], "validation": "复检有召回",
                "failure_signals": "文档确实缺失", "key": "empty-check",
                "pair_index": 0, "confidence": 0.7}]
    r = scan_skill_cards(router=_FakeRouter(payload))
    assert r["cards"] == 1
    assert r["checkpoint"] == int(SettingsStore().get(CHECKPOINT_KEY, 0))

    mem = MemoryRepo().list(mem_type="skill")
    assert len(mem) == 1 and mem[0]["review_status"] == "pending"
    assert "【方法】检索空结果先查文档状态" in mem[0]["content"]
    assert mem[0]["source_trace"] == t1

    # checkpoint 已推进：再扫无新证据对，不再调 LLM
    fake = _FakeRouter(payload)
    r2 = scan_skill_cards(router=fake)
    assert r2["pairs"] == 0 and fake.calls == 0

    # LLM 失败：不推进 checkpoint，等下轮重试
    SettingsStore().set(CHECKPOINT_KEY, 0)
    r3 = scan_skill_cards(router=_FakeRouter(exc=RuntimeError("upstream down")))
    assert r3.get("deferred") is True
    assert int(SettingsStore().get(CHECKPOINT_KEY, 0)) == 0


def test_heartbeat_tick():
    """心跳单轮：默认执行衰减与扫描；开关关闭时跳过；不抛异常。"""
    _temp_db()
    from src.core.settings_store import SettingsStore
    from src.memory.heartbeat import MemoryHeartbeat

    hb = MemoryHeartbeat.instance()
    out = hb.tick()
    assert "decay" in out and "skills" in out

    SettingsStore().set("memory.heartbeat_enabled", False)
    out2 = hb.tick()
    assert out2.get("skipped") == "disabled"
    SettingsStore().set("memory.heartbeat_enabled", True)


def test_conversation_turns():
    _temp_db()
    from src.memory.working import ConversationRepo
    repo = ConversationRepo()
    conv = repo.get_or_create()
    cid = conv["conv_id"]
    repo.append_turn(cid, "user", "第一个问题")
    repo.append_turn(cid, "assistant", "第一个回答")
    repo.append_turn(cid, "user", "第二个问题")
    turns = repo.recent_turns(cid, limit=10)
    assert [t["role"] for t in turns] == ["user", "assistant", "user"]
    assert [t["seq"] for t in turns] == [0, 1, 2]
    assert repo.get(cid)["title"] == "第一个问题"
    repo.set_focus(cid, ["定时任务", "多实例"])
    assert "定时任务" in repo.focus(cid)["terms"]


def test_store_dialect_translate():
    """PG 方言翻译：占位符、百分号、字符串字面量三者不能互相污染。"""
    from src.core.backends.postgres import _translate, _split_statements, _mask_dsn

    assert _translate("SELECT * FROM t WHERE a=? AND b=?") == \
        "SELECT * FROM t WHERE a=%s AND b=%s"
    # 字面量里的 ? 是数据
    assert _translate("SELECT 'a?b' AS x, ? AS y") == "SELECT 'a?b' AS x, %s AS y"
    # 字面量里的 % 必须转义，否则 psycopg 会把 %' 当占位符
    assert _translate("SELECT '100%' AS r, ? AS n") == "SELECT '100%%' AS r, %s AS n"
    # 不能把占位符二次转义
    assert "%%s" not in _translate("SELECT ?")
    # 转义单引号不影响切分
    assert _translate("SELECT 'it''s ?' , ?") == "SELECT 'it''s ?' , %s"

    script = "CREATE TABLE a (x TEXT);\n-- 注释里的分号; 不算\nCREATE INDEX i ON a(x);"
    stmts = _split_statements(script)
    assert len(stmts) == 2, stmts
    assert stmts[0].startswith("CREATE TABLE")
    assert "注释" not in stmts[1]

    assert "secret" not in _mask_dsn("postgresql://u:secret@h:5432/db")
    assert "***" in _mask_dsn("postgresql://u:secret@h:5432/db")


def test_store_fallback_to_local_disk():
    """没有 PG 时绝不能挡住启动：auto 回落本地磁盘，postgres 档才硬失败。"""
    from config import settings
    from src.core import db
    from src.core.backends import BackendUnavailable

    saved = (settings.store, settings.pg_dsn)
    try:
        settings.store, settings.pg_dsn = "auto", "postgresql://u:p@127.0.0.1:1/none"
        db.reset()
        info = db.backend_info()
        assert info["backend"] == "sqlite", info
        assert info["fallback_reason"], "回落原因必须可观测，不能静默"

        settings.store, settings.pg_dsn = "sqlite", ""
        db.reset()
        info = db.backend_info()
        assert info["backend"] == "sqlite"
        assert info["fallback_reason"] == ""

        settings.store, settings.pg_dsn = "postgres", ""
        db.reset()
        try:
            db.backend()
            raise AssertionError("强制 postgres 且无 DSN 时应当抛错")
        except BackendUnavailable:
            pass
    finally:
        settings.store, settings.pg_dsn = saved
        db.reset()


def test_insert_id_and_transaction():
    """自增主键走门面（PG 才有 RETURNING），事务回滚后不可见。"""
    from src.core import db
    _temp_db()
    with db.transaction():
        job_id = db.insert_id(
            "INSERT INTO jobs (tenant_id, job_type, payload_json, status, created_at) "
            "VALUES (?,?,?,?,?)", ("default", "test", "{}", "queued", db.utcnow()))
    assert job_id > 0
    assert db.query_one("SELECT id FROM jobs WHERE id=?", (job_id,))["id"] == job_id

    try:
        with db.transaction():
            db.execute(
                "INSERT INTO jobs (tenant_id, job_type, payload_json, status, created_at) "
                "VALUES (?,?,?,?,?)", ("default", "rollback", "{}", "queued", db.utcnow()))
            raise RuntimeError("rollback-on-purpose")
    except RuntimeError:
        pass
    n = db.query_one("SELECT count(*) AS n FROM jobs WHERE job_type='rollback'")["n"]
    assert n == 0, f"回滚失效，残留 {n} 行"
    assert "chunks" in db.tables()




def test_image_ssrf_guard():
    """图片链接来自用户上传的 markdown，属于不可信输入。"""
    from src.service.image_service import _is_public_host
    assert not _is_public_host("127.0.0.1")
    assert not _is_public_host("localhost")
    assert not _is_public_host("10.0.0.5")
    assert not _is_public_host("169.254.169.254")     # 云元数据地址
    assert not _is_public_host("")
    assert _is_public_host("8.8.8.8")


def test_image_ext_guess():
    from src.service.image_service import _guess_ext
    assert _guess_ext("image/png", "a") == ".png"
    assert _guess_ext("image/jpeg; charset=x", "a") == ".jpg"
    assert _guess_ext("", "https://x/y/a.webp?z=1") == ".webp"
    # 不认识的类型给 .bin，绝不把任意后缀写进缓存目录
    assert _guess_ext("text/html", "https://x/y/a.html") == ".bin"


def test_image_cache_trim():
    """缓存超预算时按最旧优先删除，且不越界删别人的文件。"""
    import tempfile
    from pathlib import Path
    from src.service.image_service import ImageService
    svc = ImageService()
    d = Path(tempfile.mkdtemp())
    for i in range(3):
        (d / f"{i}.png").write_bytes(b"x" * 1024)
    import time as _t
    for i in range(3):
        _t.sleep(0.01)
        (d / f"{i}.png").touch()
    svc.cache_dir = lambda kb_id: d          # 注入临时目录，不碰真实 data/
    r = svc.trim_cache("kb", budget_mb=0)     # 预算 0 → 全清
    assert r["removed"] == 3, r
    assert not list(d.iterdir())


def test_image_caption_map_for_reindex():
    """图片描述要能按 chunk 聚合，重建索引时才拼得进去。

    否则"补了描述但搜不到"——这是图片策略里最容易漏的一环。
    """
    _temp_db()
    from config import settings
    from src.core import db
    from src.index.manager import IndexManager
    tenant = settings.default_tenant
    now = db.utcnow()
    db.execute(
        "INSERT INTO chunks (tenant_id,kb_id,doc_id,seq,content,char_len,"
        "heading_path,created_at) VALUES (?,?,?,?,?,?,?,?)",
        (tenant, "kb1", "d1", 0, "正文", 2, "h", now))
    cid = db.query_one("SELECT id FROM chunks WHERE kb_id='kb1'")["id"]
    for cap in ("放量长上影线示意图", "止损位标注"):
        db.execute(
            "INSERT INTO images (tenant_id,kb_id,doc_id,chunk_id,src_url,status,"
            "caption,created_at) VALUES (?,?,?,?,?,?,?,?)",
            (tenant, "kb1", "d1", cid, "https://x/1.png", "remote", cap, now))
    m = IndexManager._caption_map("kb1", tenant)
    assert m.get(cid) == "放量长上影线示意图；止损位标注", m
    # 没有描述的图不该产生空字符串条目
    db.execute("UPDATE images SET caption='' WHERE id=(SELECT min(id) FROM images)")
    m2 = IndexManager._caption_map("kb1", tenant)
    assert m2.get(cid) == "止损位标注", m2





def test_label_qid_normalized():
    """同一句话带空格/全角/大小写差异不该产生多个标注条目。"""
    from src.eval.label import qid_for, norm_query
    a = qid_for("多实例 应用")
    assert a == qid_for(" 多实例应用 ")
    assert a == qid_for("多实例\u3000应用")          # 全角空格
    assert qid_for("MyBatisPlus") == qid_for("mybatisplus")
    assert norm_query(" A  B ") == "ab"


def test_label_requires_gold_unless_no_answer():
    _temp_db()
    from src.eval.label import save, get_label
    try:
        save("没有 gold 的题", [])
    except ValueError as exc:
        assert "no_answer" in str(exc)
    else:
        raise AssertionError("answer 但没勾 gold 应该报错")

    # no_answer 允许空 gold，且能读回来
    save("公司年假有几天", [], expect="no_answer")
    row = get_label("公司年假有几天")
    assert row and row["expect"] == "no_answer" and row["gold"] == []


def test_label_upsert_not_duplicate():
    """重复标同一句要更新，不能产生两条——否则评估集会重复计分。"""
    _temp_db()
    from src.core import db
    from src.eval.label import save, qid_for
    r1 = save("同一句话", [11], tags="t1")
    r2 = save("同一句话", [11, 12], tags="t2")
    assert r1["action"] == "inserted" and r2["action"] == "updated"
    n = db.query_one(
        "SELECT count(*) AS n FROM eval_queries WHERE set_id='manual' AND qid=?",
        (qid_for("同一句话"),))["n"]
    assert n == 1, n
    row = db.query_one("SELECT gold_chunk_ids, tags FROM eval_queries WHERE qid=?",
                       (qid_for("同一句话"),))
    assert row["gold_chunk_ids"] == "11,12" and row["tags"] == "t2"


def test_label_queue_excludes_labeled():
    _temp_db()
    from src.core import db
    from src.eval.label import queue, save, MANUAL_SET
    now = db.utcnow()
    kb = "kbq"          # eval_sets/eval_queries 无外键，不必先建知识库行
    db.execute("INSERT INTO eval_sets (tenant_id, set_id, name, kb_ids, origin, "
               "created_at) VALUES (?,?,?,?,?,?)",
               ("default", "ev_t", "t", kb, "silver", now))
    for i, q in enumerate(("问题甲", "问题乙")):
        db.execute("INSERT INTO eval_queries (tenant_id, set_id, qid, query, "
                   "gold_chunk_ids, created_at) VALUES (?,?,?,?,?,?)",
                   ("default", "ev_t", f"q{i}", q, "", now))
    assert queue(limit=10)["total"] == 2
    save("问题甲", [1])
    r = queue(limit=10)
    assert r["total"] == 1 and r["items"][0]["query"] == "问题乙", r


def test_trace_snapshot_shows_what_user_saw():
    """标注页要能还原"当时返回了什么"，且块已被删时必须显式标出来。

    这条覆盖的是最容易骗自己的场景：索引重建后块 id 全变了，若快照按 id 静默
    跳过，人工看到的就只剩"当时返回 1 条"，会以为系统当时确实只召回了 1 条。
    """
    _temp_db()
    from src.core import db
    from src.eval.label import trace_snapshot
    now = db.utcnow()
    db.execute(
        "INSERT INTO documents (tenant_id, kb_id, doc_id, title, source_name, "
        "content_hash, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
        ("default", "kb1", "d1", "笔记本", "a.md", "h1", now, now))
    db.execute(
        "INSERT INTO chunks (tenant_id, kb_id, doc_id, seq, content, "
        "heading_path, start_line, end_line, created_at) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        ("default", "kb1", "d1", 0, "止损怎么设：按 ATR 的 2 倍。",
         "笔记本 > 止损", 10, 12, now))
    cid = db.query_one("SELECT id FROM chunks")["id"]
    db.execute(
        "INSERT INTO traces (tenant_id, trace_id, kb_ids, raw_query, "
        "result_json, candidates_json, created_at) VALUES (?,?,?,?,?,?,?)",
        ("default", "t_x", "kb1", "止损位怎么设置", json.dumps([
            {"chunk_id": cid, "doc_id": "d1", "kb_id": "kb1", "title": "笔记本",
             "heading_path": "笔记本 > 止损", "score": 0.03, "vector_score": 0.61},
            {"chunk_id": 99999, "doc_id": "d9", "kb_id": "kb1", "title": "旧文档",
             "heading_path": "旧文档 > 已删", "score": 0.02},
        ], ensure_ascii=False),
         json.dumps({"count": 42}), now))

    s = trace_snapshot("t_x")
    assert s and s["candidates"] == 42 and s["query"] == "止损位怎么设置"
    assert [h["rank"] for h in s["hits"]] == [1, 2]
    h0 = s["hits"][0]
    assert h0["chunk_id"] == cid and "ATR" in h0["preview"]
    # 文档名已作为 title 显示，heading 里不再重复「笔记本 > 」
    assert h0["heading_path"] == "止损", h0["heading_path"]
    assert h0["missing"] is False
    # 不存在的块不能消失，要留位置并标 missing
    assert s["hits"][1]["missing"] is True and s["missing_count"] == 1
    assert trace_snapshot("t_nope") is None


def test_demo_badcase_clear_removes_derived_labels():
    """清 demo 数据必须连带清掉由它派生的人工标注。

    只删 trace 不删标注的后果很隐蔽：manual 集里留下一条"没人真问过"的用例，
    之后所有 A/B 的 recall 都被它拉着走，而且看不出是哪来的。
    """
    _temp_db()
    import importlib.util
    from src.core import db
    spec = importlib.util.spec_from_file_location(
        "demo_badcase",
        Path(__file__).resolve().parent.parent / "scripts" / "demo_badcase.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    now = db.utcnow()
    for tid, conv in (("t_demo1", "demo"), ("t_real1", "c1")):
        db.execute(
            "INSERT INTO traces (tenant_id, trace_id, conv_id, kb_ids, raw_query, "
            "result_json, created_at) VALUES (?,?,?,?,?,?,?)",
            ("default", tid, conv, "kb1", "q_" + tid, "[]", now))
    db.execute(
        "INSERT INTO eval_sets (tenant_id, set_id, name, kb_ids, origin, created_at) "
        "VALUES (?,?,?,?,?,?)", ("default", "manual", "人工集", "kb1", "manual", now))
    for qid, src in (("m_a", "t_demo1"), ("m_b", "t_real1")):
        db.execute(
            "INSERT INTO eval_queries (tenant_id, set_id, qid, query, "
            "gold_chunk_ids, source_trace, created_at) VALUES (?,?,?,?,?,?,?)",
            ("default", "manual", qid, qid, "1", src, now))

    assert mod.clear() == 0
    left = [r["trace_id"] for r in db.query("SELECT trace_id FROM traces")]
    assert left == ["t_real1"], left
    qs = [r["qid"] for r in db.query("SELECT qid FROM eval_queries ORDER BY qid")]
    assert qs == ["m_b"], qs


def test_eval_false_hit_threshold_sane():
    """误召阈值必须落在"明显高分"区间，否则 no_answer 用例要么永远误召要么永远不误召。"""
    from src.eval.label import FALSE_HIT_SCORE
    assert 0.3 <= FALSE_HIT_SCORE <= 0.9


def _ins_run(set_id, run_id, mode, recall, mrr, p50, details, tenant="default"):
    from src.core import db
    db.execute(
        "INSERT INTO eval_runs (tenant_id, set_id, run_id, mode, top_k, rerank, "
        "query_count, hit_count, recall, mrr, avg_cos, p50_ms, p95_ms, "
        "metrics_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (tenant, set_id, run_id, mode, 5, 0, len(details),
         sum(1 for d in details if (d.get("rr") or 0) > 0), recall, mrr, None,
         p50, p50 * 2, json.dumps({"per_query": details}, ensure_ascii=False),
         db.utcnow()))


def test_pairwise_finds_gain_and_loss():
    """A/B 对比要能指出"哪条退步了、从第几名掉到第几名"，否则等于只看了两个总分。"""
    _temp_db()
    from src.eval.bench import pairwise
    base = [
        {"qid": "q0", "query": "多实例应用", "gold": [1], "got": [1, 2], "rr": 1.0, "recall": 1.0},
        {"qid": "q1", "query": "止损位", "gold": [3], "got": [3], "rr": 1.0, "recall": 1.0},
        {"qid": "q2", "query": "索引重建", "gold": [5], "got": [], "rr": 0.0, "recall": 0.0},
    ]
    # q0 从第 1 掉到第 2；q1 不变；q2 从没命中变成第 1
    new = [
        {"qid": "q0", "query": "多实例应用", "gold": [1], "got": [9, 1], "rr": 0.5, "recall": 1.0},
        {"qid": "q1", "query": "止损位", "gold": [3], "got": [3], "rr": 1.0, "recall": 1.0},
        {"qid": "q2", "query": "索引重建", "gold": [5], "got": [5], "rr": 1.0, "recall": 1.0},
    ]
    _ins_run("ev_x", "ra", "hybrid", 0.6667, 0.6667, 200, base)
    _ins_run("ev_x", "rb", "hybrid", 0.8333, 0.8333, 260, new)
    out = pairwise("ra", "rb")
    assert out["ok"] and out["comparable"], out
    assert abs(out["delta"]["recall"] - 0.1666) < 1e-6, out["delta"]
    assert out["delta"]["p50_ms"] == 60
    assert out["queries"] == {"common": 3, "only_a": 0, "only_b": 0,
                             "gain": 1, "loss": 1, "same": 1}, out["queries"]
    loss = out["losses"][0]
    assert loss["qid"] == "q0" and loss["rank_a"] == 1 and loss["rank_b"] == 2, loss
    gain = out["gains"][0]
    assert gain["qid"] == "q2" and gain["rank_a"] is None and gain["rank_b"] == 1, gain


def test_pairwise_flags_incomparable_sets():
    """不同评估集的两次运行不能出逐条差异——query 和 gold 都不一样，比出来是噪声。"""
    _temp_db()
    from src.eval.bench import pairwise
    d = [{"qid": "q0", "query": "甲", "gold": [1], "got": [1], "rr": 1.0, "recall": 1.0}]
    _ins_run("ev_a", "ra", "hybrid", 1.0, 1.0, 200, d)
    _ins_run("ev_b", "rb", "hybrid", 0.5, 0.5, 200, d)
    out = pairwise("ra", "rb")
    assert out["comparable"] is False
    assert out["queries"]["common"] == 0
    assert any("评估集" in w for w in out["warnings"]), out["warnings"]
    # 聚合数字照旧给（有时只是想看两个集的整体水位），但标记不可比
    assert out["delta"]["recall"] == -0.5


def test_pairwise_missing_details_degrades():
    """早期运行没存逐条明细时要降级成"只比聚合"，不能抛异常也不能假装逐条为 0。"""
    _temp_db()
    from src.eval.bench import pairwise
    from src.core import db
    d = [{"qid": "q0", "query": "甲", "gold": [1], "got": [1], "rr": 1.0, "recall": 1.0}]
    _ins_run("ev_y", "ra", "hybrid", 1.0, 1.0, 200, d)
    db.execute(
        "INSERT INTO eval_runs (tenant_id, set_id, run_id, mode, top_k, rerank, "
        "query_count, hit_count, recall, mrr, p50_ms, p95_ms, metrics_json, "
        "created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("default", "ev_y", "rb", "hybrid", 5, 0, 1, 1, 1.0, 1.0, 150, 300, "{}",
         db.utcnow()))
    out = pairwise("ra", "rb")
    assert out["comparable"] is True
    assert out["queries"]["common"] == 0
    assert any("明细" in w for w in out["warnings"]), out["warnings"]


def test_pairwise_rejects_unknown_run():
    _temp_db()
    from src.eval.bench import pairwise
    try:
        pairwise(999999, 1)
    except ValueError as exc:
        assert "不存在" in str(exc)
    else:
        raise AssertionError("不存在的运行应该报错，不能静默返回空对比")


# =====================================================================
# 部署级能力开关：KB_ENABLE_VECTOR / KB_ENABLE_BM25
# =====================================================================
def test_resolve_search_settings_honors_env_switches():
    """环境变量是"能不能"的硬约束，设置页里的值无权把它重新打开。"""
    _temp_db()
    from config import settings
    from src.core.settings_store import SettingsStore, resolve_search_settings

    saved = (settings.enable_vector, settings.enable_bm25)
    try:
        store = SettingsStore()
        store.set_many({"search.use_vector": True, "search.use_bm25": True})

        settings.enable_vector, settings.enable_bm25 = True, True
        normal = resolve_search_settings()
        assert normal["use_vector"] and normal["use_bm25"], normal

        # 关掉向量：默认值必须跟着关，BM25 不受影响
        settings.enable_vector = False
        off = resolve_search_settings()
        assert off["use_vector"] is False and off["use_bm25"] is True, off
        # 数据库里显式设 true 也不能越权
        store.set("search.use_vector", True)
        assert resolve_search_settings()["use_vector"] is False

        settings.enable_vector, settings.enable_bm25 = True, False
        off2 = resolve_search_settings()
        assert off2["use_vector"] is True and off2["use_bm25"] is False, off2
    finally:
        settings.enable_vector, settings.enable_bm25 = saved


def test_searcher_env_switch_cannot_be_overridden_by_request():
    """请求级/评估脚本显式传 use_vector=True 时，Searcher 仍要拦住，不加载模型。"""
    from unittest.mock import patch
    _temp_db()
    from config import settings
    from src.service.search_service import Searcher

    saved = (settings.enable_vector, settings.enable_bm25)
    try:
        settings.enable_vector, settings.enable_bm25 = False, True
        with patch.object(Searcher, "allowed_kbs", return_value=["kb1"]), \
             patch("src.service.search_service.IndexManager"), \
             patch("src.service.search_service.fts_mod.search", return_value=[]), \
             patch("src.service.search_service.Embedder") as emb:
            out = Searcher().search("测试查询", use_vector=True, use_bm25=True)
            assert "vector_ms" not in out["timings"], out["timings"]
            assert out["trace"]["recall"] == {"vector": False, "bm25": True}, out["trace"]
            assert not emb.called, "环境已禁用向量，不该触碰 Embedder"

        # 两路都关时要显式说明，不能伪装成"没数据"
        settings.enable_bm25 = False
        with patch.object(Searcher, "allowed_kbs", return_value=["kb1"]), \
             patch("src.service.search_service.IndexManager"), \
             patch("src.service.search_service.fts_mod.search", return_value=[]):
            out = Searcher().search("测试查询")
            assert out["trace"]["reason"] == "all_recall_disabled", out["trace"]
    finally:
        settings.enable_vector, settings.enable_bm25 = saved


# =====================================================================
# 请求上下文兜底：审计记操作人、Repo 绑租户
# =====================================================================
def test_audit_write_picks_up_request_context():
    """调用点漏传 user_id/ip 时，从 flask.g 兜底；无上下文时保持 NULL。"""
    from flask import Flask, g
    from src.core.repo import AuditRepo
    from src.core import db

    _temp_db()
    app = Flask(__name__)

    with app.test_request_context("/"):
        g.user_id = 42
        g.client_ip = "10.1.2.3"
        AuditRepo().write("kb.create", "kb", "kb_x", {"name": "x"})
        AuditRepo().write("doc.ingest", "doc", "d1", {}, "9.9.9.9", user_id=7)

    rows = db.query("SELECT action, user_id, ip FROM audit_log ORDER BY id")
    assert rows[0]["user_id"] == 42, rows          # 漏传 → 兜底
    assert rows[0]["ip"] == "10.1.2.3", rows
    assert rows[1]["user_id"] == 7, rows           # 显式传值优先
    assert rows[1]["ip"] == "9.9.9.9", rows

    # 无请求上下文（CLI / 脚本）：不能抛异常，user_id 保持空
    AuditRepo().write("kb.create", "kb", "kb_y")
    last = db.query_one("SELECT user_id FROM audit_log ORDER BY id DESC LIMIT 1")
    assert last["user_id"] is None, last


def test_repo_binds_request_tenant():
    """请求内构造的 Repo 自动绑定当前租户，脚本里回落默认租户。"""
    from flask import Flask, g
    from config import settings
    from src.core.repo import KBRepo, DocRepo
    from src.ingest.pipeline import Ingestor

    _temp_db()
    app = Flask(__name__)
    with app.test_request_context("/"):
        g.tenant_id = "acme"
        assert KBRepo().tenant_id == "acme"
        assert DocRepo().tenant_id == "acme"
        assert Ingestor().tenant == "acme"
        assert KBRepo("other").tenant_id == "other"     # 显式传入优先

    assert KBRepo().tenant_id == settings.default_tenant
    assert Ingestor().tenant == settings.default_tenant


def test_drop_kb_clears_only_that_kb():
    """删库只清本库 FTS 行，且不需要把 chunk id 读进内存。"""
    from src.core import db
    from src.index import fts as fts_mod

    _temp_db()

    def _add(cid: int, kb: str) -> None:
        db.execute(
            "INSERT INTO chunks (id, tenant_id, kb_id, doc_id, seq, content, "
            "char_len, heading_path, start_line, end_line, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (cid, "default", kb, f"doc_{cid}", cid, f"内容 {cid}",
             5, "H1", 1, 2, db.utcnow()))

    for i in (1, 2, 3):
        _add(i, "kb_a")
    _add(4, "kb_b")
    for i in (1, 2, 3, 4):
        fts_mod.upsert(i, f"内容 {i}")
    assert fts_mod.count() == 4

    removed = fts_mod.drop_kb("default", "kb_a")
    assert removed == 3, removed
    assert fts_mod.count() == 1
    # 别的库还能正常命中
    hits = fts_mod.search("内容", ["kb_b"], limit=5)
    assert [h.chunk_id for h in hits] == [4], hits
    assert fts_mod.search("内容", ["kb_a"], limit=5) == []


# =====================================================================
# 检索候选回表：同文档限量过滤后仍要填满 top_k
# =====================================================================
def test_search_backfills_when_per_doc_limit_filters():
    """一份文档霸占前 20 名时，其余文档的候选必须能补位，不能返回不足 top_k。"""
    from dataclasses import dataclass
    from unittest.mock import patch
    from config import settings
    from src.core.repo import ChunkRepo
    from src.service.search_service import Searcher

    @dataclass
    class Hit:
        chunk_id: int
        score: float

    _temp_db()
    saved = settings.enable_vector
    try:
        settings.enable_vector = False          # 只走 BM25，避免加载模型
        # 1..20 属于同一份文档，21..30 分属另外三份文档
        hits = [Hit(i, 1.0 - i * 0.01) for i in range(1, 31)]

        def fake_get_many(ids):
            out = {}
            for i in ids:
                doc = "big" if i <= 20 else f"d{(i - 21) // 4}"
                out[int(i)] = {
                    "id": int(i), "doc_id": doc, "kb_id": "kb1",
                    "content": f"片段 {i}", "doc_title": "文档",
                    "heading_path": "H1", "start_line": i, "end_line": i + 1,
                    "page_num": None, "has_image": 0,
                }
            return out

        with patch.object(Searcher, "allowed_kbs", return_value=["kb1"]), \
             patch("src.service.search_service.IndexManager"), \
             patch("src.service.search_service.fts_mod.search", return_value=hits), \
             patch.object(ChunkRepo, "get_many", side_effect=fake_get_many):
            out = Searcher().search("查询", top_k=5, per_doc_limit=2,
                                    use_vector=False, use_bm25=True)
        got = out["results"]
        assert len(got) == 5, f"只返回 {len(got)} 条: {[r['doc_id'] for r in got]}"
        per_doc = {}
        for r in got:
            per_doc[r["doc_id"]] = per_doc.get(r["doc_id"], 0) + 1
        assert per_doc.get("big") == 2, per_doc         # 同文档限量仍生效
        assert len(per_doc) >= 3, per_doc               # 其余文档补位
    finally:
        settings.enable_vector = saved


# ---------------------------------------------------------------- PDF / MinerU

def _blank_pdf(path: Path) -> Path:
    """造一个 1 页空白 PDF，用来测解析链路（不依赖外部样本）。"""
    from pypdf import PdfWriter
    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    with open(path, "wb") as f:
        w.write(f)
    return path


def test_mineru_channel_limits():
    """免 token 通道有硬限制：>20 页或 >10MB 时必须要求 token。"""
    import tempfile
    from unittest.mock import patch
    from src.ingest.mineru import MineruClient

    tmp = Path(tempfile.mkdtemp()) / "a.pdf"
    tmp.write_bytes(b"%PDF-1.4 fake")

    c = MineruClient(token="")
    with patch("src.ingest.mineru._page_count", return_value=5):
        ch = c.channels(tmp)
        assert ch["batch"] is False, ch
        assert ch["agent"] is True, ch

    with patch("src.ingest.mineru._page_count", return_value=25):
        ch = c.channels(tmp)
        assert ch["agent"] is False, "超过 20 页不该走免 token 通道"

    with patch("src.ingest.mineru._page_count", return_value=5):
        ch = MineruClient(token="tok").channels(tmp)
        assert ch["batch"] is True, "有 token 应可用精准通道"


def test_mineru_error_is_readable():
    """两条通道都不通时，原因要能看明白（否则用户只看到"解析失败"）。"""
    import tempfile
    from unittest.mock import patch
    from src.ingest.mineru import MineruClient, MineruError

    tmp = Path(tempfile.mkdtemp()) / "big.pdf"
    tmp.write_bytes(b"%PDF-1.4 fake")

    with patch("src.ingest.mineru._page_count", return_value=500):
        try:
            MineruClient(token="").parse(tmp)
            raise AssertionError("无 token + 500 页应当报错")
        except MineruError as exc:
            assert "20 页上限" in str(exc), str(exc)
            assert "KB_MINERU_TOKEN" in str(exc), str(exc)


def test_extract_pdf_mineru_mode_does_not_silently_fallback():
    """显式选 mineru 时失败必须报错——悄悄降级会让人以为用的是 MinerU 产物。"""
    import tempfile
    from unittest.mock import patch
    from config import settings
    from src.core.errors import InvalidArgument
    from src.ingest import pipeline as pl

    pdf = _blank_pdf(Path(tempfile.mkdtemp()) / "x.pdf")
    saved = settings.pdf_parser
    try:
        settings.pdf_parser = "mineru"
        with patch("src.ingest.mineru.MineruClient.parse",
                   side_effect=RuntimeError("网络不通")):
            try:
                pl.extract_text(pdf, "pdf", "kb_test")
                raise AssertionError("mineru 模式失败应抛 InvalidArgument")
            except InvalidArgument as exc:
                assert "MinerU 解析失败" in str(exc), str(exc)
    finally:
        settings.pdf_parser = saved


def test_extract_pdf_auto_falls_back_with_reason():
    """auto 模式：MinerU 失败回落 pypdf，并把原因留在 meta 里可追。"""
    import tempfile
    from unittest.mock import patch
    from config import settings
    from src.ingest import pipeline as pl

    pdf = _blank_pdf(Path(tempfile.mkdtemp()) / "y.pdf")
    saved = settings.pdf_parser
    try:
        settings.pdf_parser = "auto"
        with patch("src.ingest.mineru.MineruClient.parse",
                   side_effect=RuntimeError("超时")):
            text, meta = pl.extract_text(pdf, "pdf", "kb_test")
        assert meta["parser"] == "pypdf", meta
        assert "超时" in (meta.get("mineru_error") or ""), meta
        assert isinstance(text, str)
    finally:
        settings.pdf_parser = saved


def test_mineru_zip_returns_images_and_rewrites_links():
    """结果包里的图要一起取出来，并把正文里的相对引用换成可访问地址。

    只取 md 不取图，正文里的 `![](images/x.jpg)` 到页面上就是碎图标。
    """
    import io
    import tempfile
    import zipfile
    from unittest.mock import patch
    from config import settings
    from src.ingest.mineru import MineruClient
    from src.ingest import pipeline as pl

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("full.md", "# 标题\n\n![](images/a.jpg)\n\n正文一段\n")
        zf.writestr("images/a.jpg", b"\xff\xd8\xff-fake-jpeg")
    blob = buf.getvalue()

    class _Resp:
        status_code = 200
        content = blob

    with patch("src.ingest.mineru.requests.get", return_value=_Resp()):
        out = MineruClient(token="tok")._md_from_zip("https://example.com/r.zip")
    assert "正文一段" in out["markdown"], out
    assert list(out["images"]) == ["a.jpg"], out["images"]

    # 图片落盘 + 链接改写（用临时数据目录，别碰真实库）
    pdf = _blank_pdf(Path(tempfile.mkdtemp()) / "with_img.pdf")
    saved_dir, saved_parser = settings.data_dir, settings.pdf_parser
    tmp_root = Path(tempfile.mkdtemp())
    try:
        settings.data_dir = tmp_root
        settings.pdf_parser = "mineru"
        fake = {"markdown": out["markdown"], "channel": "batch",
                "pages": 3, "images": out["images"]}
        with patch("src.ingest.mineru.MineruClient.parse", return_value=fake):
            md, meta = pl.extract_text(pdf, "pdf", "kb_img")
        assert "api/kbs/kb_img/assets/a.jpg" in md, md
        assert meta.get("images_saved") == 1, meta
        assert (settings.kb_converted_dir("kb_img") / "images" / "a.jpg").is_file()
        conv = settings.kb_dir("kb_img") / meta["converted"]
        assert "api/kbs/kb_img/assets/a.jpg" in conv.read_text(encoding="utf-8")
    finally:
        settings.data_dir, settings.pdf_parser = saved_dir, saved_parser


def _temp_env(kb_root_name: str = "kb"):
    """把库目录也指到临时目录，并关掉向量（不加载模型，秒级跑完）。"""
    import tempfile
    from config import settings
    tmp = Path(tempfile.mkdtemp(prefix="kb_test_"))
    _temp_db()
    saved = (settings.kb_root, settings.archive_dir, settings.enable_vector)
    settings.kb_root = tmp / kb_root_name
    settings.archive_dir = tmp / "_archive"
    settings.enable_vector = False
    return tmp, saved


def test_reindex_document_survives_its_own_delete():
    """reindex 是"删了再重建"，必须先读原文再删。

    曾经写成 `remove_document()` 之后再 `ingest_path(raw)`，而 remove 会把原文
    move 到 _archive —— 于是 reindex 永远抛"文件不存在"，文档却已经被删掉。
    这是纯粹的丢数据路径，必须有测试钉住。
    """
    from config import settings
    from src.core import db
    from src.core.repo import KBRepo
    from src.ingest.pipeline import Ingestor

    tmp, saved = _temp_env()
    try:
        KBRepo("default").create("t_reindex", "重建测试")
        ing = Ingestor("default")
        body = ("# 重建测试\n\n" + "正文段落，用于验证重建后仍然可检索。\n\n" * 30)
        first = ing.ingest_bytes("t_reindex", "demo.md", body.encode())
        old_id = first["doc"]["doc_id"]
        assert first["chunks"] > 0

        out = ing.reindex_document("t_reindex", old_id)
        assert out["chunks"] > 0, "重建后应当重新切出分块"
        assert out["doc"]["status"] == "ready"
        assert out["doc"]["doc_id"] != old_id, "重建应生成新的文档记录"

        live = ing.doc_repo.list("t_reindex")
        assert len(live) == 1, f"库里应当只有 1 份有效文档，实际 {len(live)}"
        # 原文还在 raw（新写入），旧的那份进归档
        assert (settings.kb_raw_dir("t_reindex") / "demo.md").exists()
        arch = list((settings.archive_dir / "t_reindex").glob("*.md"))
        assert arch, "旧原文应进归档而不是凭空消失"
    finally:
        settings.kb_root, settings.archive_dir, settings.enable_vector = saved
        db.reset()


def test_replace_same_name_drops_old_chunks():
    """同名但内容变了 = 新版本；不覆盖就会新旧两份一起被检索到。"""
    from config import settings
    from src.core import db
    from src.core.repo import KBRepo
    from src.ingest.pipeline import Ingestor

    tmp, saved = _temp_env()
    try:
        KBRepo("default").create("t_replace", "覆盖测试")
        ing = Ingestor("default")
        v1 = ("# 手册\n\n" + "旧版本的唯一关键词是 ALPHA_ONLY。\n\n" * 30).encode()
        v2 = ("# 手册\n\n" + "新版本的唯一关键词是 BETA_ONLY。\n\n" * 30).encode()
        ing.ingest_bytes("t_replace", "manual.md", v1)
        assert len(ing.doc_repo.list("t_replace")) == 1

        # 没带 replace：hash 不同，会新增一条（这正是要避免的"两份都在"）
        ing.ingest_bytes("t_replace", "manual.md", v2)
        assert len(ing.doc_repo.list("t_replace")) == 2, "未指定覆盖时应保留旧版本"

        # 带 replace：同名旧版本连 chunk 一起摘掉
        out = ing.ingest_bytes("t_replace", "manual.md", v2, replace=True)
        assert out["skipped"] is False
        live = ing.doc_repo.list("t_replace")
        assert len(live) == 1, f"覆盖后应只剩 1 份，实际 {len(live)}"
        alive = db.query("SELECT content FROM chunks WHERE kb_id='t_replace' "
                         "AND deleted_at IS NULL")
        joined = "".join(r["content"] for r in alive)
        assert "BETA_ONLY" in joined
        assert "ALPHA_ONLY" not in joined, "旧版本内容必须从库里摘干净"
    finally:
        settings.kb_root, settings.archive_dir, settings.enable_vector = saved
        db.reset()


def test_progress_never_goes_backwards():
    """进度条只能往前走。

    MinerU 批次通道失败转 Agent 通道时，局部进度会从 80% 掉回 0%。用户看到
    进度条倒着走只会以为出错了，所以映射层必须把它钳成单调递增。
    """
    from src.ingest.pipeline import Progress

    got = []
    p = Progress(emit=lambda pct, msg: got.append(pct))
    p.stage("start", None, "接收文件")
    p.stage("parse", 0.8, "解析 80%")
    p.stage("parse", 0.1, "换通道重来")       # 局部倒退
    p.stage("embed", 0.0, "编码开始")
    p.stage("done", 1.0, "完成")
    assert got == sorted(got), f"进度出现回退: {got}"
    assert got[0] == 0 and got[-1] == 100
    assert all(0 <= x <= 100 for x in got)


def test_as_progress_accepts_plain_callback():
    """web 层传的是 JobRunner.reporter() 返回的函数，pipeline 要能接住。"""
    from src.ingest.pipeline import Progress, as_progress

    assert as_progress(None) is None
    obj = Progress()
    assert as_progress(obj) is obj
    cb = lambda pct, msg: None       # noqa: E731
    wrapped = as_progress(cb)
    assert isinstance(wrapped, Progress) and wrapped.emit is cb


def test_sweep_stale_clears_zombie_job_and_doc():
    """服务重启后，上次的 queued/running 任务与 parsing/indexing 文档都是僵尸。

    不清理，界面上就会出现"永远索引中、0 块"的行——用户既不知道成没成功，
    也没法重传（记录还在）。
    """
    from config import settings
    from src.core import db
    from src.core.repo import DocRepo, JobRepo, KBRepo
    from src.service.job_runner import sweep_stale

    tmp, saved = _temp_env()
    try:
        KBRepo("default").create("t_sweep", "清理测试")
        job_id = JobRepo("default").create("ingest", "t_sweep", {"name": "a.md"})
        doc = DocRepo("default").create(
            "t_sweep", title="a", source_name="a.md", rel_path="a.md",
            content_hash="0" * 64)
        DocRepo("default").set_status("t_sweep", doc["doc_id"], "indexing")

        stats = sweep_stale()
        assert stats["jobs"] >= 1, stats
        assert stats["docs"] >= 1, stats

        job = JobRepo("default").get(job_id)
        assert job["status"] == "failed"
        assert "重启" in (job["message"] or "")

        after = DocRepo("default").get("t_sweep", doc["doc_id"])
        assert after["status"] == "error", after["status"]
        assert "重启" in (after["error_msg"] or "")
    finally:
        settings.kb_root, settings.archive_dir, settings.enable_vector = saved
        db.reset()


def test_page_markers_land_on_chunks():
    """`<!-- page N -->` 锚点必须回填到 chunk.page_num，且不能跨页错位。

    合规溯源要能"从答案翻到原件那一页"。PDF 的页信息只能靠解析器插锚点带进
    markdown，所以分块器必须识别它；跨页的那一块要记**起始页**，记成结束页
    会让用户点开看到的是下一页，比没有页码更误导。
    """
    # 每页正文要超过 target_chars(700)，才会按页各自 flush 成一块
    long = "这段话用来把页面撑到超过合并阈值，避免被碎片合并逻辑吸进上一块，" * 24
    md = (
        "# 手册\n\n"
        "<!-- page 1 -->\n\n"
        f"第一页的正文，讲的是适用范围。{long}\n\n"
        "<!-- page 2 -->\n\n"
        f"第二页的正文，讲的是例外情形。{long}\n\n"
        "<!-- page 3 -->\n\n"
        f"第三页的正文，讲的是生效日期。{long}\n"
    )
    chunks = chunk_markdown(md, doc_title="手册")
    pages = [c.page_num for c in chunks]
    assert None not in pages, f"每块都应带页码，实际 {pages}"
    assert pages == sorted(pages), f"页码必须单调递增: {pages}"
    assert pages[0] == 1 and pages[-1] == 3, pages

    by_text = {c.content: c.page_num for c in chunks}
    first = [p for t, p in by_text.items() if "适用范围" in t]
    second = [p for t, p in by_text.items() if "例外情形" in t]
    assert first == [1], first
    assert second == [2], second

    # 没有锚点的纯文本：page_num 应保持 None，不能被臆造出一个 1
    plain = [c.page_num for c in chunk_markdown("# 无页码\n\n正文一段。\n")]
    assert plain == [None], plain


def test_neighbor_expansion_adds_context_but_keeps_hits():
    """邻块扩展只改送给模型的正文，命中列表本身必须原样保留。

    否则用户点开的引用会跳到他没看过、也没被告知过的段落——引用与答案对不上，
    在企业场景里等同于无法审计。
    """
    from config import settings
    from src.core import db
    from src.service.chat_service import ChatService

    tmp, saved = _temp_env()
    try:
        # 直接写 chunks：这里考的是"按 doc_id + seq 取邻居"的查询逻辑，
        # 不经过入库流水线，也就不受切块参数影响。
        doc_id = "d_neighbor"
        contents = {i: f"第{i}段正文（独立成块，不依赖上游切块）。"
                    for i in range(6)}
        for seq, text in contents.items():
            db.execute(
                "INSERT INTO chunks (tenant_id, kb_id, doc_id, seq, content, "
                "char_len, created_at) VALUES (?,?,?,?,?,?,?)",
                ("default", "t_nb", doc_id, seq, text, len(text),
                 "2024-01-01T00:00:00"))
        rows = db.query(
            "SELECT id, seq, content FROM chunks WHERE kb_id='t_nb' "
            "AND doc_id=? AND deleted_at IS NULL ORDER BY seq", (doc_id,))
        assert len(rows) == 6, rows

        middle = rows[3]
        hit = {"chunk_id": int(middle["id"]), "doc_id": doc_id,
               "kb_id": "t_nb", "seq": int(middle["seq"]),
               "content": middle["content"], "title": "邻块测试"}

        svc = ChatService("default")
        out = svc._expand_neighbors([hit], 1)
        assert len(out) == 1
        assert "（上文）" in out[0]["content"], out[0]["content"]
        assert "（下文）" in out[0]["content"], out[0]["content"]
        # 邻居内容真的拼进来了（不是只加了个标签）
        assert contents[2] in out[0]["content"]
        assert contents[4] in out[0]["content"]
        assert contents[3] in out[0]["content"]
        # 引用侧的关键字段一个都不能被改写
        for key in ("chunk_id", "doc_id", "kb_id", "seq"):
            assert out[0][key] == hit[key], f"{key} 被邻块扩展改掉了"
        # 原对象不能被就地修改（同一批结果还要落 trace）
        assert hit["content"] == contents[3]

        # 首块没有上文，只补下文；不存在的邻块不能凭空编出来
        first = rows[0]
        out_first = svc._expand_neighbors(
            [{"chunk_id": int(first["id"]), "doc_id": doc_id,
              "kb_id": "t_nb", "seq": int(first["seq"]),
              "content": first["content"], "title": "邻块测试"}], 1)
        assert "（上文）" not in out_first[0]["content"]
        assert "（下文）" in out_first[0]["content"]

        # span=0 是关掉该特性，一秒都不该多花
        assert svc._expand_neighbors([hit], 0)[0]["content"] == hit["content"]
    finally:
        settings.kb_root, settings.archive_dir, settings.enable_vector = saved
        db.reset()


def test_citations_keep_page_num():
    """引用要一路带着页码，否则"打开原件第 N 页"在对话里永远出不来。

    检索页那条路是把整个 `location` 透传出去的，本身没问题；出事的是对话这条：
    引用是 `_shape_citations` 重新拼的，漏一个字段前端就少一个功能，而且不报错。
    """
    from src.service.chat_service import ChatService

    hit = {"chunk_id": 7, "doc_id": "d1", "kb_id": "kb", "title": "手册",
           "heading_path": "手册 > 附录", "content": "正文", "score": 0.5,
           "location": {"start_line": 210, "end_line": 240, "page_num": 12,
                        "has_image": False}}
    c = ChatService("default")._shape_citations([hit])[0]
    assert c["page_num"] == 12, c
    assert c["start_line"] == 210 and c["end_line"] == 240

    # 非 PDF（md/txt）没有页码，不能变成 0 或空字符串
    hit2 = dict(hit, location={"start_line": 1, "end_line": 9})
    assert ChatService("default")._shape_citations([hit2])[0]["page_num"] is None


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"[ OK ] {name}")
            except AssertionError as exc:
                fails += 1
                print(f"[FAIL] {name}: {exc}")
            except Exception as exc:
                fails += 1
                print(f"[ERR ] {name}: {type(exc).__name__}: {exc}")
    print("失败数:", fails)
    raise SystemExit(1 if fails else 0)
