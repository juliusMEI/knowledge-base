#!/usr/bin/env python
"""PostgreSQL 后端冒烟自检。

用途：**等有 PG 机器的那天**，一条命令验证"这套代码在 PG 上真的能跑"，
而不是等到上线才发现 `?` 没翻译、`lastrowid` 拿到 None。

    python scripts/pg_check.py --dsn "postgresql://kb:kb@127.0.0.1:5432/kb_test"
    python scripts/pg_check.py --dsn "..." --keep     # 保留自检数据便于排查

自检范围（全部在 `kb_pgcheck` 租户下，结束即清理）：
1. 驱动与连接
2. 建表/迁移幂等（连跑两遍）
3. 增删改查 + 自增主键回传
4. 事务提交/回滚
5. FTS：写入 token → tsvector 查询命中 → 删除后不再命中
6. 统计口径（count(*) 走命名列）
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TENANT = "kb_pgcheck"
KB = "pgcheck_kb"
DOC = "d_pgcheck"


def _ok(name: str, msg: str = "") -> None:
    print(f"[ OK ] {name:24s} {msg}")


def _fail(name: str, msg: str) -> None:
    print(f"[FAIL] {name:24s} {msg}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default=os.environ.get("KB_PG_DSN", ""),
                    help="postgresql://user:pass@host:port/dbname")
    ap.add_argument("--keep", action="store_true", help="保留自检数据")
    args = ap.parse_args()
    if not args.dsn:
        print("缺少 --dsn（或环境变量 KB_PG_DSN）")
        return 2

    os.environ["KB_STORE"] = "postgres"
    os.environ["KB_PG_DSN"] = args.dsn
    os.environ["KB_TENANT"] = TENANT

    from config import settings
    settings.store, settings.pg_dsn, settings.default_tenant = "postgres", args.dsn, TENANT

    from src.core import db
    db.reset()

    failures = 0

    # 1. 连接
    try:
        be = db.backend()
        assert be.name == "postgres", f"后端解析成了 {be.name}"
        if not be.ping():
            # ping 会吞异常，这里重放一次拿到真正的原因（驱动缺失 / 认证 / 端口）
            db.query_one("SELECT 1 AS ok")
            raise AssertionError("ping 失败但查询成功，请检查驱动实现")
        _ok("connect", db.backend_info().get("server_version", "")[:40])
    except Exception as exc:
        _fail("connect", f"{type(exc).__name__}: {exc}")
        return 1

    # 2. 建表（跑两遍验证幂等）
    try:
        db.init_db()
        db.init_db()
        tables = set(db.tables())
        need = {"chunks", "documents", "knowledge_bases", "chunks_fts", "schema_meta"}
        missing = need - tables
        if missing:
            raise AssertionError(f"缺表 {sorted(missing)}")
        _ok("schema", f"{len(tables)} 表 / version={db.get_schema_version()}")
    except Exception as exc:
        _fail("schema", f"{type(exc).__name__}: {exc}")
        return 1

    # 3. CRUD + 自增主键
    try:
        from src.core.repo import ChunkRepo, KBRepo
        kb_repo, chunk_repo = KBRepo(TENANT), ChunkRepo(TENANT)
        if not kb_repo.exists(KB):
            kb_repo.create(KB, "PG 自检库", "临时")
        ids = chunk_repo.insert_many(KB, DOC, [
            {"seq": 0, "content": "PostgreSQL 冒烟测试第一块", "heading_path": "自检"},
            {"seq": 1, "content": "第二块，用于验证 find_max_map_count 关键词", "heading_path": "自检"},
        ])
        assert all(isinstance(i, int) and i > 0 for i in ids), f"主键异常: {ids}"
        got = chunk_repo.get_many(ids)
        assert len(got) == 2, f"回读 {len(got)} 条"
        _ok("crud", f"chunk ids={ids}")
    except Exception as exc:
        _fail("crud", f"{type(exc).__name__}: {exc}")
        failures += 1
        ids = []

    # 4. 事务：回滚后不可见
    try:
        before = db.query_one(
            "SELECT count(*) AS n FROM chunks WHERE tenant_id=?", (TENANT,))["n"]
        try:
            with db.transaction():
                db.execute(
                    "INSERT INTO chunks (tenant_id, kb_id, doc_id, seq, content, "
                    "char_len, heading_path, meta_json, created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (TENANT, KB, DOC, 99, "回滚块", 6, "", "{}", db.utcnow()))
                raise RuntimeError("rollback-on-purpose")
        except RuntimeError:
            pass
        after = db.query_one(
            "SELECT count(*) AS n FROM chunks WHERE tenant_id=?", (TENANT,))["n"]
        assert before == after, f"回滚失效 {before} → {after}"
        _ok("transaction", f"rollback ok（{after} 行）")
    except Exception as exc:
        _fail("transaction", f"{type(exc).__name__}: {exc}")
        failures += 1

    # 5. FTS 往返
    try:
        from src.index import fts
        fts.upsert(ids[1], "第二块，用于验证 find_max_map_count 关键词")
        hits = fts.search("find_max_map_count", [KB], limit=5)
        assert any(h.chunk_id == ids[1] for h in hits), f"未命中，hits={hits}"
        fts.delete([ids[1]])
        hits2 = fts.search("find_max_map_count", [KB], limit=5)
        assert not any(h.chunk_id == ids[1] for h in hits2), "删除后仍命中（幽灵行）"
        _ok("fts", f"命中→删除→不命中（行数 {fts.count()}）")
    except Exception as exc:
        _fail("fts", f"{type(exc).__name__}: {exc}")
        failures += 1

    # 6. 清理
    if not args.keep:
        try:
            db.execute("DELETE FROM chunks_fts WHERE tenant_id=?", (TENANT,))
            db.execute("DELETE FROM chunks WHERE tenant_id=?", (TENANT,))
            db.execute("DELETE FROM documents WHERE tenant_id=?", (TENANT,))
            db.execute("DELETE FROM knowledge_bases WHERE tenant_id=?", (TENANT,))
            _ok("cleanup", "自检数据已清理")
        except Exception as exc:
            _fail("cleanup", f"{type(exc).__name__}: {exc}")
            failures += 1

    print("-" * 60)
    print("PG 冒烟：" + ("全部通过" if failures == 0 else f"{failures} 项失败"))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
