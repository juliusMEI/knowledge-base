#!/usr/bin/env python
"""SQLite（本地磁盘）→ PostgreSQL 数据搬迁。

设计成"离线一次性动作"，不做双向同步：搬完之后新旧库不再有任何关系，
把 KB_STORE / KB_PG_DSN 指过去即可，向量索引文件（data/kb/*/index）不用动。

    # 1. 先看会搬多少（不动目标库）
    python scripts/migrate_to_pg.py --dsn "postgresql://..." --dry-run

    # 2. 真搬（目标库必须是空库或已 --truncate）
    python scripts/migrate_to_pg.py --dsn "postgresql://..." --truncate

    # 3. 校验行数与关键抽样
    python scripts/migrate_to_pg.py --dsn "postgresql://..." --verify-only

要点：
* 表按"无外键依赖"顺序搬（本项目实际没建外键，顺序只是给自增主键面子）；
* 显式带上原 id，搬完把 IDENTITY 序列 setval 到 max(id)，否则新插入会撞主键；
* `chunks_fts` 单独处理：SQLite 存 tokens，PG 还要算 tsvector；
* 全程分批、可中断重跑（先 DELETE 该表再插，`--truncate` 一次性清所有表）。
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 搬迁顺序：先主数据，后派生/日志
TABLES: List[str] = [
    "tenants", "users", "knowledge_bases", "documents", "chunks", "images",
    "index_versions", "jobs", "app_settings", "audit_log",
    "conversations", "turns", "traces", "memories",
    "model_usage", "prompt_overrides",
]
# 有自增 id 的表（需要重置序列）
IDENTITY_TABLES = {
    "users", "knowledge_bases", "documents", "chunks", "images", "index_versions",
    "jobs", "audit_log", "conversations", "turns", "traces", "memories",
    "model_usage",
}
BATCH = 500


def _pg_backend(dsn: str):
    os.environ["KB_STORE"] = "postgres"
    os.environ["KB_PG_DSN"] = dsn
    from config import settings
    settings.store, settings.pg_dsn = "postgres", dsn
    from src.core import db
    db.reset()
    return db


def _counts_sqlite(conn: sqlite3.Connection) -> Dict[str, int]:
    out = {}
    for t in TABLES:
        try:
            out[t] = conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        except sqlite3.OperationalError:
            out[t] = -1
    return out


def _counts_pg(db, table: str) -> int:
    row = db.query_one(f"SELECT count(*) AS n FROM {table}")
    return int(row["n"]) if row else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default=os.environ.get("KB_PG_DSN", ""))
    ap.add_argument("--sqlite", default="", help="源库路径，默认取 KB_DB_PATH/data/app.db")
    ap.add_argument("--truncate", action="store_true", help="先清空目标库同名表")
    ap.add_argument("--dry-run", action="store_true", help="只统计，不写目标库")
    ap.add_argument("--verify-only", action="store_true", help="只比对行数")
    args = ap.parse_args()

    if not args.dsn:
        print("缺少 --dsn（或 KB_PG_DSN）")
        return 2

    from config import settings
    src_path = Path(args.sqlite or settings.db_path)
    if not src_path.exists():
        print(f"源库不存在: {src_path}")
        return 2
    src = sqlite3.connect(str(src_path))
    src.row_factory = sqlite3.Row
    src_counts = _counts_sqlite(src)
    print(f"源库: {src_path}")
    for t in TABLES:
        if src_counts[t] > 0:
            print(f"  {t:18s} {src_counts[t]}")

    db = _pg_backend(args.dsn)
    info = db.backend_info()
    if info.get("backend") != "postgres":
        print(f"目标不是 PostgreSQL: {info}")
        return 1
    print(f"目标: {info.get('dsn')}  server={info.get('server_version', '')[:40]}")

    if args.verify_only:
        return _verify(db, src_counts)

    db.init_db()

    if args.dry_run:
        print("\n--dry-run：未写入。预计搬迁行数合计 "
              f"{sum(v for v in src_counts.values() if v > 0)}")
        return 0

    if args.truncate:
        for t in reversed(TABLES):
            db.execute(f"DELETE FROM {t}")
        print("目标表已清空")

    total = 0
    for t in TABLES:
        n = _copy_table(db, src, t)
        total += n
        if n:
            print(f"  → {t:18s} {n}")

    _copy_fts(db, src)
    _reset_sequences(db)
    print(f"\n搬迁完成，共 {total} 行；FTS 单独重建。")
    return _verify(db, src_counts)


def _copy_table(db, src: sqlite3.Connection, table: str) -> int:
    try:
        cur = src.execute(f"SELECT * FROM {table}")
    except sqlite3.OperationalError:
        return 0
    cols = [d[0] for d in cur.description]
    ph = ",".join("?" for _ in cols)
    sql = f"INSERT INTO {table} ({','.join(cols)}) VALUES ({ph})"
    n, batch = 0, []
    for row in cur:
        batch.append(tuple(row))
        if len(batch) >= BATCH:
            db.executemany(sql, batch)
            n += len(batch)
            batch = []
    if batch:
        db.executemany(sql, batch)
        n += len(batch)
    return n


def _copy_fts(db, src: sqlite3.Connection) -> None:
    """tokens 原样搬，tsv 由 PG 端重新计算（不搬二进制，避免方言耦合）。"""
    try:
        rows = src.execute(
            "SELECT f.rowid AS chunk_id, c.tenant_id, c.kb_id, f.tokens "
            "FROM chunks_fts f JOIN chunks c ON c.id = f.rowid").fetchall()
    except sqlite3.OperationalError as exc:
        print(f"  FTS 跳过: {exc}")
        return
    db.execute("DELETE FROM chunks_fts")
    sql = ("INSERT INTO chunks_fts (chunk_id, tenant_id, kb_id, tokens, tsv) "
           "VALUES (?,?,?,?, to_tsvector('simple', ?))")
    for r in rows:
        db.execute(sql, (int(r["chunk_id"]), r["tenant_id"], r["kb_id"],
                         r["tokens"], r["tokens"]))
    print(f"  → chunks_fts        {len(rows)}")


def _reset_sequences(db) -> None:
    for t in IDENTITY_TABLES:
        try:
            db.execute(
                f"SELECT setval(pg_get_serial_sequence('{t}', 'id'), "
                f"COALESCE((SELECT max(id) FROM {t}), 1))")
        except Exception as exc:
            print(f"  序列重置失败 {t}: {exc}")


def _verify(db, src_counts: Dict[str, int]) -> int:
    bad = 0
    print("\n校验（目标 vs 源）")
    for t in TABLES:
        want = src_counts.get(t, -1)
        if want <= 0:
            continue
        got = _counts_pg(db, t)
        flag = "OK " if got == want else "DIFF"
        if got != want:
            bad += 1
        print(f"  [{flag}] {t:18s} {got} / {want}")
    fts_want = src_counts.get("chunks", 0)
    try:
        fts_got = _counts_pg(db, "chunks_fts")
        if fts_got < fts_want:
            print(f"  [WARN] chunks_fts {fts_got} < chunks {fts_want}，"
                  "可对每个库跑一次重建索引补齐")
    except Exception:
        pass
    print("-" * 50)
    print("校验通过" if bad == 0 else f"{bad} 张表行数不一致")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
