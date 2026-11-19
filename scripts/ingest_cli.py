"""命令行工具：建库、导入、重建、检索。

用法：
    python scripts/ingest_cli.py init-kb note "笔记知识库" -d "K线/交易/Java 笔记"
    python scripts/ingest_cli.py import note "示例笔记.md"
    python scripts/ingest_cli.py import note ./docs --recursive
    python scripts/ingest_cli.py list
    python scripts/ingest_cli.py docs note
    python scripts/ingest_cli.py remove note <doc_id>
    python scripts/ingest_cli.py rebuild note
    python scripts/ingest_cli.py search "长上影线怎么操作" -k note -n 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings  # noqa: E402
from src.core import db  # noqa: E402
from src.core.repo import DocRepo, KBRepo  # noqa: E402
from src.ingest.pipeline import Ingestor  # noqa: E402
from src.service.search_service import Searcher  # noqa: E402

SUPPORTED = {".md", ".markdown", ".txt", ".json", ".pdf"}


def cmd_init_kb(args) -> int:
    db.init_db()
    repo = KBRepo()
    if repo.exists(args.kb_id):
        print(f"知识库已存在: {args.kb_id}")
        return 0
    repo.create(args.kb_id, args.name, args.description or "")
    settings.kb_raw_dir(args.kb_id).mkdir(parents=True, exist_ok=True)
    settings.kb_index_dir(args.kb_id).mkdir(parents=True, exist_ok=True)
    print(f"已创建知识库 {args.kb_id}（{args.name}）→ {settings.kb_dir(args.kb_id)}")
    return 0


def cmd_import(args) -> int:
    db.init_db()
    ing = Ingestor()
    path = Path(args.path)
    if not path.exists():
        print(f"路径不存在: {path}")
        return 2

    files: list[Path] = []
    if path.is_dir():
        pattern = "**/*" if args.recursive else "*"
        files = [p for p in path.glob(pattern)
                 if p.is_file() and p.suffix.lower() in SUPPORTED]
    else:
        files = [path]

    if not files:
        print("没有找到可导入的文件")
        return 2

    ok = skipped = failed = 0
    t0 = time.time()
    for i, f in enumerate(files, 1):
        try:
            r = ing.ingest_path(args.kb_id, f, title=None, copy_to_raw=True)
            if r.get("skipped"):
                skipped += 1
                print(f"[{i}/{len(files)}] 跳过（重复）: {f.name}")
            else:
                ok += 1
                print(f"[{i}/{len(files)}] 完成: {f.name} → {r['chunks']} 块")
        except Exception as exc:
            failed += 1
            print(f"[{i}/{len(files)}] 失败: {f.name} — {type(exc).__name__}: {exc}")

    print(f"\n导入结束：成功 {ok} / 跳过 {skipped} / 失败 {failed}，"
          f"耗时 {time.time() - t0:.1f}s")
    return 0 if failed == 0 else 1


def cmd_list(args) -> int:
    db.init_db()
    for kb in KBRepo().list():
        ptr = None
        for p in settings.kb_index_dir(kb["kb_id"]).glob("active.json"):
            ptr = json.loads(p.read_text(encoding="utf-8"))
        print(f"{kb['kb_id']:16s} {kb['name']:20s} 文档 {kb['doc_count']:>4} "
              f"分块 {kb['chunk_count']:>5} 索引 "
              f"{'v' + str(ptr['version']) if ptr else '无'}")
    return 0


def cmd_docs(args) -> int:
    db.init_db()
    rows = DocRepo().list(args.kb_id)
    if not rows:
        print("没有文档")
        return 0
    print(f"{'doc_id':16s} {'状态':8s} {'块数':>5}  {'标题'}")
    for d in rows:
        print(f"{d['doc_id']:16s} {d['status']:8s} {d['chunk_count']:>5}  "
              f"{d['title'][:50]}")
    return 0


def cmd_remove(args) -> int:
    db.init_db()
    r = Ingestor().remove_document(args.kb_id, args.doc_id)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    return 0


def cmd_rebuild(args) -> int:
    db.init_db()
    t0 = time.time()
    r = Ingestor().rebuild(args.kb_id)
    print(f"重建完成 v{r['version']} 向量 {r['vectors']} / 分块 {r['chunks']}，"
          f"耗时 {time.time() - t0:.1f}s")
    return 0


def cmd_search(args) -> int:
    db.init_db()
    r = Searcher().search(args.query, kb_ids=[args.kb_id], top_k=args.top_n)
    print(f"查询: {args.query}  （{r['timings']}）\n")
    for i, it in enumerate(r["results"], 1):
        loc = it["location"]
        print(f"#{i} score={it['score']:.5f} vec={it['vector_score']} "
              f"bm25={it['bm25_score']} src={it['sources']}")
        print(f"    {it['title']} | {it['heading_path']} "
              f"| 行 {loc['start_line']}-{loc['end_line']}")
        snippet = it["content"].replace("\n", " ")[:160]
        print(f"    {snippet}...\n")
    print(f"共 {r['total']} 条  trace={r.get('trace')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="知识库命令行")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init-kb", help="创建知识库")
    p.add_argument("kb_id")
    p.add_argument("name")
    p.add_argument("-d", "--description", default="")
    p.set_defaults(func=cmd_init_kb)

    p = sub.add_parser("import", help="导入文件或目录")
    p.add_argument("kb_id")
    p.add_argument("path")
    p.add_argument("-r", "--recursive", action="store_true")
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("list", help="列出知识库")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("docs", help="列出文档")
    p.add_argument("kb_id")
    p.set_defaults(func=cmd_docs)

    p = sub.add_parser("remove", help="删除文档")
    p.add_argument("kb_id")
    p.add_argument("doc_id")
    p.set_defaults(func=cmd_remove)

    p = sub.add_parser("rebuild", help="重建索引")
    p.add_argument("kb_id")
    p.set_defaults(func=cmd_rebuild)

    p = sub.add_parser("search", help="检索")
    p.add_argument("query")
    p.add_argument("-k", "--kb-id", default="note")
    p.add_argument("-n", "--top-n", type=int, default=5)
    p.set_defaults(func=cmd_search)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
