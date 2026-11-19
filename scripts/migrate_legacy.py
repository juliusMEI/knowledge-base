"""把旧版 JSON 里的 qa_pairs 迁入 memories 表（type='qa'）。

为什么不迁 chunk：旧 chunk 是 LLM 改写过的（内含【原文】/【补充说明】标记），
且 location 是编造的，无法满足"可点到原文"的要求。真实内容已用 md 重建。
qa 对是唯一有价值的存量资产——问题是人工/半人工沉淀的，值得保留。

默认 review_status='pending'：自动迁移的记忆不直接参与检索，需审核或
高置信度自动放行（企业级要求：宁可少记，不可记错）。

用法：
    python scripts/migrate_legacy.py             # 预演（不写库）
    python scripts/migrate_legacy.py --apply     # 实际写入
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings  # noqa: E402
from src.core import db  # noqa: E402
from src.core.repo import new_id  # noqa: E402

LEGACY = settings.base_dir / "data" / "_archive" / "legacy" / "data" / "merged_knowledge_base.json"


def norm_key(q: str) -> str:
    return hashlib.sha1(" ".join(q.split()).lower().encode("utf-8")).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="实际写库")
    ap.add_argument("--file", default=str(LEGACY))
    args = ap.parse_args()

    path = Path(args.file)
    if not path.exists():
        print(f"[FAIL] 找不到旧数据: {path}")
        return 2

    data = json.loads(path.read_text(encoding="utf-8"))
    chunks = data.get("chunks", [])
    pairs = []
    for c in chunks:
        for qa in (c.get("qa_pairs") or []):
            q = (qa.get("question") or "").strip()
            a = (qa.get("answer") or "").strip()
            if q and a:
                pairs.append((q, a))

    # 去重（同问题只留一条，答案取最长）
    uniq: dict[str, tuple[str, str]] = {}
    for q, a in pairs:
        k = norm_key(q)
        if k not in uniq or len(a) > len(uniq[k][1]):
            uniq[k] = (q, a)

    print(f"旧 chunk: {len(chunks)}  qa 总数: {len(pairs)}  去重后: {len(uniq)}")
    if not args.apply:
        for q, a in list(uniq.values())[:3]:
            print(f"  Q: {q[:60]}  A: {a[:60]}")
        print("\n预演结束，加 --apply 写入")
        return 0

    db.init_db()
    now = db.utcnow()
    inserted = 0
    for k, (q, a) in uniq.items():
        # 存成可读文本而不是 JSON：这行 content 会被注入到 prompt，
        # 也会显示在审核界面里，`{"question":...}` 对人和模型都是噪音。
        content = f"Q：{q}\nA：{a}"
        try:
            db.execute(
                "INSERT INTO memories (tenant_id, mem_id, mem_type, content, key_norm, "
                "kb_scope, confidence, review_status, use_count, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (settings.default_tenant, new_id("m_"), "qa", content, k, "",
                 0.60, "pending", 0, now, now),
            )
            inserted += 1
        except Exception as exc:
            print(f"  跳过: {exc}")
    print(f"写入 memories: {inserted} 条（review_status=pending，需审核后才参与检索）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
