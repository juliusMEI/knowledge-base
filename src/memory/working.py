"""工作记忆：会话、轮次、滚动摘要、焦点实体。

三个决定：

1. **窗口只取最近 N 轮**（默认 5），不把全部历史塞进 prompt。上下文越长，
   模型越容易忽略后面的资料，而且成本线性上升。
2. **滚动摘要不是可选项**。窗口之外的信息直接丢掉，用户的"我想问的是刚才
   那个 Java 项目"就永远接不上。摘要只在轮次超过阈值时触发，且**异步**做，
   不阻塞回答。
3. **焦点实体用启发式而不是 LLM**：每轮都调一次模型抽取实体，成本比检索
   本身还高。jieba 关键词 + 引号/英文标识符已经能覆盖大部分追问场景。
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence

from config import settings
from src.core import db, log
from src.core.repo import Repo, new_id

logger = log.get("memory.working")

# 摘要触发阈值：超过这个轮次数，把最老的一半压成摘要
SUMMARY_TRIGGER_TURNS = 12
SUMMARY_KEEP_TURNS = 4


def extract_focus(text: str, limit: int = 4) -> List[str]:
    """从一句话里抽"下次追问可能引用的词"。

    优先级：反引号/引号里的内容 > 英文标识符 > jieba 关键词。
    前两类是用户明确强调的（`IndexIDMap2`、"多租户"），噪声最低。
    """
    text = text or ""
    terms: List[str] = []

    def add(t: str) -> None:
        t = t.strip(" \t\n,，。；;:：!！?？()（）[]【】\"'")
        if 2 <= len(t) <= 30 and t not in terms and not t.isdigit():
            terms.append(t)

    for m in re.findall(r"[`「『\"']([^`」』\"']{2,30})[`」』\"']", text):
        add(m)
    for m in re.findall(r"[A-Za-z][A-Za-z0-9_.\-]{2,30}", text):
        add(m)
    if len(terms) < limit:
        try:
            import jieba
            import jieba.analyse  # noqa: F401
            for w, _ in jieba.analyse.extract_tags(text, topK=limit * 3,
                                                   withWeight=True):
                add(w)
                if len(terms) >= limit:
                    break
        except Exception:
            # jieba 不在时退化为二元组，够用即可
            for i in range(len(text) - 1):
                add(text[i:i + 2])
                if len(terms) >= limit:
                    break
    return terms[:limit]


class ConversationRepo(Repo):
    table = "conversations"

    # ---------------- 读 ----------------
    def list(self, limit: int = 30) -> List[Dict[str, Any]]:
        rows = db.query(
            "SELECT conv_id, title, kb_scope, summary, turn_count, created_at, "
            "updated_at FROM conversations WHERE tenant_id=? AND deleted_at IS NULL "
            "ORDER BY updated_at DESC LIMIT ?", (self.tenant_id, limit))
        return [dict(r) for r in rows]

    def get(self, conv_id: str) -> Optional[Dict[str, Any]]:
        row = db.query_one(
            "SELECT * FROM conversations WHERE tenant_id=? AND conv_id=? "
            "AND deleted_at IS NULL", (self.tenant_id, conv_id))
        return dict(row) if row else None

    def get_or_create(self, conv_id: Optional[str] = None, *,
                      kb_scope: str = "", user_id: Optional[int] = None) -> Dict[str, Any]:
        if conv_id:
            conv = self.get(conv_id)
            if conv:
                return conv
        conv_id = conv_id or new_id("c_")
        now = db.utcnow()
        db.execute(
            "INSERT INTO conversations (tenant_id, conv_id, user_id, title, "
            "kb_scope, summary, focus_json, turn_count, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (self.tenant_id, conv_id, user_id, None, kb_scope, None, "{}",
             0, now, now))
        return self.get(conv_id) or {}

    def focus(self, conv_id: str) -> Dict[str, Any]:
        row = db.query_one(
            "SELECT focus_json FROM conversations WHERE tenant_id=? AND conv_id=?",
            (self.tenant_id, conv_id))
        if not row:
            return {"terms": [], "kb_ids": []}
        try:
            data = json.loads(row["focus_json"] or "{}")
        except json.JSONDecodeError:
            return {"terms": [], "kb_ids": []}
        data.setdefault("terms", [])
        data.setdefault("kb_ids", [])
        return data

    # ---------------- 写 ----------------
    def set_focus(self, conv_id: str, terms: Sequence[str],
                  kb_ids: Sequence[str] = ()) -> None:
        """焦点是"渐进覆盖"：新词在前，保留旧词作为追问的回落。"""
        old = self.focus(conv_id)
        merged: List[str] = []
        for t in list(terms) + list(old.get("terms") or []):
            if t and t not in merged and len(merged) < 8:
                merged.append(t)
        data = {"terms": merged,
                "kb_ids": list(kb_ids) if kb_ids else old.get("kb_ids") or []}
        db.execute(
            "UPDATE conversations SET focus_json=?, updated_at=? "
            "WHERE tenant_id=? AND conv_id=?",
            (json.dumps(data, ensure_ascii=False), db.utcnow(),
             self.tenant_id, conv_id))

    def append_turn(self, conv_id: str, role: str, content: str, *,
                    trace_id: str = "", cited: str = "") -> int:
        row = db.query_one(
            "SELECT coalesce(max(seq), -1) AS s FROM turns "
            "WHERE tenant_id=? AND conv_id=?", (self.tenant_id, conv_id))
        seq = int(row["s"]) + 1 if row else 0
        db.execute(
            "INSERT INTO turns (tenant_id, conv_id, seq, role, content, trace_id, "
            "cited_chunk_ids, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (self.tenant_id, conv_id, seq, role, content, trace_id or None,
             cited or "", db.utcnow()))
        if role == "user":
            db.execute(
                "UPDATE conversations SET turn_count=turn_count+1, updated_at=? "
                "WHERE tenant_id=? AND conv_id=?",
                (db.utcnow(), self.tenant_id, conv_id))
            # 第一句话当标题，列表里可读
            cur = db.query_one(
                "SELECT title FROM conversations WHERE tenant_id=? AND conv_id=?",
                (self.tenant_id, conv_id))
            if cur and not cur["title"]:
                db.execute(
                    "UPDATE conversations SET title=? WHERE tenant_id=? AND conv_id=?",
                    (content.strip()[:60], self.tenant_id, conv_id))
        else:
            db.execute(
                "UPDATE conversations SET updated_at=? WHERE tenant_id=? AND conv_id=?",
                (db.utcnow(), self.tenant_id, conv_id))
        return seq

    def recent_turns(self, conv_id: str, limit: int = 8) -> List[Dict[str, Any]]:
        rows = db.query(
            "SELECT seq, role, content, trace_id, cited_chunk_ids, created_at "
            "FROM turns WHERE tenant_id=? AND conv_id=? ORDER BY seq DESC LIMIT ?",
            (self.tenant_id, conv_id, limit))
        return [dict(r) for r in reversed(rows)]

    def turns_before(self, conv_id: str, seq: int, limit: int = 20
                     ) -> List[Dict[str, Any]]:
        rows = db.query(
            "SELECT seq, role, content FROM turns WHERE tenant_id=? AND conv_id=? "
            "AND seq < ? ORDER BY seq DESC LIMIT ?",
            (self.tenant_id, conv_id, seq, limit))
        return [dict(r) for r in reversed(rows)]

    def update_summary(self, conv_id: str, summary: str) -> None:
        db.execute(
            "UPDATE conversations SET summary=?, updated_at=? "
            "WHERE tenant_id=? AND conv_id=?",
            (summary[:4000], db.utcnow(), self.tenant_id, conv_id))

    def soft_delete(self, conv_id: str) -> None:
        db.execute(
            "UPDATE conversations SET deleted_at=?, updated_at=? "
            "WHERE tenant_id=? AND conv_id=?",
            (db.utcnow(), db.utcnow(), self.tenant_id, conv_id))

    # ---------------- 组装给 LLM 的上下文 ----------------
    def build_context(self, conv_id: str, history_turns: int = 5) -> Dict[str, Any]:
        conv = self.get(conv_id) or {}
        turns = self.recent_turns(conv_id, limit=max(1, history_turns) * 2)
        return {
            "conv": conv,
            "turns": turns,
            "summary": conv.get("summary") or "",
            "focus": self.focus(conv_id),
            "is_new": not turns,
        }

    def needs_summary(self, conv_id: str) -> bool:
        conv = self.get(conv_id) or {}
        return int(conv.get("turn_count") or 0) >= SUMMARY_TRIGGER_TURNS


def build_summary_input(turns: List[Dict[str, Any]]) -> str:
    lines = []
    for t in turns:
        who = "用户" if t["role"] == "user" else "助手"
        lines.append(f"{who}：{(t['content'] or '').strip()[:400]}")
    return "\n".join(lines)
