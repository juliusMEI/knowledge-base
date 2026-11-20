"""稳定记忆：跨会话长期有效的事实/偏好/术语/问答。

设计原则（都是踩过坑才有的）：

1. **宁可少记，不可记错**。错记忆会被注入每一次后续问答，而且用户很难
   发现"从哪一天开始答错"。所以默认 `pending`，只有高置信度才自动放行。
2. **写入必须去重**。同一件事每天记一遍，注入时会把上下文挤满，而且
   相互矛盾的旧条目会和新的打架。同 type + key_norm 一律合并。
3. **可撤回**。`review_status='rejected'` 的条目不参与检索，但保留记录
   （否则同一句话会被反复抽取、反复打扰用户审核）。
4. **会衰减**。90 天没被用过的记忆，置信度乘 0.9；跌破 0.3 变 `stale`
   并退出检索。人的记忆会淡，系统的也应该——否则三年后还在用
   "当时用的是 JDK 8"回答"现在用什么版本"。
5. **跨会话重复可升格**。pending 记忆出现第 2 个独立会话来源时自动转
   approved（`memory.promote_on_repeat` 可关）——同一个偏好在不同会话
   独立出现，本身就是可信度证据。计数只认 conv_id 维度，同会话反复
   抽取不算；被否决的条目不因此复活。
6. **方法卡（skill）按场景召回**。skill 类型存结构化方法卡文本（见
   skills.py），relevant() 要求与问题有词面重合才注入——方法卡不常驻
   上下文，避免挤占资料预算。
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config import settings
from src.core import db, log
from src.core.repo import Repo, new_id

logger = log.get("memory.stable")

VALID_TYPES = {"fact", "pref", "term", "qa", "skill"}
VALID_STATUS = {"pending", "approved", "rejected", "stale"}

# 明确表达"请记住"的句式：这类给高置信度
_EXPLICIT = re.compile(
    r"(记住|记一下|请记得|以后都|以后请|下次都|不要再|统一用|统一使用|"
    r"我们的约定|按这个来|keep in mind|remember)", re.I)
# 自我陈述：给中置信度，进人工审核
_SELF = re.compile(r"(我是|我在|我做|我的|我们(用|是|在)|我习惯|我一般)")


def normalize_key(text: str, key: str = "") -> str:
    """归一化去重键：去掉标点/空白/大小写差异，只留语义骨架。"""
    base = (key or text or "").strip()
    base = base.lower()
    base = re.sub(r"[\s\u3000]+", "", base)
    base = re.sub(r"[，。、；：！？,.;:!?\"'`（）()\[\]【】《》<>~\-—_/\\|]+", "", base)
    return base[:120]


# 证据列表封顶：够追溯即可，不陪跑长尾
_EVIDENCE_CAP = 30


def _merge_evidence(existing_json: Optional[str], conv_id: str,
                    trace_id: str) -> Tuple[Optional[str], int]:
    """把本次来源并进证据列表。返回 (新 evidence_json, source_count 增量)。

    计数规则（宁紧勿松）：
    * conv_id 为空（脚本调用、无会话上下文）→ 不计数；
    * conv_id 已在证据里（同一会话重复抽取）→ 不计数；
    * 证据列表原本为空（新条目创建时没记会话，或老库迁移行）→ 首次出现
      的会话**不计数**——它可能就是当初的来源，没有证据就不猜；
    * 其余情况 +1。
    """
    if not conv_id:
        return existing_json, 0
    try:
        ev = json.loads(existing_json) if existing_json else []
        if not isinstance(ev, list):
            ev = []
    except (json.JSONDecodeError, TypeError):
        ev = []
    if any(isinstance(e, dict) and e.get("conv_id") == conv_id for e in ev):
        return existing_json, 0
    increment = 1 if ev else 0
    ev.append({"conv_id": conv_id, "trace_id": trace_id or ""})
    if len(ev) > _EVIDENCE_CAP:
        ev = ev[-_EVIDENCE_CAP:]
    return json.dumps(ev, ensure_ascii=False), increment


class MemoryRepo(Repo):
    table = "memories"

    # ---------------- 写 ----------------
    def upsert(self, *, mem_type: str, content: str, key: str = "",
               confidence: float = 0.6, kb_scope: str = "",
               source_trace: str = "", conv_id: str = "",
               review_status: Optional[str] = None,
               auto_threshold: Optional[float] = None) -> Dict[str, Any]:
        """写入一条记忆。同 type + key_norm 存在时合并，不新增。

        跨会话重复升格：合并时按**独立会话来源**计数（conv_id 维度），
        pending 条目出现第 2 个独立来源时自动升格 approved——对应
        "同一个偏好/事实在多个会话独立出现"这条升格通道。被否决的条目
        不会因此复活，升格开关可配（memory.promote_on_repeat）。
        """
        if mem_type not in VALID_TYPES:
            raise ValueError(f"非法记忆类型: {mem_type}")
        content = (content or "").strip()
        if not content:
            raise ValueError("记忆内容为空")
        key_norm = normalize_key(content, key)
        conf = max(0.0, min(1.0, float(confidence)))

        if review_status is None:
            threshold = (auto_threshold if auto_threshold is not None
                         else float(self._setting("memory.auto_approve_threshold",
                                                  0.85)))
            review_status = "approved" if conf >= threshold else "pending"
        if review_status not in VALID_STATUS:
            review_status = "pending"

        existing = self._find_by_key(mem_type, key_norm)
        now = db.utcnow()
        if existing:
            # 合并：保留更高的置信度；内容更长/更新的覆盖旧的
            new_conf = max(float(existing["confidence"]), conf)
            new_content = content if len(content) >= len(existing["content"]) \
                else existing["content"]
            # 已被人否决的条目不要被自动复活
            status = existing["review_status"]
            if status == "rejected":
                status = "rejected"
            elif status == "stale":
                status = review_status
            elif review_status == "approved" and status == "pending":
                status = "approved"
            # 跨会话重复升格：独立会话来源 ≥2 的 pending 自动放行
            evidence_json, inc = _merge_evidence(
                existing.get("evidence_json"), conv_id, source_trace)
            source_count = int(existing.get("source_count") or 1) + inc
            if (status == "pending" and source_count >= 2
                    and bool(self._setting("memory.promote_on_repeat", True))):
                status = "approved"
                new_conf = min(round(new_conf + 0.15, 4), 0.95)
                logger.info("记忆跨会话重复升格 mem=%s 来源数=%s",
                            existing.get("mem_id"), source_count)
            db.execute(
                "UPDATE memories SET content=?, confidence=?, review_status=?, "
                "source_count=?, evidence_json=?, "
                "use_count=use_count+1, updated_at=? WHERE id=?",
                (new_content, new_conf, status, source_count, evidence_json,
                 now, existing["id"]))
            return self.get(existing["mem_id"]) or {}

        mem_id = new_id("m_")
        evidence_json = json.dumps(
            [{"conv_id": conv_id, "trace_id": source_trace or ""}],
            ensure_ascii=False) if conv_id else None
        db.execute(
            "INSERT INTO memories (tenant_id, mem_id, mem_type, content, key_norm, "
            "kb_scope, confidence, review_status, source_trace, source_count, "
            "evidence_json, use_count, last_used_at, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (self.tenant_id, mem_id, mem_type, content, key_norm, kb_scope,
             conf, review_status, source_trace or None, 1, evidence_json,
             1, now, now, now))
        return self.get(mem_id) or {}

    def _find_by_key(self, mem_type: str, key_norm: str) -> Optional[Dict[str, Any]]:
        row = db.query_one(
            "SELECT * FROM memories WHERE tenant_id=? AND mem_type=? AND key_norm=? "
            "AND deleted_at IS NULL ORDER BY id DESC LIMIT 1",
            (self.tenant_id, mem_type, key_norm))
        return dict(row) if row else None

    def review(self, mem_id: str, action: str) -> Dict[str, Any]:
        status = {"approve": "approved", "reject": "rejected",
                  "stale": "stale", "pending": "pending"}.get(action)
        if not status:
            raise ValueError(f"未知审核动作: {action}")
        db.execute(
            "UPDATE memories SET review_status=?, updated_at=? "
            "WHERE tenant_id=? AND mem_id=?",
            (status, db.utcnow(), self.tenant_id, mem_id))
        return self.get(mem_id) or {}

    def delete(self, mem_id: str) -> None:
        db.execute(
            "UPDATE memories SET deleted_at=?, updated_at=? "
            "WHERE tenant_id=? AND mem_id=?",
            (db.utcnow(), db.utcnow(), self.tenant_id, mem_id))

    def mark_used(self, mem_ids: Sequence[str]) -> None:
        if not mem_ids:
            return
        now = db.utcnow()
        for mid in mem_ids:
            db.execute(
                "UPDATE memories SET use_count=use_count+1, last_used_at=? "
                "WHERE tenant_id=? AND mem_id=?", (now, self.tenant_id, mid))

    # ---------------- 读 ----------------
    def get(self, mem_id: str) -> Optional[Dict[str, Any]]:
        row = db.query_one(
            "SELECT * FROM memories WHERE tenant_id=? AND mem_id=? "
            "AND deleted_at IS NULL", (self.tenant_id, mem_id))
        return dict(row) if row else None

    def list(self, *, status: Optional[str] = None, mem_type: Optional[str] = None,
             limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        sql = ("SELECT * FROM memories WHERE tenant_id=? AND deleted_at IS NULL")
        params: List[Any] = [self.tenant_id]
        if status:
            sql += " AND review_status=?"
            params.append(status)
        if mem_type:
            sql += " AND mem_type=?"
            params.append(mem_type)
        sql += " ORDER BY updated_at DESC LIMIT ? OFFSET ?"
        params += [limit, offset]
        return [dict(r) for r in db.query(sql, params)]

    def counts(self) -> Dict[str, int]:
        rows = db.query(
            "SELECT review_status, count(*) n FROM memories "
            "WHERE tenant_id=? AND deleted_at IS NULL GROUP BY review_status",
            (self.tenant_id,))
        out = {k: 0 for k in VALID_STATUS}
        for r in rows:
            out[r["review_status"]] = int(r["n"])
        out["total"] = sum(v for k, v in out.items() if k != "total")
        return out

    # ---------------- 检索注入 ----------------
    def relevant(self, query: str, kb_scope: Sequence[str] = (),
                 limit: int = 6) -> List[Dict[str, Any]]:
        """给当前问题挑要注入的记忆。

        只取 `approved`——这是"宁可少记"的落地：pending 必须人工确认过才能
        影响回答。排序 = 词面重合 + 置信度 + 使用频次，简单但可解释。
        """
        rows = db.query(
            "SELECT mem_id, mem_type, content, kb_scope, confidence, use_count, "
            "last_used_at, updated_at FROM memories "
            "WHERE tenant_id=? AND review_status='approved' AND deleted_at IS NULL "
            "ORDER BY updated_at DESC LIMIT 200", (self.tenant_id,))
        if not rows:
            return []
        q_terms = _terms(query)
        kb_set = set(kb_scope)
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for r in rows:
            scope = [x for x in (r["kb_scope"] or "").split(",") if x]
            if scope and kb_set and not (set(scope) & kb_set):
                continue
            body = r["content"]
            overlap = len(q_terms & _terms(body))
            score = overlap * 1.0 + float(r["confidence"]) * 0.6 \
                + min(int(r["use_count"] or 0), 10) * 0.02
            # 偏好类与问题无关时也不该常驻上下文
            # （skill 方法卡同理：按适用场景匹配，不常驻、不硬塞）
            if overlap == 0 and r["mem_type"] in ("fact", "qa", "skill"):
                continue
            scored.append((score, dict(r)))
        scored.sort(key=lambda x: -x[0])
        picked = [d for _, d in scored[:limit]]
        self.mark_used([d["mem_id"] for d in picked])
        return picked

    # ---------------- 衰减 ----------------
    def decay(self, days: Optional[int] = None) -> Dict[str, int]:
        days = int(days if days is not None else
                   self._setting("memory.decay_days", 90))
        cutoff = f"-{days} day"
        rows = db.query(
            "SELECT mem_id, confidence, review_status FROM memories "
            "WHERE tenant_id=? AND deleted_at IS NULL "
            "AND review_status IN ('approved','pending') "
            "AND coalesce(last_used_at, updated_at) < datetime('now', ?)",
            (self.tenant_id, cutoff))
        decayed = staled = 0
        for r in rows:
            conf = round(float(r["confidence"]) * 0.9, 4)
            status = r["review_status"]
            if conf < 0.3:
                status = "stale"
                staled += 1
            db.execute(
                "UPDATE memories SET confidence=?, review_status=?, updated_at=? "
                "WHERE tenant_id=? AND mem_id=?",
                (conf, status, db.utcnow(), self.tenant_id, r["mem_id"]))
            decayed += 1
        if decayed:
            logger.info("记忆衰减：%s 条，其中 %s 条转 stale", decayed, staled)
        return {"scanned": len(rows), "decayed": decayed, "staled": staled}

    def _setting(self, key: str, default: Any) -> Any:
        try:
            from src.core.settings_store import SettingsStore
            return SettingsStore(self.tenant_id).get(key, default)
        except Exception:
            return default


# =====================================================================
# 抽取：规则优先，LLM 兜底
# =====================================================================
def _terms(text: str) -> set:
    text = (text or "").lower()
    words = set(re.findall(r"[a-z][a-z0-9_.\-]{1,30}", text))
    cjk = "".join(re.findall(r"[\u4e00-\u9fff]+", text))
    # 中文用二元组做粗糙匹配：不需要分词依赖，召回够用
    words |= {cjk[i:i + 2] for i in range(max(0, len(cjk) - 1))}
    return words


def extract_by_rules(question: str, answer: str = "") -> List[Dict[str, Any]]:
    """不依赖 LLM 的抽取。

    为什么保留这条路径：没有配置 LLM 时记忆功能不能是"完全不可用"。
    规则只能抓到显式表达（"记住…""以后都…"），准确率高、召回率低，
    这对记忆系统是**正确的取舍**——漏记只是少一点帮助，错记会持续污染。
    """
    q = (question or "").strip()
    if not q:
        return []
    out: List[Dict[str, Any]] = []

    # 显式指令：整句就是记忆内容
    if _EXPLICIT.search(q) and len(q) <= 200:
        body = re.sub(r"^(请)?(记住|记一下|请记得)[：:，,\s]*", "", q).strip()
        if len(body) >= 4:
            out.append({"type": "pref", "content": body, "key": body,
                        "confidence": 0.9})
            return out

    # 自我陈述："我在做 Java 后端" / "我们用的是 MySQL 8"
    if _SELF.search(q) and 6 <= len(q) <= 120 and not q.endswith("?"):
        out.append({"type": "fact", "content": q, "key": q, "confidence": 0.62})

    return out


def extract_by_llm(question: str, answer: str, router=None
                   ) -> List[Dict[str, Any]]:
    """LLM 抽取。任何异常都返回空列表——记忆是增强项，不能拖垮主流程。"""
    try:
        from src.llm import prompts
        from src.llm.router import ModelRouter
        r = router or ModelRouter.instance()
        cfg = r.config()
        if not cfg.ready():
            return []
        res = r.complete(
            [{"role": "system", "content": prompts.get("memory_extract")},
             {"role": "user",
              "content": f"用户问题：{question}\n\n助手回答：{(answer or '')[:1500]}"}],
            scene="memory", temperature=0.0, max_tokens=400)
        text = (res.text or "").strip()
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
        m = re.search(r"\[.*\]", text, re.S)
        if not m:
            return []
        data = json.loads(m.group(0))
        out = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            t = str(item.get("type") or "").strip()
            c = str(item.get("content") or "").strip()
            if t in VALID_TYPES and 4 <= len(c) <= 300:
                try:
                    conf = float(item.get("confidence", 0.6))
                except (TypeError, ValueError):
                    conf = 0.6
                out.append({"type": t, "content": c,
                            "key": str(item.get("key") or c),
                            "confidence": max(0.0, min(1.0, conf))})
        return out[:6]
    except Exception as exc:
        logger.warning("LLM 记忆抽取失败（忽略）: %s", exc)
        return []


def consolidate(question: str, answer: str, *, kb_scope: str = "",
                source_trace: str = "", conv_id: str = "", use_llm: bool = True,
                tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """一次问答结束后巩固记忆。返回实际写入/合并的条目。

    conv_id 用于跨会话重复升格：同一条记忆在 ≥2 个独立会话被抽出时，
    pending 自动转 approved。
    """
    from src.core.settings_store import SettingsStore
    store = SettingsStore(tenant_id)
    if not bool(store.get("memory.enabled", True)):
        return []
    cands = extract_by_rules(question, answer)
    if use_llm and bool(store.get("memory.extract_enabled", True)):
        seen = {c["content"] for c in cands}
        for c in extract_by_llm(question, answer):
            if c["content"] not in seen:
                cands.append(c)
                seen.add(c["content"])
    if not cands:
        return []
    repo = MemoryRepo(tenant_id)
    saved = []
    for c in cands:
        try:
            saved.append(repo.upsert(
                mem_type=c["type"], content=c["content"], key=c.get("key", ""),
                confidence=c["confidence"], kb_scope=kb_scope,
                source_trace=source_trace, conv_id=conv_id))
        except Exception as exc:
            logger.warning("记忆写入失败: %s", exc)
    if saved:
        logger.info("巩固记忆 %s 条（问题：%s）", len(saved), question[:40])
    return saved
