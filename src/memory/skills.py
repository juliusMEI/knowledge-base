"""方法卡（skill 类型记忆）：从"失败→修正"证据对里沉淀可复用做法。

与 stable.py 的每轮通用抽取（fact/pref/term/qa）不同，方法卡的证据来自
traces 表的负反馈信号：同一会话里一次负反馈之后跟随的正常轮次，构成
一组候选证据对。抽取由心跳定时任务驱动（见 heartbeat.py），不走对话
主流程——失败重试不该让用户等。

分工原则（与项目一致）：结构化判断（哪些 trace 构成证据对、checkpoint
推进与否）留在代码；语义判断（这算不算值得记的方法）交给模型。

checkpoint 语义：记录"已处理到的 trace 自增 id"。只在 LLM 成功跑完时
推进——LLM 不可用/失败时保留位置，恢复后重扫同一批（重扫无害：方法卡
走 upsert 同 key 去重）。宁可重试，不漏证据。
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from src.core import db, log
from src.core.settings_store import SettingsStore

logger = log.get("memory.skills")

#: 每次扫描最多处理的负反馈条数（一批最多也就几组证据对，控住 LLM 成本）
SCAN_BATCH = 20
#: 负反馈之后往前找"修正轮次"的窗口（同会话接下来的 N 条 trace）
RETRY_WINDOW = 5
#: 方法卡正文字段拼接的模板
_CARD_TMPL = "【方法】{title}\n适用：{applies_when}\n步骤：{method}\n验证：{validation}\n失效信号：{failure_signals}"

CHECKPOINT_KEY = "memory.skill_scan_checkpoint"


def find_retry_pairs(tenant_id: Optional[str] = None, *,
                     checkpoint: int = 0, limit: int = SCAN_BATCH,
                     window: int = RETRY_WINDOW
                     ) -> Tuple[List[Dict[str, Any]], int]:
    """扫描负反馈→修正证据对。返回 (证据对列表, 本批最大 trace 自增 id)。

    判定规则（纯代码，无语义判断）：
    * 起点：feedback=-1 且 id > checkpoint 的 traces（按 id 升序）；
    * 修正轮次：同 conv_id、id 更大的接下来 window 条里，第一条
      feedback 为空或 >=0 的 trace——用户没点踩就当"这次可以"；
    * 没有修正轮次的负反馈不构成证据对（用户放弃了，没东西可学），
      但它的 id 仍计入 checkpoint 推进范围。
    """
    negs = db.query(
        "SELECT id, trace_id, conv_id, raw_query, rewritten_query, feedback "
        "FROM traces WHERE tenant_id=? AND feedback=-1 AND id>? "
        "AND conv_id IS NOT NULL ORDER BY id LIMIT ?",
        (tenant_id or _default_tenant(), int(checkpoint), int(limit)))
    pairs: List[Dict[str, Any]] = []
    max_id = int(checkpoint)
    for neg in negs:
        max_id = max(max_id, int(neg["id"]))
        follow = db.query(
            "SELECT id, trace_id, raw_query, rewritten_query, feedback "
            "FROM traces WHERE tenant_id=? AND conv_id=? AND id>? "
            "ORDER BY id LIMIT ?",
            (tenant_id or _default_tenant(), neg["conv_id"], neg["id"],
             int(window)))
        retry = next((f for f in follow
                      if f["feedback"] is None or int(f["feedback"]) >= 0),
                     None)
        if retry is None:
            continue
        pairs.append({
            "pair_index": len(pairs),
            "conv_id": neg["conv_id"],
            "failed": {"trace_id": neg["trace_id"],
                       "query": neg["rewritten_query"] or neg["raw_query"]},
            "retry": {"trace_id": retry["trace_id"],
                      "query": retry["rewritten_query"] or retry["raw_query"]},
        })
    return pairs, max_id


def extract_skill_cards(pairs: List[Dict[str, Any]],
                        router: Any = None) -> Optional[List[Dict[str, Any]]]:
    """LLM 从证据对里抽方法卡。

    返回 None 表示"这轮没跑成"（LLM 未配置 / 调用失败），调用方不应推进
    checkpoint；返回列表（可为空）表示跑成了，语义判断结果是"没有值得
    记的方法"也是合法结果。
    """
    if not pairs:
        return []
    try:
        from src.llm import prompts
        from src.llm.router import ModelRouter
        r = router or ModelRouter.instance()
        cfg = r.config()
        if not cfg.ready():
            return None
        evidence = json.dumps(pairs, ensure_ascii=False)
        res = r.complete(
            [{"role": "system", "content": prompts.get("skill_extract")},
             {"role": "user",
              "content": f"证据对（JSON，failed 是负反馈轮，retry 是其后的修正轮）：\n{evidence}"}],
            scene="memory", temperature=0.0, max_tokens=800)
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
            title = str(item.get("title") or "").strip()
            applies = str(item.get("applies_when") or "").strip()
            method = item.get("method")
            if isinstance(method, list):
                method = "；".join(str(s).strip() for s in method if str(s).strip())
            else:
                method = str(method or "").strip()
            if not title or not method:
                continue
            try:
                conf = float(item.get("confidence", 0.6))
            except (TypeError, ValueError):
                conf = 0.6
            out.append({
                "title": title[:120],
                "applies_when": applies[:300],
                "method": method[:1200],
                "validation": str(item.get("validation") or "").strip()[:300],
                "failure_signals": str(item.get("failure_signals") or "").strip()[:300],
                "key": str(item.get("key") or title)[:120],
                "pair_index": _safe_int(item.get("pair_index"), 0),
                "confidence": max(0.0, min(1.0, conf)),
            })
        return out[:4]
    except Exception as exc:
        logger.warning("LLM 方法卡抽取失败（本轮不推进 checkpoint）: %s", exc)
        return None


def scan_skill_cards(tenant_id: Optional[str] = None,
                     router: Any = None) -> Dict[str, Any]:
    """心跳入口：扫一批证据对，抽方法卡写入记忆，推进 checkpoint。"""
    tenant = tenant_id or _default_tenant()
    store = SettingsStore(tenant)
    checkpoint = int(store.get(CHECKPOINT_KEY, 0) or 0)
    pairs, max_id = find_retry_pairs(tenant, checkpoint=checkpoint)
    if not pairs:
        if max_id > checkpoint:
            store.set(CHECKPOINT_KEY, max_id)
        return {"pairs": 0, "cards": 0, "checkpoint": max_id}

    cards = extract_skill_cards(pairs, router=router)
    if cards is None:
        # LLM 没跑成：保留位置，恢复后重扫（upsert 同 key 去重，重扫无害）
        return {"pairs": len(pairs), "cards": 0, "checkpoint": checkpoint,
                "deferred": True}

    from src.memory.stable import MemoryRepo
    repo = MemoryRepo(tenant)
    saved = 0
    for c in cards:
        content = _CARD_TMPL.format(
            title=c["title"], applies_when=c["applies_when"] or "见步骤",
            method=c["method"], validation=c["validation"] or "按步骤执行后验证结果",
            failure_signals=c["failure_signals"] or "步骤执行后问题依旧")
        try:
            # 证据链回该方法卡所属的负反馈 trace；conv_id 让方法卡
            # 同样享受跨会话重复升格（第 2 个独立会话来源→approved）
            idx = min(max(int(c.get("pair_index") or 0), 0), len(pairs) - 1)
            src = pairs[idx]
            repo.upsert(
                mem_type="skill", content=content, key=c["key"],
                confidence=c["confidence"],
                source_trace=src["failed"]["trace_id"],
                conv_id=src["conv_id"])
            saved += 1
        except Exception as exc:
            logger.warning("方法卡写入失败: %s", exc)

    if max_id > checkpoint:
        store.set(CHECKPOINT_KEY, max_id)
    if saved:
        logger.info("方法卡沉淀 %s 张（本批证据对 %s 组）", saved, len(pairs))
    return {"pairs": len(pairs), "cards": saved, "checkpoint": max_id}


def _default_tenant() -> str:
    from config import settings
    return settings.default_tenant


def _safe_int(v: Any, default: int) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default
