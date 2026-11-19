"""文本展示工具。

只做"给人看"的收敛，不改数据：数据库里的 heading_path 保持解析原样，
便于排查解析问题；展示层才截断。
"""
from __future__ import annotations

from typing import Optional


def short_heading(path: Optional[str], limit: int = 72,
                  seg_limit: int = 36) -> str:
    """压缩过长的章节路径。

    真实数据里存在 OCR 出来的整行当标题的情况
    （"JAVA.LANG.INCOMPATIBLECLASSCHANGEERROR: FOUND INTERFACE ORG.COMMON.XCONTENT.TO..."），
    直接展示会把引用行撑出卡片。按段做中段省略：保留头尾，丢掉中间噪音。
    """
    if not path:
        return ""
    segs = []
    for seg in str(path).split(" > "):
        seg = seg.strip()
        if len(seg) > seg_limit:
            seg = seg[: seg_limit // 2 - 2] + "…" + seg[-(seg_limit // 2 - 2):]
        segs.append(seg)
    out = " > ".join(s for s in segs if s)
    return out if len(out) <= limit else out[: limit - 1] + "…"


def strip_doc_title(title: Optional[str], path: Optional[str]) -> str:
    """去掉 heading_path 开头重复的文档标题。

    解析器给每个分块拼上 `文档标题 > H2 > H3`，展示时外面再套《标题》
    就成了"《X》 › X > Y"。
    """
    path = path or ""
    head = (title or "").strip()
    if head and path.startswith(head):
        rest = path[len(head):].lstrip(" >")
        return rest or path
    return path
