"""FTS 公共部分：命中结构与查询构造。

查询串的分词规则两个后端完全一致（都靠 jieba），差异只在"索引怎么存、
怎么打分"，所以分词逻辑放在这里，不在两个实现里各写一遍。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from src.ingest.chunker import tokenize_for_fts


@dataclass
class FtsHit:
    chunk_id: int
    score: float


def query_tokens(query: str, max_terms: int = 24) -> List[str]:
    """去重保序，限制词数（防长 query 把召回集打散）。"""
    seen, uniq = set(), []
    for t in tokenize_for_fts(query).split():
        if t and t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq[:max_terms]


def build_match(query: str, max_terms: int = 24) -> str:
    """FTS5 的 MATCH 表达式：每个词加双引号，OR 连接。"""
    tokens = query_tokens(query, max_terms)
    if not tokens:
        return ""
    return " OR ".join('"' + t.replace('"', "") + '"' for t in tokens)


def build_plain_query(query: str, max_terms: int = 24) -> str:
    """PG `plainto_tsquery('simple', ...)` 用：空格分隔即可，无需引号。"""
    return " ".join(query_tokens(query, max_terms))
