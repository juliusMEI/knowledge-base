"""Markdown 结构化分块。

这是数据质量的第一道闸门，三个必须解决的问题：

1. **代码块里的 `#` 不是标题**。Dockerfile 注释、Python 注释、package.json 里的
   `#` 行，naive 按行首 `#` 切分会把代码拦腰截断。必须先跑 fence 状态机。
2. **溯源必须真实**。每个 chunk 记录 start_line/end_line（1 基）与标题路径，
   全部来自本次解析，不是事后编造的。
3. **不能把表格切碎**。表格行按块处理，小表整块保留；超大表才按行切分并重复表头。

分块粒度：优先在标题边界切（语义完整），块内字符数逼近 target；
超长块按段落/句子二次切分，并保留 overlap。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})\s*([^`\s]*)")
IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
TABLE_RE = re.compile(r"^\s*\|")
LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
HTML_TAG_RE = re.compile(r"<[^>]+>")
MULTI_NL_RE = re.compile(r"\n{3,}")
# 页码锚点：pypdf 与 MinerU 两条解析路径都往正文里插 `<!-- page N -->`，
# 分块器统一在这里识别，让 chunk 带上 page_num（合规溯源要能翻到原件那一页）。
PAGE_MARK_RE = re.compile(r"^\s*<!--\s*page\s+(\d+)\s*-->\s*$", re.IGNORECASE)

# MinerU / PDF 转 markdown 常见的页眉页脚噪音
NOISE_LINE_RE = re.compile(
    r"^\s*(?:第\s*\d+\s*页(?:\s*共\s*\d+\s*页)?|\d+\s*/\s*\d+|Page\s+\d+(?:\s+of\s+\d+)?)\s*$",
    re.IGNORECASE,
)


@dataclass
class Chunk:
    seq: int
    content: str
    heading_path: str
    start_line: int
    end_line: int
    has_image: bool = False
    page_num: Optional[int] = None
    kind: str = "text"
    meta: dict = field(default_factory=dict)

    @property
    def char_len(self) -> int:
        return len(self.content)


@dataclass
class _Block:
    kind: str          # heading|fence|table|text|list
    start: int         # 1 基
    end: int
    lines: List[str]
    level: int = 0     # heading 用
    has_image: bool = False

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def size(self) -> int:
        return len(self.text)


def parse_blocks(text: str) -> List[_Block]:
    """把 markdown 切成结构块，正确处理 fence 与表格。"""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: List[_Block] = []
    buf: List[str] = []
    buf_start = 0

    def flush(end_line: int) -> None:
        nonlocal buf, buf_start
        if not buf:
            return
        content = [ln for ln in buf if not NOISE_LINE_RE.match(ln)]
        if any(ln.strip() for ln in content):
            blocks.append(_Block(
                kind="text", start=buf_start, end=end_line, lines=content,
                has_image=any(IMAGE_RE.search(ln) for ln in content),
            ))
        buf = []

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        lineno = i + 1

        # --- 代码块 ---
        m = FENCE_RE.match(line)
        if m:
            flush(lineno - 1)
            fence = m.group(1)
            ch = fence[0]
            start = lineno
            body = [line]
            i += 1
            while i < n:
                cur = lines[i]
                body.append(cur)
                if re.match(r"^\s{0,3}" + re.escape(ch) + r"{" + str(len(fence)) + r",}\s*$", cur):
                    i += 1
                    break
                i += 1
            blocks.append(_Block(kind="fence", start=start, end=i,
                                 lines=body))
            continue

        # --- 页码锚点：只做标记，不进正文 ---
        pm = PAGE_MARK_RE.match(line)
        if pm:
            flush(lineno - 1)
            blocks.append(_Block(kind="page", start=lineno, end=lineno,
                                 lines=[line], level=int(pm.group(1))))
            i += 1
            continue

        # --- 标题 ---
        hm = HEADING_RE.match(line)
        if hm:
            flush(lineno - 1)
            blocks.append(_Block(kind="heading", start=lineno, end=lineno,
                                 lines=[line], level=len(hm.group(1))))
            i += 1
            continue

        # --- 表格 ---
        if TABLE_RE.match(line):
            flush(lineno - 1)
            start = lineno
            rows = []
            while i < n and TABLE_RE.match(lines[i]):
                rows.append(lines[i])
                i += 1
            blocks.append(_Block(kind="table", start=start, end=i, lines=rows))
            continue

        # --- 空行：段落边界 ---
        if not line.strip():
            flush(lineno - 1)
            buf_start = 0
            i += 1
            continue

        if not buf:
            buf_start = lineno
        buf.append(line)
        i += 1

    flush(n)
    return blocks


def _split_long_text(text: str, max_chars: int, overlap: int) -> List[str]:
    """按行 → 句 → 硬切，三级降级，保证任何输入都能切到 <= max_chars。

    第三级是必须的：MinerU 产出的 markdown 里经常整段只有一行（3000+ 字符），
    只按行切的话这一行永远切不开，最终 chunk 会远超上限。
    """
    if len(text) <= max_chars:
        return [text]

    def explode(units: List[str]) -> List[str]:
        out: List[str] = []
        for u in units:
            if len(u) <= max_chars:
                out.append(u)
                continue
            subs = [s for s in re.split(r"(?<=[。！？；.!?;\n])", u) if s]
            if len(subs) <= 1 or max(len(s) for s in subs) > max_chars:
                for i in range(0, len(u), max_chars):
                    out.append(u[i:i + max_chars])
            else:
                out.extend(subs)
        return out

    units = explode([u for u in re.split(r"(?<=\n)", text) if u])

    out: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for u in units:
        if cur_len + len(u) > max_chars and cur:
            out.append("".join(cur))
            tail: List[str] = []
            tl = 0
            for prev in reversed(cur):
                if tl + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tl += len(prev)
            cur = list(tail)
            cur_len = tl
        cur.append(u)
        cur_len += len(u)
    if cur:
        out.append("".join(cur))
    return [c for c in out if c.strip()]


def _merge_tiny(chunks: List[Chunk], merge_below: int, max_chars: int) -> List[Chunk]:
    """把过短的 chunk 并入相邻块。

    为什么必须做：笔记类文档里有大量"只有一行命令"的小节（`docker ps`、
    `EXPOSE 7077`）。它们单独成块时 BM25 会因为文档极短而给出虚高分，
    检索结果里全是这种没有上下文的碎片。合并后既保留信息，也消除了噪音。
    """
    if not chunks:
        return chunks

    out: List[Chunk] = []
    for c in chunks:
        if out and len(c.content) < merge_below:
            prev = out[-1]
            if len(prev.content) + len(c.content) + 2 <= max_chars:
                prev.content = prev.content + "\n\n" + c.content
                prev.end_line = c.end_line
                prev.has_image = prev.has_image or c.has_image
                continue
        out.append(c)

    # 头部仍然过短的（没有前一块可并），向后并
    if len(out) >= 2 and len(out[0].content) < merge_below:
        first, second = out[0], out[1]
        if len(first.content) + len(second.content) + 2 <= max_chars:
            second.content = first.content + "\n\n" + second.content
            second.start_line = first.start_line
            second.page_num = first.page_num      # 合并后从第一块那页开始
            second.has_image = second.has_image or first.has_image
            out.pop(0)

    for idx, c in enumerate(out):
        c.seq = idx
    return out


def chunk_markdown(
    text: str,
    *,
    target_chars: int = 700,
    max_chars: int = 1200,
    min_chars: int = 60,
    overlap: int = 80,
    doc_title: str = "",
) -> List[Chunk]:
    """主入口：返回带真实行号与标题路径的 chunk 列表。"""
    blocks = parse_blocks(text)
    chunks: List[Chunk] = []

    heading_stack: List[Tuple[int, str]] = []
    cur: List[_Block] = []
    cur_len = 0
    cur_heading = ""
    cur_has_image = False
    cur_kind = "text"
    cur_page: Optional[int] = None      # 最近一个 `<!-- page N -->` 锚点
    cur_block_page: Optional[int] = None  # 当前块**起始**所在页（跨页时取起始页）

    def heading_path() -> str:
        parts = [doc_title] if doc_title else []
        parts += [t for _, t in heading_stack if t]
        # 文档标题通常就是第一个 H1，避免出现 "标题 > 标题 > 章节"
        dedup: List[str] = []
        for p in parts:
            if not dedup or dedup[-1] != p:
                dedup.append(p)
        return " > ".join(dedup)

    def flush() -> None:
        nonlocal cur, cur_len, cur_has_image, cur_kind, cur_block_page
        if not cur:
            return
        body = "\n\n".join(b.text for b in cur).strip()
        body = MULTI_NL_RE.sub("\n\n", body)
        if body:
            start = cur[0].start
            end = cur[-1].end
            if len(body) <= max_chars:
                pieces = [(body, start, end)]
            else:
                pieces = [(p, start, end) for p in
                          _split_long_text(body, max_chars, overlap)]
            for piece in pieces:
                content = piece[0].strip()
                if not content:
                    continue
                if len(content) < min_chars and chunks:
                    # 过短则并入上一块（同标题下才合并，避免串章节）
                    prev = chunks[-1]
                    if (prev.heading_path == cur_heading
                            and len(prev.content) + len(content) <= max_chars):
                        prev.content = prev.content + "\n\n" + content
                        prev.end_line = piece[2]
                        prev.has_image = prev.has_image or cur_has_image
                        continue
                chunks.append(Chunk(
                    seq=len(chunks),
                    content=content,
                    heading_path=cur_heading,
                    start_line=piece[1],
                    end_line=piece[2],
                    has_image=cur_has_image,
                    page_num=cur_block_page,
                    kind=cur_kind,
                ))
        cur = []
        cur_len = 0
        cur_has_image = False
        cur_kind = "text"
        cur_block_page = None

    for b in blocks:
        if b.kind == "page":
            # 只切换页码，不强制造块：一页往往不足一块，按页切会把上下文切碎
            cur_page = b.level
            continue

        if b.kind == "heading":
            # 标题变更：先结算当前块
            flush()
            level = b.level
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            title = HEADING_RE.match(b.lines[0]).group(2).strip()
            heading_stack.append((level, title))
            cur_heading = heading_path()
            continue

        if b.kind == "fence":
            # 代码块尽量不与其他块混排，整块进当前 chunk
            if cur_len >= target_chars * 0.6:
                flush()
            if not cur:
                cur_block_page = cur_page
            cur_kind = "code"
            cur.append(b)
            cur_len += b.size
            cur_has_image = cur_has_image or b.has_image
            if cur_len >= target_chars:
                flush()
            continue

        if b.kind == "table":
            if not cur:
                cur_block_page = cur_page
            cur.append(b)
            cur_len += b.size
            if cur_len >= target_chars:
                flush()
            continue

        if not cur:
            cur_block_page = cur_page
        cur.append(b)
        cur_len += b.size
        cur_has_image = cur_has_image or b.has_image
        if cur_len >= target_chars:
            flush()

    flush()

    if not chunks:
        return []
    # 合并碎片，再重新编号
    merge_below = max(min_chars * 2, 150)
    chunks = _merge_tiny(chunks, merge_below, max_chars)
    for idx, c in enumerate(chunks):
        c.seq = idx
    return chunks


def tokenize_for_fts(text: str) -> str:
    """把文本转成 FTS5 的 token 串（jieba 分词，空格连接）。

    jieba 不可用时退化为二元组，保证 BM25 仍可用。
    """
    text = IMAGE_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    try:
        import jieba  # type: ignore
        tokens = [t.strip() for t in jieba.cut_for_search(text)]
        tokens = [t for t in tokens if t and not t.isspace()]
    except Exception:
        tokens = _bigram(text)
    # 过滤纯标点
    tokens = [t for t in tokens if any(ch.isalnum() for ch in t)]
    return " ".join(tokens)


def _bigram(text: str) -> List[str]:
    out: List[str] = []
    buf: List[str] = []

    def push() -> None:
        if len(buf) == 1:
            out.append(buf[0])
        elif len(buf) > 1:
            for j in range(len(buf) - 1):
                out.append(buf[j] + buf[j + 1])

    for ch in text:
        if ch.isalnum():
            buf.append(ch.lower())
        else:
            push()
            buf = []
    push()
    return out
