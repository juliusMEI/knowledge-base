"""文档入库流水线：解析 → 分块 → 落库 → 编码 → 索引。

设计要点：
* **幂等**：以 content_hash 去重，同一文件重复上传不会产生重复 chunk。
* **可回滚**：任何一步失败都把文档标记为 error 并写 error_msg，不会留下
  "有 chunk 但没向量" 的半成品被检索到（chunk 的 deleted_at 会回填）。
* **真实溯源**：chunk 的 heading_path / start_line / end_line 全部来自本次解析；
  图片引用逐条落 images 表（status=remote，点开才懒缓存）。
* **删除即释放**：删除文档 → 软删文档 + 硬删 chunk 行 + 从 faiss/ FTS 摘除 + 原文移到
  _archive。faiss 用 remove_ids，不做全库重建。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import settings
from src.core import ctx, db, log
from src.core.errors import InvalidArgument, NotFound
from src.core.repo import ChunkRepo, DocRepo, KBRepo
from src.index import fts as fts_mod
from src.index.embedder import Embedder
from src.index.manager import IndexManager
from src.ingest.chunker import IMAGE_RE, chunk_markdown

logger = log.get("ingest")

SUPPORTED = {".md": "md", ".markdown": "md", ".txt": "txt", ".json": "json",
             ".pdf": "pdf"}

_H1_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


def clean_title(filename_stem: str) -> str:
    """把机器文件名整理成人能读的标题。"""
    t = filename_stem
    t = re.sub(r"^(MinerU[_-]?markdown[_-]?|mineru[_-]?)", "", t)
    t = re.sub(r"[_]+", " ", t)
    t = re.sub(r"\s{2,}", " ", t).strip(" -_")
    return t or filename_stem


def pick_title(text: str, fallback: str) -> str:
    """选文档标题。

    只在**开头**找 H1：这份笔记的正文中间有 `# 多线程下生成随机值` 这样的
    章节标题，如果在全文里找 H1，会把某个小节名当成整篇文档的标题，
    连带所有 chunk 的 heading_path 都被污染。
    """
    head = "\n".join([ln for ln in text.split("\n")[:20] if ln.strip()][:5])
    m = _H1_RE.search(head)
    if m:
        t = m.group(1).strip().strip("#").strip()
        if 0 < len(t) <= 120:
            return t
    return clean_title(fallback)


# ---------------------------------------------------------------------
# 进度
# ---------------------------------------------------------------------
def fmt_duration(sec: Optional[float]) -> str:
    """把秒数说成人话。空值/负数返回空串，调用方直接拼进文案里。"""
    if sec is None or sec < 0:
        return ""
    sec = int(sec)
    if sec < 60:
        return f"{sec} 秒"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{m} 分 {s:02d} 秒"
    h, m = divmod(m, 60)
    return f"{h} 小时 {m:02d} 分"


class Progress:
    """把"某个阶段的局部进度"换算成整条入库链路的百分比。

    为什么需要它：解析（几十秒到几分钟）和编码（每块 0.1 秒）是两个完全
    不同的时间尺度，上游只知道自己那一段的完成度。这里统一映射到 0~100，
    并顺便算出"还剩多久"—— 剩余时间必须用**实测速率**推，静态估算在
    大小文件之间会差一个数量级。

    回调签名 `emit(percent:int, message:str)`，由上层决定怎么落地
    （写 jobs 表 / 打日志 / 丢弃）。任何回调异常都不允许影响入库。
    """

    #: stage -> (百分比下界, 上界)。PDF 的解析最重（云端几分钟），编码次之。
    _BANDS_PDF = {"start": (0, 3), "parse": (3, 65), "chunk": (65, 70),
                  "embed": (70, 97), "done": (97, 100)}
    #: md/txt 解析是读文件，毫秒级。按 PDF 的权重会让进度条从 3% 直接蹦到
    #: 65%，然后卡在编码段慢慢爬——看着像"一下子跳到 70% 就不动了"。
    _BANDS_TEXT = {"start": (0, 3), "parse": (3, 12), "chunk": (12, 16),
                   "embed": (16, 97), "done": (97, 100)}

    def __init__(self, emit=None, bands: Optional[dict] = None) -> None:
        self.emit = emit
        self._bands = bands or self._BANDS_PDF
        self.t0 = time.time()
        self._stage_t0 = self.t0
        self._last_pct = -1

    def tune(self, source_type: str) -> None:
        """按文件类型换权重（同一份 Progress 只调一次，在知道类型之后）。"""
        self._bands = (self._BANDS_PDF if source_type == "pdf"
                       else self._BANDS_TEXT)
        self._last_pct = -1
        self._stage_t0 = time.time()

    def enter(self, stage: str) -> None:
        self._stage_t0 = time.time()

    def stage(self, stage: str, fraction: Optional[float] = None,
              message: str = "") -> None:
        """`fraction=None` 表示"进入该阶段但不知道进度"。"""
        lo, hi = self._bands.get(stage, (0, 100))
        if fraction is None:
            pct = lo
        else:
            f = min(1.0, max(0.0, float(fraction)))
            pct = int(round(lo + (hi - lo) * f))
        # 百分比只增不减：多通道回落（批次失败转 Agent）会让局部进度倒退，
        # 用户看到进度条倒着走会以为出错了。
        pct = max(pct, self._last_pct, lo)
        if pct == self._last_pct and not message:
            return
        self._last_pct = pct
        if self.emit:
            try:
                self.emit(pct, message)
            except Exception:       # 上报失败不能中断入库
                logger.debug("进度上报异常（忽略）", exc_info=True)

    def eta(self, done: float, total: float) -> Optional[float]:
        """按本阶段实测速率推算剩余秒数。样本太少（<2 个）时返回 None。"""
        if not total or not done or done < 1:
            return None
        elapsed = time.time() - self._stage_t0
        if elapsed < 0.5:
            return None
        rate = elapsed / done
        return max(0.0, rate * (total - done))


def as_progress(p) -> Optional[Progress]:
    """把"回调函数"和"Progress 对象"统一成后者。

    web 层拿到的是 `JobRunner.reporter()` 返回的 `emit(pct, msg)` 函数，
    而 pipeline 内部需要一个能自己算阶段百分比的 Progress。允许两种形态，
    调用方就不用知道内部结构；None 原样返回，保持"没有进度就不上报"的语义。
    """
    if p is None or isinstance(p, Progress):
        return p
    return Progress(emit=p)


# ---------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_filename(name: str) -> str:
    name = os.path.basename(name.replace("\\", "/"))
    name = re.sub(r'[<>:"|?*\x00-\x1f]', "_", name).strip() or "untitled"
    return name[:180]


def extract_text(path: Path, source_type: str, kb_id: str = "",
                 progress: Optional["Progress"] = None) -> Tuple[str, dict]:
    """解析源文件为纯文本。返回 (text, meta)。

    `kb_id` 只用于 PDF 走 MinerU 时把转换结果落到 `converted/`（溯源要用它）。
    `progress` 只在 PDF 上有意义：md/txt 是本地读文件，毫秒级。
    """
    if source_type in ("md", "txt"):
        text = path.read_text(encoding="utf-8", errors="replace")
        return text, {"parser": "text"}
    if source_type == "json":
        data = json.loads(path.read_text(encoding="utf-8"))
        chunks = data.get("chunks") if isinstance(data, dict) else data
        if not isinstance(chunks, list):
            raise InvalidArgument("JSON 需为 chunks 数组或包含 chunks 字段")
        parts = []
        for c in chunks:
            if isinstance(c, dict):
                v = c.get("chunk_content") or c.get("content") or ""
            else:
                v = str(c)
            if isinstance(v, str) and v.strip():
                parts.append(v.strip())
        return "\n\n".join(parts), {"parser": "legacy-json",
                                    "raw_chunks": len(chunks)}
    if source_type == "pdf":
        return _extract_pdf(path, kb_id, progress)
    raise InvalidArgument(f"不支持的文件类型: {source_type}")


def _pdf_via_pypdf(path: Path) -> Tuple[str, dict]:
    """本地直读文本层。快，但拿不到标题层级、表格结构和阅读顺序。"""
    try:
        from pypdf import PdfReader  # type: ignore
    except Exception as exc:
        raise InvalidArgument(
            "PDF 解析需要 pypdf，请先 pip install pypdf；"
            "或设 KB_PDF_PARSER=mineru 走云端解析（大文件还需 KB_MINERU_TOKEN）"
        ) from exc
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, 1):
        pages.append(f"\n\n<!-- page {i} -->\n\n" + (page.extract_text() or ""))
    return "".join(pages), {"parser": "pypdf", "pages": len(reader.pages)}


def _short_hash(path: Path) -> str:
    """转换稿文件名加内容指纹。

    只用文件名做转换稿名会撞车：两个不同目录都叫「笔记.pdf」时，后一份
    会覆盖前一份，前一份文档的溯源就指向了别人的内容。
    """
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()[:8]


def _extract_pdf(path: Path, kb_id: str = "",
                 progress: Optional[Progress] = None) -> Tuple[str, dict]:
    """PDF 解析：按 `KB_PDF_PARSER` 选 pypdf 还是 MinerU 云端。

    * `pypdf`（默认）：本地，秒级，版式差。
    * `mineru`：云端转成 Markdown，版式好但 1~5 分钟；**失败直接报错**，
      因为用户明确选了它，悄悄降级会让人以为用的是 MinerU 的产物。
    * `auto`：先试 MinerU，失败回落 pypdf，并在 meta 里记下原因。
    """
    mode = (settings.pdf_parser or "pypdf").lower()
    if mode not in ("mineru", "auto"):
        if progress:
            progress.stage("parse", 1.0, "本地解析 PDF 文本层")
        return _pdf_via_pypdf(path)

    def _on_page(done: int, total: int) -> None:
        """MinerU 每轮轮询回调一次。有总页数就按页算，没有就按等待时长说。"""
        if not progress:
            return
        if total > 0:
            eta = progress.eta(done, total) if done else None
            msg = f"云端解析 {done}/{total} 页"
            left = fmt_duration(eta)
            if left:
                msg += f" · 约剩 {left}"
            progress.stage("parse", done / total, msg)
        else:
            waited = time.time() - progress._stage_t0
            progress.stage("parse", None,
                           f"云端解析中 · 已等 {fmt_duration(waited)}")

    try:
        from src.ingest.mineru import MineruClient
        if progress:
            progress.enter("parse")
            progress.stage("parse", None, "已提交 MinerU，等待云端解析…")
        result = MineruClient().parse(path, on_progress=_on_page)
    except Exception as exc:
        reason = getattr(exc, "reason", "") or str(exc)
        logger.warning("MinerU 解析失败 %s: %s", path.name, reason)
        if mode == "mineru":
            raise InvalidArgument(f"MinerU 解析失败：{reason}") from exc
        if progress:
            progress.enter("parse")
            progress.stage("parse", None, "云端解析失败，转本地文本层解析…")
        text, meta = _pdf_via_pypdf(path)
        meta["mineru_error"] = reason
        return text, meta

    md = result.get("markdown") or ""
    if not md.strip():
        raise InvalidArgument("MinerU 返回内容为空")
    meta = {"parser": "mineru", "channel": result.get("channel"),
            "pages": result.get("pages"), "source_type": "pdf"}
    if result.get("page_markers"):
        meta["page_markers"] = result["page_markers"]
    if kb_id:
        # 转换后的 md 是"溯源原文"：chunk 的行号指向它，而不是原始 PDF 二进制
        conv_dir = settings.kb_converted_dir(kb_id)
        conv_dir.mkdir(parents=True, exist_ok=True)
        # 图片先落盘，再把正文里的相对引用改成能直接访问的地址。
        # 不这么做的话 `![](images/x.jpg)` 在页面上全是碎图标。
        images = result.get("images") or {}
        if images:
            img_dir = conv_dir / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            for fname, blob in images.items():
                try:
                    (img_dir / fname).write_bytes(blob)
                except OSError as exc:
                    logger.warning("图片落盘失败 %s: %s", fname, exc)
            prefix = f"/api/kbs/{kb_id}/assets/"
            md = re.sub(r"!\[([^\]]*)\]\(images/([^)]+)\)",
                        lambda m: f"![{m.group(1)}]({prefix}{m.group(2)})", md)
            meta["images_saved"] = len(images)
        out = conv_dir / f"{path.stem}-{_short_hash(path)}.md"
        out.write_text(md, encoding="utf-8")
        meta["converted"] = f"converted/{out.name}"
        meta["converted_lines"] = md.count("\n") + 1
    logger.info("MinerU 解析完成 %s: %s 字符, 通道=%s", path.name, len(md),
                meta["channel"])
    return md, meta



def _link_images(kb_id: str, doc_id: str, chunk_id: int, content: str,
                 tenant: str) -> int:
    urls = IMAGE_RE.findall(content)
    if not urls:
        return 0
    now = db.utcnow()
    n = 0
    for u in urls:
        # MinerU 转出来的图已经落盘、走本站 assets 路由，不需要再登记一张
        # 远程图（否则会显示成失效图片，还会被图片预热当成外链去抓）。
        if u.startswith("api/kbs/") or u.startswith("/api/kbs/"):
            continue
        db.execute(
            "INSERT INTO images (tenant_id, kb_id, doc_id, chunk_id, src_url, "
            "status, created_at) VALUES (?,?,?,?,?,?,?)",
            (tenant, kb_id, doc_id, chunk_id, u[:1000], "remote", now))
        n += 1
    return n


# ---------------------------------------------------------------------
# 入库
# ---------------------------------------------------------------------
class Ingestor:
    def __init__(self, tenant_id: Optional[str] = None) -> None:
        self.tenant = tenant_id or ctx.tenant() or settings.default_tenant
        self.kb_repo = KBRepo(self.tenant)
        self.doc_repo = DocRepo(self.tenant)
        self.chunk_repo = ChunkRepo(self.tenant)
        self.index = IndexManager.instance()

    # ---------------- 主入口 ----------------
    def _warm_images(self, kb_id: str, doc_id: str) -> int:
        """入库时把图抓下来（可选）。

        MinerU 的图片地址形如 .../result/2026-06-18/<uuid>/<hash>.jpg，
        日期目录一旦过期整批 404。也就是说"等用户点开再懒加载"对这类来源
        必然失效，只能入库时落盘。默认关闭（入库会慢几秒），由
        `image.cache_on_ingest` 打开。
        """
        from src.core.settings_store import resolve_image_settings
        # 显式传租户：后台线程没有 flask.g，不传会回落默认租户读到别家的配置
        conf = resolve_image_settings(kb_id, self.tenant)
        if not conf.get("cache_on_ingest"):
            return 0
        from concurrent.futures import ThreadPoolExecutor
        from src.service.image_service import ImageService
        svc = ImageService()
        items = svc.repo.for_doc(kb_id, doc_id)[: int(conf.get("ingest_cache_limit") or 20)]
        if not items:
            return 0
        got = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for path, _ in pool.map(lambda it: svc.open(int(it["id"])), items):
                got += 1 if path is not None else 0
        logger.info("图片预热 kb=%s doc=%s %s/%s", kb_id, doc_id, got, len(items))
        return got

    def _auto_caption(self, kb_id: str, doc_id: str) -> None:
        """入库后自动给新图补描述（vision_mode != off 且 auto_caption_limit>0）。

        为什么是后台线程而不是同步做：一篇 MinerU 笔记几十上百张图，同步会把
        入库拖长几分钟，而描述晚几分钟生效毫无影响。也为什么不做进 JobRunner：
        入库任务本身已在跑，再排一个会跟后续上传抢队列。
        """
        try:
            from src.core.settings_store import resolve_image_settings
            conf = resolve_image_settings(kb_id, self.tenant)
            limit = int(conf.get("auto_caption_limit") or 0)
            if conf.get("vision_mode") == "off" or limit <= 0:
                return
        except Exception:
            return

        def _work() -> None:
            try:
                from src.service.image_service import run_captioning
                r = run_captioning(self.tenant, kb_id=kb_id, limit=limit)
                if r.get("skipped"):
                    logger.info("自动补描述跳过 doc=%s: %s", doc_id,
                                r.get("reason"))
            except Exception:
                logger.exception("自动补描述失败 doc=%s", doc_id)

        threading.Thread(target=_work, name="auto-caption", daemon=True).start()

    def ingest_bytes(self, kb_id: str, filename: str, data: bytes,
                     title: Optional[str] = None,
                     replace: bool = False,
                     progress: Optional[Progress] = None) -> Dict[str, Any]:
        progress = as_progress(progress)
        self.kb_repo.get_or_raise(kb_id)
        name = safe_filename(filename)
        ext = Path(name).suffix.lower()
        if ext not in SUPPORTED:
            raise InvalidArgument(f"不支持的文件扩展名: {ext}")
        source_type = SUPPORTED[ext]
        if not data:
            raise InvalidArgument("文件为空")
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise InvalidArgument(f"文件超过 {settings.max_upload_mb}MB 限制")
        if progress:
            progress.stage("start", None, f"已接收 {name}，检查重复…")

        digest = sha256_bytes(data)
        existing = self.doc_repo.find_by_hash(kb_id, digest)
        if existing and not replace:
            logger.info("命中内容哈希，跳过重复入库: %s", name)
            return {"skipped": True, "reason": "duplicate", "doc": existing}
        if existing and replace:
            self.remove_document(kb_id, existing["doc_id"])
        if replace:
            # 内容变了但文件名没变 = "同一份文档的新版本"。此时 hash 查不到旧记录，
            # 不主动摘掉的话旧版本的 chunk / 向量会一直留在库里，检索时新旧内容
            # 一起被召回，答案里混着过期信息。
            # 放在 hash 清理之后：remove_document 会让同名查询不再返回刚删掉的那份。
            olds = self.doc_repo.find_by_name(kb_id, name)
            for old in olds:
                self.remove_document(kb_id, old["doc_id"])
            if olds:
                logger.info("同名覆盖：摘除旧版本 %s 份 (%s)", len(olds), name)
        # 上次同文件失败留下的 error 记录不参与查重，但要清掉，否则列表里会堆积
        purged = self.doc_repo.purge_failed(kb_id, digest)
        if purged:
            logger.info("清理 %s 条同内容失败记录", purged)

        raw_dir = settings.kb_raw_dir(kb_id)
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_dir / name
        tmp = raw_path.with_suffix(raw_path.suffix + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, raw_path)

        return self._ingest_local_path(
            kb_id, raw_path, title=title or Path(name).stem,
            source_type=source_type, rel_path=name, digest=digest,
            size_bytes=len(data), progress=progress,
        )

    def ingest_path(self, kb_id: str, file_path: str | Path,
                    title: Optional[str] = None,
                    copy_to_raw: bool = True,
                    progress: Optional[Progress] = None) -> Dict[str, Any]:
        p = Path(file_path)
        if not p.exists():
            raise NotFound(f"文件不存在: {p}")
        data = p.read_bytes()
        if copy_to_raw:
            return self.ingest_bytes(kb_id, p.name, data, title=title,
                                     progress=progress)
        ext = p.suffix.lower()
        return self._ingest_local_path(
            kb_id, p, title=title or p.stem,
            source_type=SUPPORTED.get(ext, "txt"), rel_path=str(p),
            digest=sha256_bytes(data), size_bytes=len(data),
            progress=progress,
        )

    def _ingest_local_path(self, kb_id: str, path: Path, *, title: str,
                           source_type: str, rel_path: str, digest: str,
                           size_bytes: int,
                           progress: Optional[Progress] = None) -> Dict[str, Any]:
        progress = as_progress(progress)
        if progress:
            progress.tune(source_type)
        doc = self.doc_repo.create(
            kb_id, title=title, source_name=path.name, rel_path=rel_path,
            content_hash=digest, size_bytes=size_bytes, source_type=source_type,
            meta={"path": str(path)},
        )
        doc_id = doc["doc_id"]
        try:
            self.doc_repo.set_status(kb_id, doc_id, "parsing")
            if progress:
                progress.enter("parse")
                progress.stage("parse", None, "解析中…")
            text, meta = extract_text(path, source_type, kb_id, progress)
            if not text.strip():
                raise InvalidArgument("解析结果为空，可能是扫描件或加密文件")

            real_title = pick_title(text, title)
            if real_title != title:
                db.execute(
                    "UPDATE documents SET title=? WHERE tenant_id=? AND kb_id=? "
                    "AND doc_id=?", (real_title, self.tenant, kb_id, doc_id))
                title = real_title

            self.doc_repo.set_status(kb_id, doc_id, "indexing")
            if progress:
                progress.enter("chunk")
                progress.stage("chunk", None, "切分内容块…")
            chunks = chunk_markdown(
                text,
                target_chars=settings.chunk_target_chars,
                max_chars=settings.chunk_max_chars,
                min_chars=settings.chunk_min_chars,
                overlap=settings.chunk_overlap_chars,
                doc_title=title,
            )
            if not chunks:
                raise InvalidArgument("未能切分出有效内容块")
            if progress:
                progress.stage("chunk", 1.0, f"切分 {len(chunks)} 块，准备编码")

            payload = [{
                "seq": c.seq, "content": c.content, "char_len": c.char_len,
                "heading_path": c.heading_path, "start_line": c.start_line,
                "end_line": c.end_line, "has_image": c.has_image,
                "page_num": c.page_num, "meta": {"kind": c.kind},
            } for c in chunks]

            with db.transaction():
                ids = self.chunk_repo.insert_many(kb_id, doc_id, payload)
                db.execute(
                    "UPDATE documents SET char_count=?, meta_json=? "
                    "WHERE tenant_id=? AND kb_id=? AND doc_id=?",
                    (len(text), json.dumps(meta, ensure_ascii=False),
                     self.tenant, kb_id, doc_id))
                for cid, c in zip(ids, chunks):
                    if c.has_image:
                        _link_images(kb_id, doc_id, cid, c.content, self.tenant)

            # 编码在事务外，避免长事务阻塞写入
            if progress:
                progress.enter("embed")
                progress.stage("embed", 0.0, f"编码 0/{len(ids)} 块")
            self._index_chunks(kb_id, ids, [c.content for c in chunks],
                               [c.heading_path for c in chunks], progress)

            # 图片预热要在事务提交之后：抓图是网络 IO，塞进事务里会长时间持锁
            self._warm_images(kb_id, doc_id)
            # 自动补描述：视觉开启时顺手把新图变成可检索的文字（后台线程，
            # 不拖慢入库返回；完成后会把受影响块的索引增量刷新）
            self._auto_caption(kb_id, doc_id)

            self.doc_repo.set_status(kb_id, doc_id, "ready",
                                     chunk_count=len(ids), indexed=True)
            counts = self.kb_repo.refresh_counts(kb_id)
            if progress:
                progress.stage("done", 1.0, f"完成 · {len(ids)} 块")
            logger.info("入库完成 kb=%s doc=%s chunks=%s", kb_id, doc_id, len(ids))
            return {"skipped": False, "doc": self.doc_repo.get(kb_id, doc_id),
                    "chunks": len(ids), "counts": counts}
        except Exception as exc:
            logger.exception("入库失败 kb=%s doc=%s", kb_id, doc_id)
            # 回滚已写入的 chunk，避免"半成品"被检索
            try:
                with db.transaction():
                    ids = self.chunk_repo.hard_delete_by_doc(kb_id, doc_id)
                    fts_mod.delete(ids)
                self.index.remove_chunks(kb_id, ids,
                                         self._active_version(kb_id) or 1)
            except Exception:
                logger.exception("回滚 chunk 失败 doc=%s", doc_id)
            self.doc_repo.set_status(kb_id, doc_id, "error", error=str(exc)[:900])
            raise

    def _active_version(self, kb_id: str) -> Optional[int]:
        ptr = self.index.read_pointer(kb_id)
        return int(ptr["version"]) if ptr else None

    def _index_chunks(self, kb_id: str, ids: List[int], contents: List[str],
                      heading_paths: List[str],
                      progress: Optional[Progress] = None) -> None:
        if not settings.enable_vector:
            fts_mod.bulk_upsert(zip(ids, contents))
            if progress:
                progress.stage("embed", 1.0, f"写入关键词索引 {len(ids)} 块")
            return
        version = self._active_version(kb_id)
        if version is None:
            # 库里还没有索引文件：直接全量重建（此时数据量就是本次导入量）
            def _on_rebuild(done: int, total: int) -> None:
                if not progress:
                    return
                eta = progress.eta(done, total)
                msg = f"建立索引 {done}/{total} 块"
                left = fmt_duration(eta)
                progress.stage("embed", done / total if total else 1.0,
                               msg + (f" · 约剩 {left}" if left else ""))

            self.index.rebuild(kb_id, self.tenant,
                               progress=_on_rebuild if progress else None)
            return
        texts = [IndexManager._embed_text(hp, c)
                 for hp, c in zip(heading_paths, contents)]

        def _on_encode(done: int, total: int) -> None:
            if not progress:
                return
            eta = progress.eta(done, total)
            msg = f"编码 {done}/{total} 块"
            left = fmt_duration(eta)
            progress.stage("embed", done / total if total else 1.0,
                           msg + (f" · 约剩 {left}" if left else ""))

        self.index.add_chunks(kb_id, ids, texts, version,
                              on_progress=_on_encode if progress else None)

    # ---------------- 删除 ----------------
    def remove_document(self, kb_id: str, doc_id: str,
                        purge_raw: bool = False) -> Dict[str, Any]:
        doc = self.doc_repo.get_or_raise(kb_id, doc_id)
        ids = self.chunk_repo.ids_by_doc(kb_id, doc_id)
        version = self._active_version(kb_id)
        if version is not None:
            self.index.remove_chunks(kb_id, ids, version)
        else:
            fts_mod.delete(ids)
        with db.transaction():
            self.chunk_repo.hard_delete_by_doc(kb_id, doc_id)
            self.doc_repo.soft_delete(kb_id, doc_id)
            db.execute(
                "UPDATE images SET status='orphan' WHERE tenant_id=? AND kb_id=? "
                "AND doc_id=?", (self.tenant, kb_id, doc_id))
        # 原文归档而不是直接删：留证据，也留后悔药
        raw = settings.kb_raw_dir(kb_id) / (doc.get("rel_path") or "")
        if raw.exists() and raw.is_file():
            dest = settings.archive_dir / kb_id
            dest.mkdir(parents=True, exist_ok=True)
            try:
                shutil.move(str(raw), str(dest / f"{doc_id}_{raw.name}"))
            except OSError:
                logger.warning("归档原文失败: %s", raw)
        if purge_raw and raw.exists():
            raw.unlink(missing_ok=True)
        counts = self.kb_repo.refresh_counts(kb_id)
        logger.info("删除文档 kb=%s doc=%s 移除 chunk=%s", kb_id, doc_id, len(ids))
        return {"doc_id": doc_id, "removed_chunks": len(ids), "counts": counts}

    # ---------------- 重建 ----------------
    def rebuild(self, kb_id: str, progress=None) -> Dict[str, Any]:
        """全量重建该库向量索引。

        `progress` 是裸 `(done, total)` 计数回调（IndexManager.rebuild 的契约），
        web 层负责换算成 emit(pct, msg)。
        """
        self.kb_repo.get_or_raise(kb_id)
        result = self.index.rebuild(kb_id, self.tenant, progress=progress)
        self.kb_repo.refresh_counts(kb_id)
        return result

    def reindex_document(self, kb_id: str, doc_id: str,
                         progress: Optional[Progress] = None) -> Dict[str, Any]:
        """用同一份原文重新解析入库（换了解析器/分块参数后用这个）。

        ⚠️ 必须先把字节读进内存：`remove_document` 会把原文 `shutil.move` 到
        `_archive/`，之后再按原路径读就是"文件不存在"，结果是**文档被删了却
        重建不出来**。之前的实现直接 `ingest_path(raw)`，踩的就是这个坑。
        """
        doc = self.doc_repo.get_or_raise(kb_id, doc_id)
        raw = settings.kb_raw_dir(kb_id) / (doc.get("rel_path") or "")
        if not raw.exists():
            raise NotFound("原文已归档，无法重建，请重新上传")
        name = raw.name
        data = raw.read_bytes()
        title = doc["title"]
        self.remove_document(kb_id, doc_id)
        return self.ingest_bytes(kb_id, name, data, title=title,
                                 progress=progress)
