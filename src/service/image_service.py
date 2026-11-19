"""图片引用服务：登记 → 懒缓存 → 失效降级。

设计取舍（为什么不是"全量下载图片"）：

* MinerU 转出来的笔记一篇就有上百张截图，全量下载动辄几个 G，而绝大多数
  图从来没人点开。所以默认只在 `images` 表里登记一条引用，真正被请求时
  才落盘；
* 落盘后的地址是**本服务**的 `/api/images/<id>`，前端不直连 CDN：MinerU 的
  CDN 链接是有有效期的，过期后前端全变裂图，而这个 URL 是稳定的；
* 远端拉不到（404 / 超时 / 非图片）就把状态标记成 `gone` 并返回占位图，
  下次不再重复尝试——失败要留痕，且不能拖慢页面。

安全：远端抓取只允许 http/https 且**拒绝内网地址**。markdown 里的图片
链接来自用户上传的文档，属于不可信输入，不加限制就是一个 SSRF 洞。
"""
from __future__ import annotations

import hashlib
import ipaddress
import mimetypes
import socket
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from config import settings
from src.core import log
from src.core.repo import ImageRepo

logger = log.get("image")

# 单张图上限：超过就不缓存（只回落成"远端直链"展示），避免有人塞 200MB 的图
MAX_BYTES = 8 * 1024 * 1024
TIMEOUT = 6
# 每个库的缓存预算，超了按最久未访问淘汰
CACHE_BUDGET_MB = 200

_UA = "kb-rag-image-cache/1.0"

PLACEHOLDER_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="320" height="180" \
viewBox="0 0 320 180"><rect width="320" height="180" fill="#f1f5f9"/>\
<text x="160" y="92" font-family="sans-serif" font-size="13" fill="#94a3b8" \
text-anchor="middle">图片不可用</text>\
<text x="160" y="112" font-family="sans-serif" font-size="11" fill="#cbd5e1" \
text-anchor="middle">原链接已失效或不可访问</text></svg>"""

_locks: Dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        if key not in _locks:
            _locks[key] = threading.Lock()
        return _locks[key]


def _is_public_host(host: str) -> bool:
    """拒绝 localhost / 内网 / 元数据地址。"""
    if not host:
        return False
    try:
        infos = socket.getaddrinfo(host, None)
    except Exception:
        return False
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except Exception:
            continue
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast):
            return False
    return True


def _guess_ext(content_type: str, url: str) -> str:
    ctype = (content_type or "").split(";")[0].strip().lower()
    m = {
        "image/png": ".png", "image/jpeg": ".jpg", "image/jpg": ".jpg",
        "image/gif": ".gif", "image/webp": ".webp", "image/svg+xml": ".svg",
        "image/bmp": ".bmp",
    }
    if ctype in m:
        return m[ctype]
    ext = Path(urlparse(url).path).suffix.lower()
    return ext if ext in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp"} else ".bin"


class ImageService:
    def __init__(self, tenant_id: Optional[str] = None) -> None:
        self.tenant_id = tenant_id or settings.default_tenant
        self.repo = ImageRepo(self.tenant_id)

    # ---------------- 目录 ----------------
    def cache_dir(self, kb_id: str) -> Path:
        d = settings.kb_dir(kb_id) / "cache" / "img"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _cache_path(self, kb_id: str, image_id: int, ext: str) -> Path:
        # 文件名用 id + 短哈希：id 可读、哈希防止不同图互相覆盖
        return self.cache_dir(kb_id) / f"{image_id}{ext}"

    # ---------------- 展示层 ----------------
    def public(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """给前端的形状。`url` 永远指向本服务，前端不关心原链接会不会过期。"""
        return {
            "id": int(item["id"]),
            "url": f"/api/images/{int(item['id'])}",
            "caption": item.get("caption") or "",
            "status": item.get("status") or "remote",
            "src_url": item.get("src_url") or "",
            "doc_id": item.get("doc_id"),
            "chunk_id": item.get("chunk_id"),
            "cached": bool(item.get("local_path")),
        }

    def attach(self, hits: List[Dict[str, Any]]) -> None:
        """把图片挂到检索结果上（一次查询，不 N+1）。"""
        ids = [int(h["chunk_id"]) for h in hits if h.get("chunk_id") is not None]
        if not ids:
            for h in hits:
                h.setdefault("images", [])
            return
        grouped = self.repo.for_chunk_ids(ids)
        for h in hits:
            group = grouped.get(int(h.get("chunk_id") or 0), [])
            h["images"] = [self.public(g) for g in group]
            caps = [g["caption"] for g in group if g.get("caption")]
            if caps:
                # 给下游（对话拼上下文）用的纯文本描述
                h["image_captions"] = caps
                h.setdefault("location", {})["has_image"] = True

    # ---------------- 取图 ----------------
    def cached_path(self, image_id: int) -> Optional[Path]:
        """只查已落盘的图，**不触发网络抓取**。

        对话链路专用：远程图最长 6 秒超时，放在问答路径上会把"回答慢"
        变成"回答卡住"。所以对话只用已经缓存到本地的图，冷图交给
        补描述脚本（`scripts/caption_images.py`）在离线时落盘。
        """
        item = self.repo.get(image_id)
        if not item:
            return None
        lp = item.get("local_path")
        if not lp:
            return None
        p = Path(lp)
        try:
            if p.is_file() and p.stat().st_size <= MAX_BYTES:
                return p
        except OSError:
            return None
        return None

    def open(self, image_id: int, allow_fetch: bool = True
             ) -> Tuple[Optional[Path], str]:
        """返回 (本地路径, 状态)。拿不到图时返回 (None, 'gone')。"""
        item = self.repo.get(image_id)
        if not item:
            return None, "missing"
        kb_id = item["kb_id"]

        # 1) 已落盘
        lp = item.get("local_path")
        if lp and Path(lp).exists():
            return Path(lp), "cached"

        if not allow_fetch:
            # 调用方明确不接受网络等待（对话链路），交回状态让上层决定
            return None, "not_cached"

        lock = _lock_for(f"img:{image_id}")
        with lock:
            item = self.repo.get(image_id) or item     # 双检：可能已被别的请求缓存
            lp = item.get("local_path")
            if lp and Path(lp).exists():
                return Path(lp), "cached"

            src = (item.get("src_url") or "").strip()
            if not src:
                self.repo.mark(image_id, "gone")
                return None, "gone"

            # 2) 本地相对引用（markdown 里写 images/xxx.png 的情况）
            if not src.lower().startswith(("http://", "https://")):
                p = self._resolve_local(kb_id, src)
                if p:
                    self.repo.mark(image_id, "cached", local_path=str(p))
                    return p, "cached"
                self.repo.mark(image_id, "gone")
                return None, "gone"

            # 3) 远端懒缓存
            got = self._fetch_remote(src, self.cache_dir(kb_id), image_id)
            if got is None:
                # 抓不到就标 gone，但保留 src_url 供人工排查
                self.repo.mark(image_id, "gone")
                return None, "gone"
            self.repo.mark(image_id, "cached", local_path=str(got))
            return got, "cached"

    def _resolve_local(self, kb_id: str, src: str) -> Optional[Path]:
        raw = settings.kb_raw_dir(kb_id)
        clean = src.lstrip("./")
        for cand in (raw / clean, raw / "images" / Path(clean).name):
            try:
                cand = cand.resolve()
            except Exception:
                continue
            # 防目录穿越
            try:
                cand.relative_to(raw.resolve())
            except Exception:
                continue
            if cand.is_file() and cand.stat().st_size <= MAX_BYTES:
                return cand
        return None

    def _fetch_remote(self, url: str, out_dir: Path, image_id: int) -> Optional[Path]:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return None
        if not _is_public_host(parsed.hostname or ""):
            logger.warning("拒绝抓取内网/非法地址: %s", url[:120])
            return None
        try:
            import requests
            with requests.get(url, timeout=TIMEOUT, stream=True,
                              headers={"User-Agent": _UA}) as r:
                if r.status_code != 200:
                    logger.info("图片拉取失败 %s: HTTP %s", image_id, r.status_code)
                    return None
                ctype = r.headers.get("Content-Type", "")
                if ctype and not ctype.lower().startswith("image/"):
                    logger.info("图片拉取失败 %s: 非图片 %s", image_id, ctype)
                    return None
                buf = bytearray()
                for chunk in r.iter_content(64 * 1024):
                    buf.extend(chunk)
                    if len(buf) > MAX_BYTES:
                        logger.info("图片超过 %sMB，不缓存: %s", MAX_BYTES // 1024 // 1024, image_id)
                        return None
                if not buf:
                    return None
                path = out_dir / f"{image_id}{_guess_ext(ctype, url)}"
                tmp = path.with_suffix(path.suffix + ".part")
                tmp.write_bytes(bytes(buf))
                tmp.replace(path)          # 原子替换：避免半截文件被当成品
                return path
        except Exception as exc:
            logger.info("图片拉取异常 %s: %s", image_id, exc)
            return None

    # ---------------- 缓存治理 ----------------
    def trim_cache(self, kb_id: str, budget_mb: int = CACHE_BUDGET_MB) -> Dict[str, int]:
        d = self.cache_dir(kb_id)
        files = [(p, p.stat().st_mtime, p.stat().st_size) for p in d.iterdir() if p.is_file()]
        total = sum(s for _, _, s in files)
        budget = budget_mb * 1024 * 1024
        removed = freed = 0
        if total <= budget:
            return {"removed": 0, "freed_mb": 0, "total_mb": round(total / 1048576, 1)}
        for p, _, size in sorted(files, key=lambda x: x[1]):
            if total <= budget:
                break
            try:
                p.unlink()
                total -= size
                removed += 1
                freed += size
            except OSError:
                continue
        return {"removed": removed, "freed_mb": round(freed / 1048576, 1),
                "total_mb": round(total / 1048576, 1)}

    # ---------------- 描述（可选，VLM） ----------------
    def set_caption(self, image_id: int, caption: str) -> None:
        """只写描述，不动状态：描述失败不影响取图链路。"""
        self.repo.mark(image_id, status=(self.repo.get(image_id) or {}).get("status", "remote"),
                       caption=caption.strip()[:500])


# 单飞锁：自动补描述和手动任务可能并发触发，同一时刻只允许一个在跑。
# 否则两边都会拿到同一批 pending 列表，同一张图调两次模型——纯烧钱。
_caption_lock = threading.Lock()


def run_captioning(tenant_id: Optional[str] = None,
                   kb_id: Optional[str] = None,
                   limit: int = 50,
                   redo: bool = False,
                   wait: bool = False,
                   progress=None) -> Dict[str, Any]:
    """给图片补描述并**立即刷进索引**。入库钩子 / 手动任务 / CLI 脚本三处共用。

    返回 {"done":.., "failed":.., "skipped":.., "refreshed_chunks":..}；
    视觉不可用时返回 {"skipped": True, "reason": ..}，不抛异常——
    调用方（入库线程）不该被"模型没配好"打断。

    三条纪律：
    * 取图走 `open()`（远程图会当场落盘），所以补完描述后对话就能附原图；
    * 单飞锁防止两个任务重复描述同一张图（双倍 token，零收益）；
    * 连续失败且零成功就中止——模型读不了图时，跑 208 次只是刷日志。
    """
    from src.core.settings_store import resolve_image_settings
    from src.llm import vision

    tenant = tenant_id or settings.default_tenant
    conf = resolve_image_settings(kb_id, tenant)
    if conf.get("vision_mode") == "off":
        return {"skipped": True, "reason": "视觉识别已关闭"}
    if not vision.available():
        return {"skipped": True, "reason": "LLM 未启用或未配置"}
    use, reason = vision.should_use(tenant, kb_id=kb_id, conf=conf)
    if not use:
        return {"skipped": True, "reason": reason}

    if not _caption_lock.acquire(blocking=wait):
        return {"skipped": True, "reason": "已有补描述任务在运行"}
    try:
        svc = ImageService(tenant)
        if redo:
            sql = ("SELECT * FROM images WHERE tenant_id=?"
                   + (" AND kb_id=?" if kb_id else "")
                   + " ORDER BY id LIMIT ?")
            params: list = [tenant] + ([kb_id] if kb_id else []) + [limit]
            from src.core import db as _db
            items = [dict(r) for r in _db.query(sql, tuple(params))]
        else:
            items = svc.repo.pending_caption(limit, kb_id)
        if not items:
            return {"done": 0, "failed": 0, "skipped": 0,
                    "refreshed_chunks": 0, "total": 0}

        total = len(items)
        done = failed = skipped = 0
        touched: Dict[str, set] = {}      # kb_id -> {chunk_id}
        for i, item in enumerate(items, 1):
            if progress:
                try:
                    progress(i - 1, total)
                except Exception:
                    pass
            path, status = svc.open(int(item["id"]))
            if path is None:
                skipped += 1
                logger.info("补描述 #%s 取图失败(%s)，跳过", item["id"], status)
                continue
            desc = vision.describe(path, model=conf.get("vlm_model") or "")
            if not desc:
                failed += 1
                if done == 0 and failed >= 3:
                    logger.warning("补描述连续失败且零成功，中止（%d/%d）",
                                   i, total)
                    break
                continue
            svc.set_caption(int(item["id"]), desc)
            done += 1
            cid = item.get("chunk_id")
            if cid:
                touched.setdefault(item["kb_id"], set()).add(int(cid))

        # 描述生成完立刻刷索引：否则"自动补描述"要等全量重建才可搜，名不副实
        refreshed = 0
        from src.index.manager import IndexManager
        mgr = IndexManager.instance()
        for kb, cids in touched.items():
            try:
                refreshed += mgr.refresh_chunk_texts(kb, cids, tenant)
            except Exception as exc:
                logger.warning("描述刷索引失败 kb=%s（可稍后重建）: %s", kb, exc)

        logger.info("补描述完成 kb=%s 成功 %d / 失败 %d / 跳过 %d，刷新块 %d",
                    kb_id or "(全部)", done, failed, skipped, refreshed)
        return {"done": done, "failed": failed, "skipped": skipped,
                "refreshed_chunks": refreshed, "total": total}
    finally:
        _caption_lock.release()


def placeholder() -> bytes:
    return PLACEHOLDER_SVG.encode("utf-8")


def guess_mime(path: Optional[Path]) -> str:
    if path is None:
        return "image/svg+xml"
    return mimetypes.guess_type(str(path))[0] or "application/octet-stream"


def placeholder_image_id(url: str) -> str:
    """调试用：给出稳定短哈希，便于日志里对应到具体链接。"""
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
