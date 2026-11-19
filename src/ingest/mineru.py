"""MinerU 云端 PDF 解析客户端。

移植自 `D:/BaiduNetdiskDownload/18-rag/knowledge_base/src/mineru_parser.py`，
只保留「上传 → 轮询 → 取 Markdown」这条主线，去掉本项目不需要的部分
（离线加载已有 md、图片落盘、PyMuPDF 降级——降级由 pipeline 用 pypdf 做）。

两条通道，按能力自动选：

* **精准解析**（`/api/v4/file-urls/batch`，需 token）：无大小 / 页数限制，
  结果是一个 zip，里面取 `.md`。
* **Agent 轻量**（`/api/v1/agent/parse/file`，**免 token**）：≤10MB 且 ≤20 页，
  直接返回 `markdown_url`。

为什么不自己调 OpenAI 兼容接口：MinerU 的版面分析（标题层级、表格转 md、
阅读顺序）才是我们要的东西，本机 2GB 显存跑不了它的 VLM 后端。
"""
from __future__ import annotations

import io
import json
import re
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from config import settings
from src.core import log

logger = log.get("mineru")

# 精准 API 支持的文件类型（MinerU 自己的枚举）
_FILE_TYPE = {
    ".pdf": "pdf", ".doc": "doc", ".docx": "docx", ".ppt": "ppt",
    ".pptx": "pptx", ".xls": "xls", ".xlsx": "xlsx",
    ".png": "image", ".jpg": "image", ".jpeg": "image",
}

# Agent 通道支持的扩展名（服务端限制）
_AGENT_EXT = {
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".png", ".jpg", ".jpeg", ".jp2", ".webp", ".gif", ".bmp",
    ".html", ".htm",
}


class MineruError(RuntimeError):
    """MinerU 调用失败。`reason` 用于写进 documents.error_msg，要人能看懂。"""

    def __init__(self, message: str, reason: str = "") -> None:
        super().__init__(message)
        self.reason = reason or message


def _page_count(path: Path) -> Optional[int]:
    """快速读页数，用于判断能否走 Agent 通道。读不到就返回 None（不拦）。"""
    try:
        from pypdf import PdfReader
        return len(PdfReader(str(path)).pages)
    except Exception:
        return None


def _norm_for_match(s: str) -> str:
    """把一行文本压成可比对的骨架。

    Markdown 和 `content_list.json` 里同一个段落长得不一样（`# 标题` vs `标题`、
    表格多一层 `|`、行内加粗的 `**`），直接比对会全部落空。
    """
    return re.sub(r"[\s`*_#>|\-—]+", "", s or "").lower()


def _block_text(item: Dict[str, Any]) -> str:
    """从 content_list 的一个块里取可用于锚定的文本。图片块没有文本，跳过。"""
    for key in ("text", "table_body", "code_body", "latex", "content"):
        v = item.get(key)
        if isinstance(v, str) and v.strip():
            return v
    return ""


def _inject_page_markers(md: str, items: Any) -> Tuple[str, int]:
    """按 `content_list.json` 的 page_idx 往 markdown 里插 `<!-- page N -->`。

    为什么用"锚点回填"而不是"用 content_list 重建 markdown"：full.md 的版式
    （表格、公式、图片位置）比我们自己拼的准，重建等于把 MinerU 的工作丢掉。
    这里只在正文里打标记，分块器据此回填 page_num，原件仍然可跳页核对。

    做法：每页取第一个有文本的块，取它首行前 24 个字符的去修饰骨架，
    从上次命中的位置往后找。找不到就跳过该页（宁可少一页标记，不要插错——
    插错会让溯源指向错误的页，比没有页码更糟）。
    """
    if not isinstance(items, list) or not items:
        return md, 0

    lines = md.split("\n")
    norm = [_norm_for_match(ln) for ln in lines]
    inserts: List[Tuple[int, int]] = []
    ptr, last_page = 0, None

    for it in items:
        if not isinstance(it, dict):
            continue
        page = it.get("page_idx")
        if page is None:
            continue
        try:
            page = int(page) + 1          # page_idx 从 0 开始
        except (TypeError, ValueError):
            continue
        if page == last_page:
            continue
        last_page = page
        key = _norm_for_match(_block_text(it).split("\n")[0])[:24]
        if len(key) < 4:
            continue
        for i in range(ptr, len(norm)):
            if key in norm[i]:
                inserts.append((i, page))
                ptr = i + 1
                break

    if not inserts:
        return md, 0

    out: List[str] = []
    pos = 0
    for idx, page in inserts:
        out.extend(lines[pos:idx])
        out.append(f"<!-- page {page} -->")
        pos = idx
    out.extend(lines[pos:])
    return "\n".join(out), len(inserts)


class MineruClient:
    def __init__(self, token: Optional[str] = None,
                 base: Optional[str] = None,
                 timeout: Optional[int] = None) -> None:
        self.token = (token if token is not None else settings.mineru_token or "").strip()
        self.base = (base or settings.mineru_base or "https://mineru.net").rstrip("/")
        self.timeout = timeout or settings.mineru_timeout
        self.poll = max(1, settings.mineru_poll_interval)

    # ------------------------------------------------------------------
    # 对外
    # ------------------------------------------------------------------
    def channels(self, path: Path) -> Dict[str, bool]:
        """这条文件能走哪些通道。"""
        size = path.stat().st_size
        ext = path.suffix.lower()
        pages = _page_count(path) if ext == ".pdf" else None
        agent_ok = (
            ext in _AGENT_EXT
            and size <= settings.mineru_agent_max_mb * 1024 * 1024
            and (pages is None or pages <= settings.mineru_agent_max_pages)
        )
        return {"batch": bool(self.token), "agent": agent_ok,
                "pages": pages, "size_mb": round(size / 1024 / 1024, 2)}

    def parse(self, path: Path, on_progress=None) -> Dict[str, Any]:
        """解析一份文件，返回 `{markdown, channel, pages, images}`。

        `images` 是 `{文件名: 二进制}`：MinerU 的 markdown 里图片写成
        `![](images/xxx.jpg)`，图本体在结果 zip 里。不一起取出来的话，
        正文里的图片全是死链，所以这里顺手带上，由 pipeline 落盘。

        `on_progress(done_pages, total_pages)` 是解析进度回调：批次接口每轮
        轮询都会带 `extract_progress`，这是**真实**的页级进度，不是估算。
        475 页的 PDF 要跑几分钟，没有它前端只能干等。

        有 token 先走精准通道（质量最好、无限制）；失败或没有 token 时，
        只要文件满足 Agent 通道的限制就再试一次。两条都不行就抛异常，
        由 pipeline 决定是否回落 pypdf。
        """
        path = Path(path)
        if not path.exists():
            raise MineruError(f"文件不存在: {path}", "file_missing")
        ch = self.channels(path)
        errors = []

        if ch["batch"]:
            try:
                out = self._parse_batch(path, on_progress=on_progress)
                if out and out.get("markdown"):
                    return {"markdown": out["markdown"], "channel": "batch",
                            "pages": ch["pages"], "images": out.get("images") or {},
                            "page_markers": out.get("page_markers") or 0}
            except MineruError as exc:
                errors.append(f"精准通道: {exc.reason}")
                logger.warning("精准通道失败 %s: %s", path.name, exc.reason)

        if ch["agent"]:
            try:
                md = self._parse_agent(path, on_progress=on_progress)
                if md:
                    return {"markdown": md, "channel": "agent",
                            "pages": ch["pages"], "images": {}}
            except MineruError as exc:
                errors.append(f"Agent 通道: {exc.reason}")
                logger.warning("Agent 通道失败 %s: %s", path.name, exc.reason)
        elif not ch["batch"]:
            # 两条都不可用时，把"为什么"说清楚，否则用户只看到"解析失败"
            if ch["pages"] and ch["pages"] > settings.mineru_agent_max_pages:
                errors.append(
                    f"文件 {ch['pages']} 页，超过免 token 通道的 "
                    f"{settings.mineru_agent_max_pages} 页上限，请配置 KB_MINERU_TOKEN")
            elif ch["size_mb"] > settings.mineru_agent_max_mb:
                errors.append(
                    f"文件 {ch['size_mb']}MB，超过免 token 通道的 "
                    f"{settings.mineru_agent_max_mb}MB 上限，请配置 KB_MINERU_TOKEN")

        raise MineruError("MinerU 解析失败：" + "；".join(errors or ["未知原因"]),
                          "; ".join(errors) or "unknown")

    # ------------------------------------------------------------------
    # 精准解析（v4，需 token）
    # ------------------------------------------------------------------
    def _parse_batch(self, path: Path, on_progress=None) -> Dict[str, Any]:
        headers = {"Content-Type": "application/json",
                   "Authorization": f"Bearer {self.token}"}
        payload: Dict[str, Any] = {
            "files": [{
                "name": path.name,
                "file_type": _FILE_TYPE.get(path.suffix.lower(), "pdf"),
            }],
            "model_version": "vlm",
        }
        resp = requests.post(f"{self.base}/api/v4/file-urls/batch",
                             headers=headers, json=payload, timeout=self.timeout)
        if resp.status_code == 401:
            raise MineruError("token 无效或已过期", "token_invalid")
        if resp.status_code != 200:
            raise MineruError(f"申请上传链接失败 HTTP {resp.status_code}",
                              f"http_{resp.status_code}")
        body = resp.json()
        if body.get("code") != 0:
            raise MineruError(f"申请上传链接失败: {body.get('msg', '')}",
                              str(body.get("msg") or "batch_reject"))
        data = body.get("data") or {}
        batch_id = data.get("batch_id")
        urls = data.get("file_urls") or []
        if not batch_id or not urls:
            raise MineruError("服务端未返回 batch_id / file_urls", "bad_response")

        self._put(urls[0], path.read_bytes())
        zip_url = self._wait_batch(batch_id, path.name, on_progress)
        return self._md_from_zip(zip_url)

    def _wait_batch(self, batch_id: str, filename: str, on_progress=None) -> str:
        headers = {"Content-Type": "application/json",
                   "Authorization": f"Bearer {self.token}"}
        deadline = time.time() + self.timeout
        url = f"{self.base}/api/v4/extract-results/batch/{batch_id}"
        while time.time() < deadline:
            time.sleep(self.poll)
            try:
                resp = requests.get(url, headers=headers, timeout=30)
            except requests.RequestException as exc:
                logger.debug("轮询异常（重试）: %s", exc)
                continue
            if resp.status_code != 200:
                continue
            data = resp.json()
            if data.get("code") != 0:
                continue
            for item in (data.get("data") or {}).get("extract_result") or []:
                state = item.get("state")
                # 页级进度：pending/running 都会带 extract_progress。
                # 475 页的文件这里是最有价值的反馈——用户能看见它在动。
                prog = item.get("extract_progress") or {}
                if on_progress and state in ("pending", "running", "waiting-file"):
                    try:
                        on_progress(int(prog.get("extracted_pages") or 0),
                                    int(prog.get("total_pages") or 0))
                    except Exception:       # 进度回调不该影响解析本身
                        logger.debug("进度回调异常（忽略）", exc_info=True)
                if state == "done":
                    zip_url = item.get("full_zip_url")
                    if zip_url:
                        return zip_url
                    raise MineruError("解析完成但没有结果包地址", "no_zip")
                if state == "failed":
                    raise MineruError(
                        f"解析失败: {item.get('err_msg') or '服务端未给出原因'}",
                        str(item.get("err_msg") or "failed"))
                if state == "running":
                    logger.info("MinerU 解析中 %s: %s/%s 页", filename,
                                prog.get("extracted_pages"), prog.get("total_pages"))
        raise MineruError(f"等待超时（{self.timeout}s）", "timeout")

    def _md_from_zip(self, zip_url: str) -> Dict[str, Any]:
        resp = requests.get(zip_url, timeout=self.timeout)
        if resp.status_code != 200:
            raise MineruError(f"下载结果包失败 HTTP {resp.status_code}",
                              f"zip_http_{resp.status_code}")
        try:
            zf = zipfile.ZipFile(io.BytesIO(resp.content))
        except zipfile.BadZipFile:
            raise MineruError("结果包不是合法 zip", "bad_zip") from None
        names = [n for n in zf.namelist() if n.endswith(".md")]
        if not names:
            raise MineruError("结果包中没有 Markdown", "no_md")
        # 优先根目录的 full.md，否则取第一个 md
        names.sort(key=lambda n: (not n.endswith("full.md"), n.count("/"), n))
        md = zf.read(names[0]).decode("utf-8", errors="replace")

        # 页码来源：结果包里的 content_list.json 才有 page_idx，full.md 没有。
        # 不读它的话 chunk 永远拿不到 page_num，"打开原件第 N 页"就是空话。
        marks = 0
        for cl in [n for n in zf.namelist() if n.endswith("content_list.json")]:
            try:
                items = json.loads(zf.read(cl).decode("utf-8", errors="replace"))
                md, marks = _inject_page_markers(md, items)
                if marks:
                    break
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                logger.debug("content_list 解析失败 %s: %s", cl, exc)

        # 结果包里的图（images/xxx.jpg）一并取出，否则正文里的图是死链
        images: Dict[str, bytes] = {}
        for n in zf.namelist():
            base = n.rsplit("/", 1)[-1]
            if "/images/" in f"/{n}" and base and not n.endswith("/"):
                try:
                    images[base] = zf.read(n)
                except Exception:       # 单张图坏了不该让整份文档失败
                    logger.debug("跳过损坏图片 %s", n)
        return {"markdown": md, "images": images, "page_markers": marks}

    # ------------------------------------------------------------------
    # Agent 轻量（免 token）
    # ------------------------------------------------------------------
    def _parse_agent(self, path: Path, on_progress=None) -> Optional[str]:
        payload = {
            "file_name": path.name,
            "language": "ch",
            "enable_table": True,
            "is_ocr": False,
            "enable_formula": False,
        }
        try:
            resp = requests.post(f"{self.base}/api/v1/agent/parse/file",
                                 json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise MineruError(f"请求失败: {exc}", "network") from None
        if resp.status_code != 200:
            raise MineruError(f"申请任务失败 HTTP {resp.status_code}",
                              f"http_{resp.status_code}")
        body = resp.json()
        if body.get("code") != 0:
            raise MineruError(f"申请任务失败: {body.get('msg', '')}",
                              str(body.get("msg") or "agent_reject"))
        data = body.get("data") or {}
        task_id, file_url = data.get("task_id"), data.get("file_url")
        if not task_id or not file_url:
            raise MineruError("服务端未返回 task_id / file_url", "bad_response")

        self._put(file_url, path.read_bytes())

        deadline = time.time() + self.timeout
        poll_url = f"{self.base}/api/v1/agent/parse/{task_id}"
        while time.time() < deadline:
            time.sleep(self.poll)
            try:
                sr = requests.get(poll_url, timeout=30)
            except requests.RequestException:
                continue
            if sr.status_code != 200:
                continue
            sd = sr.json().get("data") or {}
            state = sd.get("state", "")
            if state == "done":
                md_url = sd.get("markdown_url")
                if md_url:
                    md = requests.get(md_url, timeout=self.timeout)
                    if md.status_code == 200:
                        return md.text
                    raise MineruError(f"下载 Markdown 失败 HTTP {md.status_code}",
                                      "md_download")
                if sd.get("content"):
                    return sd["content"]
                raise MineruError("解析完成但没有内容", "empty")
            if state == "failed":
                raise MineruError(f"解析失败: {sd.get('err_msg') or '未知'}",
                                  str(sd.get("err_msg") or "failed"))
            # pending / running / uploading / waiting-file → 继续等
            # Agent 通道不返回页数，(0, 0) 表示"在跑但不知道进度"，
            # 由上层按已用时间给个"已等待 X 秒"的文案。
            if on_progress:
                try:
                    on_progress(0, 0)
                except Exception:
                    logger.debug("进度回调异常（忽略）", exc_info=True)
        raise MineruError(f"等待超时（{self.timeout}s）", "timeout")

    # ------------------------------------------------------------------
    # 上传
    # ------------------------------------------------------------------
    @staticmethod
    def _put(url: str, data: bytes) -> None:
        """PUT 到对象存储。

        必须 `headers={}`：带上 Content-Type 会让 OSS 的签名校验失败
        （这是移植时踩过的坑，注释保留）。
        """
        resp = requests.put(url, data=data, headers={}, timeout=600)
        if resp.status_code not in (200, 201):
            raise MineruError(f"上传失败 HTTP {resp.status_code}",
                              f"upload_{resp.status_code}")
