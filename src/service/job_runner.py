"""入库任务执行器：把"上传即等待"改成"上传即返回，后台慢慢跑"。

## 为什么需要它

PDF 走 MinerU 要几分钟，同步 HTTP 请求只能一直挂着：浏览器看不到任何进度，
用户分不清"在解析"和"卡死了"，刷新一下就重复上传。前端能画的进度条，
前提是**有地方把进度记下来**——就是 `jobs` 表。

## 为什么单线程串行

* faiss 是进程内单写者，两个文档同时 `add` 会在保存上互相踩；
* 编码本身就把 CPU 打满，并发只会让每个任务的进度都变慢；
* 队列长度天然就是"前面还有几份在等"，前端可以直接说清楚。

## 崩溃恢复

进程重启时 `sweep_stale()` 把上次留下的 `queued/running` 任务标失败，
并清理卡在 `parsing/indexing` 的文档（它们的 chunk 是半成品，不能留着被检索）。
不做这一步，界面上就会出现"永远索引中、0 块"的幽灵行。
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Any, Callable, Dict, Optional

from src.core import db, log
from src.core.repo import ChunkRepo, DocRepo, JobRepo

logger = log.get("jobs")


class JobRunner:
    """单例。第一个任务提交时惰性启动工作线程（不在 import 时起线程）。"""

    _inst: Optional["JobRunner"] = None
    _inst_lock = threading.Lock()

    def __init__(self) -> None:
        self._q: "queue.Queue[dict]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._start_lock = threading.Lock()
        # job_id -> (上次写入的百分比, 时间)。只在工作线程里读写，无需加锁
        self._throttle: Dict[int, tuple] = {}

    @classmethod
    def instance(cls) -> "JobRunner":
        if cls._inst is None:
            with cls._inst_lock:
                if cls._inst is None:
                    cls._inst = cls()
        return cls._inst

    # ------------------------------------------------------------------
    # 对外
    # ------------------------------------------------------------------
    def start(self) -> None:
        with self._start_lock:
            if self._thread and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._loop, name="kb-job-runner", daemon=True)
            self._thread.start()
            logger.info("任务执行器已启动（单线程串行）")

    def submit(self, job_id: int, fn: Callable[[], Any], tenant: str,
               kb_id: str = "") -> int:
        """入队一个任务。返回入队后队列里的待处理数（含刚提交的）。"""
        self.start()
        self._q.put({"job_id": job_id, "fn": fn, "tenant": tenant, "kb_id": kb_id})
        return self._q.qsize()

    def pending(self) -> int:
        return self._q.qsize()

    def reporter(self, job_id: int, tenant: str) -> Callable[[int, str], None]:
        """给 pipeline 用的进度回调，带节流。

        为什么要节流：编码 374 块会回调 47 次（每批 8 块），每次都 UPDATE 一次
        SQLite 会把这个任务自己的速度拖慢。0.7 秒或 2 个百分点写一次，
        人眼看进度条完全够用。
        """
        def emit(pct: int, message: str) -> None:
            now = time.time()
            last_pct, last_ts = self._throttle.get(job_id, (-1, 0.0))
            if pct < 100 and (pct - last_pct) < 2 and (now - last_ts) < 0.7:
                return
            self._throttle[job_id] = (pct, now)
            try:
                JobRepo(tenant).update(job_id, progress=int(pct), message=message[:300])
            except Exception:       # 进度写不进去就算了，别影响入库
                logger.debug("进度写库失败 job=%s", job_id, exc_info=True)
        return emit

    # ------------------------------------------------------------------
    # 工作线程
    # ------------------------------------------------------------------
    def _loop(self) -> None:
        while True:
            item = self._q.get()
            job_id = item["job_id"]
            tenant = item["tenant"]
            repo = JobRepo(tenant)
            t0 = time.time()
            try:
                repo.update(job_id, status="running", started_at=db.utcnow(),
                            progress=1, message="开始处理")
                result = item["fn"]()
                msg, status = self._done_message(result)
                repo.update(job_id, status=status, progress=100,
                            finished_at=db.utcnow(), message=msg)
                logger.info("任务完成 job=%s 用时 %.1fs %s",
                            job_id, time.time() - t0, msg)
            except Exception as exc:
                logger.exception("任务失败 job=%s", job_id)
                repo.update(job_id, status="failed", finished_at=db.utcnow(),
                            message=str(exc)[:400] or "未知错误")
            finally:
                self._throttle.pop(job_id, None)
                self._q.task_done()

    @staticmethod
    def _done_message(result: Any) -> tuple:
        """把入库返回值翻译成一句人话。跳过的也要说清楚，否则像失败了。"""
        if isinstance(result, dict):
            if result.get("skipped"):
                reason = result.get("reason")
                if reason == "duplicate":
                    return "文件内容已存在，已跳过（未重复入库）", "done"
                return f"已跳过：{reason or '未知原因'}", "done"
            chunks = result.get("chunks")
            if chunks is not None:
                return f"完成 · {chunks} 块已入库", "done"
        return "完成", "done"


# ---------------------------------------------------------------------
# 启动清理
# ---------------------------------------------------------------------
def sweep_stale(tenant_id: Optional[str] = None, max_age_sec: int = 0) -> Dict[str, int]:
    """清理上次进程留下的僵尸任务与半成品文档。

    只在服务启动时调用一次。    判定"僵尸"不需要看时间戳：进程刚起来，
    任何 `queued/running` 的任务都不可能有活着的执行者。
    """
    stats = {"jobs": 0, "docs": 0, "chunks": 0, "versions": 0}
    now = db.utcnow()

    rows = db.query(
        "SELECT id, kb_id FROM jobs WHERE status IN ('queued','running')"
        + (" AND tenant_id=?" if tenant_id else ""),
        (tenant_id,) if tenant_id else ())
    for r in rows:
        db.execute(
            "UPDATE jobs SET status='failed', message=?, finished_at=? WHERE id=?",
            ("服务重启，任务中断，请重新上传", now, int(r["id"])))
        stats["jobs"] += 1

    # 卡在 building 的索引版本：单进程模型下启动时不可能有正在写的重建。
    # 同步时代重建不可中断，从不会残留；任务化后"重启打断重建"是正常现象，
    # 不清的话这些版本永远挂着 building，排查时像有任务在跑。只标状态不动
    # 文件——没写完的 faiss 不会被 activate 指向，版本号也不会被复用。
    vrows = db.query(
        "SELECT id FROM index_versions WHERE status='building'"
        + (" AND tenant_id=?" if tenant_id else ""),
        (tenant_id,) if tenant_id else ())
    for r in vrows:
        db.execute("UPDATE index_versions SET status='failed' WHERE id=?",
                   (int(r["id"]),))
    stats["versions"] = len(vrows)

    # 卡在 parsing/indexing 的文档：chunk 可能已写一半、索引没写完，
    # 留着就是"永远索引中、0 块"。标 error 并清掉残留分块，让用户能重传。
    stuck = db.query(
        "SELECT tenant_id, kb_id, doc_id FROM documents "
        "WHERE status IN ('parsing','indexing')"
        + (" AND tenant_id=?" if tenant_id else ""),
        (tenant_id,) if tenant_id else ())
    if stuck:
        from src.index import fts as fts_mod
        from src.index.manager import IndexManager

        index = IndexManager.instance()
        for r in stuck:
            tid, kb, doc = r["tenant_id"], r["kb_id"], r["doc_id"]
            try:
                repo = ChunkRepo(tid)
                ids = repo.ids_by_doc(kb, doc)
                if ids:
                    with db.transaction():
                        repo.hard_delete_by_doc(kb, doc)
                        fts_mod.delete(ids)
                    stats["chunks"] += len(ids)
                DocRepo(tid).set_status(
                    kb, doc, "error",
                    error="服务重启，上次入库未完成，请删除后重新上传")
                stats["docs"] += 1
            except Exception:
                logger.exception("清理僵尸文档失败 kb=%s doc=%s", kb, doc)
        try:
            index.invalidate()
        except Exception:
            pass

    if stats["jobs"] or stats["docs"]:
        logger.warning("启动清理：失败任务 %s 个 / 僵尸文档 %s 篇 / 残留分块 %s 块",
                       stats["jobs"], stats["docs"], stats["chunks"])
    return stats
