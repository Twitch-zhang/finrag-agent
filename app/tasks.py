"""后台解析队列：按知识库分队列、轮转调度、全局并发封顶，不同知识库的解析互不阻塞。

- 每个知识库一个待处理队列；工作线程按知识库轮流取任务，一个库批量上传不会堵住其他库。
- 同时解析的文档总数不超过 FINRAG_WORKERS；单个知识库同时解析的文档数不超过 FINRAG_KB_WORKERS。
- 同一文档同一时刻只有一个任务：排队中重复提交会合并；解析中再次提交（如重新解析而取消未及时生效）
  会在当前任务结束后再排队，不会出现两个线程同时解析同一文档。
- 支持取消与服务重启后续跑。
"""
from collections import Counter, OrderedDict, deque
import logging
import threading
import time
import traceback

from app.db import now
from app.ingest.pdf_parser import Cancelled
from app.pipeline import ingest_document, rechunk_document

log = logging.getLogger('finrag.tasks')


class TaskQueue:
    def __init__(self, ctx):
        self.ctx = ctx
        self.workers = max(1, int(ctx.s.workers or 1))
        self.kb_limit = max(1, min(int(getattr(ctx.s, 'kb_workers', 1) or 1), self.workers))
        self.cond = threading.Condition()
        self.pending = OrderedDict()     # kb_id -> deque[doc_id]；顺序即轮转顺序
        self.queued = {}                 # doc_id -> kb_id（排队中）
        self.running = {}                # doc_id -> kb_id（解析中）
        self.kb_running = Counter()      # kb_id -> 解析中的文档数
        self.rerun = set()               # 解析中又被提交的文档，结束后重新排队
        self.rechunk = set()             # 只重新切片（不重新解析）的文档；同一文档又要完整解析时以完整解析为准
        self.cancel_events = {}
        self.threads = []
        self._generation = 0             # stop() 后旧线程据此退出，避免 start() 后线程数翻倍

    # ---- 生命周期 ----
    def start(self):
        with self.cond:
            if self.threads:
                return
            self._generation += 1
            gen = self._generation
            self.threads = [threading.Thread(target=self._loop, args=(gen,), name=f'finrag-worker-{i}', daemon=True)
                            for i in range(self.workers)]
        for t in self.threads:
            t.start()
        log.info('解析队列已启动：全局并发 %d，单库并发 %d', self.workers, self.kb_limit)
        self._resume()

    def stop(self):
        """通知工作线程退出：正在解析的文档做完当前这一份，排队中的保持 queued，下次启动时续跑。"""
        with self.cond:
            self._generation += 1
            self.threads = []
            self.cond.notify_all()

    def _resume(self):
        rows = self.ctx.db.query("SELECT id, kb_id, stage FROM documents WHERE status IN ('queued','parsing','indexing') "
                                 "AND COALESCE(kb_id,'') NOT IN (SELECT id FROM knowledge_bases WHERE deleting=1) "
                                 'ORDER BY created_at')
        for row in rows:
            if self.ctx.s.auto_resume:
                rechunk_only = row.get('stage') == 'rechunk'
                next_stage = 'rechunk' if rechunk_only else 'queued'
                self.ctx.db.execute("UPDATE documents SET status='queued', stage=?, progress=0, "
                                    "message='服务重启后重新排队' WHERE id=?", (next_stage, row['id']))
                self.submit(row['id'], row.get('kb_id') or '', rechunk_only=rechunk_only)
            else:
                self.ctx.db.execute("UPDATE documents SET status='failed', error='服务重启导致中断，请重新解析' "
                                    'WHERE id=?', (row['id'],))

    # ---- 提交与取消 ----
    def _kb_of(self, doc_id):
        row = self.ctx.db.one('SELECT kb_id FROM documents WHERE id=?', (doc_id,))
        return (row or {}).get('kb_id') or ''

    def submit(self, doc_id, kb_id=None, rechunk_only=False):
        if kb_id is None:
            kb_id = self._kb_of(doc_id)
        with self.cond:
            if not rechunk_only:
                self.rechunk.discard(doc_id)
            elif doc_id not in self.queued and doc_id not in self.rerun:
                self.rechunk.add(doc_id)
            self._enqueue(doc_id, kb_id)

    def _enqueue(self, doc_id, kb_id):
        """调用方持有 self.cond。"""
        if doc_id in self.running:
            self.rerun.add(doc_id)
            return
        if doc_id in self.queued:
            return
        self.cancel_events[doc_id] = threading.Event()
        self.queued[doc_id] = kb_id
        self.pending.setdefault(kb_id, deque()).append(doc_id)
        self.cond.notify_all()

    def cancel(self, doc_id, wait=15):
        """排队中的直接移出队列；解析中的发出取消信号，并最多等待 wait 秒让它停下。"""
        with self.cond:
            self.rerun.discard(doc_id)
            self.rechunk.discard(doc_id)
            kb_id = self.queued.pop(doc_id, None)
            if kb_id is not None:
                dq = self.pending.get(kb_id)
                if dq is not None:
                    try:
                        dq.remove(doc_id)
                    except ValueError:
                        pass
                    if not dq:
                        del self.pending[kb_id]
                self.cancel_events.pop(doc_id, None)
                self.cond.notify_all()      # 唤醒 wait_idle
                return
            event = self.cancel_events.get(doc_id)
            if event:
                event.set()
            deadline = time.monotonic() + wait
            while doc_id in self.running:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.cond.wait(remaining)

    def cancel_many(self, doc_ids, wait=15):
        """批量取消：排队中的一次移出，解析中的统一发信号，总共最多等 wait 秒。"""
        drop = set(doc_ids)
        with self.cond:
            self.rerun -= drop
            self.rechunk -= drop
            for kb_id in list(self.pending):
                dq = self.pending[kb_id]
                kept = deque(d for d in dq if d not in drop)
                if len(kept) == len(dq):
                    continue
                if kept:
                    self.pending[kb_id] = kept
                else:
                    del self.pending[kb_id]
            for doc_id in [d for d in self.queued if d in drop]:
                self.queued.pop(doc_id, None)
                self.cancel_events.pop(doc_id, None)
            running = [d for d in self.running if d in drop]
            for doc_id in running:
                event = self.cancel_events.get(doc_id)
                if event:
                    event.set()
            self.cond.notify_all()
            deadline = time.monotonic() + wait
            while any(d in self.running for d in running):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.cond.wait(remaining)

    # ---- 调度 ----
    def _pick(self):
        """按知识库轮转取下一个任务，跳过已达单库并发上限的库；调用方持有 self.cond。"""
        for kb_id in list(self.pending):
            if self.kb_running[kb_id] >= self.kb_limit:
                continue
            dq = self.pending[kb_id]
            doc_id = dq.popleft()
            if dq:
                self.pending.move_to_end(kb_id)     # 本库还有任务：排到末尾，先轮到其他库
            else:
                del self.pending[kb_id]
            del self.queued[doc_id]
            return kb_id, doc_id
        return None

    def _loop(self, gen):
        while True:
            with self.cond:
                task = None
                while gen == self._generation:
                    task = self._pick()
                    if task is not None:
                        break
                    self.cond.wait()
                if task is None:
                    return
                kb_id, doc_id = task
                event = self.cancel_events.get(doc_id) or threading.Event()
                self.running[doc_id] = kb_id
                self.kb_running[kb_id] += 1
                job = rechunk_document if doc_id in self.rechunk else ingest_document
                self.rechunk.discard(doc_id)
            try:
                job(self.ctx, doc_id, event)
            except Cancelled:
                log.info('文档 %s 已取消', doc_id)
            except Exception as exc:
                log.error('文档 %s 解析失败：%s\n%s', doc_id, exc, traceback.format_exc())
                try:
                    self.ctx.db.execute("UPDATE documents SET status='failed', stage='failed', error=?, "
                                        'updated_at=? WHERE id=?', (str(exc)[:1000], now(), doc_id))
                except Exception:
                    pass
            finally:
                new_kb = None
                if doc_id in self.rerun:
                    try:
                        new_kb = self._kb_of(doc_id)   # 排队期间可能被移动到其他知识库
                    except Exception:
                        new_kb = None
                with self.cond:
                    self.running.pop(doc_id, None)
                    self.kb_running[kb_id] -= 1
                    if self.kb_running[kb_id] <= 0:
                        del self.kb_running[kb_id]
                    if self.cancel_events.get(doc_id) is event:
                        self.cancel_events.pop(doc_id, None)
                    if doc_id in self.rerun:
                        self.rerun.discard(doc_id)
                        self._enqueue(doc_id, kb_id if new_kb is None else new_kb)
                    self.cond.notify_all()

    def wait_idle(self, timeout=600):
        deadline = time.monotonic() + timeout
        with self.cond:
            while self.queued or self.running:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self.cond.wait(remaining)
            return True
