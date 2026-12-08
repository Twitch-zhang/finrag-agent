"""解析队列：知识库之间互不阻塞、轮转调度、并发上限、去重/重跑/取消，以及 MuPDF 公平锁。"""
from collections import Counter
import threading
import time
from types import SimpleNamespace

from app import tasks
from app.ingest.mupdf import FairRLock
from app.tasks import TaskQueue


class FakeDB:
    def __init__(self, kbs):
        self.kbs = kbs
        self.executed = []

    def one(self, _sql, params=()):
        kb = self.kbs.get(params[0])
        return {'kb_id': kb} if kb else None

    def query(self, _sql, _params=()):
        return []

    def execute(self, sql, params=()):
        self.executed.append((sql, params))
        return 0


def make_queue(kbs, workers, kb_workers):
    s = SimpleNamespace(workers=workers, kb_workers=kb_workers, auto_resume=True)
    return TaskQueue(SimpleNamespace(s=s, db=FakeDB(kbs)))


class Recorder:
    """替代 ingest_document：记录开始顺序与并发情况；block 中的文档会停住直到放行。"""

    def __init__(self, kbs, block=(), delay=0.0):
        self.kbs, self.delay = kbs, delay
        self.lock = threading.Lock()
        self.order = []
        self.active = Counter()          # doc_id -> 正在运行的份数
        self.kb_active = Counter()
        self.max_total = 0
        self.max_per_doc = Counter()
        self.max_per_kb = Counter()
        self.gates = {d: threading.Event() for d in block}
        self.started = {}

    def _started(self, doc_id):
        with self.lock:
            return self.started.setdefault(doc_id, threading.Event())

    def wait_started(self, doc_id, timeout=5):
        return self._started(doc_id).wait(timeout)

    def release_all(self):
        for g in self.gates.values():
            g.set()

    def __call__(self, _ctx, doc_id, _cancel_event):
        kb = self.kbs.get(doc_id)
        with self.lock:
            self.order.append(doc_id)
            self.active[doc_id] += 1
            self.kb_active[kb] += 1
            self.max_per_doc[doc_id] = max(self.max_per_doc[doc_id], self.active[doc_id])
            self.max_per_kb[kb] = max(self.max_per_kb[kb], self.kb_active[kb])
            self.max_total = max(self.max_total, sum(self.active.values()))
        self._started(doc_id).set()
        try:
            gate = self.gates.get(doc_id)
            if gate is not None:
                assert gate.wait(10)
            if self.delay:
                time.sleep(self.delay)
        finally:
            with self.lock:
                self.active[doc_id] -= 1
                self.kb_active[kb] -= 1


def test_other_kb_starts_while_kb_a_is_busy(monkeypatch):
    kbs = {f'a{i}': 'A' for i in range(5)} | {'b0': 'B'}
    rec = Recorder(kbs, block=kbs)
    monkeypatch.setattr(tasks, 'ingest_document', rec)
    tq = make_queue(kbs, workers=2, kb_workers=1)
    tq.start()
    try:
        for i in range(5):
            tq.submit(f'a{i}')
        tq.submit('b0')
        # B 不必等 A 的 5 个文档解析完：A 正在解析第 1 个时，B 已经开始
        assert rec.wait_started('a0') and rec.wait_started('b0')
        time.sleep(0.2)
        assert sorted(rec.order) == ['a0', 'b0']          # A 受单库上限约束，a1 还在排队
        rec.release_all()
        assert tq.wait_idle(5)
    finally:
        rec.release_all()
        tq.stop()
    assert [d for d in rec.order if d.startswith('a')] == [f'a{i}' for i in range(5)]   # 库内保持上传顺序
    assert rec.max_per_kb['A'] == 1 and max(rec.max_per_doc.values()) == 1


def test_round_robin_between_kbs(monkeypatch):
    kbs = {'a1': 'A', 'a2': 'A', 'a3': 'A', 'b1': 'B', 'b2': 'B'}
    rec = Recorder(kbs)
    monkeypatch.setattr(tasks, 'ingest_document', rec)
    tq = make_queue(kbs, workers=1, kb_workers=1)
    for d in ['a1', 'a2', 'a3', 'b1', 'b2']:      # 先全部入队再启动，顺序确定
        tq.submit(d)
    tq.start()
    try:
        assert tq.wait_idle(5)
    finally:
        tq.stop()
    assert rec.order == ['a1', 'b1', 'a2', 'b2', 'a3']


def test_global_and_per_kb_limits(monkeypatch):
    kbs = {f'{k}{i}': k.upper() for k in 'abc' for i in range(4)}
    rec = Recorder(kbs, delay=0.05)
    monkeypatch.setattr(tasks, 'ingest_document', rec)
    tq = make_queue(kbs, workers=3, kb_workers=2)
    tq.start()
    try:
        for d in kbs:
            tq.submit(d)
        assert tq.wait_idle(10)
    finally:
        tq.stop()
    assert sorted(rec.order) == sorted(kbs)
    assert rec.max_total <= 3 and max(rec.max_per_kb.values()) <= 2


def test_duplicate_submit_while_queued_runs_once(monkeypatch):
    kbs = {'x': 'A', 'y': 'A'}
    rec = Recorder(kbs, block=['x'])
    monkeypatch.setattr(tasks, 'ingest_document', rec)
    tq = make_queue(kbs, workers=1, kb_workers=1)
    tq.start()
    try:
        tq.submit('x')
        assert rec.wait_started('x')
        tq.submit('y')
        tq.submit('y')                    # 排队中重复提交（如连续点两次“重新解析”）
        rec.release_all()
        assert tq.wait_idle(5)
    finally:
        rec.release_all()
        tq.stop()
    assert rec.order == ['x', 'y']


def test_resubmit_while_running_reruns_after_finish(monkeypatch):
    kbs = {'d': 'A'}
    rec = Recorder(kbs, block=['d'])
    monkeypatch.setattr(tasks, 'ingest_document', rec)
    tq = make_queue(kbs, workers=2, kb_workers=2)
    tq.start()
    try:
        tq.submit('d')
        assert rec.wait_started('d')
        tq.cancel('d', wait=0.1)          # 模拟模型调用卡住，取消没能在等待时间内生效
        tq.submit('d')                    # 重新解析
        time.sleep(0.2)
        assert rec.order == ['d']         # 不会有第二个线程同时解析同一文档
        rec.release_all()
        assert tq.wait_idle(5)
    finally:
        rec.release_all()
        tq.stop()
    assert rec.order == ['d', 'd'] and rec.max_per_doc['d'] == 1


def test_cancel_queued_document(monkeypatch):
    kbs = {'x': 'A', 'y': 'A'}
    rec = Recorder(kbs, block=['x'])
    monkeypatch.setattr(tasks, 'ingest_document', rec)
    tq = make_queue(kbs, workers=1, kb_workers=1)
    tq.start()
    try:
        tq.submit('x')
        assert rec.wait_started('x')
        tq.submit('y')
        started = time.monotonic()
        tq.cancel('y')                    # 排队中的直接移出，不必等待
        assert time.monotonic() - started < 1
        rec.release_all()
        assert tq.wait_idle(5)
    finally:
        rec.release_all()
        tq.stop()
    assert rec.order == ['x']


def test_failure_marks_document_failed(monkeypatch):
    kbs = {'bad': 'A', 'ok': 'A'}

    def fake(_ctx, doc_id, _event):
        if doc_id == 'bad':
            raise RuntimeError('解析炸了')

    monkeypatch.setattr(tasks, 'ingest_document', fake)
    tq = make_queue(kbs, workers=1, kb_workers=1)
    tq.start()
    try:
        tq.submit('bad')
        tq.submit('ok')
        assert tq.wait_idle(5)
    finally:
        tq.stop()
    failed = [p for sql, p in tq.ctx.db.executed if "status='failed'" in sql]
    assert len(failed) == 1 and failed[0][0] == '解析炸了' and failed[0][2] == 'bad'


def test_stop_keeps_pending_and_restart_resumes(monkeypatch):
    kbs = {'x': 'A', 'y': 'A'}
    rec = Recorder(kbs, block=['x'])
    monkeypatch.setattr(tasks, 'ingest_document', rec)
    tq = make_queue(kbs, workers=1, kb_workers=1)
    tq.start()
    try:
        tq.submit('x')
        assert rec.wait_started('x')
        tq.submit('y')
        tq.stop()                         # 当前文档做完即退出，排队中的不再处理
        rec.release_all()
        time.sleep(0.3)
        assert rec.order == ['x'] and 'y' in tq.queued
        tq.start()                        # 重新启动后继续处理
        assert tq.wait_idle(5)
    finally:
        rec.release_all()
        tq.stop()
    assert rec.order == ['x', 'y']


def test_fair_lock_is_reentrant_and_fifo():
    lock = FairRLock()
    with lock:
        with lock:                        # 可重入
            pass
    order = []
    lock.acquire()

    def contender(name, delay):
        time.sleep(delay)
        with lock:
            order.append(name)

    threads = [threading.Thread(target=contender, args=(n, d)) for n, d in (('t1', 0.0), ('t2', 0.1))]
    for t in threads:
        t.start()
    time.sleep(0.3)                       # 两个线程都已排队
    lock.release()
    # 释放后立即再抢：公平锁下要排到已等待的 t1、t2 之后
    lock.acquire()
    order.append('main')
    lock.release()
    for t in threads:
        t.join(5)
    assert order == ['t1', 't2', 'main']
