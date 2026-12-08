"""PyMuPDF 全局锁。

PyMuPDF 官方文档明确不支持多线程并发调用（底层 MuPDF 有全局缓存，即使各线程打开不同文档，
也可能结果错误甚至进程崩溃）。多个文档并行解析、页面预览接口与后台解析同时运行时，
所有 fitz 调用都经由 MUPDF 串行。

锁的粒度控制在“单页 / 单次渲染”：页与页之间释放，多个文档的解析交替推进；
大模型转写、图片描述、OCR 识别、向量化等耗时环节都在锁外执行，仍能并行。

用公平（先到先得）的可重入锁：普通 Lock 释放后往往被同一线程立即抢回，
一个大文档逐页解析时会把其他文档饿死。
"""
from collections import deque
import threading


class FairRLock:
    def __init__(self):
        self._cond = threading.Condition(threading.Lock())
        self._waiters = deque()
        self._owner = None
        self._depth = 0

    def acquire(self):
        me = threading.get_ident()
        with self._cond:
            if self._owner == me:
                self._depth += 1
                return True
            if self._owner is None and not self._waiters:
                self._owner, self._depth = me, 1
                return True
            ticket = object()
            self._waiters.append(ticket)
            try:
                while not (self._owner is None and self._waiters[0] is ticket):
                    self._cond.wait()
            except BaseException:
                self._waiters.remove(ticket)
                self._cond.notify_all()
                raise
            self._waiters.popleft()
            self._owner, self._depth = me, 1
            return True

    def release(self):
        with self._cond:
            if self._owner != threading.get_ident():
                raise RuntimeError('释放了未持有的 MuPDF 锁')
            self._depth -= 1
            if self._depth == 0:
                self._owner = None
                self._cond.notify_all()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_exc):
        self.release()
        return False


MUPDF = FairRLock()
