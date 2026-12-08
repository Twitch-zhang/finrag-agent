"""应用上下文：集中持有配置、数据库、模型、索引与任务队列。"""
import logging
import shutil
import threading
import time

from app.db import Database, new_id, now
from app.index.bm25 import BM25Index, add_words, tokenize
from app.index.chunk_rules import RuleStore
from app.index.vectorstore import create_store
from app.ingest import ocr
from app.llm import DashScopeEmbedder, DashScopeReranker, HashEmbedder, LexicalReranker, LLMClient
from app.local_embed import LocalEmbedder

log = logging.getLogger('finrag')
DEFAULT_KB_ID = 'kb_default'
KB_DELETE_BATCH = 200
INDEX_SYNC_BATCH = 200
INDEX_SYNC_RETRY_S = 60


class AppContext:
    def __init__(self, settings):
        settings.prepare()
        self.s = settings
        self._deleting = set()
        self._deleting_lock = threading.Lock()
        self._closed = threading.Event()
        self._index_sync_wake = threading.Event()
        self._bm25_thread = None
        self.db = Database(settings.db_path)
        self.rules = RuleStore(self.db, settings.config['chunk'])
        self.llm = LLMClient(settings)
        # 向量可独立选择远程 API 或本地 Qwen / BGE；强制离线时仍使用哈希替身。
        if settings.offline:
            self.embedder = HashEmbedder()
        elif settings.embed_provider == 'api':
            self.embedder = DashScopeEmbedder(settings, self.llm) if settings.embed_enabled else HashEmbedder()
        else:
            self.embedder = LocalEmbedder(settings)
        self.reranker = DashScopeReranker(settings, self.llm) if settings.rerank_enabled else LexicalReranker(tokenize)
        self.fallback_reranker = LexicalReranker(tokenize)
        self.vectors = create_store(settings, self.embedder)
        self.bm25 = BM25Index(self.db)
        self._adopt_orphans()
        self._load_indexes()
        from app.tasks import TaskQueue
        self.tasks = TaskQueue(self)
        threading.Thread(target=self._index_sync_loop, name='finrag-index-sync', daemon=True).start()

    def _load_indexes(self):
        names = []
        for row in self.db.query('SELECT DISTINCT company, short_name FROM documents WHERE status="done"'):
            names += [row['company'], row['short_name']]
        add_words([n for n in names if n])
        # 百万级切片首次升级或上次异常退出后要补的文档可能很多，放后台做，不挡服务启动；
        # 补完之前关键词检索可能缺少部分文档，问答结果仍按 documents 表过滤，不会混入错误文档。
        self._bm25_thread = threading.Thread(target=self._sync_bm25, name='finrag-bm25-sync', daemon=True)
        self._bm25_thread.start()

    def _sync_bm25(self):
        try:
            self.bm25.sync_from_chunks()
        except Exception:
            log.exception('BM25 索引后台同步失败，下次启动会重新比对')

    def wait_bm25_sync(self, timeout=600):
        t = self._bm25_thread
        if t is not None:
            t.join(timeout)
        return t is None or not t.is_alive()

    def chunk_ids(self, doc_id):
        return [r['id'] for r in self.db.query('SELECT id FROM chunks WHERE doc_id=? ORDER BY rowid', (doc_id,))]

    def set_documents_enabled(self, doc_ids, enabled):
        """启用 / 停用：documents 与关键词索引在同一事务里改，向量库由后台按 index_dirty 补写。"""
        ids = list(dict.fromkeys(d for d in doc_ids if d))
        ts = now()
        with self.db.transaction() as conn:
            for i in range(0, len(ids), KB_DELETE_BATCH):
                batch = ids[i:i + KB_DELETE_BATCH]
                conn.execute(f'UPDATE documents SET enabled=?, index_dirty=1, updated_at=? '
                             f'WHERE id IN ({",".join("?" * len(batch))})', [int(bool(enabled)), ts, *batch])
                self.bm25.set_docs_enabled(batch, enabled, conn=conn)
        self._index_sync_wake.set()

    def move_document(self, doc_id, kb_id):
        """移库：先在同一事务里改 documents 与关键词索引并标记待同步，再当场改向量库；中途退出由后台补完。"""
        with self.db.transaction() as conn:
            conn.execute('UPDATE documents SET kb_id=?, index_dirty=1, updated_at=? WHERE id=?', (kb_id, now(), doc_id))
            self.bm25.update_doc_kb(doc_id, kb_id, conn=conn)
        self.sync_doc_index(doc_id)

    def sync_doc_index(self, doc_id):
        """按 documents 表把该文档在向量库与关键词索引里的 kb_id / 启用状态改对，成功后清除待同步标记。"""
        row = self.db.one('SELECT kb_id, enabled FROM documents WHERE id=?', (doc_id,))
        if not row:
            return
        kb_id, enabled = row['kb_id'] or '', int(row['enabled'])
        self.vectors.update_doc_meta(doc_id, chunk_ids=self.chunk_ids(doc_id), kb_id=kb_id, enabled=bool(enabled))
        with self.db.transaction() as conn:
            self.bm25.update_doc_kb(doc_id, kb_id, conn=conn)
            self.bm25.set_docs_enabled([doc_id], enabled, conn=conn)
        # 期间又被移库或启停时状态已变，不清标记，留给下一轮
        self.db.execute("UPDATE documents SET index_dirty=0 WHERE id=? AND COALESCE(kb_id, '')=? AND enabled=?",
                        (doc_id, kb_id, enabled))

    def mark_index_dirty(self, doc_id):
        self.db.execute('UPDATE documents SET index_dirty=1 WHERE id=?', (doc_id,))
        self._index_sync_wake.set()

    def _index_sync_loop(self):
        self._index_sync_wake.set()
        while not self._closed.is_set():
            self._index_sync_wake.wait(INDEX_SYNC_RETRY_S)
            self._index_sync_wake.clear()
            if self._closed.is_set():
                return
            try:
                self._drain_index_dirty()
            except Exception:
                log.exception('向量库启用状态同步失败，%d 秒后重试', INDEX_SYNC_RETRY_S)

    def _drain_index_dirty(self):
        """按 rowid 扫一遍待同步文档；扫描期间又变动的文档由下一次唤醒处理。"""
        last = 0
        while not self._closed.is_set():
            rows = self.db.query('SELECT rowid AS rid, id FROM documents WHERE index_dirty=1 AND rowid>? '
                                 'ORDER BY rowid LIMIT ?', (last, INDEX_SYNC_BATCH))
            if not rows:
                return
            for r in rows:
                self.sync_doc_index(r['id'])
            last = rows[-1]['rid']

    def wait_index_sync(self, timeout=30):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.db.one('SELECT 1 AS ok FROM documents WHERE index_dirty=1 LIMIT 1'):
                return True
            self._index_sync_wake.set()
            time.sleep(0.05)
        return False

    def default_kb(self):
        """返回最早创建的知识库；一个都没有时创建“默认知识库”。正在删除的库不算。"""
        row = self.db.one('SELECT id FROM knowledge_bases WHERE deleting=0 ORDER BY created_at, rowid LIMIT 1')
        if row:
            return row['id']
        kb_id = new_id('kb_') if self.db.one('SELECT id FROM knowledge_bases WHERE id=?', (DEFAULT_KB_ID,)) else DEFAULT_KB_ID
        self.db.execute('INSERT OR IGNORE INTO knowledge_bases(id, name, description, created_at, updated_at) '
                        'VALUES(?,?,?,?,?)', (kb_id, '默认知识库', '', now(), now()))
        return kb_id

    def _adopt_orphans(self):
        """升级前上传的文档与会话没有知识库归属，统一归入默认知识库。"""
        kb_id = self.default_kb()
        with self.db.transaction() as conn:
            conn.execute('UPDATE documents SET kb_id=? WHERE kb_id IS NULL', (kb_id,))
            conn.execute('UPDATE sessions SET kb_id=? WHERE kb_id IS NULL', (kb_id,))

    def kb_doc_ids(self, kb_id):
        return [r['id'] for r in self.db.query('SELECT id FROM documents WHERE kb_id=?', (kb_id,))]

    def delete_documents(self, doc_ids):
        """批量删文档：取消解析、向量、检索索引都按整批处理，数据库按批提交，避免长时间锁库。"""
        doc_ids = list(dict.fromkeys(doc_ids))
        self.tasks.cancel_many(doc_ids)
        self.vectors.delete_docs(doc_ids)
        self.bm25.remove_docs(doc_ids)
        for i in range(0, len(doc_ids), KB_DELETE_BATCH):
            batch = doc_ids[i:i + KB_DELETE_BATCH]
            marks = ','.join('?' * len(batch))
            with self.db.transaction() as conn:
                for table in ('blocks', 'sections', 'chunks', 'facts'):
                    conn.execute(f'DELETE FROM {table} WHERE doc_id IN ({marks})', batch)
                conn.execute(f'DELETE FROM documents WHERE id IN ({marks})', batch)
            for doc_id in batch:
                shutil.rmtree(self.doc_dir(doc_id), ignore_errors=True)

    def delete_documents_later(self, doc_ids):
        """把文档移入一个“删除中”的临时库后台删完：列表立即不再显示，重启后也会接着删。"""
        doc_ids = list(dict.fromkeys(doc_ids))
        trash = new_id('kb_del_')
        with self.db.transaction() as conn:
            conn.execute('INSERT INTO knowledge_bases(id, name, description, created_at, updated_at, deleting) '
                         'VALUES(?,?,?,?,?,1)', (trash, '批量删除中', '', now(), now()))
            for i in range(0, len(doc_ids), KB_DELETE_BATCH):
                batch = doc_ids[i:i + KB_DELETE_BATCH]
                conn.execute(f'UPDATE documents SET kb_id=? WHERE id IN ({",".join("?" * len(batch))})',
                             [trash, *batch])
        self._start_kb_delete(trash)

    def delete_kb(self, kb_id):
        """整库删除：优先按 kb_id 整库删向量与 BM25（百万切片下避免拼超长 doc_id 列表），再删文档与会话。"""
        doc_ids = self.kb_doc_ids(kb_id)
        if doc_ids:
            self.tasks.cancel_many(doc_ids)
        if not self.vectors.delete_kb(kb_id):
            self.vectors.delete_docs(doc_ids)
        self.bm25.remove_kb(kb_id)
        if doc_ids:
            # 兜底清理可能存在的旧记录（无 kb_id 或临时移动的）
            self.bm25.remove_docs(doc_ids)
        for i in range(0, len(doc_ids), KB_DELETE_BATCH):
            batch = doc_ids[i:i + KB_DELETE_BATCH]
            marks = ','.join('?' * len(batch))
            with self.db.transaction() as conn:
                for table in ('blocks', 'sections', 'chunks', 'facts'):
                    conn.execute(f'DELETE FROM {table} WHERE doc_id IN ({marks})', batch)
                conn.execute(f'DELETE FROM documents WHERE id IN ({marks})', batch)
            for doc_id in batch:
                shutil.rmtree(self.doc_dir(doc_id), ignore_errors=True)
        with self.db.transaction() as conn:
            conn.execute('DELETE FROM messages WHERE session_id IN (SELECT id FROM sessions WHERE kb_id=?)', (kb_id,))
            conn.execute('DELETE FROM sessions WHERE kb_id=?', (kb_id,))
            conn.execute('DELETE FROM knowledge_bases WHERE id=?', (kb_id,))

    def delete_kb_later(self, kb_id):
        """标记为删除中并在后台删完；列表立即不再显示该库。"""
        self.db.execute('UPDATE knowledge_bases SET deleting=1, updated_at=? WHERE id=?', (now(), kb_id))
        self._start_kb_delete(kb_id)

    def resume_kb_deletes(self):
        for row in self.db.query('SELECT id FROM knowledge_bases WHERE deleting=1'):
            self._start_kb_delete(row['id'])

    def _start_kb_delete(self, kb_id):
        with self._deleting_lock:
            if kb_id in self._deleting:
                return
            self._deleting.add(kb_id)

        def run():
            try:
                log.info('开始后台删除知识库 %s', kb_id)
                self.delete_kb(kb_id)
                log.info('知识库 %s 已删除', kb_id)
            except Exception:
                log.exception('后台删除知识库 %s 失败，重启服务后会继续删除', kb_id)
            finally:
                with self._deleting_lock:
                    self._deleting.discard(kb_id)

        threading.Thread(target=run, name=f'finrag-delete-{kb_id}', daemon=True).start()

    def wait_kb_deletes(self, timeout=600):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._deleting_lock:
                if not self._deleting:
                    return True
            time.sleep(0.05)
        return False

    def get_ocr(self):
        return ocr.get_engine(self.s.ocr_engine)

    def doc_dir(self, doc_id):
        return self.s.files_dir / doc_id

    def index_signature_mismatch(self):
        """切换模型或上次重建中断后需要重建：当前集合应覆盖全部切片。"""
        n_chunks = self.db.one('SELECT COUNT(*) AS n FROM chunks')['n']
        return n_chunks > 0 and self.vectors.count() != n_chunks

    def remove_derived(self, doc_id):
        self.vectors.delete_doc(doc_id)
        self.bm25.remove_doc(doc_id)
        with self.db.transaction() as conn:
            for table in ('blocks', 'sections', 'chunks', 'facts'):
                conn.execute(f'DELETE FROM {table} WHERE doc_id=?', (doc_id,))
        for sub in ('assets', 'mineru', 'cache'):
            shutil.rmtree(self.doc_dir(doc_id) / sub, ignore_errors=True)

    def delete_document(self, doc_id):
        self.remove_derived(doc_id)
        self.db.execute('DELETE FROM documents WHERE id=?', (doc_id,))
        shutil.rmtree(self.doc_dir(doc_id), ignore_errors=True)

    def close(self):
        self._closed.set()
        self._index_sync_wake.set()
        self.tasks.stop()
        self.db.close()
