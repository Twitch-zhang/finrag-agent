"""jieba 分词（加载金融词典）与磁盘持久化 SQLite FTS5 BM25 索引。

采用 SQLite FTS5 + 轻量元数据表（bm25_meta）替代纯内存 Python 倒排表：
- 服务重启零加载、几乎零常驻内存，可稳定支撑几十 GB 文档对应的数百万级切片；
- 支持按 kb_id / doc_id / exclude_doc_ids / 启用状态过滤与文档移库同步；
- 启动时按文档逐个比对切片数、所属知识库与启用状态，只补有差异的文档；
- 保留 jieba + 金融词典分词结果，确保中文金融术语与数字召回精度。
"""
from collections import defaultdict
import logging
from pathlib import Path
import re
import sqlite3
import threading
import warnings

with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    import jieba

from app.finance.normalize import to_halfwidth

jieba.setLogLevel(logging.WARNING)
log = logging.getLogger('finrag.bm25')
_dict_lock = threading.Lock()
_dict_loaded = False
STOPWORDS = set('的 了 和 与 及 或 是 在 为 对 等 中 之 其 该 本 有 被 将 并 由 于 以 上 下 也 而 但 这 那 '
                '哪些 什么 多少 如何 怎么 怎样 是否 请问 请 吗 呢 吧 啊 情况 相关 有关 一下 分别'.split())
_PUNCT = re.compile(r'^[\W_]+$')
_SQL_BATCH = 400
_MAX_QUERY_TERMS = 40

FTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS bm25_meta(
  rowid INTEGER PRIMARY KEY AUTOINCREMENT,
  chunk_id TEXT UNIQUE NOT NULL,
  doc_id TEXT NOT NULL,
  kb_id TEXT NOT NULL DEFAULT '',
  enabled INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_bm25_kb ON bm25_meta(kb_id);
CREATE VIRTUAL TABLE IF NOT EXISTS bm25_fts USING fts5(tokens, tokenize='unicode61');
"""
# 覆盖索引：按文档统计（启动比对）与按 doc_id 删改都走它
FTS_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_bm25_doc_state ON bm25_meta(doc_id, kb_id, enabled);
DROP INDEX IF EXISTS idx_bm25_doc;
"""


def _ensure_dict():
    global _dict_loaded
    if _dict_loaded:
        return
    with _dict_lock:
        if not _dict_loaded:
            jieba.load_userdict(str(Path(__file__).resolve().parents[1] / 'finance' / 'fin_terms.txt'))
            _dict_loaded = True


def add_words(words):
    _ensure_dict()
    for w in words:
        if w and len(w) >= 2:
            jieba.add_word(w, freq=50000)


def tokenize(text):
    _ensure_dict()
    text = to_halfwidth(text or '').lower()
    out = []
    for w in jieba.cut_for_search(text):
        w = w.strip()
        if not w or w in STOPWORDS or _PUNCT.match(w):
            continue
        out.append(w)
    return out


def _tokens_str(tokens):
    if isinstance(tokens, str):
        return tokens
    return ' '.join(t for t in (tokens or ()) if t)


def _fts_query(tokens):
    """将分词列表转为安全的 FTS5 MATCH 表达式（词项间 OR 匹配，避免特殊字符触发语法错）。"""
    seen, parts = set(), []
    for raw in tokens or ():
        t = str(raw).replace('"', '').replace('\x00', '').strip()
        if not t or _PUNCT.match(t) or t in seen:
            continue
        seen.add(t)
        parts.append(f'"{t}"')
        if len(parts) >= _MAX_QUERY_TERMS:
            break
    return ' OR '.join(parts)


class _MemDB:
    """无外部 Database 时用于单元测试的内存 SQLite 包装。"""
    def __init__(self):
        self._conn_obj = sqlite3.connect(':memory:', check_same_thread=False)
        self._conn_obj.row_factory = sqlite3.Row
        self._lock = threading.RLock()

    def _conn(self):
        return self._conn_obj

    def transaction(self):
        from contextlib import contextmanager

        @contextmanager
        def _tx():
            with self._lock:
                try:
                    yield self._conn_obj
                    self._conn_obj.commit()
                except BaseException:
                    self._conn_obj.rollback()
                    raise
        return _tx()

    def query(self, sql, params=()):
        with self._lock:
            return [dict(r) for r in self._conn_obj.execute(sql, params).fetchall()]

    def one(self, sql, params=()):
        with self._lock:
            r = self._conn_obj.execute(sql, params).fetchone()
            return dict(r) if r else None


class BM25Index:
    """磁盘持久化 SQLite FTS5 BM25 索引（共享 Database 的 WAL 并发连接）。"""

    def __init__(self, db=None):
        self.db = db if db is not None else _MemDB()
        self._sync_lock = threading.Lock()
        self.sync_state = {'running': False, 'total_docs': 0, 'done_docs': 0, 'error': None}
        with self.db.transaction() as conn:
            conn.executescript(FTS_SCHEMA)
            if 'enabled' not in {r[1] for r in conn.execute('PRAGMA table_info(bm25_meta)')}:
                # 旧版索引没有启用状态：先全部记为启用，启动比对时按 documents 表改正
                conn.execute('ALTER TABLE bm25_meta ADD COLUMN enabled INTEGER NOT NULL DEFAULT 1')
            conn.executescript(FTS_INDEXES)

    def sync_from_chunks(self):
        """按文档比对 chunks 表与 FTS5（切片数、所属知识库、启用状态），只重建有差异的文档、删掉多余的文档。
        返回处理的文档数；全部一致时为 0。可在后台线程运行，单个文档的重建在一个写事务内完成。"""
        with self._sync_lock:
            state = self.sync_state
            state.update(running=True, total_docs=0, done_docs=0, error=None)
            try:
                want = {r['doc_id']: r['n'] for r in self.db.query(
                    'SELECT doc_id, COUNT(*) AS n FROM chunks GROUP BY doc_id')}
                docs = {r['id']: (r['kb_id'] or '', int(r['enabled'])) for r in self.db.query(
                    'SELECT id, kb_id, enabled FROM documents')}
                have = defaultdict(list)
                for r in self.db.query('SELECT doc_id, kb_id, enabled, COUNT(*) AS n FROM bm25_meta '
                                       'GROUP BY doc_id, kb_id, enabled'):
                    have[r['doc_id']].append((r['kb_id'], int(r['enabled']), r['n']))
                stale = [d for d in have if d not in want]
                todo = [d for d, n in want.items() if have.get(d) != [(*docs.get(d, ('', 1)), n)]]
                state['total_docs'] = len(stale) + len(todo)
                if not state['total_docs']:
                    return 0
                log.info('同步 FTS5 BM25 索引：%d 份文档需重建，%d 份文档需删除', len(todo), len(stale))
                self.remove_docs(stale)
                state['done_docs'] = len(stale)
                for doc_id in todo:
                    self._rebuild_doc(doc_id)
                    state['done_docs'] += 1
                log.info('FTS5 BM25 索引同步完成：处理 %d 份文档', state['total_docs'])
                return state['total_docs']
            except Exception as exc:
                state['error'] = str(exc)[:500]
                raise
            finally:
                state['running'] = False

    def _rebuild_doc(self, doc_id):
        # 先执行 DELETE 开启写事务，之后读到的切片与文档状态在本事务内不会被其他写入改动
        with self.db.transaction() as conn:
            conn.execute('DELETE FROM bm25_fts WHERE rowid IN (SELECT rowid FROM bm25_meta WHERE doc_id=?)', (doc_id,))
            conn.execute('DELETE FROM bm25_meta WHERE doc_id=?', (doc_id,))
            doc = conn.execute('SELECT kb_id, enabled FROM documents WHERE id=?', (doc_id,)).fetchone()
            kb_id, enabled = ((doc[0] or ''), int(doc[1])) if doc else ('', 1)
            for chunk_id, tokens in conn.execute(
                    'SELECT id, tokens FROM chunks WHERE doc_id=? ORDER BY rowid', (doc_id,)).fetchall():
                cur = conn.execute('INSERT INTO bm25_meta(chunk_id, doc_id, kb_id, enabled) VALUES(?,?,?,?)',
                                   (chunk_id, doc_id, kb_id, enabled))
                conn.execute('INSERT INTO bm25_fts(rowid, tokens) VALUES(?,?)', (cur.lastrowid, tokens or ''))

    def add(self, chunk_id, doc_id, tokens, kb_id='', enabled=True):
        self.add_many([(chunk_id, doc_id, kb_id or '', tokens, enabled)])

    def add_many(self, items):
        """批量写入：items 为 [(chunk_id, doc_id, kb_id, tokens[, enabled]), ...]，enabled 缺省为启用。"""
        if not items:
            return
        with self.db.transaction() as conn:
            # 替换已存在的 chunk_id（单条覆盖或幂等写入）
            cids = [it[0] for it in items]
            for i in range(0, len(cids), _SQL_BATCH):
                part = cids[i:i + _SQL_BATCH]
                marks = ','.join('?' * len(part))
                old = [r[0] for r in conn.execute(f'SELECT rowid FROM bm25_meta WHERE chunk_id IN ({marks})', part)]
                if old:
                    omarks = ','.join('?' * len(old))
                    conn.execute(f'DELETE FROM bm25_fts WHERE rowid IN ({omarks})', old)
                    conn.execute(f'DELETE FROM bm25_meta WHERE rowid IN ({omarks})', old)
            for item in items:
                chunk_id, doc_id, kb_id, tokens = item[:4]
                enabled = int(bool(item[4])) if len(item) > 4 else 1
                cur = conn.execute('INSERT INTO bm25_meta(chunk_id, doc_id, kb_id, enabled) VALUES(?,?,?,?)',
                                   (chunk_id, doc_id, kb_id or '', enabled))
                conn.execute('INSERT INTO bm25_fts(rowid, tokens) VALUES(?,?)',
                             (cur.lastrowid, _tokens_str(tokens)))

    def remove_doc(self, doc_id):
        self.remove_docs([doc_id])

    def remove_docs(self, doc_ids):
        ids = list(dict.fromkeys(d for d in (doc_ids or ()) if d))
        if not ids:
            return
        for i in range(0, len(ids), _SQL_BATCH):
            part = ids[i:i + _SQL_BATCH]
            marks = ','.join('?' * len(part))
            with self.db.transaction() as conn:
                rowids = [r[0] for r in conn.execute(f'SELECT rowid FROM bm25_meta WHERE doc_id IN ({marks})', part)]
                for j in range(0, len(rowids), _SQL_BATCH):
                    rpart = rowids[j:j + _SQL_BATCH]
                    rmarks = ','.join('?' * len(rpart))
                    conn.execute(f'DELETE FROM bm25_fts WHERE rowid IN ({rmarks})', rpart)
                conn.execute(f'DELETE FROM bm25_meta WHERE doc_id IN ({marks})', part)

    def remove_kb(self, kb_id):
        if not kb_id:
            return
        while True:
            with self.db.transaction() as conn:
                rowids = [r[0] for r in conn.execute(
                    'SELECT rowid FROM bm25_meta WHERE kb_id=? LIMIT ?', (kb_id, _SQL_BATCH))]
                if not rowids:
                    break
                marks = ','.join('?' * len(rowids))
                conn.execute(f'DELETE FROM bm25_fts WHERE rowid IN ({marks})', rowids)
                conn.execute(f'DELETE FROM bm25_meta WHERE rowid IN ({marks})', rowids)

    def update_doc_kb(self, doc_id, kb_id, conn=None):
        if not doc_id:
            return
        if conn is not None:
            conn.execute('UPDATE bm25_meta SET kb_id=? WHERE doc_id=?', (kb_id or '', doc_id))
            return
        with self.db.transaction() as tx:
            tx.execute('UPDATE bm25_meta SET kb_id=? WHERE doc_id=?', (kb_id or '', doc_id))

    def set_docs_enabled(self, doc_ids, enabled, conn=None):
        """更新启用状态；传入 conn 时与调用方的 documents 更新放在同一事务里提交。"""
        ids = list(dict.fromkeys(d for d in (doc_ids or ()) if d))
        if not ids:
            return

        def run(c):
            for i in range(0, len(ids), _SQL_BATCH):
                part = ids[i:i + _SQL_BATCH]
                c.execute(f'UPDATE bm25_meta SET enabled=? WHERE doc_id IN ({",".join("?" * len(part))})',
                          [int(bool(enabled)), *part])

        if conn is not None:
            run(conn)
        else:
            with self.db.transaction() as tx:
                run(tx)

    def has_doc(self, doc_id):
        return bool(self.db.one('SELECT 1 AS ok FROM bm25_meta WHERE doc_id=? LIMIT 1', (doc_id,)))

    @property
    def chunk_doc(self):
        """向后兼容测试检查；主流程不调用，避免大库全量加载。"""
        return {r['chunk_id']: r['doc_id'] for r in self.db.query('SELECT chunk_id, doc_id FROM bm25_meta')}

    def search(self, tokens, top_k=20, doc_ids=None, kb_id=None, exclude_doc_ids=None, enabled_only=False):
        q = _fts_query(tokens)
        if not q or top_k <= 0:
            return []
        where = ['bm25_fts MATCH ?']
        params = [q]
        post_filter = None

        if enabled_only:
            where.append('m.enabled = 1')
        if kb_id:
            where.append('m.kb_id = ?')
            params.append(kb_id)
        if doc_ids is not None:
            ids = list(dict.fromkeys(doc_ids))
            if not ids:
                return []
            if len(ids) <= _SQL_BATCH:
                where.append(f'm.doc_id IN ({",".join("?" * len(ids))})')
                params.extend(ids)
            else:
                post_filter = set(ids)
        elif exclude_doc_ids:
            ex = list(dict.fromkeys(exclude_doc_ids))
            if len(ex) <= _SQL_BATCH:
                where.append(f'm.doc_id NOT IN ({",".join("?" * len(ex))})')
                params.extend(ex)
            else:
                ex_set = set(ex)
                post_filter = lambda d: d not in ex_set  # noqa: E731

        limit = top_k if post_filter is None else max(top_k * 10, 500)
        sql = (f'SELECT m.chunk_id, m.doc_id, -bm25(bm25_fts) AS score '
               f'FROM bm25_fts JOIN bm25_meta m ON m.rowid = bm25_fts.rowid '
               f'WHERE {" AND ".join(where)} ORDER BY bm25(bm25_fts) LIMIT ?')
        params.append(limit)
        try:
            rows = self.db.query(sql, params)
        except sqlite3.OperationalError as exc:
            log.warning('FTS5 BM25 查询异常：%s', exc)
            return []
        if post_filter is None:
            return [(r['chunk_id'], float(r['score'])) for r in rows]
        out = []
        for r in rows:
            ok = post_filter(r['doc_id']) if callable(post_filter) else (r['doc_id'] in post_filter)
            if ok:
                out.append((r['chunk_id'], float(r['score'])))
                if len(out) >= top_k:
                    break
        return out

    def __len__(self):
        row = self.db.one('SELECT COUNT(*) AS n FROM bm25_meta')
        return int(row['n']) if row else 0
