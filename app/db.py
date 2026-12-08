"""SQLite 存储：每个线程一个连接，WAL 模式支持后台解析与问答并发读写。"""
from contextlib import contextmanager
from datetime import datetime
import json
import sqlite3
import threading
import uuid

DOCUMENTS_DDL = """CREATE TABLE IF NOT EXISTS documents(
  id TEXT PRIMARY KEY, kb_id TEXT, filename TEXT NOT NULL, ext TEXT, sha256 TEXT, size INTEGER,
  status TEXT NOT NULL DEFAULT 'queued', stage TEXT, progress REAL DEFAULT 0, message TEXT, error TEXT,
  page_count INTEGER, doc_type TEXT, company TEXT, short_name TEXT, stock_code TEXT,
  report_year INTEGER, report_period TEXT, unit TEXT, parser TEXT,
  stats_json TEXT, meta_json TEXT, created_at TEXT, updated_at TEXT, finished_at TEXT,
  enabled INTEGER NOT NULL DEFAULT 1, rel_path TEXT, type_source TEXT, type_reason TEXT,
  index_dirty INTEGER NOT NULL DEFAULT 0)"""

SCHEMA = DOCUMENTS_DDL + """;
CREATE TABLE IF NOT EXISTS knowledge_bases(
  id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT, created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS blocks(
  id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, seq INTEGER, page INTEGER, type TEXT, level INTEGER,
  section_path TEXT, text TEXT, html TEXT, data_json TEXT, bbox_json TEXT, asset TEXT);
CREATE INDEX IF NOT EXISTS idx_blocks_doc ON blocks(doc_id, seq);
CREATE TABLE IF NOT EXISTS sections(
  id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, kind TEXT, section_path TEXT, content TEXT,
  page_start INTEGER, page_end INTEGER, blocks_json TEXT);
CREATE INDEX IF NOT EXISTS idx_sections_doc ON sections(doc_id);
CREATE TABLE IF NOT EXISTS chunks(
  id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, parent_id TEXT, chunk_type TEXT, seq INTEGER,
  section_path TEXT, content TEXT, embed_text TEXT, tokens TEXT, page_start INTEGER, page_end INTEGER,
  block_ids TEXT, locs_json TEXT);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS facts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT NOT NULL, company TEXT, metric TEXT,
  metric_raw TEXT, period TEXT, year INTEGER, period_kind TEXT, value REAL, unit TEXT,
  value_std REAL, raw TEXT, page INTEGER, block_id TEXT, caption TEXT, scope TEXT, currency TEXT);
CREATE INDEX IF NOT EXISTS idx_facts_metric ON facts(metric, year);
CREATE INDEX IF NOT EXISTS idx_facts_doc ON facts(doc_id);
CREATE TABLE IF NOT EXISTS sessions(
  id TEXT PRIMARY KEY, kb_id TEXT, title TEXT, doc_ids TEXT, created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS messages(
  id TEXT PRIMARY KEY, session_id TEXT NOT NULL, role TEXT, content TEXT, sources_json TEXT,
  meta_json TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, created_at);
"""


def _columns(conn, table):
    return {row[1] for row in conn.execute(f'PRAGMA table_info({table})')}


def _migrate(conn):
    """旧版数据库升级：文档表增加 kb_id / enabled，并把 sha256 全局唯一改为知识库内唯一。"""
    ddl = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='documents'").fetchone()[0]
    if 'sha256 TEXT UNIQUE' in ddl:
        old_cols = _columns(conn, 'documents')
        conn.execute('ALTER TABLE documents RENAME TO documents_old')
        conn.execute(DOCUMENTS_DDL)
        cols = ','.join(c for c in _columns(conn, 'documents') if c in old_cols)
        conn.execute(f'INSERT INTO documents({cols}) SELECT {cols} FROM documents_old')
        conn.execute('DROP TABLE documents_old')
    for table in ('documents', 'sessions'):
        if 'kb_id' not in _columns(conn, table):
            conn.execute(f'ALTER TABLE {table} ADD COLUMN kb_id TEXT')
    if 'enabled' not in _columns(conn, 'documents'):
        conn.execute('ALTER TABLE documents ADD COLUMN enabled INTEGER NOT NULL DEFAULT 1')
    if 'rel_path' not in _columns(conn, 'documents'):
        # 按文件夹上传时文件所在的子目录（相对上传的文件夹），仅用于展示和区分同名文件
        conn.execute('ALTER TABLE documents ADD COLUMN rel_path TEXT')
    if 'type_source' not in _columns(conn, 'documents'):
        # 文件类型是怎么定的：keyword 关键词 / model 模型 / manual 人工指定 / pending 等重新识别；type_reason 为依据
        conn.execute('ALTER TABLE documents ADD COLUMN type_source TEXT')
        conn.execute('ALTER TABLE documents ADD COLUMN type_reason TEXT')
    if 'index_dirty' not in _columns(conn, 'documents'):
        # 1 = 向量库里该文档的 kb_id / 启用状态还没同步（移库、启停后由后台补写，重启后接着补）
        conn.execute('ALTER TABLE documents ADD COLUMN index_dirty INTEGER NOT NULL DEFAULT 0')
    if 'deleting' not in _columns(conn, 'knowledge_bases'):
        # 大知识库删除改为后台清理：置 1 后列表即不再显示，重启后接着删完
        conn.execute('ALTER TABLE knowledge_bases ADD COLUMN deleting INTEGER NOT NULL DEFAULT 0')
    if 'blocks_json' not in _columns(conn, 'sections'):
        # 父块内各原文块的字符区间与位置，用于把“提供给模型的上下文”映射回页面
        conn.execute('ALTER TABLE sections ADD COLUMN blocks_json TEXT')
    if 'scope' not in _columns(conn, 'facts'):
        # 报表口径：consolidated（合并）/ parent（母公司）/ 空
        conn.execute('ALTER TABLE facts ADD COLUMN scope TEXT')
    if 'currency' not in _columns(conn, 'facts'):
        # 币种：CNY / USD / HKD / EUR 等
        conn.execute('ALTER TABLE facts ADD COLUMN currency TEXT')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_documents_kb ON documents(kb_id, sha256)')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_sessions_kb ON sessions(kb_id, updated_at)')


def now():
    return datetime.now().isoformat(timespec='seconds')


def new_id(prefix=''):
    return prefix + uuid.uuid4().hex[:16]


def dumps(value):
    return json.dumps(value, ensure_ascii=False)


def loads(value, default=None):
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


class Database:
    def __init__(self, path):
        self.path = str(path)
        self._local = threading.local()
        with self.transaction() as conn:
            conn.executescript(SCHEMA)
            _migrate(conn)

    def _conn(self):
        conn = getattr(self._local, 'conn', None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute('PRAGMA journal_mode=WAL')
            conn.execute('PRAGMA synchronous=NORMAL')
            conn.execute('PRAGMA foreign_keys=ON')
            self._local.conn = conn
        return conn

    @contextmanager
    def transaction(self):
        conn = self._conn()
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    def query(self, sql, params=()):
        return [dict(row) for row in self._conn().execute(sql, params).fetchall()]

    def one(self, sql, params=()):
        row = self._conn().execute(sql, params).fetchone()
        return dict(row) if row else None

    def execute(self, sql, params=()):
        with self.transaction() as conn:
            return conn.execute(sql, params).rowcount

    def insert_many(self, table, rows):
        if not rows:
            return
        cols = list(rows[0].keys())
        sql = f'INSERT INTO {table}({",".join(cols)}) VALUES({",".join("?" * len(cols))})'
        with self.transaction() as conn:
            conn.executemany(sql, [tuple(row.get(c) for c in cols) for row in rows])

    def update(self, table, key, values):
        values = dict(values)
        cols = ', '.join(f'{c}=?' for c in values)
        return self.execute(f'UPDATE {table} SET {cols} WHERE id=?', (*values.values(), key))

    def close(self):
        conn = getattr(self._local, 'conn', None)
        if conn is not None:
            conn.close()
            self._local.conn = None
