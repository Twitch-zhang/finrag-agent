"""大知识库生产级优化测试：SQLite FTS5 BM25、Milvus Standalone 分区键与无锁并发、全链路 kb_id 隔离与移库同步。"""
from contextlib import nullcontext
import json
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from app.api import create_app
from app.db import Database
from app.index.bm25 import BM25Index, tokenize
from app.index.vectorstore import MilvusStore
from app.rag.retriever import Retriever
from app.settings import Settings


def test_fts5_bm25_persistence_filter_move_and_special_chars(tmp_path):
    db = Database(tmp_path / 'finrag.sqlite3')
    bm25 = BM25Index(db)
    bm25.add_many([
        ('c1', 'd1', 'kb_a', tokenize('华信智能 2025年 营业收入 38.57亿元 同比增长 15.2%')),
        ('c2', 'd2', 'kb_a', tokenize('华信智能 2025年 归母净利润 4.12亿元')),
        ('c3', 'd3', 'kb_b', tokenize('长风科技 2025年 营业收入 88.00亿元')),
    ])
    assert len(bm25) == 3 and bm25.has_doc('d1')

    # 按 kb_id 过滤
    res_a = bm25.search(tokenize('2025年 营业收入 38.57'), kb_id='kb_a')
    assert [cid for cid, _ in res_a] == ['c1', 'c2'] or res_a[0][0] == 'c1'
    assert all(cid != 'c3' for cid, _ in res_a)

    # 按 exclude_doc_ids 排除停用文档
    res_ex = bm25.search(tokenize('营业收入'), kb_id='kb_a', exclude_doc_ids=['d1'])
    assert all(cid != 'c1' for cid, _ in res_ex)

    # 特殊符号与 FTS5 关键字安全转义
    assert bm25.search(['38.57%', 'OR', 'NOT', '"quoted"', 'A-B', '营业收入'], kb_id='kb_a')

    # 移动文档到另一个知识库，毫秒级生效
    bm25.update_doc_kb('d1', 'kb_b')
    assert all(cid != 'c1' for cid, _ in bm25.search(tokenize('营业收入'), kb_id='kb_a'))
    assert any(cid == 'c1' for cid, _ in bm25.search(tokenize('营业收入'), kb_id='kb_b'))

    # 模拟重启：新 BM25Index 直接复用磁盘 FTS5，无需重新建索引
    bm25_reopened = BM25Index(db)
    assert len(bm25_reopened) == 3
    assert any(cid == 'c1' for cid, _ in bm25_reopened.search(tokenize('营业收入'), kb_id='kb_b'))

    # 按 kb_id 整库删除
    bm25_reopened.remove_kb('kb_b')
    assert len(bm25_reopened) == 1 and not bm25_reopened.has_doc('d1') and not bm25_reopened.has_doc('d3')


def test_fts5_bm25_20k_chunks_performance(tmp_path):
    """2 万条切片规模压测：验证批量写入与 kb_id 过滤查询耗时在几十毫秒级别。"""
    db = Database(tmp_path / 'perf.sqlite3')
    bm25 = BM25Index(db)
    items = [(f'c_{i}', f'd_{i // 20}', f'kb_{i % 4}',
              f'营业收入 净利润 2025年 第{i}条 财务报表 资产负债率 现金流 公司{i % 50}')
             for i in range(20000)]
    t0 = time.perf_counter()
    bm25.add_many(items)
    write_s = time.perf_counter() - t0
    assert len(bm25) == 20000 and write_s < 5.0

    t1 = time.perf_counter()
    hits = bm25.search(['营业收入', '公司12', '2025年'], top_k=24, kb_id='kb_0')
    search_ms = (time.perf_counter() - t1) * 1000
    assert len(hits) == 24 and search_ms < 500


def _fake_milvus(monkeypatch, captured):
    """替身 pymilvus：记录建表、建索引、检索参数与索引重建调用。"""

    class FakeSchema:
        def __init__(self):
            self.fields = []

        def add_field(self, name, dtype, **kw):
            self.fields.append((name, dtype, kw))

    class FakeIndex:
        def __init__(self):
            self.indexes = []

        def add_index(self, **kw):
            self.indexes.append(kw)

    class FakeClient:
        def __init__(self, uri, token=None):
            captured['uri'] = uri
            self.exists = captured.get('pre_exists', False)
            self.pre_fields = captured.get('pre_fields', [])
            self.rows = {}
            self.query_count = 0

        def has_collection(self, name):
            return self.exists

        def describe_collection(self, name):
            return {'fields': [{'name': f} for f in self.pre_fields]}

        def create_schema(self, **kw):
            return FakeSchema()

        def prepare_index_params(self):
            return FakeIndex()

        def create_collection(self, name, schema=None, index_params=None, **kw):
            self.exists = True
            captured['schema'] = schema.fields
            captured['indexes'] = index_params.indexes
            captured['create_kw'] = kw

        def upsert(self, name, rows):
            for r in rows:
                self.rows[r['id']] = dict(r)

        def search(self, name, data, limit=20, filter='', output_fields=None, search_params=None):
            captured['last_filter'] = filter
            captured['last_search_params'] = search_params
            return [[{'id': k, 'distance': 0.9} for k in list(self.rows)[:limit]]]

        def query(self, name, filter='', output_fields=None):
            self.query_count += 1
            if output_fields == ['count(*)']:
                return [{'count(*)': len(self.rows)}]
            captured.setdefault('queries', []).append(filter)
            if filter.startswith('id in '):
                ids = set(json.loads(filter[len('id in '):]))
                return [dict(r) for r in self.rows.values() if r['id'] in ids]
            return [dict(r) for r in self.rows.values() if f'"{r["doc_id"]}"' in filter]

        def delete(self, name, filter=''):
            captured['last_delete'] = filter
            if filter.startswith('kb_id == '):
                kb = filter.split('==', 1)[1].strip().strip('"')
                self.rows = {k: v for k, v in self.rows.items() if v.get('kb_id') != kb}

        def drop_collection(self, name):
            self.exists = False
            self.rows.clear()

        def list_indexes(self, name, field_name=''):
            return ['vector']

        def describe_index(self, name, index_name=''):
            return {'index_type': captured.get('pre_index_type', 'AUTOINDEX')}

        def release_collection(self, name):
            captured.setdefault('admin', []).append('release')

        def drop_index(self, name, index_name=''):
            captured.setdefault('admin', []).append(f'drop:{index_name}')

        def create_index(self, name, index_params):
            captured.setdefault('admin', []).append('create')
            captured['pre_index_type'] = index_params.indexes[0]['index_type']
            captured['rebuilt_index'] = index_params.indexes

        def load_collection(self, name):
            captured.setdefault('admin', []).append('load')

    fake_mod = SimpleNamespace(
        DataType=SimpleNamespace(VARCHAR='VARCHAR', FLOAT_VECTOR='FLOAT_VECTOR', INT64='INT64', BOOL='BOOL'),
        MilvusClient=FakeClient,
    )
    monkeypatch.setitem(__import__('sys').modules, 'pymilvus', fake_mod)


def test_milvus_standalone_partition_key_lockfree_and_compat(monkeypatch):
    """验证远端 Milvus Standalone：启用 kb_id Partition Key、doc_id INVERTED 索引、去掉客户端大锁、支持移库与旧集合兼容。"""
    captured = {}
    _fake_milvus(monkeypatch, captured)

    store = MilvusStore('http://milvus:19530', dim=4, signature='test_v4', num_partitions=64)
    assert store.is_remote is True
    assert store.has_kb_id is True
    assert isinstance(store.lock, nullcontext)
    kb_field = next(f for f in captured['schema'] if f[0] == 'kb_id')
    assert kb_field[2].get('is_partition_key') is True
    assert captured['create_kw'].get('num_partitions') == 64
    assert any(idx['field_name'] == 'doc_id' and idx['index_type'] == 'INVERTED' for idx in captured['indexes'])

    store.upsert([{'id': 'c1', 'vector': [1, 0, 0, 0], 'doc_id': 'd1', 'kb_id': 'kb_1'}])
    assert store.count() == 1 and store.count() == 1  # 第二次命中 TTL 缓存
    assert store.client.query_count == 1

    store.search([1, 0, 0, 0], filters={'kb_id': 'kb_1', 'exclude_doc_ids': ['d_off']})
    assert captured['last_filter'] == 'kb_id == "kb_1" and doc_id not in ["d_off"]'

    store.search([1, 0, 0, 0], filters={'kb_id': 'kb_1', 'enabled_only': True})
    assert captured['last_filter'] == 'kb_id == "kb_1" and enabled == true'
    assert store.client.rows['c1']['enabled'] is True

    store.update_doc_kb('d1', 'kb_2')
    assert store.client.rows['c1']['kb_id'] == 'kb_2'

    # 按切片 id 分批改启用状态；状态没变的行不回写
    store.update_doc_meta('d1', chunk_ids=['c1'], enabled=False)
    assert captured['queries'][-1] == 'id in ["c1"]' and store.client.rows['c1']['enabled'] is False
    n_before = store.client.query_count
    store.update_doc_meta('d1', chunk_ids=[], enabled=False)
    assert store.client.query_count == n_before

    assert store.delete_kb('kb_2') is True
    assert captured['last_delete'] == 'kb_id == "kb_2"' and store.count() == 0

    # 兼容老集合（无 kb_id / enabled 字段）：不报错，自动降级忽略对应过滤
    captured['pre_exists'] = True
    captured['pre_fields'] = ['id', 'vector', 'doc_id', 'company', 'year', 'doc_type', 'chunk_type']
    legacy = MilvusStore('http://milvus:19530', dim=4, signature='legacy_v4')
    assert legacy.has_kb_id is False and legacy.has_enabled is False
    legacy.upsert([{'id': 'c9', 'vector': [1, 0, 0, 0], 'doc_id': 'd9', 'kb_id': 'kb_1', 'enabled': False}])
    assert 'kb_id' not in legacy.client.rows['c9'] and 'enabled' not in legacy.client.rows['c9']
    legacy.search([1, 0, 0, 0], filters={'kb_id': 'kb_1', 'doc_ids': ['d9'], 'enabled_only': True})
    assert captured['last_filter'] == 'doc_id in ["d9"]'
    legacy.update_doc_meta('d9', enabled=False)
    assert 'enabled' not in legacy.client.rows['c9']


def test_milvus_index_type_configurable_and_rebuild(monkeypatch, tmp_path):
    """向量索引类型与参数可配置；已有集合按新配置只重建索引；Lite 固定 AUTOINDEX。"""
    captured = {}
    _fake_milvus(monkeypatch, captured)

    store = MilvusStore('http://milvus:19530', dim=4, signature='hnsw_v4',
                        index_type='hnsw', index_params={'M': 32}, search_params={'ef': 64})
    vec_idx = next(i for i in captured['indexes'] if i['field_name'] == 'vector')
    assert vec_idx['index_type'] == 'HNSW' and vec_idx['params'] == {'M': 32, 'efConstruction': 200}
    assert store.index_info()['actual'] == 'HNSW'
    store.search([1, 0, 0, 0], top_k=100)
    assert captured['last_search_params'] == {'metric_type': 'COSINE', 'params': {'ef': 100}}

    # 已有集合是 AUTOINDEX，配置改成 IVF_SQ8：启动时只告警，调用 rebuild_index 才切换
    captured.update(pre_exists=True, pre_index_type='AUTOINDEX',
                    pre_fields=['id', 'vector', 'kb_id', 'enabled', 'doc_id'])
    sq8 = MilvusStore('http://milvus:19530', dim=4, signature='sq8_v4', index_type='IVF_SQ8')
    assert sq8.index_info()['actual'] == 'AUTOINDEX' and sq8.index_info()['configured'] == 'IVF_SQ8'
    info = sq8.rebuild_index()
    assert captured['admin'] == ['release', 'drop:vector', 'create', 'load']
    assert info['actual'] == 'IVF_SQ8' and captured['rebuilt_index'][0]['params'] == {'nlist': 4096}
    sq8.search([1, 0, 0, 0], top_k=10)
    assert captured['last_search_params'] == {'metric_type': 'COSINE', 'params': {'nprobe': 64}}

    with pytest.raises(ValueError):
        MilvusStore('http://milvus:19530', dim=4, signature='bad', index_type='SCANN_X')

    captured['pre_exists'] = False
    lite = MilvusStore(str(tmp_path / 'lite.db'), dim=4, signature='lite_v4', index_type='DISKANN')
    assert lite.index_type == 'AUTOINDEX'
    lite.search([1, 0, 0, 0])
    assert captured['last_search_params'] is None


def test_settings_milvus_index_env(monkeypatch, tmp_path):
    monkeypatch.setenv('MILVUS_INDEX_TYPE', 'ivf_sq8')
    monkeypatch.setenv('MILVUS_INDEX_PARAMS', '{"nlist": 8192}')
    monkeypatch.setenv('MILVUS_SEARCH_PARAMS', '{"nprobe": 32}')
    s = Settings(data_dir=tmp_path)
    assert (s.milvus_index_type, s.milvus_index_params, s.milvus_search_params) == ('IVF_SQ8', {'nlist': 8192},
                                                                                     {'nprobe': 32})
    monkeypatch.setenv('MILVUS_INDEX_PARAMS', '{nlist: 8192}')
    with pytest.raises(ValueError, match='MILVUS_INDEX_PARAMS'):
        Settings(data_dir=tmp_path)


def _seed_chunks(db, docs):
    """docs: {doc_id: (kb_id, enabled, n_chunks)}，直接写 documents / chunks 表模拟已入库数据。"""
    with db.transaction() as conn:
        for doc_id, (kb_id, enabled, n) in docs.items():
            conn.execute("INSERT INTO documents(id, kb_id, filename, status, enabled) VALUES(?,?,?,'done',?)",
                         (doc_id, kb_id, f'{doc_id}.md', enabled))
            for i in range(n):
                conn.execute('INSERT INTO chunks(id, doc_id, tokens) VALUES(?,?,?)',
                             (f'{doc_id}_c{i}', doc_id, f'营业收入 {doc_id} 第{i}段'))


def test_bm25_sync_only_repairs_changed_docs(tmp_path):
    """启动比对：一致时不动；只重建切片数 / 所属库 / 启用状态不一致的文档，删掉已不存在的文档。"""
    db = Database(tmp_path / 'sync.sqlite3')
    _seed_chunks(db, {'d1': ('kb_a', 1, 3), 'd2': ('kb_a', 1, 2), 'd3': ('kb_b', 0, 2), 'd4': ('kb_b', 1, 1)})
    bm25 = BM25Index(db)
    assert bm25.sync_from_chunks() == 4 and len(bm25) == 8
    assert bm25.sync_from_chunks() == 0
    assert bm25.sync_state['running'] is False and bm25.sync_state['error'] is None

    # 停用文档不进 enabled_only 检索
    assert all(not cid.startswith('d3_') for cid, _ in bm25.search(['营业收入'], top_k=50, enabled_only=True))

    # 模拟异常退出：d1 少一条、d2 移库未同步、d4 启停未同步、多出已删除文档 d9
    with db.transaction() as conn:
        conn.execute("DELETE FROM bm25_meta WHERE chunk_id='d1_c0'")
        conn.execute("UPDATE documents SET kb_id='kb_b' WHERE id='d2'")
        conn.execute("UPDATE documents SET enabled=0 WHERE id='d4'")
    bm25.add_many([('d9_c0', 'd9', 'kb_a', '营业收入 d9')])
    untouched = db.one("SELECT rowid AS r FROM bm25_meta WHERE chunk_id='d3_c0'")['r']

    assert bm25.sync_from_chunks() == 4
    assert bm25.sync_state['total_docs'] == bm25.sync_state['done_docs'] == 4
    assert len(bm25) == 8 and not bm25.has_doc('d9')
    assert db.one("SELECT rowid AS r FROM bm25_meta WHERE chunk_id='d3_c0'")['r'] == untouched
    assert db.one("SELECT kb_id FROM bm25_meta WHERE chunk_id='d2_c0'")['kb_id'] == 'kb_b'
    assert db.one("SELECT enabled FROM bm25_meta WHERE chunk_id='d4_c0'")['enabled'] == 0
    assert bm25.sync_from_chunks() == 0


def test_bm25_upgrade_adds_enabled_column(tmp_path):
    """旧版 bm25_meta 没有 enabled 列：启动时补列，再按 documents 表改正停用文档。"""
    db = Database(tmp_path / 'old.sqlite3')
    _seed_chunks(db, {'d1': ('kb_a', 0, 2)})
    with db.transaction() as conn:
        conn.executescript("""
            CREATE TABLE bm25_meta(rowid INTEGER PRIMARY KEY AUTOINCREMENT, chunk_id TEXT UNIQUE NOT NULL,
                                   doc_id TEXT NOT NULL, kb_id TEXT NOT NULL DEFAULT '');
            CREATE INDEX idx_bm25_doc ON bm25_meta(doc_id);
            CREATE VIRTUAL TABLE bm25_fts USING fts5(tokens, tokenize='unicode61');
            INSERT INTO bm25_meta(chunk_id, doc_id, kb_id) VALUES('d1_c0','d1','kb_a'), ('d1_c1','d1','kb_a');
            INSERT INTO bm25_fts(rowid, tokens) VALUES(1, '营业收入 d1'), (2, '营业收入 d1');
        """)
    bm25 = BM25Index(db)
    idx = {r['name'] for r in db.query("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='bm25_meta'")}
    assert 'idx_bm25_doc_state' in idx and 'idx_bm25_doc' not in idx
    assert bm25.sync_from_chunks() == 1
    assert not bm25.search(['营业收入'], enabled_only=True)
    assert len(bm25.search(['营业收入'])) == 2


def test_end_to_end_kb_partition_retrieval_and_move_doc(tmp_path):
    """端到端验证：按 kb_id 分区检索、停用文档排除、跨库移动文档后向量与 FTS5 同步、分页 reindex。"""
    settings = Settings(data_dir=tmp_path / 'data', vector_backend='faiss', offline=True, access_token='')
    with TestClient(create_app(settings)) as c:
        kb1 = c.post('/api/kbs', json={'name': '项目库A'}).json()['id']
        kb2 = c.post('/api/kbs', json={'name': '项目库B'}).json()['id']

        c.post('/api/documents', data={'kb_id': kb1}, files=[
            ('files', ('甲公司年报.md', '# 甲公司2025年年报\n\n甲公司2025年营业收入为98.76亿元，核心产品为特高压变压器。'.encode())),
            ('files', ('停用文档.md', '# 停用说明\n\n本文件包含独一无二的停用关键词量子超导。'.encode())),
        ])
        c.app.state.ctx.tasks.wait_idle(60)
        docs = c.get('/api/documents', params={'kb_id': kb1}).json()['items']
        doc_a = next(d for d in docs if d['filename'] == '甲公司年报.md')
        doc_off = next(d for d in docs if d['filename'] == '停用文档.md')

        # 健康检查暴露新架构状态
        h = c.get('/api/health').json()
        assert h['bm25_backend'] == 'sqlite_fts5' and h['vector_kb_partitioned'] is True

        # kb1 可召回，kb2 召回为空
        r1 = c.post(f'/api/kbs/{kb1}/retrieve', json={'query': '特高压变压器 营业收入'}).json()
        assert any(s['doc_id'] == doc_a['id'] for s in r1['sources'] if s['type'] == 'chunk')
        r2 = c.post(f'/api/kbs/{kb2}/retrieve', json={'query': '特高压变压器 营业收入'}).json()
        assert not [s for s in r2['sources'] if s['type'] == 'chunk']

        # 停用文档排除生效
        c.patch(f'/api/documents/{doc_off["id"]}', json={'enabled': False})
        r_off = c.post(f'/api/kbs/{kb1}/retrieve', json={'query': '量子超导'}).json()
        assert all(s['doc_id'] != doc_off['id'] for s in r_off['sources'] if s['type'] == 'chunk')

        # 跨知识库移动文档：kb1 不再召回，kb2 立即可召回
        assert c.patch(f'/api/documents/{doc_a["id"]}', json={'kb_id': kb2}).status_code == 200
        r1_after = c.post(f'/api/kbs/{kb1}/retrieve', json={'query': '特高压变压器'}).json()
        assert all(s['doc_id'] != doc_a['id'] for s in r1_after['sources'] if s['type'] == 'chunk')
        r2_after = c.post(f'/api/kbs/{kb2}/retrieve', json={'query': '特高压变压器'}).json()
        assert any(s['doc_id'] == doc_a['id'] for s in r2_after['sources'] if s['type'] == 'chunk')

        # 分页 reindex 保留 kb_id
        assert c.post('/api/admin/reindex').json()['ok'] is True
        for _ in range(50):
            if not c.get('/api/health').json()['reindex']['running']:
                break
            time.sleep(0.1)
        r2_re = c.post(f'/api/kbs/{kb2}/retrieve', json={'query': '特高压变压器'}).json()
        assert any(s['doc_id'] == doc_a['id'] for s in r2_re['sources'] if s['type'] == 'chunk')


def test_many_disabled_docs_filtered_by_field_milvus_lite(tmp_path):
    """真实 Milvus Lite：库内停用文档超过 200 份时，向量与关键词检索都按 enabled 字段排除，重新启用后恢复召回。"""
    settings = Settings(data_dir=tmp_path / 'data', vector_backend='milvus', offline=True, access_token='')
    with TestClient(create_app(settings)) as c:
        ctx = c.app.state.ctx
        assert ctx.wait_bm25_sync(30)
        kb = c.post('/api/kbs', json={'name': '大库'}).json()['id']
        c.post('/api/documents', data={'kb_id': kb}, files=[
            ('files', ('甲公司.md', '# 甲公司\n\n甲公司研发量子超导材料，营业收入12亿元。'.encode())),
            ('files', ('乙公司.md', '# 乙公司\n\n乙公司同样研发量子超导材料，营业收入9亿元。'.encode())),
        ])
        ctx.tasks.wait_idle(60)
        docs = {d['filename']: d['id'] for d in c.get('/api/documents', params={'kb_id': kb}).json()['items']}
        doc_a, doc_b = docs['甲公司.md'], docs['乙公司.md']
        assert ctx.vectors.has_enabled and c.get('/api/health').json()['vector_enabled_filter'] is True
        with ctx.db.transaction() as conn:
            for i in range(250):
                conn.execute("INSERT INTO documents(id, kb_id, filename, status, enabled) VALUES(?,?,?,'done',0)",
                             (f'd_off_{i}', kb, f'off{i}.md'))

        chunk_doc = {r['id']: r['doc_id'] for r in ctx.db.query('SELECT id, doc_id FROM chunks')}
        vec = ctx.embedder.embed_query(['量子超导材料'])[0]

        def recalled(kb_filter):
            v = {chunk_doc[cid] for cid, _ in ctx.vectors.search(vec, 50, {**kb_filter, 'enabled_only': True})}
            k = {chunk_doc[cid] for cid, _ in ctx.bm25.search(tokenize('量子超导材料'), 50, kb_id=kb, enabled_only=True)}
            return v, k

        assert c.patch(f'/api/documents/{doc_b}', json={'enabled': False}).status_code == 200
        assert ctx.wait_index_sync(30)
        base, _ = Retriever(ctx)._kb_scope(SimpleNamespace(companies=[]), kb)
        assert base == {'kb_id': kb}
        v, k = recalled(base)
        assert doc_a in v and doc_b not in v and doc_a in k and doc_b not in k
        r = c.post(f'/api/kbs/{kb}/retrieve', json={'query': '量子超导材料'}).json()
        got = {s['doc_id'] for s in r['sources'] if s['type'] == 'chunk'}
        assert doc_a in got and doc_b not in got

        assert c.post('/api/documents/batch', json={'action': 'enable', 'ids': [doc_b]}).json()['done'] == [doc_b]
        assert ctx.wait_index_sync(30)
        v, k = recalled(base)
        assert doc_b in v and doc_b in k

        # 移库后向量与关键词索引都跟着换库
        kb2 = c.post('/api/kbs', json={'name': '另一个库'}).json()['id']
        assert c.patch(f'/api/documents/{doc_b}', json={'kb_id': kb2}).status_code == 200
        assert not ctx.db.one('SELECT index_dirty FROM documents WHERE id=?', (doc_b,))['index_dirty']
        assert doc_b not in recalled({'kb_id': kb})[0]
        assert doc_b in {chunk_doc[cid] for cid, _ in ctx.vectors.search(vec, 50, {'kb_id': kb2, 'enabled_only': True})}


def test_milvus_count_safe_during_reset_and_index_rebuild(monkeypatch):
    """reset() 删建集合、rebuild_index() 释放集合或瞬态查询异常时，count() 不抛 500 也不阻塞。"""
    import threading

    captured = {}
    _fake_milvus(monkeypatch, captured)
    store = MilvusStore('http://milvus:19530', dim=4, signature='test_race', index_type='HNSW')
    store.upsert([{'id': 'c1', 'vector': [1, 0, 0, 0], 'doc_id': 'd1', 'kb_id': 'kb_1'}])
    assert store.count() == 1

    # 1) reset() 刚 drop 完集合、还未 create_collection 时，并发 count() 返回 0 且不调用 query
    entered, proceed = threading.Event(), threading.Event()
    orig_create = store.client.create_collection

    def slow_create(*a, **kw):
        entered.set()
        assert proceed.wait(5)
        return orig_create(*a, **kw)

    store.client.create_collection = slow_create
    t = threading.Thread(target=store.reset)
    t.start()
    assert entered.wait(5)
    q_before = store.client.query_count
    assert store.count() == 0
    assert store.client.query_count == q_before
    proceed.set()
    t.join(5)
    assert not t.is_alive()
    store.client.create_collection = orig_create

    store.upsert([
        {'id': 'c1', 'vector': [1, 0, 0, 0], 'doc_id': 'd1', 'kb_id': 'kb_1'},
        {'id': 'c2', 'vector': [0, 1, 0, 0], 'doc_id': 'd1', 'kb_id': 'kb_1'},
    ])
    assert store.count() == 2

    # 2) rebuild_index() 期间集合已 release，并发 count() 不阻塞、不查库、返回已有缓存值
    entered2, proceed2 = threading.Event(), threading.Event()
    orig_create_idx = store.client.create_index

    def slow_create_idx(*a, **kw):
        entered2.set()
        assert proceed2.wait(5)
        return orig_create_idx(*a, **kw)

    store.client.create_index = slow_create_idx
    t2 = threading.Thread(target=store.rebuild_index)
    t2.start()
    assert entered2.wait(5)
    q_before2 = store.client.query_count
    assert store.count() == 2
    assert store.client.query_count == q_before2
    proceed2.set()
    t2.join(5)
    assert not t2.is_alive()
    store.client.create_index = orig_create_idx

    # 3) 瞬态查询异常（例如集合刚加载尚未就绪）：不抛错、不写脏缓存，恢复后立刻查到最新值
    store._invalidate_count()
    orig_query = store.client.query

    def flaky_query(*a, **kw):
        raise RuntimeError('collection not loaded')

    store.client.query = flaky_query
    assert store.count() == 0
    store.client.query = orig_query
    assert store.count() == 2
