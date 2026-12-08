"""多知识库：增删改查、上传去重、问答/会话/指标的知识库隔离，以及旧库迁移。"""
import sqlite3

from app.context import AppContext
from app.db import Database
from app.settings import Settings

NOTE = '# 子公司公告\n\n星河科技2025年度研发投入为12,345万元，主要用于新一代芯片设计。'.encode()


def _upload(client, kb_id, name, body):
    return client.post('/api/documents', data={'kb_id': kb_id}, files=[('files', (name, body))]).json()['items'][0]


def test_kb_crud_and_validation(client):
    default_id = client.get('/api/kbs').json()['default_kb_id']
    kb = client.post('/api/kbs', json={'name': '  行业研究  ', 'description': '半导体'}).json()
    assert kb['name'] == '行业研究' and kb['doc_count'] == 0
    assert client.post('/api/kbs', json={'name': '行业研究'}).status_code == 409
    assert client.post('/api/kbs', json={'name': '   '}).status_code == 400
    renamed = client.patch(f'/api/kbs/{kb["id"]}', json={'name': '行业研究库', 'description': ''}).json()
    assert renamed['name'] == '行业研究库' and renamed['description'] == ''
    assert client.patch(f'/api/kbs/{kb["id"]}', json={'name': client.get(f'/api/kbs/{default_id}').json()['name']}
                        ).status_code == 409
    ids = [k['id'] for k in client.get('/api/kbs').json()['items']]
    assert ids[0] == default_id and kb['id'] in ids
    assert client.post('/api/documents', data={'kb_id': 'kb_missing'},
                       files=[('files', ('a.md', b'x'))]).status_code == 404
    assert client.post('/api/ask', json={'question': '营业收入', 'kb_id': 'kb_missing'}).status_code == 404
    assert client.delete(f'/api/kbs/{kb["id"]}').json()['ok']
    assert client.get(f'/api/kbs/{kb["id"]}').status_code == 404


def test_kb_isolation_and_delete(client):
    ctx = client.app.state.ctx
    default_id = client.get('/api/kbs').json()['default_kb_id']
    default_docs = {d['id'] for d in client.get('/api/documents', params={'kb_id': default_id}).json()['items']}
    assert len(default_docs) == 4
    kb_id = client.post('/api/kbs', json={'name': '子公司资料'}).json()['id']

    first = _upload(client, kb_id, '研发公告.md', NOTE)
    assert _upload(client, kb_id, '副本.md', NOTE)['duplicate']
    other = _upload(client, default_id, '研发公告.md', NOTE)       # 不同知识库允许相同文件
    assert not other.get('duplicate') and other['id'] != first['id']
    ctx.tasks.wait_idle(60)
    assert client.delete(f'/api/documents/{other["id"]}').json()['ok']

    listed = client.get('/api/documents', params={'kb_id': kb_id}).json()['items']
    assert [d['id'] for d in listed] == [first['id']] and listed[0]['kb_id'] == kb_id
    stats = client.get(f'/api/kbs/{kb_id}').json()
    assert stats['doc_count'] == 1 and stats['done_count'] == 1

    out = client.post('/api/ask', json={'question': '星河科技研发投入是多少？', 'kb_id': kb_id}).json()
    assert '12,345' in out['answer']
    assert {s['doc_id'] for s in out['sources'] if s['type'] == 'chunk'} == {first['id']}
    sid = out['session_id']
    # 不传 kb_id 继续该会话时沿用会话所属知识库。
    follow = client.post('/api/ask', json={'question': '营业收入是多少', 'session_id': sid}).json()
    assert {s.get('doc_id') for s in follow['sources'] if s['type'] == 'chunk'} <= {first['id']}

    main = client.post('/api/ask', json={'question': '星河科技研发投入是多少？', 'kb_id': default_id}).json()
    assert first['id'] not in {s.get('doc_id') for s in main['sources']}
    assert {s['doc_id'] for s in main['sources'] if s['type'] == 'chunk'} <= default_docs
    revenue = client.get('/api/facts', params={'metric': '营业收入', 'kb_id': kb_id}).json()['items']
    assert all(f['doc_id'] == first['id'] for f in revenue)

    sessions = client.get('/api/sessions', params={'kb_id': kb_id}).json()['items']
    assert [s['id'] for s in sessions] == [sid]
    assert sid not in {s['id'] for s in client.get('/api/sessions', params={'kb_id': default_id}).json()['items']}

    deleted = client.delete(f'/api/kbs/{kb_id}').json()
    assert deleted['deleted_documents'] == 1
    assert client.get(f'/api/documents/{first["id"]}').status_code == 404
    assert client.get(f'/api/sessions/{sid}').status_code == 404
    assert not ctx.db.query('SELECT id FROM chunks WHERE doc_id=?', (first['id'],))
    assert {d['id'] for d in client.get('/api/documents').json()['items']} == default_docs


def test_large_kb_deletes_in_background(client, monkeypatch):
    import app.api
    ctx = client.app.state.ctx
    monkeypatch.setattr(app.api, 'KB_SYNC_DELETE_LIMIT', 0)
    kb_id = client.post('/api/kbs', json={'name': '待重传库'}).json()['id']
    doc = _upload(client, kb_id, '研发公告.md', NOTE)
    ctx.tasks.wait_idle(60)
    assert ctx.db.query('SELECT id FROM chunks WHERE doc_id=?', (doc['id'],))
    vectors_before = ctx.vectors.count()

    res = client.delete(f'/api/kbs/{kb_id}').json()
    assert res['background'] is True and res['deleted_documents'] == 1
    assert kb_id not in {k['id'] for k in client.get('/api/kbs').json()['items']}
    assert client.get(f'/api/kbs/{kb_id}').status_code == 404
    # 后台清理期间即可用原名重建
    again = client.post('/api/kbs', json={'name': '待重传库'}).json()['id']

    assert ctx.wait_kb_deletes(60)
    assert not ctx.db.one('SELECT id FROM knowledge_bases WHERE id=?', (kb_id,))
    assert not ctx.db.query('SELECT id FROM chunks WHERE doc_id=?', (doc['id'],))
    assert not ctx.db.query('SELECT id FROM documents WHERE id=?', (doc['id'],))
    assert doc['id'] not in set(ctx.bm25.chunk_doc.values())
    assert ctx.vectors.count() < vectors_before
    assert not ctx.doc_dir(doc['id']).exists()
    client.delete(f'/api/kbs/{again}')


def test_many_documents_batch_delete_in_background(client, monkeypatch):
    import app.api
    ctx = client.app.state.ctx
    kb_id = client.post('/api/kbs', json={'name': '批量删除库'}).json()['id']
    first = _upload(client, kb_id, '公告一.md', NOTE)
    second = _upload(client, kb_id, '公告二.md', NOTE + '补充说明。'.encode())
    ctx.tasks.wait_idle(60)

    # 少量文档：当场删完
    res = client.post('/api/documents/batch', json={'ids': [first['id'], 'd_missing'], 'action': 'delete'}).json()
    assert res['done'] == [first['id']] and res['failed'][0]['id'] == 'd_missing' and res['background'] is False
    assert not ctx.db.query('SELECT id FROM chunks WHERE doc_id=?', (first['id'],))

    # 超过阈值：立即从列表消失，后台删完
    monkeypatch.setattr(app.api, 'KB_SYNC_DELETE_LIMIT', 0)
    res = client.post('/api/documents/batch', json={'ids': [second['id']], 'action': 'delete'}).json()
    assert res['done'] == [second['id']] and res['background'] is True
    assert client.get('/api/documents', params={'kb_id': kb_id}).json()['items'] == []
    assert second['id'] not in {d['id'] for d in client.get('/api/documents').json()['items']}
    assert client.get(f'/api/documents/{second["id"]}').status_code == 404
    assert client.get(f'/api/kbs/{kb_id}').json()['doc_count'] == 0
    assert ctx.wait_kb_deletes(60)
    assert not ctx.db.query('SELECT id FROM documents WHERE id=?', (second['id'],))
    assert not ctx.db.query('SELECT id FROM chunks WHERE doc_id=?', (second['id'],))
    assert not ctx.db.query("SELECT id FROM knowledge_bases WHERE id LIKE 'kb_del_%'")
    client.delete(f'/api/kbs/{kb_id}')


def test_unfinished_kb_delete_resumes_on_restart(tmp_path):
    settings = Settings(data_dir=tmp_path)
    settings.offline = True
    ctx = AppContext(settings)
    try:
        ctx.db.execute("INSERT INTO knowledge_bases(id, name, deleting) VALUES('kb_gone', '旧库', 1)")
        ctx.db.execute("INSERT INTO documents(id, kb_id, filename, status) VALUES('d_gone', 'kb_gone', 'a.md', 'queued')")
        ctx.db.execute("INSERT INTO chunks(id, doc_id, content) VALUES('c_gone', 'd_gone', 'x')")
        assert ctx.default_kb() != 'kb_gone'
        ctx.resume_kb_deletes()
        assert ctx.wait_kb_deletes(30)
        assert not ctx.db.query("SELECT id FROM documents WHERE kb_id='kb_gone'")
        assert not ctx.db.query("SELECT id FROM chunks WHERE id='c_gone'")
        assert not ctx.db.query("SELECT id FROM knowledge_bases WHERE id='kb_gone'")
    finally:
        ctx.close()


def test_empty_kb_answers_without_sources(client):
    kb_id = client.post('/api/kbs', json={'name': '空库'}).json()['id']
    out = client.post('/api/ask', json={'question': '2025年营业收入是多少？', 'kb_id': kb_id}).json()
    assert out['sources'] == [] and out['answer']
    assert client.delete(f'/api/kbs/{kb_id}').json()['ok']


def test_legacy_database_migrates_into_default_kb(tmp_path):
    settings = Settings(data_dir=tmp_path)
    settings.offline = True
    settings.prepare()
    conn = sqlite3.connect(settings.db_path)
    conn.executescript("""
        CREATE TABLE documents(id TEXT PRIMARY KEY, filename TEXT NOT NULL, ext TEXT, sha256 TEXT UNIQUE, size INTEGER,
          status TEXT NOT NULL DEFAULT 'queued', stage TEXT, progress REAL DEFAULT 0, message TEXT, error TEXT,
          page_count INTEGER, doc_type TEXT, company TEXT, short_name TEXT, stock_code TEXT, report_year INTEGER,
          report_period TEXT, unit TEXT, parser TEXT, stats_json TEXT, meta_json TEXT, created_at TEXT,
          updated_at TEXT, finished_at TEXT);
        CREATE TABLE sessions(id TEXT PRIMARY KEY, title TEXT, doc_ids TEXT, created_at TEXT, updated_at TEXT);
        INSERT INTO documents(id, filename, ext, sha256, size, status) VALUES('d_old', '旧年报.pdf', '.pdf', 'abc', 10, 'done');
        INSERT INTO sessions(id, title) VALUES('s_old', '旧对话');
    """)
    conn.commit()
    conn.close()

    ctx = AppContext(settings)
    try:
        kb_id = ctx.default_kb()
        assert ctx.db.one('SELECT kb_id, filename FROM documents WHERE id="d_old"') == {'kb_id': kb_id, 'filename': '旧年报.pdf'}
        assert ctx.db.one('SELECT kb_id FROM sessions WHERE id="s_old"')['kb_id'] == kb_id
        ctx.db.execute('INSERT INTO documents(id, kb_id, filename, sha256, status) VALUES("d_new", "kb_x", "a", "abc", "done")')
    finally:
        ctx.close()
    assert len(Database(settings.db_path).query('SELECT id FROM documents WHERE sha256="abc"')) == 2


def test_doc_update_batch_and_retrieve(client):
    ctx = client.app.state.ctx
    default_id = client.get('/api/kbs').json()['default_kb_id']
    kb_id = client.post('/api/kbs', json={'name': '文档操作库'}).json()['id']
    doc = _upload(client, kb_id, '研发公告.md', NOTE)
    ctx.tasks.wait_idle(60)

    # 重命名：扩展名自动保留
    renamed = client.patch(f'/api/documents/{doc["id"]}', json={'filename': '  星河研发公告.md  '}).json()
    assert renamed['filename'] == '星河研发公告.md'
    assert client.patch(f'/api/documents/{doc["id"]}', json={'filename': '   '}).status_code in (400, 422)

    # 停用后问答检索不到，启用后恢复
    assert client.patch(f'/api/documents/{doc["id"]}', json={'enabled': False}).json()['enabled'] is False
    out = client.post('/api/ask', json={'question': '星河科技研发投入是多少？', 'kb_id': kb_id}).json()
    assert out['sources'] == []
    empty = client.post('/api/kbs/kb_default/retrieve', json={'query': '星河科技研发投入', 'doc_ids': [doc['id']]}).json()
    assert empty['sources'] == [] and empty['debug']['reason'] == 'empty_scope'
    assert client.patch(f'/api/documents/{doc["id"]}', json={'enabled': True}).json()['enabled'] is True
    hit = client.post(f'/api/kbs/{kb_id}/retrieve', json={'query': '星河科技研发投入'}).json()
    assert hit['plan']['rewritten'] and hit['elapsed_ms'] >= 0
    assert {s['doc_id'] for s in hit['sources'] if s['type'] == 'chunk'} == {doc['id']}
    assert client.post('/api/kbs/kb_missing/retrieve', json={'query': 'x'}).status_code == 404

    # 批量操作：停用/启用/移动/删除，目标库有相同文件时报错跳过
    other = client.post('/api/kbs', json={'name': '批量目标库'}).json()['id']
    res = client.post('/api/documents/batch', json={'ids': [doc['id']], 'action': 'disable'}).json()
    assert res['done'] == [doc['id']] and not res['failed']
    res = client.post('/api/documents/batch', json={'ids': [doc['id']], 'action': 'move', 'kb_id': other}).json()
    assert res['done'] == [doc['id']]
    assert client.get(f'/api/documents/{doc["id"]}').json()['kb_id'] == other
    same = _upload(client, default_id, '研发公告.md', NOTE)
    ctx.tasks.wait_idle(60)
    clash = client.post('/api/documents/batch', json={'ids': [same['id']], 'action': 'move', 'kb_id': other}).json()
    assert clash['failed'][0]['error'] == '目标知识库已存在相同文件'
    res = client.post('/api/documents/batch', json={'ids': [doc['id'], 'd_missing'], 'action': 'delete'}).json()
    assert res['done'] == [doc['id']] and res['failed'][0]['id'] == 'd_missing'
    assert client.post('/api/documents/batch', json={'ids': [same['id']], 'action': 'move'}).status_code == 400
    client.delete(f'/api/documents/{same["id"]}')
    client.delete(f'/api/kbs/{other}')
    client.delete(f'/api/kbs/{kb_id}')


def test_folder_upload_keeps_relative_dir(client):
    kb_id = client.post('/api/kbs', json={'name': '文件夹导入'}).json()['id']
    other = '# 简报\n\n星河科技2025年第三季度营业收入为3.2亿元。'.encode()
    resp = client.post('/api/documents', data={'kb_id': kb_id, 'paths': ['资料/2025/公告.md', '../../etc/简报.md']},
                       files=[('files', ('公告.md', NOTE)), ('files', ('简报.md', other))]).json()['items']
    assert [x['rel_path'] for x in resp] == ['资料/2025', 'etc']
    dup = client.post('/api/documents', data={'kb_id': kb_id, 'paths': ['备份/公告副本.md']},
                      files=[('files', ('公告副本.md', NOTE))]).json()['items'][0]
    assert dup['duplicate'] and dup['filename'] == '公告副本.md' and dup['existing_filename'] == '公告.md'
    plain = _upload(client, kb_id, 'a.md', b'# a\n\n' + NOTE + b'x')
    assert plain['rel_path'] is None
    client.app.state.ctx.tasks.wait_idle(60)
    listed = {d['filename']: d['rel_path'] for d in client.get('/api/documents', params={'kb_id': kb_id}).json()['items']}
    assert listed == {'公告.md': '资料/2025', '简报.md': 'etc', 'a.md': None}
    health = client.get('/api/health').json()
    assert health['max_upload_mb'] > 0 and health['workers'] >= 1


def test_chat_only_queries_documents_in_scope(client, monkeypatch):
    """问答只查询所选知识库内的文档，不再每次全表读取 documents。"""
    from types import SimpleNamespace

    ctx = client.app.state.ctx
    retriever = client.app.state.chat.retriever
    kb_id = client.post('/api/kbs', json={'name': '范围查询库'}).json()['id']
    doc = _upload(client, kb_id, '星河公告.md', NOTE.replace('芯片'.encode(), '传感器'.encode()))
    ctx.tasks.wait_idle(60)
    plan = SimpleNamespace(companies=[])

    allowed, _, unrestricted = retriever.scope(plan, ctx.kb_doc_ids(kb_id))
    assert allowed == {doc['id']} and unrestricted is False
    assert retriever.scope(plan, []) == (set(), {}, False)
    everything = retriever.scope(plan, None)
    done = [d['id'] for d in ctx.db.query("SELECT id FROM documents WHERE status='done'")]
    assert retriever.scope(plan, done) == everything and doc['id'] in everything[0]

    sqls = []
    real_query = ctx.db.query
    monkeypatch.setattr(ctx.db, 'query', lambda sql, params=(): sqls.append(sql) or real_query(sql, params))
    out = client.post('/api/ask', json={'question': '星河科技研发投入是多少？', 'kb_id': kb_id}).json()
    assert {s['doc_id'] for s in out['sources'] if s['type'] == 'chunk'} == {doc['id']}
    assert all(s['filename'] == '星河公告.md' for s in out['sources'] if s['type'] == 'chunk')
    doc_queries = [q for q in sqls if 'FROM documents' in q and 'JOIN' not in q]
    assert doc_queries and all('kb_id=?' in q or 'id IN' in q for q in doc_queries), doc_queries
