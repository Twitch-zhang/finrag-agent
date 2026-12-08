"""端到端：离线模式下导入全部样例文档，验证解析产物、问答链路与接口行为。"""
import json


def test_all_samples_parsed(docs):
    assert len(docs) == 4
    assert all(d['status'] == 'done' for d in docs.values()), {k: d.get('error') for k, d in docs.items()}
    pdf = docs['华信智能_2025年年度报告.pdf']
    assert pdf['doc_type'] == 'annual_report' and pdf['stock_code'] == '688888' and pdf['report_year'] == 2025
    assert pdf['stats']['scanned_pages'] == [7]
    assert pdf['stats']['blocks']['table'] >= 4 and pdf['stats']['blocks']['image'] >= 2
    assert docs['可比公司估值表.xlsx']['doc_type'] == 'data_sheet'


def test_cross_page_table_merged(client, docs):
    pdf = docs['华信智能_2025年年度报告.pdf']
    blocks = client.get(f'/api/documents/{pdf["id"]}/blocks').json()['items']
    balance = [b for b in blocks if b['type'] == 'table' and '货币资金' in b['text']]
    assert len(balance) == 1
    assert {loc['page'] for loc in balance[0]['locs']} == {5, 6}
    assert '负债合计' in balance[0]['text']


def test_scanned_page_ocr(client, docs):
    pdf = docs['华信智能_2025年年度报告.pdf']
    blocks = client.get(f'/api/documents/{pdf["id"]}/blocks?page=7').json()['items']
    text = ''.join(b['text'] for b in blocks)
    assert '35.62' in text and '控股股东' in text
    assert all(b['locs'][0]['bbox'] for b in blocks if b['page'] == 7)


def test_facts_endpoint(client):
    items = client.get('/api/facts', params={'metric': '营业收入', 'year': 2025}).json()['items']
    values = {round(f['value_std']) for f in items}
    assert 3856742316 in values          # 年报主要会计数据（元）
    assert 986123400 in values           # 简报第三季度（万元换算）


def test_page_preview_and_assets(client, docs):
    pdf = docs['华信智能_2025年年度报告.pdf']
    r = client.get(f'/api/documents/{pdf["id"]}/pages/4.png')
    assert r.status_code == 200 and r.content[:4] == b'\x89PNG'
    blocks = client.get(f'/api/documents/{pdf["id"]}/blocks').json()['items']
    image = next(b for b in blocks if b['type'] == 'image' and b['asset'])
    assert client.get(f'/api/documents/{pdf["id"]}/{image["asset"]}').status_code == 200
    assert client.get(f'/api/documents/{pdf["id"]}/assets/..%2F..%2Ffinrag.sqlite3').status_code == 404


def test_ask_returns_cited_answer(client):
    out = client.post('/api/ask', json={'question': '2025年营业收入是多少？同比增长多少？'}).json()
    assert '38.57' in out['answer']
    assert out['verify']['unverified'] == [] and out['verify']['invalid_citations'] == []
    assert any(s['type'] == 'facts' for s in out['sources'])
    assert any(c['expression'].startswith('growth(') for c in out.get('calculations', []))


def test_doc_scope_filters_sources(client, docs):
    xlsx = docs['可比公司估值表.xlsx']['id']
    out = client.post('/api/ask', json={'question': '营业收入是多少', 'doc_ids': [xlsx]}).json()
    assert out['sources']
    assert {s.get('doc_id') for s in out['sources'] if s['type'] == 'chunk'} == {xlsx}
    assert all(f['doc_id'] == xlsx for s in out['sources'] if s['type'] == 'facts' for f in s['facts'])


def test_chat_stream_and_session(client):
    with client.stream('POST', '/api/chat', json={'question': '公司控股股东是谁？'}) as r:
        events = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith('data:')]
    kinds = [e['type'] for e in events]
    assert kinds[0] == 'session' and kinds[-1] == 'done'
    assert 'sources' in kinds and 'delta' in kinds and 'verify' in kinds
    sid = events[0]['session_id']
    session = client.get(f'/api/sessions/{sid}').json()
    assert [m['role'] for m in session['messages']] == ['user', 'assistant']
    assert session['messages'][1]['sources']
    assert client.delete(f'/api/sessions/{sid}').json()['ok']


def test_upload_validation(client):
    items = client.post('/api/documents', files=[('files', ('a.exe', b'MZ')), ('files', ('empty.txt', b''))]).json()['items']
    assert '不支持' in items[0]['error'] and '为空' in items[1]['error']


def test_duplicate_upload_and_text_document_lifecycle(client):
    body = '# 测试公告\n\n本公司2025年度拟回购股份金额不低于5,000万元。'.encode()
    first = client.post('/api/documents', files=[('files', ('回购公告.md', body))]).json()['items'][0]
    dup = client.post('/api/documents', files=[('files', ('copy.md', body))]).json()['items'][0]
    assert dup['duplicate'] and dup['id'] == first['id']
    client.app.state.ctx.tasks.wait_idle(60)
    out = client.post('/api/ask', json={'question': '回购股份金额', 'doc_ids': [first['id']]}).json()
    assert '5,000' in out['answer']
    assert client.delete(f'/api/documents/{first["id"]}').json()['ok']
    assert client.get(f'/api/documents/{first["id"]}').status_code == 404
    out = client.post('/api/ask', json={'question': '回购股份金额', 'doc_ids': [first['id']]}).json()
    assert not out['sources']
