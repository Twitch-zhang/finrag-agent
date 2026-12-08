"""投行平台调用入口：整表快照带上切片规则和变更记录；试切样本按 file 字段转发上传。"""
import base64
import time


def test_export_includes_chunk_rules(client):
    data = client.post('/internal/znwd/export').json()
    assert data['ok']
    catalog = data['catalog']
    assert {'knowledge_bases', 'documents', 'sessions', 'messages', 'chunk_rules', 'chunk_rule_logs'} <= set(catalog)
    assert any(r['doc_type'] == '*' for r in catalog['chunk_rules'])


def test_call_forwards_rule_change_and_sample_upload(client):
    saved = client.post('/internal/znwd/call', json={
        'method': 'PUT', 'path': '/chunk-rules/meeting_minutes',
        'json': {'strategy': 'section', 'params': {'child_size': 300}, 'note': '投行平台改'}}).json()
    assert saved['ok'] and saved['data']['strategy'] == 'section'
    assert any(r['doc_type'] == 'meeting_minutes' and r['note'] == '投行平台改' for r in saved['catalog']['chunk_rule_logs'])

    text = '# 董事会会议纪要\n\n会议审议通过了年度预算。'.encode()
    up = client.post('/internal/znwd/call', json={
        'method': 'POST', 'path': '/chunk-rules/samples', 'file_field': 'file',
        'files': [{'name': '会议纪要.md', 'content_base64': base64.b64encode(text).decode()}]}).json()
    assert up['ok'] and up['data']['filename'] == '会议纪要.md', up
    sample_id = up['data']['id']
    for _ in range(100):
        info = client.post('/internal/znwd/call', json={'method': 'GET', 'path': f'/chunk-rules/samples/{sample_id}'}).json()
        if info['data']['status'] != 'parsing':
            break
        time.sleep(0.2)
    assert info['data']['status'] == 'done' and info['data']['meta']['doc_type'] == 'meeting_minutes'
    client.post('/internal/znwd/call', json={'method': 'POST', 'path': '/chunk-rules/meeting_minutes/reset', 'json': {}})
