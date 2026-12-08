"""投行平台调用入口。解析、检索、问答和大模型仍留在本进程。"""
import base64
import hmac
import os

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse

LIVE_KB = "COALESCE(kb_id,'') NOT IN (SELECT id FROM knowledge_bases WHERE deleting=1)"
CATALOG = {
    'knowledge_bases': 'SELECT * FROM knowledge_bases WHERE deleting=0',
    'documents': 'SELECT * FROM documents WHERE ' + LIVE_KB,
    'sessions': 'SELECT * FROM sessions WHERE ' + LIVE_KB,
    'messages': 'SELECT * FROM messages WHERE session_id IN (SELECT id FROM sessions WHERE ' + LIVE_KB + ')',
    'chunk_rules': 'SELECT * FROM chunk_rules',
    'chunk_rule_logs': 'SELECT * FROM chunk_rule_logs',
}


def mount_znwd_internal(app, settings, ctx):
    def authorized(header: str) -> bool:
        expected = os.getenv('ZNWD_INTERNAL_TOKEN', '').strip()
        if not expected:
            return True
        return hmac.compare_digest(expected, header or '')

    def catalog(names=None):
        if names is None:
            return {name: ctx.db.query(sql) for name, sql in CATALOG.items()}
        return {name: ctx.db.query(CATALOG[name]) for name in names if name in CATALOG}

    def target_tables(method, path, requested):
        if requested is not None:
            return [name for name in requested if name in CATALOG]
        if method == 'GET':
            return []
        if path == '/kbs' or path.startswith('/kbs/'):
            if path.endswith('/retrieve'):
                return []
            if method == 'DELETE':
                return ['knowledge_bases', 'documents', 'sessions', 'messages']
            return ['knowledge_bases']
        if path == '/documents' or path.startswith('/documents/'):
            return ['documents']
        if path == '/ask' or path.startswith('/sessions/'):
            return ['sessions', 'messages']
        if path.startswith('/chunk-rules'):
            if path == '/chunk-rules/rebuild':
                return ['documents']
            if path in ('/chunk-rules/preview', '/chunk-rules/samples'):
                return []
            return ['chunk_rules', 'chunk_rule_logs']
        return []

    @app.post('/internal/znwd/export')
    async def export_catalog(request: Request):
        if not authorized(request.headers.get('x-znwd-token', '')):
            return JSONResponse({'ok': False, 'detail': '内部调用口令不正确'}, status_code=401)
        return {'ok': True, 'catalog': catalog()}

    @app.post('/internal/znwd/call')
    async def call_api(request: Request):
        if not authorized(request.headers.get('x-znwd-token', '')):
            return JSONResponse({'ok': False, 'detail': '内部调用口令不正确'}, status_code=401)
        body = await request.json()
        method = str(body.get('method') or 'GET').upper()
        path = str(body.get('path') or '/')
        if not path.startswith('/'):
            path = '/' + path
        headers = {}
        if settings.access_token:
            headers['X-FinRAG-Token'] = settings.access_token
        query = body.get('query') or {}
        transport = httpx.ASGITransport(app=app)
        timeout = httpx.Timeout(300.0, connect=8.0)
        async with httpx.AsyncClient(transport=transport, base_url='http://znwd', timeout=timeout) as client:
            files = _files(body)
            if files is not None:
                response = await client.request(
                    method, '/api' + path, params=query, data=_form(body), files=files, headers=headers,
                )
            elif method in ('GET', 'DELETE'):
                response = await client.request(method, '/api' + path, params=query, headers=headers)
            else:
                response = await client.request(
                    method, '/api' + path, params=query,
                    json=body.get('json') if body.get('json') is not None else {},
                    headers=headers,
                )
        payload, ok, detail = _read(response)
        result = {'ok': ok, 'data': payload if ok else None, 'detail': detail}
        if ok:
            tables = target_tables(method, path, body.get('sync_tables'))
            if tables:
                result['catalog'] = catalog(tables)
        return result


def _files(body):
    items = body.get('files') or []
    if not items:
        return None
    # 文档上传的表单字段叫 files（可多份），试切样本叫 file（一份）
    field = body.get('file_field') or 'files'
    files = []
    for item in items:
        raw = base64.b64decode(item.get('content_base64') or '')
        name = item.get('name') or 'upload.bin'
        files.append((field, (name, raw, item.get('mime') or 'application/octet-stream')))
    return files


def _form(body):
    # httpx 0.28 把列表形式的 data 当作同步字节流，AsyncClient 会拒绝；须用 dict，同名多值放 list。
    form = body.get('form') or {}
    data = {'paths': [item.get('path') or item.get('name') or '' for item in body.get('files') or []]}
    if form.get('kb_id'):
        data['kb_id'] = str(form.get('kb_id'))
    return data


def _read(response):
    content_type = (response.headers.get('content-type') or '').lower()
    if response.status_code >= 400:
        detail = '处理失败'
        try:
            body = response.json()
            raw = body.get('detail') if isinstance(body, dict) else body
            detail = raw if isinstance(raw, str) else str(raw)
        except Exception:
            text = response.text
            if text:
                detail = text[:300]
        return None, False, detail
    if 'application/json' in content_type or content_type.startswith('text/'):
        try:
            return response.json(), True, ''
        except Exception:
            return {'text': response.text}, True, ''
    disposition = response.headers.get('content-disposition') or ''
    filename = ''
    if 'filename=' in disposition:
        filename = disposition.split('filename=', 1)[1].strip().strip('"')
    return {
        'content_base64': base64.b64encode(response.content).decode('ascii'),
        'mime': content_type.split(';', 1)[0] or 'application/octet-stream',
        'filename': filename,
    }, True, ''
