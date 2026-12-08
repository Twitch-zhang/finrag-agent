"""HTTP 接口与静态页面。"""
from contextlib import asynccontextmanager
import hashlib
import json
import logging
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Literal

import fitz
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.chunk_rules_api import mount_chunk_rules
from app.context import AppContext
from app.db import loads, new_id, now
from app.finance.doc_types import SOURCE_LABELS
from app.finance.metadata import DOC_TYPE_LABELS, detect_period
from app.ingest.convert import SUPPORTED
from app.ingest.mupdf import MUPDF
from app.pipeline import load_blocks
from app.rag.query import understand
from app.rag.service import ChatService
from app.settings import ROOT, Settings
from app.znwd_internal import mount_znwd_internal

log = logging.getLogger('finrag.api')
STATIC = ROOT / 'app' / 'static'
VERSION = '1.0.0'
# 一次删除的文档数超过此值（删整库或批量删文档）改为后台删除，接口立即返回。
KB_SYNC_DELETE_LIMIT = 200
# 不属于“删除中”知识库的文档。
LIVE_DOC = "COALESCE(kb_id,'') NOT IN (SELECT id FROM knowledge_bases WHERE deleting=1)"


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None
    kb_id: str | None = None
    doc_ids: list[str] = Field(default_factory=list)


class KBCreate(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    description: str = Field('', max_length=500)


class KBUpdate(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=60)
    description: str | None = Field(None, max_length=500)


class DocUpdate(BaseModel):
    filename: str | None = Field(None, min_length=1, max_length=200)
    kb_id: str | None = None
    enabled: bool | None = None
    doc_type: str | None = None     # 人工指定的类型；传 auto 表示撤销人工指定、重新自动识别


class DocBatch(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=1000)
    action: Literal['delete', 'reparse', 'enable', 'disable', 'move']
    kb_id: str | None = None


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    doc_ids: list[str] = Field(default_factory=list)


KB_STATS_SQL = """
SELECT k.*, COUNT(d.id) AS doc_count,
       SUM(CASE WHEN d.status='done' THEN 1 ELSE 0 END) AS done_count,
       SUM(CASE WHEN d.status IN ('queued','parsing','indexing') THEN 1 ELSE 0 END) AS active_count,
       SUM(CASE WHEN d.status='failed' THEN 1 ELSE 0 END) AS failed_count,
       SUM(CASE WHEN d.enabled=0 THEN 1 ELSE 0 END) AS disabled_count,
       COALESCE(SUM(d.size), 0) AS total_size, COALESCE(SUM(d.page_count), 0) AS page_count,
       MAX(d.updated_at) AS last_doc_at,
       (SELECT COUNT(*) FROM chunks c JOIN documents x ON x.id=c.doc_id WHERE x.kb_id=k.id) AS chunk_count,
       (SELECT COUNT(*) FROM facts f JOIN documents x ON x.id=f.doc_id WHERE x.kb_id=k.id) AS fact_count,
       (SELECT COUNT(*) FROM sessions s WHERE s.kb_id=k.id) AS session_count
FROM knowledge_bases k LEFT JOIN documents d ON d.kb_id = k.id
"""


def _rel_dir(path):
    """取相对路径中的目录部分，去掉盘符、“.”“..”等片段，避免借路径注入奇怪内容。"""
    parts = [p.strip() for p in re.split(r'[\\/]+', path or '')][:-1]
    parts = [p for p in parts if p and p not in ('.', '..') and not p.endswith(':')]
    return '/'.join(parts)[:255] or None


def _doc_view(row):
    if not row:
        return None
    out = dict(row)
    out['stats'] = loads(out.pop('stats_json', None), {})
    meta = loads(out.pop('meta_json', None), {})
    out['pages'] = meta.get('pages') or []
    out['has_preview'] = bool(meta.get('source_pdf'))
    out['doc_type_label'] = DOC_TYPE_LABELS.get(out.get('doc_type') or 'other', '')
    out['type_source_label'] = SOURCE_LABELS.get(out.get('type_source') or '', '')
    out['enabled'] = bool(out.get('enabled', 1))
    return out


def create_app(settings=None, start_workers=True):
    settings = settings or Settings()
    ctx = AppContext(settings)
    chat = ChatService(ctx)
    reindex_state = {'running': False, 'done': 0, 'total': 0, 'error': None}
    index_rebuild_state = {'running': False, 'error': None}

    @asynccontextmanager
    async def lifespan(_app):
        if start_workers:
            ctx.tasks.start()
        ctx.resume_kb_deletes()
        yield
        ctx.close()

    app = FastAPI(title='金融文档智能问答', version=VERSION, lifespan=lifespan)
    app.state.ctx = ctx
    app.state.chat = chat

    @app.middleware('http')
    async def auth(request: Request, call_next):
        token = settings.access_token
        path = request.url.path
        if token and path.startswith('/api/') and path != '/api/health':
            given = request.headers.get('X-FinRAG-Token') or request.query_params.get('token')
            if given != token:
                return JSONResponse({'detail': '未授权：请提供访问口令'}, status_code=401)
        response = await call_next(request)
        if path == '/finrag' or path.startswith('/static/'):
            # 前端无构建步骤，强制协商缓存，升级后浏览器立即拿到新脚本。
            response.headers['Cache-Control'] = 'no-cache'
        return response

    def get_kb(kb_id):
        row = ctx.db.one(KB_STATS_SQL + ' WHERE k.id=? AND k.deleting=0 GROUP BY k.id', (kb_id,))
        if not row:
            raise HTTPException(404, '知识库不存在')
        return row

    def check_kb_name(name, exclude=None):
        clash = ctx.db.one('SELECT id FROM knowledge_bases WHERE name=? AND id IS NOT ? AND deleting=0', (name, exclude))
        if clash:
            raise HTTPException(409, f'已存在名为“{name}”的知识库')

    def get_doc(doc_id):
        row = ctx.db.one(f'SELECT * FROM documents WHERE id=? AND {LIVE_DOC}', (doc_id,))
        if not row:
            raise HTTPException(404, '文档不存在')
        return row

    # ---- 页面 ----
    @app.get('/', include_in_schema=False)
    def index_redirect():
        return RedirectResponse('/finrag')

    @app.get('/finrag', include_in_schema=False)
    def index_page():
        return FileResponse(STATIC / 'index.html')

    app.mount('/static', StaticFiles(directory=str(STATIC)), name='static')

    @app.get('/api/health')
    def health():
        s = settings
        return {
            'ok': True, 'version': VERSION, 'llm_enabled': s.llm_enabled, 'offline': not s.llm_enabled,
            'models': {'chat': s.chat_model if s.llm_enabled else '',
                       'vision': s.vision_model if s.vision_llm_enabled and s.vision_enabled else '',
                       'embedding': ctx.embedder.signature, 'embedding_provider': getattr(ctx.embedder, 'provider', 'api'),
                       'rerank': s.rerank_model if s.rerank_enabled else ctx.reranker.name},
            'vector_backend': ctx.vectors.backend,
            'vector_mode': 'standalone' if ctx.vectors.is_remote else ('faiss' if ctx.vectors.backend == 'faiss' else 'lite'),
            'vector_kb_partitioned': bool(ctx.vectors.has_kb_id),
            'vector_enabled_filter': bool(ctx.vectors.has_enabled),
            'vector_index': ctx.vectors.index_info(), 'vector_index_rebuild': index_rebuild_state,
            'bm25_backend': 'sqlite_fts5', 'bm25_sync': dict(ctx.bm25.sync_state),
            'vector_count': ctx.vectors.count(),
            'chunk_count': ctx.db.one('SELECT COUNT(*) AS n FROM chunks')['n'],
            'ocr_engine': s.ocr_engine, 'mineru_enabled': s.mineru_enabled, 'vision_enabled': s.vision_enabled,
            'needs_reindex': ctx.index_signature_mismatch(), 'reindex': reindex_state,
            'access_token_required': bool(s.access_token), 'supported_types': sorted(SUPPORTED),
            'max_upload_mb': s.max_upload_mb, 'workers': s.workers, 'kb_workers': ctx.tasks.kb_limit,
            'kb_count': ctx.db.one('SELECT COUNT(*) AS n FROM knowledge_bases WHERE deleting=0')['n'],
            'default_kb_id': ctx.default_kb(),
            'doc_types': [{'key': k, 'label': v} for k, v in DOC_TYPE_LABELS.items()],
        }

    # ---- 知识库 ----
    @app.get('/api/kbs')
    def list_kbs():
        rows = ctx.db.query(KB_STATS_SQL + ' WHERE k.deleting=0 GROUP BY k.id ORDER BY k.created_at, k.rowid')
        return {'items': rows, 'default_kb_id': ctx.default_kb()}

    @app.post('/api/kbs')
    def create_kb(req: KBCreate):
        name = req.name.strip()
        if not name:
            raise HTTPException(400, '名称不能为空')
        check_kb_name(name)
        kb_id = new_id('kb_')
        ctx.db.execute('INSERT INTO knowledge_bases(id, name, description, created_at, updated_at) VALUES(?,?,?,?,?)',
                       (kb_id, name, req.description.strip(), now(), now()))
        return get_kb(kb_id)

    @app.get('/api/kbs/{kb_id}')
    def kb_detail(kb_id: str):
        return get_kb(kb_id)

    @app.patch('/api/kbs/{kb_id}')
    def update_kb(kb_id: str, req: KBUpdate):
        get_kb(kb_id)
        values = {}
        if req.name is not None:
            name = req.name.strip()
            if not name:
                raise HTTPException(400, '名称不能为空')
            check_kb_name(name, kb_id)
            values['name'] = name
        if req.description is not None:
            values['description'] = req.description.strip()
        if values:
            ctx.db.update('knowledge_bases', kb_id, {**values, 'updated_at': now()})
        return get_kb(kb_id)

    @app.delete('/api/kbs/{kb_id}')
    def delete_kb(kb_id: str):
        kb = get_kb(kb_id)
        background = (kb['doc_count'] or 0) > KB_SYNC_DELETE_LIMIT
        if background:
            ctx.delete_kb_later(kb_id)
        else:
            ctx.delete_kb(kb_id)
        return {'ok': True, 'deleted_documents': kb['doc_count'], 'background': background,
                'default_kb_id': ctx.default_kb()}

    @app.post('/api/kbs/{kb_id}/retrieve')
    def kb_retrieve(kb_id: str, req: RetrieveRequest):
        """召回测试：与问答相同的查询理解 + 检索 + 重排，但不生成回答。"""
        get_kb(kb_id)
        started = time.perf_counter()
        selected_docs = list(req.doc_ids) if req.doc_ids else None
        plan = understand(ctx, req.query.strip(), [], doc_ids=selected_docs, kb_id=kb_id)
        hits, debug = chat.retriever.retrieve(plan, doc_ids=selected_docs, kb_id=kb_id)
        facts = chat.retriever.lookup_facts(plan, doc_ids=selected_docs, kb_id=kb_id)
        sources = chat.build_sources(hits, facts)
        return {'plan': plan.as_dict(), 'debug': debug,
                'sources': [{k: v for k, v in s.items() if k != 'context'} for s in sources],
                'elapsed_ms': round((time.perf_counter() - started) * 1000)}

    # ---- 文档 ----
    @app.post('/api/documents')
    async def upload(files: list[UploadFile] = File(...), kb_id: str | None = Form(None),
                     paths: list[str] = Form(default=[])):
        """paths 与 files 一一对应，为文件在所选文件夹内的相对路径（如“东风股份/2025/半年报.pdf”），可省略。"""
        kb_id = kb_id or ctx.default_kb()
        get_kb(kb_id)
        items = []
        limit = settings.max_upload_mb * 1024 * 1024
        for i, f in enumerate(files):
            name = Path(f.filename or 'unnamed').name
            rel_path = _rel_dir(paths[i] if i < len(paths) else '')
            ext = Path(name).suffix.lower()
            if ext not in SUPPORTED:
                items.append({'filename': name, 'error': f'不支持的文件类型 {ext or "(无扩展名)"}'})
                continue
            doc_id = new_id('d_')
            workdir = ctx.doc_dir(doc_id)
            workdir.mkdir(parents=True, exist_ok=True)
            target = workdir / f'original{ext}'
            digest, size, too_big = hashlib.sha256(), 0, False
            with open(target, 'wb') as out:
                while chunk := await f.read(1 << 20):
                    size += len(chunk)
                    if size > limit:
                        too_big = True
                        break
                    digest.update(chunk)
                    out.write(chunk)
            if too_big or size == 0:
                shutil.rmtree(workdir, ignore_errors=True)
                items.append({'filename': name, 'error': '文件为空' if size == 0 else
                              f'文件超过 {settings.max_upload_mb} MB 上限'})
                continue
            sha = digest.hexdigest()
            existing = ctx.db.one('SELECT id, filename, status FROM documents WHERE sha256=? AND kb_id=?',
                                  (sha, kb_id))
            if existing:
                shutil.rmtree(workdir, ignore_errors=True)
                items.append({**existing, 'filename': name, 'existing_filename': existing['filename'],
                              'duplicate': True})
                continue
            ctx.db.execute('INSERT INTO documents(id, kb_id, filename, ext, sha256, size, status, stage, progress, '
                           'message, created_at, updated_at, rel_path) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                           (doc_id, kb_id, name, ext, sha, size, 'queued', 'queued', 0, '排队中', now(), now(),
                            rel_path))
            ctx.tasks.submit(doc_id, kb_id)
            items.append({'id': doc_id, 'filename': name, 'status': 'queued', 'rel_path': rel_path})
        return {'items': items}

    @app.get('/api/documents')
    def list_documents(kb_id: str | None = None):
        if kb_id:
            rows = ctx.db.query('SELECT * FROM documents WHERE kb_id=? ORDER BY created_at DESC', (kb_id,))
        else:
            rows = ctx.db.query(f'SELECT * FROM documents WHERE {LIVE_DOC} ORDER BY created_at DESC')
        return {'items': [_doc_view(r) for r in rows]}

    @app.get('/api/documents/{doc_id}')
    def document_detail(doc_id: str):
        return _doc_view(get_doc(doc_id))

    @app.get('/api/documents/{doc_id}/blocks')
    def document_blocks(doc_id: str, page: int | None = None):
        get_doc(doc_id)
        sql, params = 'SELECT * FROM blocks WHERE doc_id=?', [doc_id]
        if page is not None:
            sql += ' AND (page=? OR id IN (SELECT id FROM blocks WHERE doc_id=? AND data_json LIKE ?))'
            params += [page, doc_id, f'%"page": {page},%']
        rows = ctx.db.query(sql + ' ORDER BY seq LIMIT 3000', params)
        items = []
        for r in rows:
            data = loads(r.pop('data_json'), {})
            r['bbox'] = loads(r.pop('bbox_json'), None)
            r['locs'] = data.get('spans') or ([{'page': r['page'], 'bbox': r['bbox']}] if r['page'] else [])
            r['data'] = {k: v for k, v in data.items() if k not in ('rows', 'header_rows', 'spans')}
            items.append(r)
        return {'items': items}

    @app.get('/api/documents/{doc_id}/pages/{page_no}.png')
    def page_image(doc_id: str, page_no: int, dpi: int = Query(110, ge=50, le=200)):
        row = get_doc(doc_id)
        source = loads(row['meta_json'], {}).get('source_pdf')
        if not source:
            raise HTTPException(404, '该文档没有页面预览')
        workdir = ctx.doc_dir(doc_id)
        cache = workdir / 'cache' / f'page_{page_no}_{dpi}.png'
        if not cache.exists():
            # PyMuPDF 不支持多线程并发：与后台解析共用同一把锁
            with MUPDF, fitz.open(str(workdir / source)) as pdf:
                if not 1 <= page_no <= pdf.page_count:
                    raise HTTPException(404, '页码超出范围')
                cache.parent.mkdir(parents=True, exist_ok=True)
                pdf[page_no - 1].get_pixmap(dpi=dpi).save(str(cache))
        return FileResponse(cache, media_type='image/png')

    @app.get('/api/documents/{doc_id}/assets/{name}')
    def asset(doc_id: str, name: str):
        get_doc(doc_id)
        base = (ctx.doc_dir(doc_id) / 'assets').resolve()
        path = (base / name).resolve()
        if base not in path.parents or not path.exists():
            raise HTTPException(404, '资源不存在')
        return FileResponse(path)

    @app.get('/api/documents/{doc_id}/file')
    def original_file(doc_id: str):
        row = get_doc(doc_id)
        return FileResponse(ctx.doc_dir(doc_id) / f'original{row["ext"]}', filename=row['filename'])

    @app.get('/api/documents/{doc_id}/facts')
    def document_facts(doc_id: str):
        get_doc(doc_id)
        return {'items': ctx.db.query('SELECT * FROM facts WHERE doc_id=? ORDER BY id', (doc_id,))}

    @app.get('/api/documents/{doc_id}/chunks')
    def document_chunks(doc_id: str, limit: int = Query(500, le=5000)):
        get_doc(doc_id)
        rows = ctx.db.query('SELECT id, chunk_type, section_path, content, page_start, page_end FROM chunks '
                            'WHERE doc_id=? ORDER BY seq LIMIT ?', (doc_id, limit))
        return {'items': rows}

    def rename_doc(row, filename):
        ext = row['ext'] or ''
        name = Path(filename.strip()).name
        if ext and name.lower().endswith(ext):
            name = name[:-len(ext)]
        name = name.strip()
        if not name:
            raise HTTPException(400, '文件名不能为空')
        ctx.db.update('documents', row['id'], {'filename': name + ext, 'updated_at': now()})

    def move_doc(row, kb_id):
        get_kb(kb_id)
        if kb_id == row['kb_id']:
            return
        if ctx.db.one('SELECT id FROM documents WHERE sha256=? AND kb_id=?', (row['sha256'], kb_id)):
            raise HTTPException(409, '目标知识库已存在相同文件')
        ctx.move_document(row['id'], kb_id)

    def requeue(doc_id):
        ctx.tasks.cancel(doc_id)
        ctx.db.execute("UPDATE documents SET status='queued', stage='queued', progress=0, message='重新排队', "
                       'error=NULL, updated_at=? WHERE id=?', (now(), doc_id))
        ctx.tasks.submit(doc_id)

    @app.patch('/api/documents/{doc_id}')
    def update_document(doc_id: str, req: DocUpdate):
        row = get_doc(doc_id)
        if req.filename is not None:
            rename_doc(row, req.filename)
        if req.kb_id is not None:
            move_doc(row, req.kb_id)
        if req.enabled is not None:
            ctx.set_documents_enabled([doc_id], req.enabled)
        if req.doc_type is not None:
            change_type(get_doc(doc_id), req.doc_type)
        return _doc_view(get_doc(doc_id))

    def change_type(row, doc_type):
        """人工改类型（或撤销人工、重新识别）后，只按新类型的切片规则重切这一份，不重新解析原文。"""
        if doc_type != 'auto' and doc_type not in DOC_TYPE_LABELS:
            raise HTTPException(400, f'未知的文件类型：{doc_type}')
        if row['status'] != 'done':
            raise HTTPException(409, '文件还在处理中或处理失败，处理完成后再修改类型')
        if doc_type == 'auto':
            values = {'type_source': 'pending', 'type_reason': '等待重新识别'}
        elif doc_type == row['doc_type'] and row['type_source'] == 'manual':
            return
        else:
            values = {'doc_type': doc_type, 'type_source': 'manual', 'type_reason': '人工指定',
                      'report_period': detect_period(doc_type, load_blocks(ctx.db, row['id']), row['filename'])}
        ctx.db.update('documents', row['id'], {**values, 'status': 'queued', 'stage': 'rechunk', 'progress': 0,
                                               'message': '按新的文件类型重新切片', 'updated_at': now()})
        ctx.tasks.submit(row['id'], row['kb_id'] or '', rechunk_only=True)

    @app.post('/api/documents/batch')
    def batch_documents(req: DocBatch):
        if req.action == 'delete':
            return batch_delete(list(dict.fromkeys(req.ids)))
        if req.action == 'move':
            if not req.kb_id:
                raise HTTPException(400, '请选择目标知识库')
            get_kb(req.kb_id)
        done, failed = [], []
        for doc_id in dict.fromkeys(req.ids):
            row = ctx.db.one('SELECT * FROM documents WHERE id=?', (doc_id,))
            if not row:
                failed.append({'id': doc_id, 'filename': '', 'error': '文档不存在'})
                continue
            try:
                if req.action == 'reparse':
                    requeue(doc_id)
                elif req.action == 'move':
                    move_doc(row, req.kb_id)
                else:
                    ctx.set_documents_enabled([doc_id], req.action == 'enable')
                done.append(doc_id)
            except HTTPException as exc:
                failed.append({'id': doc_id, 'filename': row['filename'], 'error': exc.detail})
        return {'done': done, 'failed': failed}

    def batch_delete(ids):
        found = set()
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            found.update(r['id'] for r in ctx.db.query(
                f'SELECT id FROM documents WHERE id IN ({",".join("?" * len(part))}) AND {LIVE_DOC}', part))
        done = [doc_id for doc_id in ids if doc_id in found]
        failed = [{'id': doc_id, 'filename': '', 'error': '文档不存在'} for doc_id in ids if doc_id not in found]
        background = len(done) > KB_SYNC_DELETE_LIMIT
        if background:
            ctx.delete_documents_later(done)
        elif done:
            ctx.delete_documents(done)
        return {'done': done, 'failed': failed, 'background': background}

    @app.post('/api/documents/{doc_id}/reparse')
    def reparse(doc_id: str):
        get_doc(doc_id)
        requeue(doc_id)
        return {'ok': True}

    @app.delete('/api/documents/{doc_id}')
    def delete_document(doc_id: str):
        get_doc(doc_id)
        ctx.tasks.cancel(doc_id)
        ctx.delete_document(doc_id)
        return {'ok': True}

    @app.get('/api/facts')
    def search_facts(metric: str = '', company: str = '', year: int | None = None, kb_id: str | None = None,
                     limit: int = Query(200, le=2000)):
        sql = 'SELECT f.*, d.filename FROM facts f JOIN documents d ON d.id=f.doc_id WHERE 1=1'
        params = []
        if kb_id:
            sql += ' AND d.kb_id=?'
            params.append(kb_id)
        if metric:
            sql += ' AND (f.metric LIKE ? OR f.metric_raw LIKE ?)'
            params += [f'%{metric}%', f'%{metric}%']
        if company:
            sql += ' AND (f.company LIKE ? OR d.short_name LIKE ?)'
            params += [f'%{company}%', f'%{company}%']
        if year:
            sql += ' AND f.year=?'
            params.append(year)
        return {'items': ctx.db.query(sql + ' ORDER BY f.company, f.metric, f.year DESC LIMIT ?', params + [limit])}

    @app.get('/api/chunks/{chunk_id}')
    def chunk_detail(chunk_id: str):
        row = ctx.db.one('SELECT * FROM chunks WHERE id=?', (chunk_id,))
        if not row:
            raise HTTPException(404, '切片不存在')
        row['locs'] = loads(row.pop('locs_json'), [])
        row['parent'] = ctx.db.one('SELECT * FROM sections WHERE id=?', (row['parent_id'],))
        return row

    # ---- 问答 ----
    @app.post('/api/chat')
    def chat_stream(req: ChatRequest):
        if req.kb_id:
            get_kb(req.kb_id)

        def events():
            try:
                for event in chat.stream(req.question, req.session_id, req.doc_ids or None, req.kb_id):
                    yield f'data: {json.dumps(event, ensure_ascii=False)}\n\n'
            except Exception as exc:
                log.exception('问答失败')
                yield f'data: {json.dumps({"type": "error", "message": str(exc)[:500]}, ensure_ascii=False)}\n\n'
        return StreamingResponse(events(), media_type='text/event-stream',
                                 headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})

    @app.post('/api/ask')
    def ask(req: ChatRequest):
        """非流式问答，便于脚本与系统集成。"""
        if req.kb_id:
            get_kb(req.kb_id)
        answer, out = '', {}
        for event in chat.stream(req.question, req.session_id, req.doc_ids or None, req.kb_id):
            if event['type'] == 'delta':
                answer += event['text']
            elif event['type'] == 'replace':
                answer = event['text']
            elif event['type'] in ('sources', 'verify', 'plan', 'session'):
                out.update({k: v for k, v in event.items() if k != 'type'})
            elif event['type'] == 'error':
                raise HTTPException(400, event['message'])
            elif event['type'] == 'tool':
                out.setdefault('calculations', []).append({k: v for k, v in event.items() if k != 'type'})
        out['answer'] = answer
        return out

    @app.get('/api/sessions')
    def sessions(kb_id: str | None = None):
        if kb_id:
            return {'items': ctx.db.query('SELECT * FROM sessions WHERE kb_id=? ORDER BY updated_at DESC LIMIT 200',
                                          (kb_id,))}
        return {'items': ctx.db.query('SELECT * FROM sessions ORDER BY updated_at DESC LIMIT 200')}

    @app.get('/api/sessions/{session_id}')
    def session_detail(session_id: str):
        row = ctx.db.one('SELECT * FROM sessions WHERE id=?', (session_id,))
        if not row:
            raise HTTPException(404, '会话不存在')
        msgs = ctx.db.query('SELECT * FROM messages WHERE session_id=? ORDER BY created_at, rowid', (session_id,))
        for m in msgs:
            m['sources'] = loads(m.pop('sources_json'), [])
            m['meta'] = loads(m.pop('meta_json'), {})
        row['doc_ids'] = loads(row['doc_ids'], [])
        return {**row, 'messages': msgs}

    @app.delete('/api/sessions/{session_id}')
    def delete_session(session_id: str):
        with ctx.db.transaction() as conn:
            conn.execute('DELETE FROM messages WHERE session_id=?', (session_id,))
            conn.execute('DELETE FROM sessions WHERE id=?', (session_id,))
        return {'ok': True}

    # ---- 运维 ----
    @app.post('/api/admin/reindex')
    def reindex():
        """更换向量模型后，用已有切片重建向量索引（不重新解析文档）。"""
        if reindex_state['running']:
            return {'ok': False, 'message': '重建已在进行中', **reindex_state}
        if index_rebuild_state['running']:
            return {'ok': False, 'message': '向量索引正在重建，完成后再试', **reindex_state}

        def run():
            reindex_state.update(running=True, done=0, error=None)
            try:
                ctx.vectors.reset()
                docs = {d['id']: d for d in ctx.db.query(f"SELECT * FROM documents WHERE status='done' AND {LIVE_DOC}")}
                live_sql = LIVE_DOC.replace('kb_id', 'd.kb_id')
                total_row = ctx.db.one(
                    f"SELECT COUNT(*) AS n FROM chunks c JOIN documents d ON d.id=c.doc_id "
                    f"WHERE d.status='done' AND {live_sql}")
                reindex_state['total'] = total_row['n'] if total_row else 0
                last_rowid = 0
                batch_size = max(50, ctx.s.embed_batch * max(1, ctx.s.embed_concurrency))
                while True:
                    part = ctx.db.query(
                        f"SELECT c.rowid AS _rid, c.id, c.doc_id, c.chunk_type, c.embed_text FROM chunks c "
                        f"JOIN documents d ON d.id=c.doc_id WHERE d.status='done' AND {live_sql} AND c.rowid>? "
                        'ORDER BY c.rowid LIMIT ?', (last_rowid, batch_size))
                    if not part:
                        break
                    last_rowid = part[-1]['_rid']
                    vecs = ctx.embedder.embed([r['embed_text'] for r in part])
                    ctx.vectors.upsert([{
                        'id': r['id'], 'vector': v, 'doc_id': r['doc_id'],
                        'kb_id': (docs.get(r['doc_id']) or {}).get('kb_id') or '',
                        'enabled': bool((docs.get(r['doc_id']) or {}).get('enabled', 1)),
                        'company': (docs.get(r['doc_id']) or {}).get('company') or '',
                        'year': (docs.get(r['doc_id']) or {}).get('report_year') or 0,
                        'doc_type': (docs.get(r['doc_id']) or {}).get('doc_type') or '',
                        'chunk_type': r['chunk_type'],
                    } for r, v in zip(part, vecs)])
                    reindex_state['done'] += len(part)
                ctx.bm25.sync_from_chunks()
            except Exception as exc:
                log.exception('重建索引失败')
                reindex_state['error'] = str(exc)[:500]
            finally:
                reindex_state['running'] = False

        threading.Thread(target=run, daemon=True).start()
        return {'ok': True, 'message': '已开始重建'}

    @app.post('/api/admin/vector-index/rebuild')
    def rebuild_vector_index():
        """改 MILVUS_INDEX_TYPE / 参数并重启后，按新配置只重建向量索引，不重新向量化；期间问答检索不可用。"""
        if not callable(getattr(ctx.vectors, 'rebuild_index', None)) or not ctx.vectors.is_remote:
            raise HTTPException(400, '只有 Milvus Standalone 支持切换向量索引类型')
        if index_rebuild_state['running'] or reindex_state['running']:
            return {'ok': False, 'message': '向量索引正在重建', **index_rebuild_state}

        def run():
            index_rebuild_state.update(running=True, error=None)
            try:
                ctx.vectors.rebuild_index()
            except Exception as exc:
                log.exception('重建向量索引失败')
                index_rebuild_state['error'] = str(exc)[:500]
            finally:
                index_rebuild_state['running'] = False

        threading.Thread(target=run, daemon=True).start()
        return {'ok': True, 'message': '已开始重建向量索引', 'index': ctx.vectors.index_info()}

    @app.get('/favicon.ico', include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    mount_chunk_rules(app, ctx, LIVE_DOC)
    mount_znwd_internal(app, settings, ctx)
    return app
