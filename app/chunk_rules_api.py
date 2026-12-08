"""切片策略配置接口：规则列表、修改与恢复默认、变更记录与恢复、待重建文件、试切对照、按新规则重建。"""
from pathlib import Path
import re
import time
from typing import Literal

from fastapi import File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from app.db import loads, now
from app.finance.metadata import DOC_TYPE_LABELS
from app.index.chunk_rules import FALLBACK, PARAMS, STRATEGIES, RuleError, strategy_params, type_label
from app.index.chunker import ANSWER, QUESTION, build_chunks, is_article_group, is_clause, is_question
from app.ingest.convert import SUPPORTED
from app.pipeline import load_blocks
from app.samples import SampleStore

PREVIEW_LIMIT = 300
ACTIVE = ('queued', 'parsing', 'indexing')
FLAG_LABELS = {'long': '超长', 'short': '过短', 'qa_split': '问答被拆开'}
SHORT_CHARS = 15


class RuleSave(BaseModel):
    strategy: str
    params: dict = Field(default_factory=dict)
    enabled: bool = True
    note: str = Field('', max_length=200)


class PreviewRequest(BaseModel):
    doc_id: str | None = None        # 已入库的文件
    sample_id: str | None = None     # 或上传的试切样本
    strategy: str
    params: dict = Field(default_factory=dict)


class RebuildRequest(BaseModel):
    doc_type: str
    scope: Literal['stale', 'all'] = 'stale'
    kb_id: str = ''


# 切片中间出现的提问，用来判断整份文件是不是问答体
_QUESTION_ANY = re.compile(r'【问题?】|问题?\s*[\d一二三四五六七八九十]{0,3}\s*[：:]|Q\s*\d{0,3}\s*[：:]')
QA_DOC_MIN = 3


def chunk_flags(chunk, cfg, after_question=False):
    """正文切片的问题标记：超长（超过检索小段的 1.6 倍，整份存一片除外）、过短、问答被拆开。
    after_question：问答体文件里，前面的切片已经出现过提问；这时不以提问开头的切片，是从上一组问答中间切开的。"""
    if chunk['chunk_type'] != 'text':
        return []
    text = chunk['content'].strip()
    flags = []
    if cfg.get('strategy') != 'whole' and len(text) > int(cfg.get('child_size') or 420) * 1.6:
        flags.append('long')
    if len(re.sub(r'[\s\W_]+', '', text)) < SHORT_CHARS:
        flags.append('short')
    if (ANSWER.match(text) or (QUESTION.match(text) and not ANSWER.search(text))
            or (after_question and not QUESTION.match(text))):
        flags.append('qa_split')
    return flags


def flag_all(chunks, cfg):
    """按顺序给每片打标记；文件里提问不少于 3 处才按问答体检查“从中间切开”。"""
    qa_doc = sum(len(_QUESTION_ANY.findall(c['content'])) for c in chunks if c['chunk_type'] == 'text') >= QA_DOC_MIN
    seen, out = False, []
    for c in chunks:
        out.append(chunk_flags(c, cfg, qa_doc and seen))
        if c['chunk_type'] == 'text' and _QUESTION_ANY.search(c['content']):
            seen = True
    return out


def _summary(chunks, cfg, flags_list):
    by_type, flags = {}, {k: 0 for k in FLAG_LABELS}
    for c, fl in zip(chunks, flags_list):
        by_type[c['chunk_type']] = by_type.get(c['chunk_type'], 0) + 1
        for f in fl:
            flags[f] += 1
    texts = [len(c['content']) for c in chunks if c['chunk_type'] == 'text']
    return {'total': len(chunks), 'by_type': by_type, 'text_count': len(texts), 'flags': flags,
            'text_avg': round(sum(texts) / len(texts)) if texts else 0, 'text_max': max(texts) if texts else 0}


def _item_dict(seq, c, fl):
    return {'seq': seq, 'chunk_type': c['chunk_type'], 'section_path': c['section_path'], 'content': c['content'],
            'page_start': c['page_start'], 'page_end': c['page_end'], 'length': len(c['content']), 'flags': fl}


def _items(chunks, flags_list):
    return [_item_dict(i + 1, c, fl) for i, (c, fl) in enumerate(zip(chunks[:PREVIEW_LIMIT], flags_list))]


def _flagged_items(chunks, flags_list):
    """全文范围内的异常切片（保留真实序号），避免长文档里第 300 片之后的异常切片勾选后看不到。"""
    out = []
    for i, (c, fl) in enumerate(zip(chunks, flags_list)):
        if fl:
            out.append(_item_dict(i + 1, c, fl))
            if len(out) >= PREVIEW_LIMIT:
                break
    return out


def _doc_features(blocks):
    """统计文档结构特征，用于试切界面提示不同切法是否命中条款、问答、短文或表格为主等条件。"""
    body_chars = sum(len(b.text) for b in blocks if b.type in ('heading', 'text') and not b.data.get('toc'))
    text_blocks = [b for b in blocks if b.type == 'text' and not b.data.get('toc')]
    clause_hits = sum(1 for b in text_blocks if is_clause(b))
    qa_hits = sum(1 for b in text_blocks if is_question(b))
    table_blocks = sum(1 for b in blocks if b.type == 'table')
    groups, cur = [], []
    for b in blocks:
        if b.data.get('toc'):
            continue
        if b.type == 'heading' and cur:
            groups.append(cur)
            cur = []
        cur.append(b)
    if cur:
        groups.append(cur)
    article_chapters = sum(1 for g in groups if is_article_group(g))
    return {
        'body_chars': body_chars, 'text_blocks': len(text_blocks), 'table_blocks': table_blocks,
        'clause_hits': clause_hits, 'qa_hits': qa_hits, 'article_chapters': article_chapters,
        'chapters': len(groups),
    }


def mount_chunk_rules(app, ctx, live_doc):
    rules = ctx.rules
    samples = SampleStore(ctx)

    def bad(exc):
        return HTTPException(400, str(exc))

    def effective_map():
        """每个文件类型实际使用的规则（本类型启用的规则或通用规则）。"""
        own = rules.all()
        fallback = own[FALLBACK]
        return own, {t: own[t] if t in own and own[t]['enabled'] else fallback for t in DOC_TYPE_LABELS}

    def live_docs(status_sql, params=(), kb_id=''):
        sql = (f"SELECT id, kb_id, filename, status, COALESCE(doc_type,'other') AS doc_type, stats_json FROM documents "
               f"WHERE {status_sql} AND {live_doc}")
        args = list(params)
        if kb_id:
            sql += ' AND kb_id=?'
            args.append(kb_id)
        return ctx.db.query(sql, args)

    def is_stale(doc, rule):
        used = loads(doc['stats_json'], {}).get('chunk_rule') or {}
        return used.get('rule') != rule['doc_type'] or used.get('version') != rule['version']

    def rule_of(eff, own, doc_type):
        return eff.get(doc_type, own[FALLBACK])

    def in_scope(doc_type_filter, rule, doc):
        """doc_type_filter 为 * 时指“用通用规则的文件”，否则指该类型的文件。"""
        return rule['doc_type'] == FALLBACK if doc_type_filter == FALLBACK else doc['doc_type'] == doc_type_filter

    @app.get('/api/chunk-rules')
    def overview(kb_id: str = ''):
        own, eff = effective_map()
        empty = {'doc_count': 0, 'stale_count': 0, 'active_count': 0}
        counts = {}

        def bump(doc, field):
            rule = rule_of(eff, own, doc['doc_type'])
            for key in (doc['doc_type'], ('rule', rule['doc_type'])):
                counts.setdefault(key, dict(empty))[field] += 1
            return rule

        for d in live_docs("status='done'", kb_id=kb_id):
            rule = bump(d, 'doc_count')
            if is_stale(d, rule):
                bump(d, 'stale_count')
        active = live_docs(f"status IN ({','.join('?' * len(ACTIVE))})", ACTIVE, kb_id=kb_id)
        for d in active:
            bump(d, 'active_count')
        logs = rules.log_counts()
        types = []
        for t, label in DOC_TYPE_LABELS.items():
            rule = eff[t]
            types.append({'doc_type': t, 'label': label, 'own': own.get(t), 'follows_fallback': rule['doc_type'] == FALLBACK,
                          'strategy': rule['strategy'], 'params': rule['params'], 'version': rule['version'],
                          'is_default': rules.is_default(t, own.get(t)), 'system_default': rules.default_state(t),
                          'log_count': logs.get(t, 0), **counts.get(t, empty)})
        fb = own[FALLBACK]
        return {'strategies': STRATEGIES, 'params': PARAMS, 'flag_labels': FLAG_LABELS,
                'defaults': {s['key']: strategy_params(s['key'], rules.base) for s in STRATEGIES},
                'fallback': {**fb, 'label': type_label(FALLBACK), 'is_default': rules.is_default(FALLBACK, fb),
                             'system_default': rules.default_state(FALLBACK), 'log_count': logs.get(FALLBACK, 0),
                             **counts.get(('rule', FALLBACK), empty)},
                'types': types, 'active_total': len(active)}

    @app.put('/api/chunk-rules/{doc_type}')
    def save_rule(doc_type: str, req: RuleSave):
        try:
            return rules.save(doc_type, req.strategy, req.params, req.enabled, req.note.strip())
        except RuleError as exc:
            raise bad(exc)

    @app.delete('/api/chunk-rules/{doc_type}')
    def delete_rule(doc_type: str, note: str = Query('', max_length=200)):
        try:
            rules.remove(doc_type, note.strip() or '改回用通用规则')
        except RuleError as exc:
            raise bad(exc)
        return {'ok': True}

    @app.post('/api/chunk-rules/{doc_type}/reset')
    def reset_rule(doc_type: str):
        if doc_type != FALLBACK and doc_type not in DOC_TYPE_LABELS:
            raise HTTPException(400, f'未知的文件类型：{doc_type}')
        return {'rule': rules.reset(doc_type)}

    @app.get('/api/chunk-rules/logs')
    def rule_logs(limit: int = Query(200, ge=1, le=1000)):
        return {'items': rules.logs(limit)}

    @app.post('/api/chunk-rules/logs/{log_id}/restore')
    def restore_rule(log_id: int):
        try:
            return {'rule': rules.restore(log_id)}
        except RuleError as exc:
            raise bad(exc)

    @app.get('/api/chunk-rules/stale')
    def stale_docs(doc_type: str, kb_id: str = '', limit: int = Query(500, ge=1, le=5000)):
        """某类（或用通用规则的）文件里，不是按当前规则切的那些，以及正在重建的。"""
        own, eff = effective_map()
        kb_names = {k['id']: k['name'] for k in ctx.db.query('SELECT id, name FROM knowledge_bases')}
        items = []
        for d in live_docs(f"status IN ('done',{','.join('?' * len(ACTIVE))})", ACTIVE, kb_id=kb_id):
            rule = rule_of(eff, own, d['doc_type'])
            if not in_scope(doc_type, rule, d):
                continue
            active = d['status'] != 'done'
            if not active and not is_stale(d, rule):
                continue
            items.append({'id': d['id'], 'kb_id': d['kb_id'], 'kb_name': kb_names.get(d['kb_id'], ''),
                          'filename': d['filename'], 'doc_type_label': DOC_TYPE_LABELS.get(d['doc_type'], ''),
                          'active': active, 'used': loads(d['stats_json'], {}).get('chunk_rule'),
                          'current': {'rule_label': type_label(rule['doc_type']), 'version': rule['version']}})
        items.sort(key=lambda x: (not x['active'], x['filename']))
        return {'items': items[:limit], 'total': len(items)}

    @app.get('/api/chunk-rules/docs')
    def sample_docs(kb_id: str = '', doc_type: str = '', q: str = '', limit: int = Query(50, ge=1, le=200)):
        """试切可选的文件：已解析完成的文件，可按知识库、类型和文件名筛选。"""
        sql = f"SELECT id, filename, doc_type, kb_id, stats_json FROM documents WHERE status='done' AND {live_doc}"
        params = []
        if kb_id:
            sql += ' AND kb_id=?'
            params.append(kb_id)
        if doc_type and doc_type != FALLBACK:
            sql += " AND COALESCE(doc_type,'other')=?"
            params.append(doc_type)
        if q.strip():
            sql += ' AND filename LIKE ?'
            params.append(f'%{q.strip()}%')
        rows = ctx.db.query(sql + ' ORDER BY updated_at DESC LIMIT ?', params + [limit])
        kb_names = {k['id']: k['name'] for k in ctx.db.query('SELECT id, name FROM knowledge_bases')}
        for r in rows:
            r['kb_name'] = kb_names.get(r['kb_id'], '')
            r['doc_type_label'] = DOC_TYPE_LABELS.get(r['doc_type'] or 'other', '')
            r['chunks'] = loads(r.pop('stats_json'), {}).get('chunks')
        return {'items': rows}

    @app.post('/api/chunk-rules/samples')
    async def upload_sample(file: UploadFile = File(...)):
        """上传一份文件用来试切：只解析和识别类型，不入库。"""
        name = Path(file.filename or 'unnamed').name
        ext = Path(name).suffix.lower()
        if ext not in SUPPORTED:
            raise HTTPException(400, f'不支持的文件类型 {ext or "(无扩展名)"}')
        data = await file.read(ctx.s.max_upload_mb * 1024 * 1024 + 1)
        if not data:
            raise HTTPException(400, '文件为空')
        if len(data) > ctx.s.max_upload_mb * 1024 * 1024:
            raise HTTPException(400, f'文件超过 {ctx.s.max_upload_mb} MB 上限')
        return samples.create(name, ext, data)

    @app.get('/api/chunk-rules/samples/{sample_id}')
    def sample_info(sample_id: str):
        try:
            return samples.info(sample_id)
        except KeyError:
            raise HTTPException(404, '试切样本不存在或已过期，请重新上传')

    def preview_source(req):
        """返回 (文档信息, 版面块, 现在的切片, 现在切片对应的配置, 现在切片用的规则, 是否样本)。"""
        if req.sample_id:
            try:
                info = samples.info(req.sample_id)
            except KeyError:
                raise HTTPException(404, '试切样本不存在或已过期，请重新上传')
            if info.get('status') != 'done':
                raise HTTPException(409, '样本还在解析中' if info.get('status') == 'parsing' else info.get('message', '样本解析失败'))
            doc, blocks = samples.doc(req.sample_id), samples.blocks(req.sample_id)
            current_cfg, used = rules.resolve(doc.get('doc_type'))
            return doc, blocks, build_chunks(doc, blocks, current_cfg)[1], current_cfg, used, True
        doc = ctx.db.one(f"SELECT * FROM documents WHERE id=? AND status='done' AND {live_doc}", (req.doc_id,))
        if not doc:
            raise HTTPException(404, '文件不存在或还没解析完成')
        blocks = load_blocks(ctx.db, doc['id'])
        if not blocks:
            raise HTTPException(400, '这份文件没有可用的解析结果，请先重新解析')
        current = ctx.db.query('SELECT chunk_type, section_path, content, page_start, page_end FROM chunks '
                               'WHERE doc_id=? ORDER BY seq', (doc['id'],))
        used = loads(doc['stats_json'], {}).get('chunk_rule') or None
        current_cfg = dict(rules.base, **(used or {}).get('params', {}), strategy=(used or {}).get('strategy', 'auto'))
        return doc, blocks, current, current_cfg, used, False

    @app.post('/api/chunk-rules/preview')
    def preview(req: PreviewRequest):
        if not req.doc_id and not req.sample_id:
            raise HTTPException(400, '请先选一份文件或上传一份样本')
        try:
            cfg = rules.preview_cfg(req.strategy, req.params)
        except RuleError as exc:
            raise bad(exc)
        t0 = time.monotonic()
        doc, blocks, current, current_cfg, used, is_sample = preview_source(req)
        _, chunks = build_chunks(doc, blocks, cfg)
        features = _doc_features(blocks)
        body_chars = features['body_chars']
        whole_fallback = (req.strategy == 'whole' and body_chars > int(cfg.get('whole_max_chars') or 3000))
        doc_type = doc.get('doc_type') or 'other'
        _, now_rule = rules.resolve(doc_type)
        cur_flags, new_flags = flag_all(current, current_cfg), flag_all(chunks, cfg)
        elapsed_ms = max(1, round((time.monotonic() - t0) * 1000))
        return {
            'doc': {'id': doc['id'], 'kb_id': doc.get('kb_id'), 'filename': doc['filename'], 'doc_type': doc_type,
                    'doc_type_label': DOC_TYPE_LABELS.get(doc_type, ''), 'chunk_rule': used, 'sample': is_sample,
                    'body_chars': body_chars},
            'rule_now': now_rule, 'whole_fallback': whole_fallback, 'features': features, 'elapsed_ms': elapsed_ms,
            'current': _summary(current, current_cfg, cur_flags), 'preview': _summary(chunks, cfg, new_flags),
            'current_items': _items(current, cur_flags), 'items': _items(chunks, new_flags),
            'current_flagged_items': _flagged_items(current, cur_flags),
            'flagged_items': _flagged_items(chunks, new_flags)}

    @app.post('/api/chunk-rules/rebuild')
    def rebuild(req: RebuildRequest):
        """按当前规则重新切片：只重做切片和向量，不重新解析原文。"""
        own, eff = effective_map()
        if req.doc_type not in (FALLBACK, 'all') and req.doc_type not in DOC_TYPE_LABELS:
            raise HTTPException(400, f'未知的文件类型：{req.doc_type}')
        targets = []
        for d in live_docs("status='done'", kb_id=req.kb_id):
            rule = rule_of(eff, own, d['doc_type'])
            hit = True if req.doc_type == 'all' else in_scope(req.doc_type, rule, d)
            if hit and (req.scope == 'all' or is_stale(d, rule)):
                targets.append(d)
        for d in targets:
            ctx.db.execute("UPDATE documents SET status='queued', stage='rechunk', progress=0, "
                           "message='等待按新规则重新切片', updated_at=? WHERE id=?", (now(), d['id']))
            ctx.tasks.submit(d['id'], d['kb_id'] or '', rechunk_only=True)
        return {'queued': len(targets)}
