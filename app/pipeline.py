"""入库流水线：解析 → 元数据 → 图片理解 → 事实抽取 → 表格摘要 → 切分 → 向量化与索引。

表格摘要与向量化都是逐次调用模型接口，耗时主要在网络等待上，均按配置并发执行。
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import time

from app.db import dumps, loads, now
from app.finance.facts import extract_facts
from app.finance.metadata import detect_metadata
from app.index.bm25 import add_words
from app.index.chunker import build_chunks
from app.ingest import vlm_scan
from app.ingest.dispatch import parse_file
from app.ingest.images import describe_images
from app.ingest.pdf_parser import Cancelled, ParseContext
from app.ingest.tables import table_markdown
from app.models import Block

log = logging.getLogger('finrag.pipeline')


class Progress:
    def __init__(self, ctx, doc_id):
        self.ctx, self.doc_id = ctx, doc_id
        self._last = 0

    def __call__(self, stage, value, message, force=False):
        t = time.monotonic()
        if not force and t - self._last < 0.5:
            return
        self._last = t
        self.ctx.db.execute('UPDATE documents SET status=?, stage=?, progress=?, message=?, updated_at=? WHERE id=?',
                            (stage, stage, round(min(max(value, 0), 1), 3), message, now(), self.doc_id))


def _summary_prompt(b):
    return ('用 2-3 句中文概括下面这张金融表格反映的核心信息（主体、期间、关键数值与变化），'
            '数值必须与表格一致，不要推测：\n'
            f'表题：{b.data.get("caption") or " > ".join(b.section_path)}\n'
            f'单位：{b.data.get("unit") or "未注明"}\n{table_markdown(b.data, b.data["rows"][:40])}')


def _summarize_tables(ctx, blocks, check, progress):
    targets = [b for b in blocks if b.type == 'table' and len(b.data.get('rows') or []) >= 3][:60]
    if not targets:
        return

    def one(b):
        check()
        try:
            b.data['summary'] = ctx.llm.chat([{'role': 'user', 'content': _summary_prompt(b)}],
                                             model=ctx.s.fast_model or None, max_tokens=300).strip()
        except Exception as exc:
            log.warning('表格摘要失败：%s', exc)

    workers = max(1, int(ctx.s.cfg('chunk', 'table_summary_concurrency') or 1))
    with ThreadPoolExecutor(max_workers=min(workers, len(targets))) as pool:
        futures = [pool.submit(one, b) for b in targets]
        try:
            for i, f in enumerate(as_completed(futures), 1):
                f.result()          # 取消时抛出 Cancelled
                progress(0.72 + 0.06 * i / len(targets), f'表格摘要 {i}/{len(targets)}')
        except BaseException:
            for f in futures:
                f.cancel()
            raise


def _infer_known_company(ctx, meta, blocks, filename, kb_id):
    """文档里没有公司全称时（简报、截图等），用同一知识库中已有公司的简称/代码匹配。"""
    head = filename + '\n' + '\n'.join(b.text for b in blocks[:20] if b.type in ('heading', 'text'))
    for row in ctx.db.query("SELECT DISTINCT company, short_name, stock_code FROM documents "
                            "WHERE status='done' AND company IS NOT NULL AND company != '' AND kb_id IS ?", (kb_id,)):
        if any(n and len(n) >= 2 and n in head for n in (row['short_name'], row['stock_code'], row['company'])):
            meta['company'] = row['company']
            meta['short_name'] = meta.get('short_name') or row['short_name']
            return


def _embed_chunks(ctx, chunks, check, report):
    report('indexing', 0.8, f'向量化 {len(chunks)} 个切片', force=True)
    vectors = []
    # 每批交给向量服务时再按 embed_batch 切分并发请求；批次放大到能占满并发数
    batch = max(50, ctx.s.embed_batch * max(1, ctx.s.embed_concurrency))
    for i in range(0, len(chunks), batch):
        check()
        vectors.extend(ctx.embedder.embed([c['embed_text'] for c in chunks[i:i + batch]]))
        report('indexing', 0.8 + 0.17 * min(1, (i + batch) / max(1, len(chunks))),
               f'向量化 {min(i + batch, len(chunks))}/{len(chunks)}')
    check()
    return vectors


def _doc_index_state(ctx, doc_id):
    row = ctx.db.one('SELECT kb_id, enabled FROM documents WHERE id=?', (doc_id,))
    return ((row['kb_id'] or ''), bool(row['enabled'])) if row else None


def _write_chunks(ctx, doc_id, meta, sections, chunks, vectors, kb_id=''):
    kb_id = kb_id or meta.get('kb_id') or ''
    state = _doc_index_state(ctx, doc_id)
    enabled = state[1] if state else True
    ctx.db.insert_many('sections', sections)
    ctx.db.insert_many('chunks', [{k: v for k, v in c.items() if k != 'locs'} | {'locs_json': dumps(c['locs'])}
                                  for c in chunks])
    ctx.vectors.upsert([{'id': c['id'], 'vector': v, 'doc_id': doc_id, 'kb_id': kb_id, 'enabled': enabled,
                         'company': meta.get('company') or '',
                         'year': meta.get('report_year') or 0, 'doc_type': meta.get('doc_type') or '',
                         'chunk_type': c['chunk_type']} for c, v in zip(chunks, vectors)])
    ctx.bm25.add_many([(c['id'], doc_id, kb_id, c['tokens'], enabled) for c in chunks])
    # 写入期间被移库或启停：交给后台按 documents 表改正
    if state is not None and _doc_index_state(ctx, doc_id) != (kb_id, enabled):
        ctx.mark_index_dirty(doc_id)


def load_blocks(db, doc_id):
    """从库里取回已解析的版面块，用于试切和按新规则重切（不重新解析原文）。"""
    out = []
    for r in db.query('SELECT * FROM blocks WHERE doc_id=? ORDER BY seq', (doc_id,)):
        out.append(Block(r['type'], r['text'] or '', page=r['page'], bbox=loads(r['bbox_json'], None),
                         level=r['level'] or 0, html=r['html'] or '', data=loads(r['data_json'], {}),
                         asset=r['asset'] or '', section_path=(r['section_path'] or '').split(' > ')
                         if r['section_path'] else [], id=r['id'], seq=r['seq']))
    return out


def rechunk_document(ctx, doc_id, cancel_event):
    """按当前切片规则重新切片并重建索引：沿用已解析的版面块和表格摘要，只重做切片和向量化。"""
    db = ctx.db
    doc = db.one('SELECT * FROM documents WHERE id=?', (doc_id,))
    if not doc:
        return
    blocks = load_blocks(db, doc_id)
    if not blocks:
        return ingest_document(ctx, doc_id, cancel_event)

    def check():
        if cancel_event.is_set():
            raise Cancelled()

    report = Progress(ctx, doc_id)
    if doc.get('type_source') == 'pending':
        report('indexing', 0.05, '重新识别文件类型', force=True)
        meta = detect_metadata(blocks, doc['filename'], ctx.llm, rel_path=doc.get('rel_path') or '')
        doc.update({k: meta.get(k) for k in ('doc_type', 'type_source', 'type_reason', 'report_period')})
        db.update('documents', doc_id, {k: doc[k] for k in ('doc_type', 'type_source', 'type_reason', 'report_period')})
    report('indexing', 0.1, '按当前切片规则重新切片', force=True)
    chunk_cfg, rule_info = ctx.rules.resolve(doc.get('doc_type'))
    sections, chunks = build_chunks(doc, blocks, chunk_cfg)
    vectors = _embed_chunks(ctx, chunks, check, report)
    ctx.vectors.delete_doc(doc_id)
    ctx.bm25.remove_doc(doc_id)
    with db.transaction() as conn:
        conn.execute('DELETE FROM sections WHERE doc_id=?', (doc_id,))
        conn.execute('DELETE FROM chunks WHERE doc_id=?', (doc_id,))
    _write_chunks(ctx, doc_id, doc, sections, chunks, vectors, kb_id=doc.get('kb_id') or '')
    stats = loads(doc['stats_json'], {})
    stats.update(chunks=len(chunks), embedding=ctx.embedder.signature, chunk_rule=dict(rule_info, at=now()))
    db.update('documents', doc_id, {'status': 'done', 'stage': 'done', 'progress': 1.0, 'message': '完成',
                                    'error': None, 'stats_json': dumps(stats), 'updated_at': now()})
    log.info('文档 %s 按规则 %s 第 %s 版重新切片：%d 个切片', doc['filename'], rule_info['rule_label'],
             rule_info['version'], len(chunks))


def ingest_document(ctx, doc_id, cancel_event):
    db = ctx.db
    doc = db.one('SELECT * FROM documents WHERE id=?', (doc_id,))
    if not doc:
        return

    def check():
        if cancel_event.is_set():
            raise Cancelled()

    report = Progress(ctx, doc_id)
    workdir = ctx.doc_dir(doc_id)
    source = workdir / f'original{doc["ext"]}'
    ctx.remove_derived(doc_id)
    started = time.monotonic()
    report('parsing', 0.02, '开始解析', force=True)

    parse_cfg = dict(ctx.s.config['parse'])
    scan_reader = None
    if ctx.s.vision_enabled and ctx.llm.vision_enabled:
        def scan_reader(png):
            return vlm_scan.transcribe(ctx.llm, png, max_tokens=parse_cfg.get('scan_vlm_max_tokens', 8000))
    pctx = ParseContext(asset_dir=workdir / 'assets', cfg=parse_cfg, get_ocr=ctx.get_ocr,
                        progress=lambda f, m: report('parsing', 0.02 + 0.53 * f, m), check=check,
                        scan_reader=scan_reader)
    result = parse_file(source, doc['ext'], workdir, pctx, ctx.s)
    blocks = result.blocks
    for seq, b in enumerate(blocks):
        b.id, b.seq = f'{doc_id}_b{seq:05d}', seq
    check()

    report('parsing', 0.56, '识别文档元数据', force=True)
    manual = doc['doc_type'] if doc.get('type_source') == 'manual' else None
    meta = detect_metadata(blocks, doc['filename'], ctx.llm, rel_path=doc.get('rel_path') or '', fixed_type=manual)
    if not meta.get('company'):
        _infer_known_company(ctx, meta, blocks, doc['filename'], doc.get('kb_id'))
    for name in (meta.get('company'), meta.get('short_name')):
        if name:
            add_words([name])

    has_images = any(b.type == 'image' and b.asset for b in blocks)
    n_images = describe_images(
        blocks, workdir, ctx.llm, ctx.get_ocr() if has_images else None, ctx.s.vision_enabled,
        concurrency=ctx.s.cfg('parse', 'caption_concurrency'),
        progress=lambda f, m: report('parsing', 0.56 + 0.16 * f, m), check=check) if has_images else 0

    facts = []
    for b in blocks:
        if b.type == 'table':
            b.data['doc_id'] = doc_id
            facts.extend(extract_facts(b, meta))
            b.data.pop('doc_id', None)
    for f in facts:
        f['doc_id'] = doc_id
    if ctx.llm.enabled and ctx.s.cfg('chunk', 'table_summary'):
        _summarize_tables(ctx, blocks, check, lambda v, m: report('parsing', v, m))
    check()

    doc_info = dict(doc, **meta)
    chunk_cfg, rule_info = ctx.rules.resolve(meta.get('doc_type'))
    sections, chunks = build_chunks(doc_info, blocks, chunk_cfg)
    vectors = _embed_chunks(ctx, chunks, check, report)

    db.insert_many('blocks', [{
        'id': b.id, 'doc_id': doc_id, 'seq': b.seq, 'page': b.page, 'type': b.type, 'level': b.level,
        'section_path': ' > '.join(b.section_path), 'text': b.text, 'html': b.html,
        'data_json': dumps(b.data), 'bbox_json': dumps(b.bbox) if b.bbox else None, 'asset': b.asset}
        for b in blocks])
    _write_chunks(ctx, doc_id, meta, sections, chunks, vectors, kb_id=doc.get('kb_id') or '')
    db.insert_many('facts', facts)

    counts = {}
    for b in blocks:
        counts[b.type] = counts.get(b.type, 0) + 1
    stats = {'blocks': counts, 'chunks': len(chunks), 'facts': len(facts), 'images_described': n_images,
             'scanned_pages': result.scanned_pages, 'seconds': round(time.monotonic() - started, 1),
             'embedding': ctx.embedder.signature, 'warnings': result.warnings[:50],
             'chunk_rule': dict(rule_info, at=now())}
    db.update('documents', doc_id, {
        'status': 'done', 'stage': 'done', 'progress': 1.0, 'message': '完成', 'error': None,
        'page_count': len(result.pages) or None, 'doc_type': meta.get('doc_type'),
        'type_source': meta.get('type_source'), 'type_reason': meta.get('type_reason'),
        'company': meta.get('company'), 'short_name': meta.get('short_name'),
        'stock_code': meta.get('stock_code'), 'report_year': meta.get('report_year'),
        'report_period': meta.get('report_period'), 'unit': meta.get('unit'), 'parser': result.parser,
        'stats_json': dumps(stats), 'meta_json': dumps({'pages': result.pages, 'source_pdf': result.source_pdf}),
        'updated_at': now(), 'finished_at': now()})
    log.info('文档 %s 入库完成：%s', doc['filename'], stats)
