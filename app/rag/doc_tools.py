"""长文档浏览工具：供大模型在宏观总结、全面风险排查、跨章节核查时按需翻目录并通读完整章节。

所有读取严格受当前知识库 kb_id、限定文档 doc_ids 以及文档启用状态（status='done' AND enabled=1）约束。
"""

TOC_TOOL_SPEC = {
    'type': 'function',
    'function': {
        'name': 'get_doc_toc',
        'description': ('查看当前检索范围内文档的章节目录（section_id、章节路径、起止页码与字数）。'
                        '适用于宏观总结、全面风险排查、跨章节核查等初始切片覆盖不全的问题；普通单点问题无需调用。'),
        'parameters': {
            'type': 'object',
            'properties': {
                'doc_id': {'type': 'string', 'description': '可选，指定文档 ID；留空查看当前范围内主要文档的目录'},
                'keyword': {'type': 'string', 'description': '可选，按章节标题关键词筛选（如“风险”“关联交易”“募集资金”）'},
            },
        },
    },
}

READ_SECTION_TOOL_SPEC = {
    'type': 'function',
    'function': {
        'name': 'read_section',
        'description': '按 get_doc_toc 返回的 section_id 通读完整章节正文或整张大表（上限 6000 字）。',
        'parameters': {
            'type': 'object',
            'properties': {
                'section_id': {'type': 'string', 'description': '章节 ID（由 get_doc_toc 返回）'},
                'max_chars': {'type': 'integer', 'description': '可选，最大返回字数（默认 4000，最高 6000）'},
            },
            'required': ['section_id'],
        },
    },
}

DOC_TOOL_SPECS = [TOC_TOOL_SPEC, READ_SECTION_TOOL_SPEC]


def _allowed_docs(db, kb_id=None, doc_ids=None, requested_doc_id=None):
    sql = "SELECT id, filename, company, doc_type FROM documents WHERE status='done' AND enabled=1"
    params = []
    if kb_id:
        sql += ' AND kb_id=?'
        params.append(kb_id)
    if requested_doc_id:
        sql += ' AND id=?'
        params.append(requested_doc_id)
    if doc_ids is not None:
        ids = sorted(set(doc_ids))
        if not ids:
            return []
        if len(ids) <= 400:
            sql += f' AND id IN ({",".join("?" * len(ids))})'
            params.extend(ids)
        else:
            id_set = set(ids)
            return [d for d in db.query(sql, params) if d['id'] in id_set]
    return db.query(sql + ' ORDER BY created_at DESC LIMIT 10', params)


def get_doc_toc(db, kb_id=None, doc_ids=None, doc_id=None, keyword='', limit=60):
    docs = _allowed_docs(db, kb_id=kb_id, doc_ids=doc_ids, requested_doc_id=(doc_id or '').strip() or None)
    if not docs:
        return {'error': '当前检索范围内没有可查阅的文档', 'documents': []}
    kw = (keyword or '').strip().lower()
    out, total = [], 0
    for d in docs[:5]:
        rows = db.query(
            'SELECT id, kind, section_path, page_start, page_end, LENGTH(content) AS chars '
            'FROM sections WHERE doc_id=? ORDER BY id',
            (d['id'],),
        )
        items = []
        for r in rows:
            path = r.get('section_path') or ''
            if kw and kw not in path.lower():
                continue
            items.append({
                'section_id': r['id'],
                'kind': r['kind'],
                'section_path': path or '(未命名章节)',
                'page_start': r['page_start'],
                'page_end': r['page_end'],
                'chars': r['chars'] or 0,
            })
            total += 1
            if total >= limit:
                break
        if items or not kw:
            out.append({'doc_id': d['id'], 'filename': d['filename'], 'sections': items})
        if total >= limit:
            break
    return {'documents': out, 'total_sections': total, 'truncated': total >= limit}


def read_section(db, section_id, kb_id=None, doc_ids=None, max_chars=4000):
    sid = (section_id or '').strip()
    if not sid:
        return {'error': '缺少 section_id'}
    cap = max(500, min(int(max_chars or 4000), 6000))
    sql = ("SELECT s.id, s.doc_id, s.kind, s.section_path, s.content, s.page_start, s.page_end, "
           "d.filename, d.kb_id FROM sections s JOIN documents d ON d.id=s.doc_id "
           "WHERE s.id=? AND d.status='done' AND d.enabled=1")
    params = [sid]
    if kb_id:
        sql += ' AND d.kb_id=?'
        params.append(kb_id)
    row = db.one(sql, params)
    if not row:
        return {'error': f'章节 {sid} 不存在或不在当前检索范围内'}
    if doc_ids is not None and row['doc_id'] not in set(doc_ids):
        return {'error': f'章节 {sid} 不在当前选定文档范围内'}
    content = row['content'] or ''
    return {
        'section_id': row['id'],
        'doc_id': row['doc_id'],
        'filename': row['filename'],
        'section_path': row['section_path'] or '',
        'page_start': row['page_start'],
        'page_end': row['page_end'],
        'content': content[:cap],
        'truncated': len(content) > cap,
    }
