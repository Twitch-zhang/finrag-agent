"""问答服务：查询理解 → 检索 → 带引用流式生成（计算走工具）→ 数字校验 → 会话持久化。"""
import json
import logging
import re

from app.db import dumps, loads, new_id, now
from app.finance.metadata import DOC_TYPE_LABELS
from app.finance.normalize import format_value
from app.index.bm25 import tokenize
from app.llm import ModelError
from app.rag.calculator import TOOL_SPEC, CalcError, evaluate, format_result
from app.rag.doc_tools import DOC_TOOL_SPECS, get_doc_toc, read_section
from app.rag.query import broaden_for_retry, known_companies, understand
from app.rag.retriever import Retriever, chunk_assets
from app.rag.verifier import check_citations, verify_answer

log = logging.getLogger('finrag.chat')

SYSTEM_PROMPT = """你是一名严谨的金融文档问答助手，服务于投研、投行与风控人员。只能依据【参考资料】回答。
规则：
1. 每个事实或数字后用 [编号] 标注出处，例如“营业收入为 38.57 亿元[1]”；只能使用给出的资料编号。
2. 数值必须与资料一致，并注明期间和单位；换算单位时同时给出原值，例如“385,674.23 万元（约 38.57 亿元）”。
3. 凡涉及计算（增长率、差额、合计、占比、复合增长率等）必须调用 calculate 工具，不要心算，并在答案中注明“经计算”。
4. 若问题属于宏观总结、全面风险排查或跨章节核查且【参考资料】覆盖不全，可调用 get_doc_toc 查看目录并调用 read_section 通读指定章节；普通单点问题直接依据【参考资料】回答即可。
5. 资料未覆盖的问题，明确回答“根据现有资料无法确定”，说明缺少哪些信息，不得编造或用常识补充。
6. 不同资料数据不一致时（或合并报表与母公司报表并存时），指出口径与差异并分别标注出处；默认优先使用合并报表口径。
7. 使用简体中文和 Markdown：先给结论，再列依据；多期或多主体对比优先用表格。
8. 不提供投资建议。
9. 对话历史只用于理解指代和省略；只回答本轮问题，不要复核、评价或更正历史回答，历史回答里的数字不能作为本轮依据。"""

NO_RESULT = '根据现有资料无法确定：知识库中没有检索到与该问题相关的内容。请确认相关文档已上传并解析完成，或调整问题的表述。'


CALC_TOOL_CHOICE = {'type': 'function', 'function': {'name': 'calculate'}}


def _full_question(question, rewritten):
    """追问（如“那上一年呢？”）附上查询理解补全后的完整问题，避免生成阶段按历史里的其他期间或主体作答。"""
    q = (question or '').strip()
    r = (rewritten or '').strip()
    if not r or r == q:
        return q
    return f'{q}\n（结合对话上下文，本轮问题的完整含义是：{r}）'


def _source_header(n, src):
    if src['type'] == 'facts':
        return f'[{n}] 来源：指标事实表（从文档表格中结构化抽取，金额已统一换算为元）'
    pages = ''
    if src.get('page_start'):
        pages = f'第{src["page_start"]}页' if src['page_start'] == src.get('page_end') else \
            f'第{src["page_start"]}-{src["page_end"]}页'
    kind = {'table': '表格', 'table_row': '表格', 'table_summary': '表格', 'image': '图片'}.get(src['chunk_type'], '正文')
    parts = [f'《{src["filename"]}》', pages, src.get('section_path') or '', kind]
    return f'[{n}] 来源：' + '｜'.join(p for p in parts if p)


def facts_table(facts):
    lines = ['| 公司 | 指标 | 原始科目 | 期间 | 数值 | 出处 | 所在表格 |', '|---|---|---|---|---|---|---|']
    for f in facts:
        value = format_value(f['value_std'], f['unit'])
        raw = f['raw'] or ''
        shown = f'{raw} ≈ {value}' if f['unit'] == '元' else value
        if f.get('currency') and f['currency'] != 'CNY':
            shown = f'{shown}（{f["currency"]}）'
        page = f'第{f["page"]}页' if f.get('page') else ''
        company = f['company'] if f['company'] and f['company'] != f.get('doc_company') else \
            (f.get('short_name') or f['company'] or '')
        metric_raw = f'{f["metric_raw"]}（母公司）' if f.get('scope') == 'parent' else f['metric_raw']
        caption = re.sub(r'\s+', '', f.get('caption') or '')[:40]
        lines.append(f'| {company} | {f["metric"]} | {metric_raw} | '
                     f'{f["period"]} | {shown} | 《{f["filename"]}》{page} | {caption} |')
    return '\n'.join(lines)


class ChatService:
    def __init__(self, ctx):
        self.ctx = ctx
        self.retriever = Retriever(ctx)

    # ---- 会话 ----
    def ensure_session(self, session_id, question, doc_ids, kb_id=None):
        if session_id and self.ctx.db.one('SELECT id FROM sessions WHERE id=?', (session_id,)):
            self.ctx.db.execute('UPDATE sessions SET updated_at=?, doc_ids=?, kb_id=COALESCE(?, kb_id) WHERE id=?',
                                (now(), dumps(doc_ids or []), kb_id, session_id))
            return session_id
        sid = session_id or new_id('s_')
        self.ctx.db.execute('INSERT INTO sessions(id, kb_id, title, doc_ids, created_at, updated_at) '
                            'VALUES(?,?,?,?,?,?)', (sid, kb_id, question[:40], dumps(doc_ids or []), now(), now()))
        return sid

    def resolve_scope(self, kb_id, doc_ids):
        """检索范围：指定知识库时限定在库内（可再按文档缩小）；都不指定时检索全部文档。"""
        if kb_id:
            kb_docs = set(self.ctx.kb_doc_ids(kb_id))
            return sorted(kb_docs & set(doc_ids)) if doc_ids else sorted(kb_docs)
        return list(doc_ids) if doc_ids else None

    def history(self, session_id):
        turns = self.ctx.s.cfg('generate', 'history_turns')
        rows = self.ctx.db.query('SELECT role, content, meta_json FROM messages WHERE session_id=? '
                                 'ORDER BY created_at DESC, rowid DESC LIMIT ?', (session_id, turns * 2))
        out = []
        for r in reversed(rows):
            item = {'role': r['role'], 'content': r['content']}
            meta = loads(r.get('meta_json'), {}) or {}
            if isinstance(meta.get('plan'), dict):
                item['plan'] = meta['plan']
            if r['role'] == 'assistant' and (r['content'] or '').strip() == NO_RESULT:
                item['abstained'] = True
            out.append(item)
        return out

    def _save(self, session_id, role, content, sources=None, meta=None):
        mid = new_id('m_')
        self.ctx.db.execute('INSERT INTO messages(id, session_id, role, content, sources_json, meta_json, created_at) '
                            'VALUES(?,?,?,?,?,?,?)', (mid, session_id, role, content, dumps(sources or []),
                                                      dumps(meta or {}), now()))
        return mid

    # ---- 资料 ----
    def _block_locs(self, block_ids):
        ids = sorted({b for b in block_ids if b})
        if not ids:
            return {}
        rows = self.ctx.db.query(f'SELECT id, page, bbox_json, data_json FROM blocks WHERE id IN ({",".join("?" * len(ids))})',
                                 ids)
        out = {}
        for r in rows:
            spans = (loads(r['data_json'], {}) or {}).get('spans')
            bbox = loads(r['bbox_json'], None)
            out[r['id']] = spans or ([{'page': r['page'], 'bbox': bbox}] if r['page'] else [])
        return out

    def build_sources(self, hits, facts):
        sources = []
        doc_ids = sorted({h.chunk['doc_id'] for h in hits} | {f['doc_id'] for f in facts})
        docs = {d['id']: d for d in self.ctx.db.query(
            f'SELECT id, filename, doc_type, company FROM documents WHERE id IN ({",".join("?" * len(doc_ids))})',
            doc_ids)} if doc_ids else {}
        assets = chunk_assets(self.ctx.db, [h.chunk for h in hits])
        for h in hits:
            c = h.chunk
            doc = docs.get(c['doc_id'], {})
            block = assets.get((c['block_ids'] or '').split(',')[0], {})
            sources.append({
                'type': 'chunk', 'chunk_id': c['id'], 'doc_id': c['doc_id'], 'filename': doc.get('filename', ''),
                'doc_type': DOC_TYPE_LABELS.get(doc.get('doc_type') or 'other', ''), 'chunk_type': c['chunk_type'],
                'section_path': c['section_path'], 'page_start': c['page_start'], 'page_end': c['page_end'],
                'content': c['content'][:1500], 'context': h.context, 'locs': loads(c['locs_json'], []),
                'context_locs': h.context_locs,
                'block_id': (c['block_ids'] or '').split(',')[0], 'score': round(h.rerank, 4), 'via': sorted(h.via),
                'html': block.get('html', ''),
                'asset': block.get('asset', '')})
        if facts:
            locs = self._block_locs(f.get('block_id') for f in facts)
            for f in facts:
                f['doc_company'] = (docs.get(f['doc_id']) or {}).get('company')
            table = facts_table(facts)
            sources.append({'type': 'facts', 'chunk_type': 'facts', 'filename': '指标事实表',
                            'content': table, 'context': table,
                            'facts': [{**{k: f.get(k) for k in ('doc_id', 'company', 'metric', 'metric_raw', 'period',
                                                                 'period_kind', 'year', 'value', 'unit', 'value_std',
                                                                 'page', 'filename', 'block_id', 'caption',
                                                                 'scope', 'currency')},
                                       'locs': locs.get(f.get('block_id'), [])}
                                      for f in facts]})
        for i, s in enumerate(sources, start=1):
            s['n'] = i
        return sources

    # ---- 主流程 ----
    def stream(self, question, session_id=None, doc_ids=None, kb_id=None):
        question = (question or '').strip()
        if not question:
            yield {'type': 'error', 'message': '问题不能为空'}
            return
        sid = self.ensure_session(session_id, question, doc_ids, kb_id)
        if not kb_id:
            kb_id = (self.ctx.db.one('SELECT kb_id FROM sessions WHERE id=?', (sid,)) or {}).get('kb_id')
        selected_docs = list(doc_ids) if doc_ids else None
        history = self.history(sid)
        self._save(sid, 'user', question)
        yield {'type': 'session', 'session_id': sid}
        yield {'type': 'status', 'message': '分析问题'}
        plan = understand(self.ctx, question, history, doc_ids=selected_docs, kb_id=kb_id)
        yield {'type': 'plan', 'plan': plan.as_dict()}
        yield {'type': 'status', 'message': '检索资料'}
        hits, debug = self.retriever.retrieve(plan, doc_ids=selected_docs, kb_id=kb_id)
        facts = self.retriever.lookup_facts(plan, doc_ids=selected_docs, kb_id=kb_id)
        # CRAG 纠错重检：初检 0 命中时换用正式金融术语扩写查询重检 1 次，降低口语问法导致的误拒答
        if not hits and not facts and self.ctx.llm.enabled:
            known = known_companies(self.ctx.db, selected_docs, kb_id=kb_id)
            retry_plan = broaden_for_retry(self.ctx, plan, known)
            if retry_plan:
                yield {'type': 'status', 'message': '换词重检资料'}
                r_hits, r_debug = self.retriever.retrieve(retry_plan, doc_ids=selected_docs, kb_id=kb_id)
                if r_hits:
                    hits, debug = r_hits, {**r_debug, 'crag_retried': True}
                    plan = retry_plan
                    yield {'type': 'plan', 'plan': plan.as_dict()}
        sources = self.build_sources(hits, facts)
        yield {'type': 'sources', 'sources': sources}

        answer, calc, extra_texts, error = '', [], [], None
        if not sources:
            answer = NO_RESULT
            yield {'type': 'delta', 'text': answer}
        elif self.ctx.llm.enabled:
            yield {'type': 'status', 'message': '生成回答'}
            try:
                for event in self._generate(question, history, sources, calc, extra_texts,
                                            kb_id=kb_id, doc_ids=selected_docs, needs_calc=plan.needs_calc,
                                            rewritten=plan.rewritten):
                    if event['type'] == 'delta':
                        answer += event['text']
                    yield event
            except ModelError as exc:
                error = str(exc)
                log.error('生成失败：%s', exc)
                n_calc = len(calc)
                reason = ' '.join(error.split())[:160]
                fallback = (f'\n\n> 大模型调用失败（{reason}），以下为检索结果摘录，未经大模型归纳。\n\n' +
                            self._offline_answer(plan, sources, calc, notice=False))
                yield from self._calc_events(calc[n_calc:])
                answer += fallback
                yield {'type': 'delta', 'text': fallback}
        else:
            answer = self._offline_answer(plan, sources, calc)
            yield from self._calc_events(calc)
            yield {'type': 'delta', 'text': answer}

        source_contexts = [s['context'] for s in sources]
        calc_vals = [c['value'] for c in calc if 'value' in c]
        verify = verify_answer(answer, source_contexts, calc_vals, extra_texts=extra_texts)
        cited, invalid = check_citations(answer, len(sources))
        verify.update({'cited': cited, 'invalid_citations': invalid, 'self_corrected': False})

        # 后置 Self-Correction：仅在校验抓到未核验数字/引用错位/无效引用时触发最多 1 轮精准自纠，且严格要求变好才采纳
        has_issues = bool(verify['unverified'] or verify['citation_mismatches'] or invalid)
        if has_issues and self.ctx.llm.enabled and sources and not error:
            yield {'type': 'status', 'message': '核验发现数字或引用偏差，自动复核修正'}
            before_score = len(verify['unverified']) + len(verify['citation_mismatches']) + len(invalid)
            try:
                corrected = ''
                for event in self._self_correct(_full_question(question, plan.rewritten), sources, answer, verify, calc):
                    if event['type'] == 'corrected_text':
                        corrected = event['text']
                    else:
                        yield event
                if corrected:
                    new_vals = [c['value'] for c in calc if 'value' in c]
                    new_verify = verify_answer(corrected, source_contexts, new_vals, extra_texts=extra_texts)
                    new_cited, new_invalid = check_citations(corrected, len(sources))
                    after_score = (len(new_verify['unverified']) + len(new_verify['citation_mismatches'])
                                   + len(new_invalid))
                    if after_score < before_score:
                        answer = corrected
                        verify = {**new_verify, 'cited': new_cited, 'invalid_citations': new_invalid,
                                  'self_corrected': True}
                        yield {'type': 'replace', 'text': answer}
            except Exception as exc:
                log.warning('后置自动修正失败，保留原回答：%s', exc)

        yield {'type': 'verify', 'verify': verify}
        # 保留 context：引用面板要展示“模型实际看到的内容”，而不只是命中的切片
        mid = self._save(sid, 'assistant', answer, sources,
                         {'plan': plan.as_dict(), 'verify': verify, 'calc': calc, 'error': error, 'debug': debug})
        yield {'type': 'done', 'session_id': sid, 'message_id': mid}

    @staticmethod
    def _calc_events(items):
        for c in items:
            yield {'type': 'tool', 'tool': 'calculate', 'expression': c['expression'],
                   'result': format_result(c['value']), 'purpose': c.get('purpose', '')}

    def _messages(self, question, history, sources, needs_calc=False, rewritten=None):
        context = '\n\n'.join(f'{_source_header(s["n"], s)}\n{s["context"]}' for s in sources)
        messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]
        for m in history:
            messages.append({'role': m['role'], 'content': m['content'][:1200]})
        calc_hint = ('\n\n【重要计算约束】本题涉及增长率/差额/占比或复合增长率计算，'
                     '必须先调用 calculate 工具精确计算，严禁任何心算或口算。') if needs_calc else ''
        messages.append({'role': 'user', 'content': f'【参考资料】\n{context}\n\n【问题】{_full_question(question, rewritten)}{calc_hint}'})
        return messages

    def _self_correct(self, question, sources, draft, verify, calc):
        """针对校验检出的具体数字或引用问题，执行 1 轮精准自纠（仍可使用 calculate 工具）。"""
        cfg = self.ctx.s.config['generate']
        context = '\n\n'.join(f'{_source_header(s["n"], s)}\n{s["context"]}' for s in sources)
        issues = []
        if verify.get('citation_mismatches'):
            items = '；'.join(
                f'{m["raw"]} 标注了 [{",".join(map(str, m["cited"]))}]，实际出现在 [{",".join(map(str, m["found_in"]))}]'
                for m in verify['citation_mismatches'][:6]
            )
            issues.append(f'1. 引用编号错位：{items}。请把对应引用编号修正为实际出处。')
        if verify.get('unverified'):
            issues.append(
                f'2. 以下数字未在所标注的引用来源或计算器结果中找到：{"、".join(verify["unverified"][:8])}。'
                '如果这些数字是心算得出的差额/增速/占比，请务必调用 calculate 工具重新精确计算；'
                '如果参考资料中确实没有该数字，请删除或改为参考资料中的原始准确数值。'
            )
        if verify.get('invalid_citations'):
            issues.append(f'3. 存在无效引用编号 {verify["invalid_citations"]}，有效范围为 [1]~[{len(sources)}]，请修正。')

        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': f'【参考资料】\n{context}\n\n【问题】{question}'},
            {'role': 'assistant', 'content': draft},
            {'role': 'user', 'content': (
                '自动校验发现上述回答存在以下数字或引用问题，请严格依据【参考资料】修正并输出完整、严谨的最终回答'
                '（不要解释校验过程，直接输出修正后的正式回答）：\n' + '\n'.join(issues)
            )},
        ]
        final_text = ''
        for round_no in range(2):
            tools = [TOOL_SPEC] if round_no == 0 else None
            pending, text = None, ''
            for kind, payload in self.ctx.llm.chat_stream(messages, tools=tools, temperature=cfg['temperature'],
                                                          max_tokens=cfg['max_tokens']):
                if kind == 'delta':
                    text += payload
                elif kind == 'tool_calls':
                    pending = payload
            if not pending:
                final_text = text.strip()
                break
            messages.append({'role': 'assistant', 'content': text, 'tool_calls': pending})
            for call in pending:
                try:
                    args = json.loads((call.get('function') or {}).get('arguments') or '{}')
                except ValueError:
                    args = {}
                expr = str(args.get('expression', ''))
                try:
                    value = evaluate(expr)
                    result = {'expression': expr, 'result': format_result(value)}
                    calc.append({'tool': 'calculate', 'expression': expr, 'value': value,
                                 'purpose': args.get('purpose', '') or '复核计算'})
                except CalcError as exc:
                    result = {'expression': expr, 'error': str(exc)}
                yield {'type': 'tool', 'tool': 'calculate', **result}
                messages.append({'role': 'tool', 'tool_call_id': call.get('id') or 'call_sc',
                                 'content': json.dumps(result, ensure_ascii=False)})
        if final_text:
            yield {'type': 'corrected_text', 'text': final_text}

    def _generate(self, question, history, sources, calc, extra_texts=None, kb_id=None, doc_ids=None, needs_calc=False,
                  rewritten=None):
        cfg = self.ctx.s.config['generate']
        messages = self._messages(question, history, sources, needs_calc=needs_calc, rewritten=rewritten)
        all_tools = [TOOL_SPEC, *DOC_TOOL_SPECS]
        for round_no in range(cfg['max_tool_rounds'] + 1):
            tools = all_tools if round_no < cfg['max_tool_rounds'] else None
            # 计算类问题首轮强制走计算器：只靠提示词约束时，模型仍会心算增长率并写错小数位
            force_calc = needs_calc and round_no == 0 and tools is not None and not any(
                c.get('tool') == 'calculate' for c in calc)
            pending, text = None, ''
            for kind, payload in self.ctx.llm.chat_stream(
                    messages, tools=tools, temperature=cfg['temperature'], max_tokens=cfg['max_tokens'],
                    tool_choice=CALC_TOOL_CHOICE if force_calc else None):
                if kind == 'delta':
                    text += payload
                    yield {'type': 'delta', 'text': payload}
                elif kind == 'tool_calls':
                    pending = payload
            if not pending:
                return
            messages.append({'role': 'assistant', 'content': text, 'tool_calls': pending})
            for call in pending:
                fname = (call.get('function') or {}).get('name') or 'calculate'
                try:
                    args = json.loads((call.get('function') or {}).get('arguments') or '{}')
                except ValueError:
                    args = {}
                if fname == 'get_doc_toc':
                    result = get_doc_toc(self.ctx.db, kb_id=kb_id, doc_ids=doc_ids,
                                         doc_id=args.get('doc_id'), keyword=args.get('keyword') or '')
                    summary = f'查阅目录（命中 {result.get("total_sections", 0)} 个章节）'
                    if args.get('keyword'):
                        summary += f' · 关键词：{args["keyword"]}'
                    calc.append({'tool': 'get_doc_toc', 'expression': summary,
                                 'result': f'{len(result.get("documents") or [])} 份文档'})
                    yield {'type': 'tool', 'tool': 'get_doc_toc', 'expression': summary,
                           'result': f'{len(result.get("documents") or [])} 份文档'}
                elif fname == 'read_section':
                    result = read_section(self.ctx.db, args.get('section_id'), kb_id=kb_id, doc_ids=doc_ids,
                                          max_chars=args.get('max_chars') or 4000)
                    if result.get('content') and extra_texts is not None:
                        extra_texts.append(result['content'])
                    label = result.get('section_path') or args.get('section_id') or ''
                    summary = f'通读章节：《{result.get("filename", "")}》{label}'
                    res_text = f'{len(result.get("content") or "")} 字' if not result.get('error') else ''
                    calc.append({'tool': 'read_section', 'expression': summary,
                                 'result': res_text, 'error': result.get('error')})
                    yield {'type': 'tool', 'tool': 'read_section', 'expression': summary,
                           'result': res_text, **({'error': result['error']} if result.get('error') else {})}
                else:
                    expr = str(args.get('expression', ''))
                    try:
                        value = evaluate(expr)
                        result = {'expression': expr, 'result': format_result(value)}
                        calc.append({'tool': 'calculate', 'expression': expr, 'value': value,
                                     'purpose': args.get('purpose', '')})
                    except CalcError as exc:
                        result = {'expression': expr, 'error': str(exc)}
                    yield {'type': 'tool', 'tool': 'calculate', **result}
                messages.append({'role': 'tool', 'tool_call_id': call.get('id') or 'call_0',
                                 'content': json.dumps(result, ensure_ascii=False)})

    # ---- 离线摘录式回答 ----
    def _offline_answer(self, plan, sources, calc, notice=True):
        lines = ['> 当前为离线模式（未配置问答模型），以下为检索结果摘录，未经大模型归纳。', ''] if notice else []
        facts_src = next((s for s in sources if s['type'] == 'facts'), None)
        if facts_src:
            facts = facts_src['facts']
            wanted = set(plan.years)
            shown = [f for f in facts if not wanted or f['year'] in wanted] or facts
            lines.append('**指标数据**')
            for f in shown[:10]:
                lines.append(f'- {f["metric_raw"]}（{f["period"]}）：{format_value(f["value_std"], f["unit"])} '
                             f'[{facts_src["n"]}]')
            by_metric = {}
            for f in facts:
                if f['unit'] == '元' and f['year'] and f.get('period_kind') == 'annual':
                    by_metric.setdefault((f['metric'], f['metric_raw']), {})[f['year']] = f['value_std']
            if plan.needs_calc:
                for (metric, raw), series in list(by_metric.items())[:3]:
                    years = sorted(series, reverse=True)
                    if len(years) >= 2 and series[years[1]]:
                        expr = f'growth({series[years[0]]}, {series[years[1]]})'
                        value = evaluate(expr)
                        calc.append({'expression': expr, 'value': value, 'purpose': f'{raw}同比'})
                        lines.append(f'- 经计算，{years[0]}年{raw}同比变动 {value:.2f}% [{facts_src["n"]}]')
            lines.append('')
        q_tokens = set(tokenize(plan.rewritten))
        excerpts = []
        for s in sources:
            if s['type'] != 'chunk':
                continue
            if s['chunk_type'] in ('table', 'table_row', 'table_summary'):
                excerpts.append(f'- {s["content"].splitlines()[0][:200]} [{s["n"]}]')
                continue
            sentences = [x for x in re.split(r'(?<=[。！？；])', s['context'] or s['content']) if x.strip()]
            ranked = sorted(sentences, key=lambda x: -len(q_tokens & set(tokenize(x))))
            best = [x.strip() for x in ranked[:2] if q_tokens & set(tokenize(x))]
            if best:
                excerpts.append(f'- {"".join(best)[:300]} [{s["n"]}]')
            if len(excerpts) >= 4:
                break
        if excerpts:
            lines.append('**相关原文**')
            lines.extend(excerpts)
        if len(lines) <= (2 if notice else 0):
            return NO_RESULT
        return '\n'.join(lines)
