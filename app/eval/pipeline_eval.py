"""FinRAG 全链路 6 层评测引擎：
1. 入库解析、切片质量与结构化指标事实表评测
2. Query 理解、多轮槽位追踪与防漂移护栏评测
3. 多路检索与精排消融对比（vector / bm25 / rrf / rerank）
4. 生成质量、引用绑定与数字忠实度评测（含可选 LLM-as-a-Judge）
5. 拒答校准与多轮会话端到端成功率评测
6. 分阶段延迟与系统性能统计
"""
from collections import defaultdict
import json
import re
import time
import uuid

from app.chunk_rules_api import flag_all
from app.db import loads
from app.eval.metrics import (
    abstention_metrics, fact_coverage, hit_at_k, mean, mrr_at_k, ndcg_at_k,
    percentile, safe_div, token_f1,
)
from app.rag.query import QueryPlan, rule_plan, understand
from app.rag.retriever import Retriever
from app.rag.service import NO_RESULT, ChatService

_ABSTAIN_RE = re.compile(r'根据现有资料无法确定|无法确定|资料未提及|未提及.*(?:具体|任何|相关)|没有.*(?:任何|相关).*(?:财务数据|记载|资料)')


def _is_abstained(answer):
    """判定回答是否为拒答：检查 NO_RESULT 或开篇结论（前 160 字）是否明确拒答，避免正文末尾附注误判。"""
    s = (answer or '').strip()
    if not s or s == NO_RESULT:
        return True
    head = s[:160]
    return bool(_ABSTAIN_RE.search(head))

JUDGE_PROMPT = """你是严谨的金融 RAG 盲审评审员。只根据【参考资料】评估【模型回答】，输出严格 JSON：
{{"faithfulness": 1-5整数（回答事实与数字是否完全忠实于参考资料，无编造）,
 "relevance": 1-5整数（是否直接准确回应问题）,
 "completeness": 1-5整数（关键要点、单位、期间、口径是否完整）,
 "reason": "不超过40字简评"}}
【问题】{question}
【参考资料】
{context}
【模型回答】
{answer}"""


# ---------------- Stage 1: 入库解析、切片质量与事实抽取 ----------------
def eval_ingest_and_facts(ctx, expected_facts=None, kb_id=None):
    where = "WHERE status='done'" + (' AND kb_id=?' if kb_id else '')
    params = [kb_id] if kb_id else []
    docs = ctx.db.query(f'SELECT * FROM documents {where}', params)
    doc_ids = [d['id'] for d in docs]
    if not doc_ids:
        return {'documents': 0, 'error': '知识库中没有已解析文档'}
    marks = ','.join('?' * len(doc_ids))
    blocks = ctx.db.query(f'SELECT id, doc_id, type, data_json FROM blocks WHERE doc_id IN ({marks})', doc_ids)
    chunks = ctx.db.query(f'SELECT id, doc_id, chunk_type, content, section_path, page_start, page_end '
                          f'FROM chunks WHERE doc_id IN ({marks})', doc_ids)
    facts = ctx.db.query(f'SELECT f.*, d.filename FROM facts f JOIN documents d ON d.id=f.doc_id '
                         f'WHERE f.doc_id IN ({marks})', doc_ids)

    by_block_type = defaultdict(int)
    cross_page_tables = 0
    for b in blocks:
        by_block_type[b['type']] += 1
        if b['type'] == 'table':
            spans = (loads(b['data_json'], {}) or {}).get('spans') or []
            if len({s.get('page') for s in spans if s.get('page')}) > 1:
                cross_page_tables += 1

    by_chunk_type = defaultdict(int)
    text_lens = []
    for c in chunks:
        by_chunk_type[c['chunk_type']] += 1
        if c['chunk_type'] == 'text':
            text_lens.append(len(c['content'] or ''))

    # 切片质量体检（复用 chunk_rules_api.flag_all）
    flag_counts = {'long': 0, 'short': 0, 'qa_split': 0}
    chunks_by_doc = defaultdict(list)
    for c in chunks:
        chunks_by_doc[c['doc_id']].append(c)
    for d in docs:
        rule = (loads(d.get('stats_json'), {}) or {}).get('chunk_rule') or {}
        cfg = {**ctx.s.config['chunk'], **(rule.get('params') or {}), 'strategy': rule.get('strategy') or 'auto'}
        for fl in flag_all(chunks_by_doc[d['id']], cfg):
            for k in fl:
                flag_counts[k] = flag_counts.get(k, 0) + 1
    n_text = max(1, len(text_lens))

    # 预期指标事实抽取评测
    facts_eval = {'expected': 0, 'matched': 0, 'recall': None, 'unit_accuracy': None, 'scope_accuracy': None, 'misses': []}
    if expected_facts:
        matched, unit_ok, scope_labeled, scope_ok = 0, 0, 0, 0
        for exp in expected_facts:
            cands = [f for f in facts
                     if (not exp.get('doc') or exp['doc'] in (f.get('filename') or ''))
                     and f.get('metric') == exp['metric']
                     and (exp.get('year') is None or f.get('year') == exp['year'])
                     and (not exp.get('period_kind') or f.get('period_kind') == exp['period_kind'])]
            target = exp.get('value_std')
            hit = None
            for f in cands:
                if target is None:
                    hit = f
                    break
                val = f.get('value_std')
                if val is not None and abs(val - target) <= max(1e-6, abs(target) * 0.005):
                    hit = f
                    break
            if hit:
                matched += 1
                if not exp.get('unit') or hit.get('unit') == exp['unit']:
                    unit_ok += 1
                if exp.get('scope'):
                    scope_labeled += 1
                    if hit.get('scope') == exp['scope']:
                        scope_ok += 1
            else:
                facts_eval['misses'].append(exp)
        facts_eval.update({
            'expected': len(expected_facts),
            'matched': matched,
            'recall': safe_div(matched, len(expected_facts)),
            'unit_accuracy': safe_div(unit_ok, matched),
            'scope_accuracy': safe_div(scope_ok, scope_labeled) if scope_labeled else None,
        })

    return {
        'documents': len(docs),
        'total_pages': sum(d.get('page_count') or 0 for d in docs),
        'blocks_total': len(blocks),
        'blocks_by_type': dict(by_block_type),
        'cross_page_tables_merged': cross_page_tables,
        'chunks_total': len(chunks),
        'chunks_by_type': dict(by_chunk_type),
        'text_chunk_avg_chars': round(mean(text_lens) or 0, 1),
        'chunk_quality': {
            'long_count': flag_counts['long'],
            'long_rate': safe_div(flag_counts['long'], n_text),
            'short_count': flag_counts['short'],
            'short_rate': safe_div(flag_counts['short'], n_text),
            'qa_split_count': flag_counts['qa_split'],
            'qa_split_rate': safe_div(flag_counts['qa_split'], n_text),
        },
        'facts_total': len(facts),
        'facts_eval': facts_eval,
    }


# ---------------- Stage 2: Query 理解、多轮槽位追踪与防漂移护栏 ----------------
def eval_query_understanding(ctx, query_cases, use_llm=False, kb_id=None):
    if not query_cases:
        return {'cases': 0}
    histories = defaultdict(list)
    comp_ok, year_ok, metric_ok, intent_ok, joint_ok, followup_ok = [], [], [], [], [], []
    latencies, details = [], []

    for idx, case in enumerate(query_cases):
        conv = case.get('conversation_id') or f'single_{idx}'
        hist = histories[conv]
        t0 = time.perf_counter()
        plan = understand(ctx, case['question'], hist, use_llm=use_llm, kb_id=kb_id)
        ms = (time.perf_counter() - t0) * 1000
        latencies.append(ms)

        exp = case.get('expected') or {}
        checks = {}
        if 'companies' in exp:
            ok = set(plan.companies) == set(exp['companies']) or all(
                any(w in c for c in plan.companies) for w in exp['companies']) and len(plan.companies) == len(exp['companies'])
            comp_ok.append(float(ok))
            checks['companies'] = ok
        if 'years' in exp:
            ok = sorted(plan.years) == sorted(exp['years'])
            year_ok.append(float(ok))
            checks['years'] = ok
        if 'metrics' in exp:
            ok = set(plan.metrics) == set(exp['metrics'])
            metric_ok.append(float(ok))
            checks['metrics'] = ok
        if 'intent' in exp:
            ok = plan.intent == exp['intent']
            intent_ok.append(float(ok))
            checks['intent'] = ok
        all_pass = all(checks.values()) if checks else True
        joint_ok.append(float(all_pass))
        if case.get('is_followup'):
            followup_ok.append(float(all_pass))

        details.append({
            'id': case.get('id', f'q{idx}'),
            'conversation_id': conv,
            'question': case['question'],
            'rewritten': plan.rewritten,
            'plan': plan.as_dict(),
            'checks': checks,
            'ok': all_pass,
            'latency_ms': round(ms, 2),
        })
        hist.append({'role': 'user', 'content': case['question']})
        hist.append({'role': 'assistant', 'content': case.get('mock_answer') or '已回答。', 'plan': plan.as_dict()})

    return {
        'cases': len(query_cases),
        'mode': 'llm' if (use_llm and ctx.llm.enabled) else 'rules',
        'company_accuracy': mean(comp_ok),
        'year_accuracy': mean(year_ok),
        'metric_accuracy': mean(metric_ok),
        'intent_accuracy': mean(intent_ok),
        'joint_goal_accuracy': mean(joint_ok),
        'multi_turn_followup_accuracy': mean(followup_ok),
        'latency_p50_ms': percentile(latencies, 50),
        'latency_p95_ms': percentile(latencies, 95),
        'failed_cases': [d for d in details if not d['ok']],
    }


# ---------------- Stage 3: 多路检索与精排消融评测 ----------------
def _grade_source(case, src):
    """按文档名、页码和关键词对召回来源打分级相关性（0 / 1 / 2）。"""
    if not case.get('doc'):
        return 0
    pages = set(case.get('pages') or [])
    terms = [re.sub(r'[\s\u3000]+', '', str(x)) for x in (case.get('all') or case.get('any') or [])]
    if src.get('type') == 'facts':
        facts = [f for f in (src.get('facts') or []) if case['doc'] in (f.get('filename') or '')]
        if not facts:
            return 0
        page_ok = not pages or any(f.get('page') in pages for f in facts) or all(f.get('page') is None for f in facts)
        if not page_ok:
            return 0
        txt = re.sub(r'[\s\u3000]+', '', src.get('context') or '')
        return 2 if (not terms or any(t in txt for t in terms)) else 1
    if case['doc'] not in (src.get('filename') or ''):
        return 0
    if pages and src.get('page_start') is not None:
        span = set(range(src['page_start'], (src.get('page_end') or src['page_start']) + 1))
        span |= {loc.get('page') for loc in (src.get('locs') or []) if loc.get('page')}
        if not (span & pages):
            return 0
    txt = re.sub(r'[\s\u3000]+', '', (src.get('context') or src.get('content') or ''))
    return 2 if (not terms or any(t in txt for t in terms)) else 1


def eval_retrieval_ablation(ctx, qa_cases, modes=('vector', 'bm25', 'rrf', 'rerank'), k=8,
                            use_llm_plan=False, kb_id=None):
    retriever = Retriever(ctx)
    chat = ChatService(ctx)
    labeled = [c for c in qa_cases if c.get('doc') and not c.get('should_abstain')]
    if not labeled:
        return {'modes': {}, 'cases': 0}

    # 固定同一批 QueryPlan（控制变量，确保消融公平）
    histories = defaultdict(list)
    plans = {}
    for idx, case in enumerate(labeled):
        conv = case.get('conversation_id') or f'ret_{idx}'
        plan = understand(ctx, case['question'], histories[conv], use_llm=use_llm_plan, kb_id=kb_id)
        plans[case['id']] = plan
        histories[conv].append({'role': 'user', 'content': case['question']})
        histories[conv].append({'role': 'assistant', 'content': 'ok', 'plan': plan.as_dict()})

    summary = {}
    for mode in modes:
        h1, h3, h5, hk, mrrs, ndcgs, facts_hits, lats = [], [], [], [], [], [], [], []
        via_counts = {'vector_only': 0, 'bm25_only': 0, 'both': 0}
        misses = []
        for case in labeled:
            plan = plans[case['id']]
            t0 = time.perf_counter()
            hits, _ = retriever.retrieve(plan, kb_id=kb_id, mode=mode)
            facts = retriever.lookup_facts(plan, kb_id=kb_id)
            lats.append((time.perf_counter() - t0) * 1000)

            sources = chat.build_sources(hits, facts)
            chunk_sources = [s for s in sources if s['type'] == 'chunk']
            facts_sources = [s for s in sources if s['type'] == 'facts']

            # 纯切片排序指标（清晰衡量 vector / bm25 / rrf / rerank 的真实排序能力）
            grades = [_grade_source(case, s) for s in chunk_sources]
            ideal = [2] * max(1, sum(1 for g in grades if g > 0))
            h1.append(hit_at_k(grades, 1))
            h3.append(hit_at_k(grades, 3))
            h5.append(hit_at_k(grades, 5))
            hk.append(hit_at_k(grades, k))
            mrrs.append(mrr_at_k(grades, k))
            ndcgs.append(ndcg_at_k(grades, ideal, k))

            if plan.metrics:
                f_hit = any(_grade_source(case, fs) > 0 for fs in facts_sources)
                facts_hits.append(1.0 if f_hit else 0.0)

            for s, g in zip(chunk_sources, grades):
                if g > 0:
                    via = set(s.get('via') or [])
                    if via == {'vector'}:
                        via_counts['vector_only'] += 1
                    elif via == {'bm25'}:
                        via_counts['bm25_only'] += 1
                    elif {'vector', 'bm25'} <= via:
                        via_counts['both'] += 1
                    break
            if not any(g > 0 for g in grades[:k]):
                misses.append({'id': case['id'], 'question': case['question']})

        total_via = sum(via_counts.values())
        summary[mode] = {
            'cases': len(labeled),
            'hit@1': mean(h1),
            'hit@3': mean(h3),
            'hit@5': mean(h5),
            f'hit@{k}': mean(hk),
            f'mrr@{k}': mean(mrrs),
            f'ndcg@{k}': mean(ndcgs),
            'facts_hit_rate': mean(facts_hits),
            'channel_first_hit': {
                **via_counts,
                'vector_only_share': safe_div(via_counts['vector_only'], total_via),
                'bm25_only_share': safe_div(via_counts['bm25_only'], total_via),
                'both_share': safe_div(via_counts['both'], total_via),
            },
            'latency_p50_ms': percentile(lats, 50),
            'latency_p95_ms': percentile(lats, 95),
            'misses': misses,
        }

    # 计算相对增益（Rerank vs RRF，RRF vs 单路）
    deltas = {}
    if 'rrf' in summary and 'rerank' in summary:
        deltas['rerank_vs_rrf'] = {
            'delta_hit@1': round((summary['rerank']['hit@1'] or 0) - (summary['rrf']['hit@1'] or 0), 4),
            f'delta_mrr@{k}': round((summary['rerank'][f'mrr@{k}'] or 0) - (summary['rrf'][f'mrr@{k}'] or 0), 4),
            f'delta_ndcg@{k}': round((summary['rerank'][f'ndcg@{k}'] or 0) - (summary['rrf'][f'ndcg@{k}'] or 0), 4),
        }
    if 'vector' in summary and 'rrf' in summary:
        deltas['rrf_vs_vector'] = {
            'delta_hit@3': round((summary['rrf']['hit@3'] or 0) - (summary['vector']['hit@3'] or 0), 4),
            f'delta_mrr@{k}': round((summary['rrf'][f'mrr@{k}'] or 0) - (summary['vector'][f'mrr@{k}'] or 0), 4),
        }
    return {'k': k, 'cases': len(labeled), 'modes': summary, 'deltas': deltas}


# ---------------- Stage 4 & 5 & 6: 生成、引用绑定、拒答校准、多轮会话与延迟 ----------------
def _judge_answer(ctx, question, sources, answer):
    context = '\n\n'.join(f'[{s["n"]}] {s["context"][:1200]}' for s in sources[:6])
    try:
        data = ctx.llm.chat_json([{'role': 'user', 'content': JUDGE_PROMPT.format(
            question=question, context=context, answer=answer[:2000])}], max_tokens=200)
        if isinstance(data, dict) and all(k in data for k in ('faithfulness', 'relevance', 'completeness')):
            return {k: int(data[k]) for k in ('faithfulness', 'relevance', 'completeness')} | {
                'reason': str(data.get('reason') or '')[:80]}
    except Exception:
        pass
    return None


def eval_generation_and_conversations(ctx, qa_cases, use_judge=False, kb_id=None):
    chat = ChatService(ctx)
    run_id = uuid.uuid4().hex[:8]
    created_sessions = set()
    llm_enabled = ctx.llm.enabled

    rows = []
    conv_turns = defaultdict(list)
    abstain_pairs = []
    e2e_ms, plan_ms, retrieve_ms = [], [], []
    judge_scores = {'faithfulness': [], 'relevance': [], 'completeness': []}

    try:
        for idx, case in enumerate(qa_cases):
            conv = case.get('conversation_id') or f'single_{idx}'
            sid = f'eval_{run_id}_{conv}'
            created_sessions.add(sid)

            t0 = time.perf_counter()
            t_plan = t_ret = None
            answer, sources, tools_used, verify, plan_dict = '', [], [], {}, {}
            for ev in chat.stream(case['question'], session_id=sid, kb_id=kb_id):
                et = ev['type']
                if et == 'plan':
                    plan_dict = ev['plan']
                    t_plan = (time.perf_counter() - t0) * 1000
                elif et == 'sources':
                    sources = ev['sources']
                    t_ret = (time.perf_counter() - t0) * 1000 - (t_plan or 0)
                elif et == 'delta':
                    answer += ev['text']
                elif et == 'replace':
                    answer = ev['text']
                elif et == 'tool':
                    tools_used.append(ev)
                elif et == 'verify':
                    verify = ev['verify']
            total_ms = (time.perf_counter() - t0) * 1000
            e2e_ms.append(total_ms)
            if t_plan is not None:
                plan_ms.append(t_plan)
            if t_ret is not None:
                retrieve_ms.append(t_ret)

            abstained = _is_abstained(answer)
            if 'should_abstain' in case and (llm_enabled or not case.get('llm_only')):
                abstain_pairs.append((abstained, bool(case['should_abstain'])))

            judged = llm_enabled or not case.get('llm_only')
            cov, ans_ok = fact_coverage(answer, case.get('all'), case.get('any')) if judged else (None, None)
            tf1 = token_f1(answer, case.get('reference')) if (judged and case.get('reference')) else None

            cited = verify.get('cited') or []
            invalid_cites = verify.get('invalid_citations') or []
            unverified = verify.get('unverified') or []
            mismatches = verify.get('citation_mismatches') or []
            verify_clean = (not unverified) and (not invalid_cites) and (not mismatches)

            # 引用精确率代理：回答引用的 [n] 是否命中期望文档/页码
            cite_prec = None
            if cited and case.get('doc'):
                by_n = {s['n']: s for s in sources}
                valid_cited = [by_n[n] for n in cited if n in by_n]
                if valid_cited:
                    cite_prec = safe_div(sum(1 for s in valid_cited if _grade_source(case, s) > 0), len(valid_cited))

            calc_ok = None
            if case.get('expect_calc') and llm_enabled:
                calc_ok = any(t.get('tool') == 'calculate' and not t.get('error') for t in tools_used)

            judge = _judge_answer(ctx, case['question'], sources, answer) if (use_judge and llm_enabled and judged) else None
            if judge:
                for k_name in judge_scores:
                    judge_scores[k_name].append(judge[k_name])

            # 本轮综合是否成功
            assertions = []
            if ans_ok is not None:
                assertions.append(ans_ok)
            if 'should_abstain' in case and judged:
                assertions.append(abstained == bool(case['should_abstain']))
            if not case.get('should_abstain') and judged:
                assertions.append(verify_clean)
            if calc_ok is not None:
                assertions.append(calc_ok)
            turn_ok = all(assertions) if assertions else None
            conv_turns[conv].append(turn_ok)

            rows.append({
                'id': case['id'],
                'conversation_id': conv,
                'question': case['question'],
                'rewritten': plan_dict.get('rewritten', ''),
                'answer_ok': ans_ok,
                'fact_coverage': cov,
                'token_f1': tf1,
                'abstained': abstained,
                'citation_count': len(cited),
                'citation_precision': cite_prec,
                'invalid_citations': invalid_cites,
                'unverified': unverified,
                'citation_mismatches': mismatches,
                'verify_clean': verify_clean,
                'self_corrected': bool(verify.get('self_corrected')),
                'calc_ok': calc_ok,
                'tools_used': [t.get('tool') for t in tools_used],
                'judge': judge,
                'turn_success': turn_ok,
                'latency_ms': round(total_ms, 1),
                'answer_preview': answer[:300],
            })
    finally:
        # 清理评测临时会话，不污染业务会话列表
        if created_sessions:
            marks = ','.join('?' * len(created_sessions))
            sids = list(created_sessions)
            with ctx.db.transaction() as conn:
                conn.execute(f'DELETE FROM messages WHERE session_id IN ({marks})', sids)
                conn.execute(f'DELETE FROM sessions WHERE id IN ({marks})', sids)

    complete_convs = [ts for ts in conv_turns.values() if ts and all(v is not None for v in ts)]
    multi_convs = [ts for ts in complete_convs if len(ts) > 1]
    judged_rows = [r for r in rows if r['answer_ok'] is not None]
    calc_rows = [r for r in rows if r['calc_ok'] is not None]

    return {
        'mode': 'llm' if llm_enabled else 'offline',
        'cases': len(rows),
        'answer_judged': len(judged_rows),
        'answer_accuracy': mean([float(r['answer_ok']) for r in judged_rows]),
        'fact_coverage_avg': mean([r['fact_coverage'] for r in rows]),
        'token_f1_avg': mean([r['token_f1'] for r in rows]),
        'citation': {
            'present_rate': safe_div(sum(1 for r in rows if r['citation_count'] > 0 and not r['abstained']),
                                     sum(1 for r in rows if not r['abstained'])),
            'precision_avg': mean([r['citation_precision'] for r in rows]),
            'invalid_citation_rate': safe_div(sum(1 for r in rows if r['invalid_citations']), len(rows)),
            'mismatch_rate': safe_div(sum(1 for r in rows if r['citation_mismatches']), len(rows)),
        },
        'numeric_verify_clean_rate': safe_div(sum(1 for r in rows if r['verify_clean']), len(rows)),
        'self_corrected_count': sum(1 for r in rows if r.get('self_corrected')),
        'calculator_tool_accuracy': mean([float(r['calc_ok']) for r in calc_rows]),
        'abstention': abstention_metrics(abstain_pairs),
        'conversations': {
            'turn_success_rate': mean([float(r['turn_success']) for r in rows if r['turn_success'] is not None]),
            'conversation_success_rate': mean([float(all(ts)) for ts in complete_convs]),
            'multi_turn_success_rate': mean([float(all(ts)) for ts in multi_convs]),
            'total_conversations': len(complete_convs),
            'multi_turn_conversations': len(multi_convs),
        },
        'llm_judge': {k: mean(v) for k, v in judge_scores.items()} if any(judge_scores.values()) else None,
        'latency_ms': {
            'plan_p50': percentile(plan_ms, 50),
            'plan_p95': percentile(plan_ms, 95),
            'retrieve_p50': percentile(retrieve_ms, 50),
            'retrieve_p95': percentile(retrieve_ms, 95),
            'e2e_p50': percentile(e2e_ms, 50),
            'e2e_p95': percentile(e2e_ms, 95),
        },
        'failed_cases': [r for r in rows if r['turn_success'] is False],
        'rows': rows,
    }


def run_full_evaluation(ctx, suite, modes=('vector', 'bm25', 'rrf', 'rerank'), k=8,
                        use_llm_plan=None, use_judge=False, kb_id=None):
    """运行全链路 6 层评测，返回完整结构化报告。"""
    if use_llm_plan is None:
        use_llm_plan = ctx.llm.enabled
    return {
        'meta': {
            'llm_enabled': ctx.llm.enabled,
            'chat_model': ctx.s.chat_model if ctx.llm.enabled else 'offline',
            'embedding': ctx.embedder.signature,
            'reranker': ctx.reranker.name,
            'vector_backend': ctx.vectors.backend,
        },
        'stage1_ingest_and_facts': eval_ingest_and_facts(ctx, suite.get('ingest_facts'), kb_id=kb_id),
        'stage2_query_understanding': eval_query_understanding(ctx, suite.get('query_cases'),
                                                               use_llm=use_llm_plan, kb_id=kb_id),
        'stage3_retrieval_ablation': eval_retrieval_ablation(ctx, suite.get('qa_cases') or [], modes=modes, k=k,
                                                             use_llm_plan=use_llm_plan, kb_id=kb_id),
        'stage4_5_6_generation_and_e2e': eval_generation_and_conversations(ctx, suite.get('qa_cases') or [],
                                                                           use_judge=use_judge, kb_id=kb_id),
    }


def _pct(v):
    return '-' if v is None else f'{v * 100:.1f}%'


def _num(v):
    return '-' if v is None else f'{v:.4f}'


def format_markdown_report(report):
    meta = report['meta']
    s1 = report['stage1_ingest_and_facts']
    s2 = report['stage2_query_understanding']
    s3 = report['stage3_retrieval_ablation']
    s4 = report['stage4_5_6_generation_and_e2e']
    k = s3.get('k', 8)

    lines = [
        '# FinRAG 全链路分层评测报告',
        '',
        f'- **模型配置**：问答 `{meta["chat_model"]}` ｜ 向量 `{meta["embedding"]}` ｜ 重排 `{meta["reranker"]}` ｜ 向量库 `{meta["vector_backend"]}`',
        '',
        '## 1. 入库解析、切片质量与结构化事实抽取',
        f'- 文档 `{s1.get("documents", 0)}` 份（共 `{s1.get("total_pages", 0)}` 页），解析块 `{s1.get("blocks_total", 0)}` 个，跨页续表合并 `{s1.get("cross_page_tables_merged", 0)}` 张。',
        f'- 总切片 `{s1.get("chunks_total", 0)}` 个（正文平均 `{s1.get("text_chunk_avg_chars", 0)}` 字），超长率 `{_pct((s1.get("chunk_quality") or {}).get("long_rate"))}`，过短率 `{_pct((s1.get("chunk_quality") or {}).get("short_rate"))}`，问答拆开率 `{_pct((s1.get("chunk_quality") or {}).get("qa_split_rate"))}`。',
        f'- 抽取财务事实 `{s1.get("facts_total", 0)}` 条；标准集事实召回率 `{_pct((s1.get("facts_eval") or {}).get("recall"))}`，单位准确率 `{_pct((s1.get("facts_eval") or {}).get("unit_accuracy"))}`，口径准确率 `{_pct((s1.get("facts_eval") or {}).get("scope_accuracy"))}`。',
        '',
        '## 2. Query 理解与多轮槽位追踪',
        f'- 样本 `{s2.get("cases", 0)}` 条（模式 `{s2.get("mode", "-")}`）：公司准确率 `{_pct(s2.get("company_accuracy"))}` ｜ 年份准确率 `{_pct(s2.get("year_accuracy"))}` ｜ 指标准确率 `{_pct(s2.get("metric_accuracy"))}` ｜ 意图准确率 `{_pct(s2.get("intent_accuracy"))}` ｜ **整句全槽位准确率（JGA） `{_pct(s2.get("joint_goal_accuracy"))}`** ｜ **多轮追问准确率 `{_pct(s2.get("multi_turn_followup_accuracy"))}`**（P50 `{s2.get("latency_p50_ms")} ms`）。',
        '',
        f'## 3. 多路检索与精排消融对比（Top-{k}，共 {s3.get("cases", 0)} 题）',
        '',
        f'| 检索模式 | Hit@1 | Hit@3 | Hit@{k} | MRR@{k} | NDCG@{k} | 事实表命中率 | 延迟 P50 (ms) | 延迟 P95 (ms) |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for mode, m in (s3.get('modes') or {}).items():
        lines.append(
            f'| `{mode}` | {_pct(m["hit@1"])} | {_pct(m["hit@3"])} | {_pct(m[f"hit@{k}"])} '
            f'| {_num(m[f"mrr@{k}"])} | {_num(m[f"ndcg@{k}"])} | {_pct(m["facts_hit_rate"])} '
            f'| {m["latency_p50_ms"]} | {m["latency_p95_ms"]} |'
        )
    if s3.get('deltas'):
        lines.append('')
        lines.append('**消融增益**：`' + json.dumps(s3['deltas'], ensure_ascii=False) + '`')

    ab = s4.get('abstention') or {}
    cv = s4.get('conversations') or {}
    ct = s4.get('citation') or {}
    lt = s4.get('latency_ms') or {}
    lines.extend([
        '',
        '## 4. 生成质量、引用绑定、拒答校准与多轮端到端',
        f'- **答案正确率**：`{_pct(s4.get("answer_accuracy"))}`（已评 `{s4.get("answer_judged", 0)}/{s4.get("cases", 0)}` 题）｜ 关键事实覆盖率 `{_pct(s4.get("fact_coverage_avg"))}`',
        f'- **数字与引用忠实度**：数字核验清洁率 `{_pct(s4.get("numeric_verify_clean_rate"))}`（自动自纠 `{s4.get("self_corrected_count", 0)}` 次） ｜ 引用精确率 `{_pct(ct.get("precision_avg"))}` ｜ 无效引用率 `{_pct(ct.get("invalid_citation_rate"))}` ｜ **跨来源引用错位率 `{_pct(ct.get("mismatch_rate"))}`** ｜ 计算器工具准确率 `{_pct(s4.get("calculator_tool_accuracy"))}`',
        f'- **拒答校准**：准确率 `{_pct(ab.get("accuracy"))}` ｜ Precision `{_pct(ab.get("precision"))}` ｜ Recall `{_pct(ab.get("recall"))}` ｜ 误拒率 `{_pct(ab.get("false_abstention_rate"))}` ｜ 无证据强答率 `{_pct(ab.get("unsupported_answer_rate"))}`',
        f'- **多轮会话**：单轮成功率 `{_pct(cv.get("turn_success_rate"))}` ｜ 整段会话成功率 `{_pct(cv.get("conversation_success_rate"))}` ｜ 多轮会话成功率 `{_pct(cv.get("multi_turn_success_rate"))}`（`{cv.get("multi_turn_conversations", 0)}` 组多轮会话）',
        f'- **分阶段延迟**：改写 P50 `{lt.get("plan_p50")} ms` ｜ 检索 P50 `{lt.get("retrieve_p50")} ms` ｜ 端到端 P50 `{lt.get("e2e_p50")} ms` / P95 `{lt.get("e2e_p95")} ms`',
    ])
    if s4.get('llm_judge'):
        lines.append(f'- **LLM-as-a-Judge（1-5分）**：`{json.dumps(s4["llm_judge"], ensure_ascii=False)}`')
    if s4.get('failed_cases'):
        lines.extend(['', '### 失败样本清单'])
        for fc in s4['failed_cases'][:15]:
            lines.append(f'- `{fc["id"]}` {fc["question"]}（answer_ok={fc["answer_ok"]}, unverified={fc["unverified"]}, mismatches={fc["citation_mismatches"]}）')
    return '\n'.join(lines) + '\n'
