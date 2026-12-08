"""金融场景离线难负样本挖掘 + 假负样本去噪 + 防泄漏分组切分（Group Split）。

三路难负样本来源：
1. 金融结构化定向硬负样本（利用 facts / chunks 元数据构造 4 类高价值金融“毒丸”）：
   - same_company_wrong_year: 同公司不同年份/期间（如 2024 vs 2025）
   - same_company_wrong_scope: 同公司不同报表口径（合并报表 <-> 母公司报表）
   - wrong_company_same_metric: 同指标不同公司（跨公司主体混淆）
   - same_company_wrong_metric: 同公司同年份/同章节但不同指标或派生列（金额 vs 占比/单价等）
2. 检索器自挖硬负样本（bm25_hard）：
   - 复用线上 FTS5 BM25 检索器拉 Top-50，剔除正样本及其同父块切片，抽取 Rank 3~50 高分干扰块。
3. 线上错引日志飞轮（online_citation_mismatch）：
   - 从 messages.meta_json 的 verify.citation_mismatches 自动回收历史上误导模型标错 [n] 的干扰块。

两道假负样本去噪护栏（False Negative Denoising）：
1. 规则语义去噪：踢掉与正样本同 parent_id、或同时包含目标公司+目标年份+等价数值（跨元/万元/亿元）的同义正确页；
2. 分数 Margin + 强模型去噪：若提供 scorer（LexicalReranker / Cross-Encoder），剔除
   score(neg) >= score(pos) - margin 或 score(neg) >= abs_threshold 的疑似正样本。
"""
from collections import Counter, defaultdict
import hashlib
import json
import logging
from pathlib import Path
import random
import re

from app.db import loads
from app.finance.normalize import UNIT_FACTORS, format_amount
from app.index.bm25 import tokenize
from app.rag.verifier import verify_answer

log = logging.getLogger('finrag.training.mining')

# 多样化中文金融提问模板：避免单一模板导致微调过拟合
_QUERY_TEMPLATES = (
    '{company}{period}{metric}是多少？',
    '请查询{company}在{period}的{metric}数据。',
    '{company}{period}{scope_label}{metric}为多少？',
    '{period}{company}实现{metric}多少？',
    '根据财报，{company}{period}的{metric}具体金额或数值是多少？',
)

_JUNK_COMPANY = re.compile(
    r'^(?:合计|小计|总计|汇总|其他|其中|平均|均值|中位数|总和|合计金额|小计金额|'
    r'[一二三四五六七八九十\d]+年以[内外上下]|[一二三四五六七八九十\d]+[-~至][一二三四五六七八九十\d]+年)$'
)
_SCOPE_LABEL = {
    'consolidated': '合并报表',
    'parent': '母公司报表',
}


def _short_company(company, short_name=''):
    if short_name and len(short_name) >= 2:
        return short_name
    if not company:
        return ''
    s = re.sub(r'(?:股份)?有限公司$|有限责任公司$|集团(?:股份)?有限公司$', '', company).strip()
    return s if len(s) >= 2 else company


def _is_synonym_positive(chunk_text, company, short_name, year, value_std, unit, pos_parent_id, cand_parent_id):
    """规则级假负样本判定：
    1) 与正样本属于同一父块（同一章节相邻重叠切片，极易同含答案）；
    2) 候选切片同时出现目标公司（或简称）、目标年份以及与正样本等价的数值（支持元/万元/亿元换算）。
    """
    if pos_parent_id and cand_parent_id and pos_parent_id == cand_parent_id:
        return True, 'same_parent'
    text = chunk_text or ''
    names = [n for n in (company, short_name) if n and len(n) >= 2]
    if names and not any(n in text for n in names):
        return False, ''
    if year and str(year) not in text:
        return False, ''
    if value_std is None:
        return False, ''
    # 复用线上确定性数字核验器，检查目标数值是否已等价出现在候选文本中
    probe = format_amount(value_std) if unit in UNIT_FACTORS else f'{value_std:.2f}{unit or ""}'
    res = verify_answer(f'数值为 {probe}', [text])
    if res['checked'] > 0 and not res['unverified']:
        return True, 'same_answer_value'
    return False, ''


def _default_lexical_score(query, text):
    """轻量词法相关性打分（无外部 Cross-Encoder 时的默认去噪打分器）。"""
    q_terms = set(tokenize(query))
    if not q_terms:
        return 0.0
    d_terms = set(tokenize((text or '')[:2000]))
    cover = len(q_terms & d_terms) / len(q_terms)
    q_bi = {query[i:i + 2] for i in range(max(0, len(query) - 1))}
    bi = sum(1 for g in q_bi if g in (text or '')) / max(1, len(q_bi)) if q_bi else 0.0
    return round(0.6 * cover + 0.4 * bi, 4)


def _index_chunks_by_block(chunks):
    """建立 block_id -> [chunk, ...] 映射，便于从 facts.block_id 精确回溯正样本切片。"""
    by_block = defaultdict(list)
    for c in chunks:
        for bid in (c.get('block_ids') or '').split(','):
            bid = bid.strip()
            if bid:
                by_block[bid].append(c)
    return by_block


def _pick_best_positive_chunk(candidates, fact):
    """在命中同一 block_id 的多个切片中，优先选 table_row / table（最紧凑精确），避免选截断段。"""
    if not candidates:
        return None
    metric_raw = (fact.get('metric_raw') or '').split('｜')[0]
    metric = fact.get('metric') or ''
    raw_num = (fact.get('raw') or '').split('（')[0].strip()

    def _rank(c):
        txt = c.get('content') or ''
        has_num = 1 if (raw_num and raw_num in txt) else 0
        has_metric = 1 if ((metric_raw and metric_raw in txt) or (metric and metric in txt)) else 0
        type_prio = {'table_row': 3, 'table': 2, 'table_summary': 1}.get(c.get('chunk_type'), 0)
        return (has_num, has_metric, type_prio, -len(txt))

    return max(candidates, key=_rank)


def mine_online_mismatch_negatives(db, kb_id=None):
    """第 3 路来源：从历史对话 messages.meta_json 回收引发跨来源引用错位的真实干扰块。"""
    sql = "SELECT m.content, m.sources_json, m.meta_json, s.kb_id FROM messages m JOIN sessions s ON s.id=m.session_id WHERE m.role='assistant'"
    params = []
    if kb_id:
        sql += ' AND s.kb_id=?'
        params.append(kb_id)
    rows = db.query(sql, params)
    out = []
    for r in rows:
        meta = loads(r.get('meta_json'), {}) or {}
        verify = meta.get('verify') or {}
        mismatches = verify.get('citation_mismatches') or []
        if not mismatches:
            continue
        sources = loads(r.get('sources_json'), []) or []
        by_n = {s.get('n'): s for s in sources if s.get('type') == 'chunk'}
        plan = meta.get('plan') or {}
        query = (plan.get('rewritten') or '').strip()
        if not query:
            continue
        for mm in mismatches:
            found_ids = [by_n[n] for n in (mm.get('found_in') or []) if n in by_n]
            wrong_ids = [by_n[n] for n in (mm.get('cited') or []) if n in by_n]
            if not found_ids or not wrong_ids:
                continue
            pos = found_ids[0]
            out.append({
                'query': query,
                'pos_id': pos['chunk_id'],
                'pos_doc_id': pos['doc_id'],
                'neg_chunks': [w['chunk_id'] for w in wrong_ids if w['chunk_id'] != pos['chunk_id']],
                'neg_type': 'online_citation_mismatch',
            })
    return out


def mine_dataset(
    db,
    bm25=None,
    kb_id=None,
    max_samples=800,
    max_per_doc=150,
    neg_per_query=7,
    bm25_top_k=40,
    scorer=None,
    denoise_margin=0.15,
    denoise_abs_threshold=0.80,
    seed=42,
):
    """从 FinRAG SQLite 知识库离线挖掘高质量金融 (Query, Positive, Hard Negatives) 数据集。

    Args:
        db: Database 实例。
        bm25: 可选 BM25Index 实例（提供时启用第 2 路检索器差集硬负样本挖掘）。
        kb_id: 可选限定知识库 ID。
        max_samples: 最大导出样本数。
        max_per_doc: 单文档最大样本数，防止超厚招股书一家独大。
        neg_per_query: 每条 Query 保留的最大去噪后硬负样本数。
        bm25_top_k: BM25 差集挖掘召回深度。
        scorer: 可选相关性打分函数 (query, text) -> float；为空时使用轻量词法打分器。
        denoise_margin: 假负样本去噪 Margin（score(neg) >= score(pos) - margin 剔除）。
        denoise_abs_threshold: 假负样本绝对高分阈值（仅对外部神经 Cross-Encoder 生效）。
        seed: 随机种子。

    Returns:
        (samples: list[dict], stats: dict)
    """
    rng = random.Random(seed)
    score_fn = scorer or _default_lexical_score
    use_abs_thresh = scorer is not None

    doc_sql = "SELECT id, kb_id, filename, company, short_name, report_year, doc_type FROM documents WHERE status='done' AND enabled=1"
    doc_params = []
    if kb_id:
        doc_sql += ' AND kb_id=?'
        doc_params.append(kb_id)
    docs = db.query(doc_sql, doc_params)
    if not docs:
        return [], {'error': '未找到已解析文档', 'samples': 0}

    doc_map = {d['id']: d for d in docs}
    doc_ids = list(doc_map.keys())
    marks = ','.join('?' * len(doc_ids))

    chunks = db.query(
        f'SELECT id, doc_id, parent_id, chunk_type, section_path, content, embed_text, block_ids '
        f'FROM chunks WHERE doc_id IN ({marks})',
        doc_ids,
    )
    chunk_map = {c['id']: c for c in chunks}
    by_block = _index_chunks_by_block(chunks)

    # 预先按 (doc_id) 组织切片，便于快速抽样
    facts = db.query(
        f'SELECT id, doc_id, company, metric, metric_raw, period, year, period_kind, '
        f'value, unit, value_std, raw, block_id, scope, currency '
        f'FROM facts WHERE doc_id IN ({marks}) AND metric IS NOT NULL AND metric != "" AND block_id IS NOT NULL',
        doc_ids,
    )

    # 为结构化定向硬负样本建立多维倒排桶
    by_company_metric = defaultdict(list)       # (company, metric) -> [(fact, chunk)]
    by_metric_other_co = defaultdict(list)      # metric -> [(fact, chunk)]
    by_company_year = defaultdict(list)         # (company, year) -> [(fact, chunk)]

    fact_pairs = []
    seen_fact_keys = set()
    for f in facts:
        doc = doc_map.get(f['doc_id'])
        if not doc:
            continue
        company = (f.get('company') or doc.get('company') or '').strip()
        if not company or company.startswith('（') or _JUNK_COMPANY.match(company) or len(company) < 2:
            continue
        cands = by_block.get(f['block_id'])
        pos_chunk = _pick_best_positive_chunk(cands, f)
        if not pos_chunk:
            continue
        # 去重同一 (doc_id, company, metric, period, scope) 避免高度重复样本
        dedup_key = (f['doc_id'], company, f['metric'], f.get('period') or '', f.get('scope') or '')
        if dedup_key in seen_fact_keys:
            continue
        seen_fact_keys.add(dedup_key)

        item = (f, pos_chunk, doc, company)
        fact_pairs.append(item)
        by_company_metric[(company, f['metric'])].append((f, pos_chunk))
        by_metric_other_co[f['metric']].append((f, pos_chunk, company))
        if f.get('year'):
            by_company_year[(company, f['year'])].append((f, pos_chunk))

    rng.shuffle(fact_pairs)

    # 统计计数器
    stats = {
        'documents': len(docs),
        'total_chunks': len(chunks),
        'total_facts': len(facts),
        'candidate_fact_pairs': len(fact_pairs),
        'neg_type_counts': Counter(),
        'denoised_counts': Counter(),
        'online_mismatch_hits': 0,
    }

    # 预处理线上错引日志（按 query 聚合）
    online_mismatches = mine_online_mismatch_negatives(db, kb_id=kb_id)

    samples = []
    doc_counts = Counter()
    used_queries = set()

    def _try_add_neg(neg_list, seen_ids, cand_chunk, neg_type, query, pos_score, meta_ctx):
        cid = cand_chunk['id']
        if cid in seen_ids:
            return False
        text = cand_chunk.get('embed_text') or cand_chunk.get('content') or ''
        if len(text.strip()) < 12:
            return False

        # 护栏 1：确定性假负样本语义去噪
        is_fn, reason = _is_synonym_positive(
            text,
            meta_ctx['company'],
            meta_ctx['short_name'],
            meta_ctx['year'],
            meta_ctx['value_std'],
            meta_ctx['unit'],
            meta_ctx['pos_parent_id'],
            cand_chunk.get('parent_id'),
        )
        if is_fn:
            stats['denoised_counts'][f'rule_{reason}'] += 1
            return False

        # 护栏 2：分数 Margin + 强模型绝对高分去噪
        n_score = float(score_fn(query, text))
        if use_abs_thresh and n_score >= denoise_abs_threshold:
            stats['denoised_counts']['scorer_abs_threshold'] += 1
            return False
        if pos_score > 0 and n_score >= pos_score - denoise_margin and neg_type == 'bm25_hard':
            # 对无标签 BM25 差集严格执行 Margin 去噪，防止同义正确页混入负样本
            stats['denoised_counts']['scorer_margin'] += 1
            return False

        seen_ids.add(cid)
        neg_list.append({
            'id': cid,
            'doc_id': cand_chunk['doc_id'],
            'text': text,
            'neg_type': neg_type,
            'score': round(n_score, 4),
        })
        stats['neg_type_counts'][neg_type] += 1
        return True

    for idx, (f, pos_chunk, doc, company) in enumerate(fact_pairs):
        if len(samples) >= max_samples:
            break
        if doc_counts[f['doc_id']] >= max_per_doc:
            continue

        short_co = _short_company(company, doc.get('short_name') or '')
        period = f.get('period') or (f'{f["year"]}年' if f.get('year') else '')
        if not period:
            continue
        scope = f.get('scope') or ''
        scope_label = _SCOPE_LABEL.get(scope, '')

        # 按确定性哈希轮换模板，保证句式多样性且可复现
        h = int(hashlib.md5(f'{f["id"]}:{company}:{period}:{f["metric"]}'.encode()).hexdigest()[:8], 16)
        tpl = _QUERY_TEMPLATES[h % len(_QUERY_TEMPLATES)]
        if '{scope_label}' in tpl and not scope_label:
            tpl = _QUERY_TEMPLATES[0]
        query_company = short_co if (h % 2 == 0) else company
        query = tpl.format(company=query_company, period=period, metric=f['metric'], scope_label=scope_label)
        if query in used_queries:
            continue

        pos_text = pos_chunk.get('embed_text') or pos_chunk.get('content') or ''
        if len(pos_text.strip()) < 15:
            continue
        pos_score = float(score_fn(query, pos_text))
        meta_ctx = {
            'company': company,
            'short_name': short_co,
            'year': f.get('year'),
            'value_std': f.get('value_std'),
            'unit': f.get('unit') or '',
            'pos_parent_id': pos_chunk.get('parent_id'),
        }

        negs = []
        seen_ids = {pos_chunk['id']}

        # ---- 第 1 路：4 类金融结构化定向硬负样本 ----
        # 1a) 同公司不同年份 / 期间（same_company_wrong_year）
        same_cm = by_company_metric.get((company, f['metric']), [])
        wrong_year_cands = [
            c for of, c in same_cm
            if (of.get('year') and f.get('year') and of['year'] != f['year'])
            or (of.get('period') and of['period'] != period)
        ]
        rng.shuffle(wrong_year_cands)
        added_wy = 0
        for cand in wrong_year_cands:
            if _try_add_neg(negs, seen_ids, cand, 'same_company_wrong_year', query, pos_score, meta_ctx):
                added_wy += 1
                if added_wy >= 2:
                    break

        # 1b) 同公司不同报表口径：合并 <-> 母公司（same_company_wrong_scope）
        if scope in ('consolidated', 'parent'):
            other_scope = 'parent' if scope == 'consolidated' else 'consolidated'
            wrong_scope_cands = [c for of, c in same_cm if of.get('scope') == other_scope]
            rng.shuffle(wrong_scope_cands)
            for cand in wrong_scope_cands:
                if _try_add_neg(negs, seen_ids, cand, 'same_company_wrong_scope', query, pos_score, meta_ctx):
                    break

        # 1c) 同指标不同公司（wrong_company_same_metric）
        other_co_cands = [c for _, c, oc in by_metric_other_co.get(f['metric'], []) if oc != company]
        rng.shuffle(other_co_cands)
        added_wc = 0
        for cand in other_co_cands:
            if _try_add_neg(negs, seen_ids, cand, 'wrong_company_same_metric', query, pos_score, meta_ctx):
                added_wc += 1
                if added_wc >= 2:
                    break

        # 1d) 同公司同年份不同指标或派生列（same_company_wrong_metric）
        if f.get('year'):
            wrong_metric_cands = [
                c for of, c in by_company_year.get((company, f['year']), [])
                if of.get('metric') != f['metric']
            ]
            rng.shuffle(wrong_metric_cands)
            for cand in wrong_metric_cands:
                if _try_add_neg(negs, seen_ids, cand, 'same_company_wrong_metric', query, pos_score, meta_ctx):
                    break

        # ---- 第 2 路：BM25 检索器差集硬负样本（bm25_hard，取 Rank 3~K） ----
        if bm25 is not None and len(negs) < neg_per_query:
            q_tokens = tokenize(query)
            if q_tokens:
                hits = bm25.search(q_tokens, top_k=bm25_top_k, kb_id=kb_id, enabled_only=True)
                # 跳过最顶部 2 条（高概率是同义正样本），从 Rank 3 开始挖掘高相似干扰块
                for cid, _ in hits[2:]:
                    if len(negs) >= neg_per_query:
                        break
                    cand = chunk_map.get(cid)
                    if cand is None:
                        continue
                    _try_add_neg(negs, seen_ids, cand, 'bm25_hard', query, pos_score, meta_ctx)

        if not negs:
            continue

        used_queries.add(query)
        doc_counts[f['doc_id']] += 1
        samples.append({
            'id': f'hn_{len(samples) + 1:05d}',
            'query': query,
            'pos_id': pos_chunk['id'],
            'pos_text': pos_text,
            'pos_score': round(pos_score, 4),
            'negatives': negs[:neg_per_query],
            'company': company,
            'group_key': (doc.get('company') or doc.get('filename') or company).strip(),
            'doc_id': f['doc_id'],
            'filename': doc.get('filename', ''),
            'year': f.get('year'),
            'period': period,
            'metric': f['metric'],
            'scope': scope,
            'source': 'facts_mined',
        })

    # ---- 第 3 路：并入线上错引日志（online_citation_mismatch） ----
    for mm in online_mismatches:
        pos_c = chunk_map.get(mm['pos_id'])
        if not pos_c:
            continue
        doc = doc_map.get(pos_c['doc_id'], {})
        negs = []
        for nid in mm['neg_chunks']:
            nc = chunk_map.get(nid)
            if nc:
                negs.append({
                    'id': nid,
                    'doc_id': nc['doc_id'],
                    'text': nc.get('embed_text') or nc.get('content') or '',
                    'neg_type': 'online_citation_mismatch',
                    'score': float(score_fn(mm['query'], nc.get('embed_text') or nc.get('content') or '')),
                })
                stats['neg_type_counts']['online_citation_mismatch'] += 1
        if negs:
            stats['online_mismatch_hits'] += 1
            samples.append({
                'id': f'hn_mm_{stats["online_mismatch_hits"]:04d}',
                'query': mm['query'],
                'pos_id': pos_c['id'],
                'pos_text': pos_c.get('embed_text') or pos_c.get('content') or '',
                'pos_score': float(score_fn(mm['query'], pos_c.get('embed_text') or pos_c.get('content') or '')),
                'negatives': negs[:neg_per_query],
                'company': doc.get('company') or doc.get('filename') or 'unknown',
                'group_key': (doc.get('company') or doc.get('filename') or 'unknown').strip(),
                'doc_id': pos_c['doc_id'],
                'filename': doc.get('filename', ''),
                'year': doc.get('report_year'),
                'period': '',
                'metric': '',
                'scope': '',
                'source': 'online_citation_mismatch',
            })

    stats['samples'] = len(samples)
    stats['avg_negatives_per_query'] = round(
        sum(len(s['negatives']) for s in samples) / len(samples), 2
    ) if samples else 0.0
    stats['neg_type_counts'] = dict(stats['neg_type_counts'])
    stats['denoised_counts'] = dict(stats['denoised_counts'])
    stats['total_denoised'] = sum(stats['denoised_counts'].values())
    return samples, stats


def group_split_by_company(samples, val_ratio=0.15, test_ratio=0.25, seed=42):
    """按公司（无公司名时按 doc_id）做严格防泄漏分组切分（Group Split）。

    确保同一家公司的所有样本只出现在 train / val / test 之一，
    彻底杜绝同一份招股书切片跨训练/测试集导致的“假涨真跌”数据泄漏。
    """
    by_group = defaultdict(list)
    for s in samples:
        # 优先按文档归属主公司（group_key）分组，确保同一份财报及其附注子公司绝不跨 train/test 泄漏
        key = (s.get('group_key') or s.get('company') or s.get('doc_id') or 'unknown').strip()
        by_group[key].append(s)

    groups = sorted(by_group.keys())
    rng = random.Random(seed)
    rng.shuffle(groups)
    n = len(groups)

    if n <= 1:
        split_groups = {'train': groups, 'val': [], 'test': []}
    elif n == 2:
        split_groups = {'train': [groups[0]], 'val': [], 'test': [groups[1]]}
    else:
        n_test = max(1, round(n * test_ratio))
        n_val = max(1, round(n * val_ratio)) if n >= 4 else 0
        if n_test + n_val >= n:
            n_val = max(0, n - n_test - 1)
        test_g = groups[:n_test]
        val_g = groups[n_test:n_test + n_val]
        train_g = groups[n_test + n_val:]
        split_groups = {'train': train_g, 'val': val_g, 'test': test_g}

    splits = {
        k: [s for g in g_list for s in by_group[g]]
        for k, g_list in split_groups.items()
    }
    return splits, split_groups


def save_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def load_jsonl(path):
    records = []
    with Path(path).open('r', encoding='utf-8') as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                records.append(json.loads(ln))
    return records
