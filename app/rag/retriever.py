"""混合检索：多查询 × (向量 + BM25) → RRF 融合 → 重排 → 父块扩展；数值问题并行查询指标事实表。"""
from collections import defaultdict
from dataclasses import dataclass, field
import itertools
import logging
import re

from app.db import loads
from app.finance.normalize import metric_aliases
from app.index.bm25 import tokenize

log = logging.getLogger('finrag.retrieve')


@dataclass
class Hit:
    chunk: dict
    rrf: float
    rerank: float = 0.0
    via: set = field(default_factory=set)
    context: str = ''
    context_locs: list = field(default_factory=list)   # 上下文涉及的原文位置（命中切片以外的部分）


def _placeholders(items):
    return ','.join('?' * len(items))


class Retriever:
    def __init__(self, ctx):
        self.ctx = ctx

    @property
    def cfg(self):
        return self.ctx.s.config['retrieve']

    def scope(self, plan, doc_ids=None, kb_id=None):
        """解析文档检索范围：支持按 kb_id 分区（避免展开上万 doc_ids）或精确 doc_ids。"""
        sql = "SELECT id, company, enabled FROM documents WHERE status='done'"
        params = []
        if kb_id:
            sql += ' AND kb_id=?'
            params.append(kb_id)
        if doc_ids is None:
            docs = self.ctx.db.query(sql, params)
            total = len(docs) if not kb_id else self.ctx.db.one("SELECT COUNT(*) AS n FROM documents WHERE status='done'")['n']
        else:
            ids = sorted(set(doc_ids))
            if not ids:
                docs = []
            elif len(ids) <= 400:
                docs = self.ctx.db.query(sql + f' AND id IN ({_placeholders(ids)})', params + ids)
            else:
                id_set = set(ids)
                docs = [d for d in self.ctx.db.query(sql, params) if d['id'] in id_set]
            total = self.ctx.db.one("SELECT COUNT(*) AS n FROM documents WHERE status='done'")['n']
        allowed = {d['id'] for d in docs if d['enabled']}
        # 所问公司 → 其文档（按提问顺序）；没有文档的公司不出现
        groups = {}
        for company in plan.companies:
            ids = {d['id'] for d in docs if d['company'] == company} & allowed
            if ids:
                groups[company] = ids
        # 停用的文档及其他知识库的文档仍有切片在索引里，只有范围覆盖全部文档时才能不带过滤条件检索。
        return allowed, groups, len(allowed) == total

    def _kb_scope(self, plan, kb_id):
        """大知识库快速路径：直接走 kb_id 分区键 + 启用状态字段过滤，避免把上万份文档展开成超长 doc_id 列表。"""
        has_active = self.ctx.db.one(
            "SELECT 1 AS ok FROM documents WHERE kb_id=? AND status='done' AND enabled=1 LIMIT 1", (kb_id,))
        if not has_active:
            return None, {}
        base_filter = {'kb_id': kb_id}
        if not self.ctx.vectors.has_enabled:
            # 旧版向量集合没有 enabled 字段（重建向量后升级）：只能排除少量停用文档
            disabled = [r['id'] for r in self.ctx.db.query(
                "SELECT id FROM documents WHERE kb_id=? AND status='done' AND enabled=0 LIMIT 201", (kb_id,))]
            if disabled and len(disabled) <= 200:
                base_filter['exclude_doc_ids'] = disabled
        groups = {}
        if plan.companies:
            c_rows = self.ctx.db.query(
                f"SELECT id, company FROM documents WHERE kb_id=? AND status='done' AND enabled=1 "
                f"AND company IN ({_placeholders(plan.companies)})", [kb_id, *plan.companies])
            for company in plan.companies:
                ids = {r['id'] for r in c_rows if r['company'] == company}
                if ids:
                    groups[company] = ids
        return base_filter, groups

    def _metric_terms(self, plan):
        aliases, _ = metric_aliases()
        terms = []
        for metric in plan.metrics[:3]:
            names = [metric] + [a for a, c in aliases.items() if c == metric][:3]
            for name in names:
                terms.extend(tokenize(name))
        return terms

    def _recall(self, plan, filters, queries, vectors, mode='rerank'):
        cfg = self.cfg
        filters = filters or {}
        extra = self._metric_terms(plan)
        bm25_docs = filters.get('doc_ids')
        bm25_kb = filters.get('kb_id')
        bm25_excl = filters.get('exclude_doc_ids')
        vec_filters = {**filters, 'enabled_only': True}
        rrf, via = defaultdict(float), defaultdict(set)
        # 主改写查询锚定权重 1.0，其余子查询/原句变体共享归一化总权重 0.6，避免拆出越多子查询越稀释主问题
        n_sub = max(0, len(queries) - 1)
        sub_weight = (0.6 / n_sub) if n_sub else 0.0
        use_vector = mode != 'bm25'
        use_bm25 = mode != 'vector'
        for idx, (q, vec) in enumerate(zip(queries, vectors)):
            weight = 1.0 if idx == 0 else sub_weight
            ranked = []
            if use_vector:
                ranked.append(('vector', [cid for cid, _ in self.ctx.vectors.search(vec, cfg['vector_top_k'], vec_filters)]))
            if use_bm25:
                ranked.append(('bm25', [cid for cid, _ in self.ctx.bm25.search(
                    tokenize(q) + extra, cfg['bm25_top_k'],
                    doc_ids=bm25_docs, kb_id=bm25_kb, exclude_doc_ids=bm25_excl, enabled_only=True)]))
            for name, ids in ranked:
                for rank, cid in enumerate(ids):
                    rrf[cid] += weight / (cfg['rrf_k'] + rank + 1)
                    via[cid].add(name)
        return rrf, via

    def retrieve(self, plan, doc_ids=None, kb_id=None, mode='rerank'):
        if mode not in ('vector', 'bm25', 'rrf', 'rerank'):
            raise ValueError(f'不支持的检索模式：{mode}')
        vectors_store = getattr(self.ctx, 'vectors', None)
        use_kb_partition = bool(kb_id and doc_ids is None and vectors_store is not None and vectors_store.has_kb_id)
        if use_kb_partition:
            base_filter, groups = self._kb_scope(plan, kb_id)
            if base_filter is None:
                return [], {'reason': 'empty_scope', 'mode': mode}
        else:
            allowed, groups, all_docs = self.scope(plan, doc_ids, kb_id=kb_id)
            if not allowed:
                return [], {'reason': 'empty_scope', 'mode': mode}
            base_filter = {} if all_docs else {'doc_ids': sorted(allowed)}
            if kb_id and vectors_store is not None and vectors_store.has_kb_id and not all_docs:
                base_filter['kb_id'] = kb_id

        queries = plan.queries()
        recall_mode = mode
        if mode != 'bm25':
            try:
                vectors = self.ctx.embedder.embed_query(queries)
            except Exception as exc:
                if mode == 'vector':
                    raise
                log.warning('查询向量化失败，自动降级为 BM25 检索：%s', exc)
                recall_mode = 'bm25'
                vectors = [None] * len(queries)
        else:
            vectors = [None] * len(queries)
        n_cand = self.cfg['rerank_candidates']
        rrf, via, cand_ids = {}, {}, []
        if len(groups) >= 2:
            # 多公司（对比类问题）：每家公司单独召回并分配候选名额，避免资料多的公司挤掉其他公司
            per = max(4, n_cand // len(groups))
            ranked = []
            for ids in groups.values():
                g_filter = {'doc_ids': sorted(ids)}
                if kb_id and vectors_store is not None and vectors_store.has_kb_id:
                    g_filter['kb_id'] = kb_id
                g_rrf, g_via = self._recall(plan, g_filter, queries, vectors, mode=recall_mode)
                rrf.update(g_rrf)
                via.update(g_via)
                ranked.append(sorted(g_rrf, key=lambda c: -g_rrf[c])[:per])
            cand_ids = [c for row in itertools.zip_longest(*ranked) for c in row if c]
        if not cand_ids:
            company_docs = set().union(*groups.values()) if groups else set()
            filter_chain = []
            if company_docs:
                cf = {'doc_ids': sorted(company_docs)}
                if kb_id and vectors_store is not None and vectors_store.has_kb_id:
                    cf['kb_id'] = kb_id
                filter_chain.append(cf)
            filter_chain.append(base_filter)
            for flt in filter_chain:
                rrf, via = self._recall(plan, flt, queries, vectors, mode=recall_mode)
                if rrf:
                    break
            cand_ids = sorted(rrf, key=lambda c: -rrf[c])[:n_cand]
        if not cand_ids:
            return [], {'reason': 'no_recall', 'mode': mode}
        # 强一致兜底：确保只返回当前已完成且启用的目标库切片（避免大量停用或删除中文档混入）
        sql = (f"SELECT c.* FROM chunks c JOIN documents d ON d.id=c.doc_id "
               f"WHERE c.id IN ({_placeholders(cand_ids)}) AND d.status='done' AND d.enabled=1")
        qparams = list(cand_ids)
        if kb_id:
            sql += ' AND d.kb_id=?'
            qparams.append(kb_id)
        rows = {r['id']: r for r in self.ctx.db.query(sql, qparams)}
        hits = [Hit(rows[c], rrf[c], via=via[c]) for c in cand_ids if c in rows]
        if not hits:
            return [], {'reason': 'no_recall', 'mode': mode}
        reranker_name = 'none'
        if mode == 'rerank':
            reranker = self.ctx.reranker
            docs = [f'{h.chunk["section_path"]}\n{h.chunk["content"]}'[:1800] for h in hits]
            try:
                scored = reranker.rerank(plan.rewritten, docs)
            except Exception as exc:
                log.warning('重排失败，改用词法重排：%s', exc)
                reranker = self.ctx.fallback_reranker
                scored = reranker.rerank(plan.rewritten, docs)
            for idx, score in scored:
                hits[idx].rerank = score
            hits.sort(key=lambda h: (-h.rerank, -h.rrf))
            if reranker.name == 'dashscope':
                hits = [h for h in hits if h.rerank >= self.cfg['rerank_threshold']]
            else:
                hits = [h for h in hits if h.rerank > 0] or hits[:3]
            reranker_name = reranker.name
        else:
            for h in hits:
                h.rerank = h.rrf
            hits.sort(key=lambda h: -h.rrf)
        final = self._select(hits, groups if len(groups) >= 2 else {})
        self._expand(final)
        return [h for h in final if h.context], {'reranker': reranker_name, 'mode': mode, 'candidates': len(cand_ids)}

    def _select(self, hits, groups):
        """按重排分数取 final_top_k 条，同一父块限流；多公司时先保证每家公司的名额，
        并轮流排在前面，免得上下文预算被一家公司用完。"""
        top_k, per_parent = self.cfg['final_top_k'], defaultdict(int)
        picked = set()

        def take(h):
            pid = h.chunk['parent_id']
            if id(h) in picked or per_parent[pid] >= self.cfg['max_children_per_parent']:
                return False
            per_parent[pid] += 1
            picked.add(id(h))
            return True

        final = []
        if groups:
            quota = max(1, top_k // len(groups))
            queues = [[h for h in hits if h.chunk['doc_id'] in ids] for ids in groups.values()]
            chosen = [[] for _ in queues]
            for q, out in zip(queues, chosen):
                for h in q:
                    if len(out) >= quota:
                        break
                    if take(h):
                        out.append(h)
            final = [h for row in itertools.zip_longest(*chosen) for h in row if h][:top_k]
        for h in hits:
            if len(final) >= top_k:
                break
            if take(h):
                final.append(h)
        return final

    def _expand(self, hits):
        """子块 → 父块上下文：短章节整段给出，长章节取子块附近窗口；同一父块只展开一次。"""
        parent_ids = list({h.chunk['parent_id'] for h in hits if h.chunk['parent_id']})
        parents = {r['id']: r for r in self.ctx.db.query(
            f'SELECT * FROM sections WHERE id IN ({_placeholders(parent_ids)})', parent_ids)} if parent_ids else {}
        doc_ids = list({h.chunk['doc_id'] for h in hits if h.chunk.get('doc_id')})
        doc_windows = {}
        if doc_ids:
            for r in self.ctx.db.query(
                    f'SELECT id, stats_json FROM documents WHERE id IN ({_placeholders(doc_ids)})', doc_ids):
                rule = loads(r.get('stats_json'), {}).get('chunk_rule') or {}
                params = rule.get('params') or {}
                ps = params.get('parent_size')
                if isinstance(ps, int) and ps > 0:
                    if rule.get('strategy') == 'whole' and isinstance(params.get('whole_max_chars'), int):
                        ps = max(ps, params['whole_max_chars'])
                    doc_windows[r['id']] = ps
        default_window = self.cfg['parent_window_chars']
        budget = self.cfg['context_chars']
        whole_used = set()
        for h in hits:
            parent = parents.get(h.chunk['parent_id'])
            child = h.chunk['content']
            own_locs = loads(h.chunk.get('locs_json'), [])
            window = doc_windows.get(h.chunk.get('doc_id'), default_window)
            start = None
            if parent is None:
                text = child
            elif parent['id'] in whole_used:
                continue
            elif parent['kind'] == 'table':
                text, start = parent['content'][:6000], 0
                whole_used.add(parent['id'])
            elif len(parent['content']) <= window * 1.3:
                text, start = parent['content'], 0
                whole_used.add(parent['id'])
            else:
                content = parent['content']
                pos = _locate_in_parent(parent, child, own_locs)
                if pos < 0:
                    text = child
                else:
                    span = max(window, len(child))
                    start = max(0, min(pos - max(0, span - len(child)) // 2, len(content) - span))
                    text = content[start:start + span]
            if budget <= 0:
                break
            h.context = text[:budget]
            budget -= len(h.context)
            if parent is not None and start is not None:
                h.context_locs = _context_locs(parent, start, start + len(h.context), own_locs)

    def lookup_facts(self, plan, doc_ids=None, kb_id=None):
        if not plan.metrics:
            return []
        limit = self.cfg['facts_limit']
        params = list(plan.metrics)
        sql = (f'SELECT f.*, d.filename, d.short_name, d.company AS doc_company FROM facts f '
               f'JOIN documents d ON d.id=f.doc_id '
               f"WHERE f.metric IN ({_placeholders(plan.metrics)}) AND d.status='done' AND d.enabled=1")
        if kb_id and doc_ids is None:
            sql += ' AND d.kb_id=?'
            params.append(kb_id)
            if plan.companies:
                c_ids = [r['id'] for r in self.ctx.db.query(
                    f"SELECT id FROM documents WHERE kb_id=? AND status='done' AND enabled=1 "
                    f"AND company IN ({_placeholders(plan.companies)})", [kb_id, *plan.companies])]
                if c_ids and len(c_ids) <= 400:
                    sql += f' AND f.doc_id IN ({_placeholders(c_ids)})'
                    params += c_ids
        else:
            allowed, groups, _ = self.scope(plan, doc_ids, kb_id=kb_id)
            scope = sorted(set().union(*groups.values()) or allowed)
            if not scope:
                return []
            if len(scope) <= 400:
                sql += f' AND f.doc_id IN ({_placeholders(scope)})'
                params += scope
            elif kb_id:
                sql += ' AND d.kb_id=?'
                params.append(kb_id)
        if plan.years:
            years = sorted(set(plan.years) | {y - 1 for y in plan.years})
            sql += f' AND f.year IN ({_placeholders(years)})'
            params += years
        # 只作内存保护；截断与排序在下面按主体均衡进行，不能在 SQL 里按公司名排序后截断（会挤掉排在后面的公司）
        sql += ' ORDER BY f.year DESC, f.id LIMIT ?'
        params.append(limit * 25)
        rows = self.ctx.db.query(sql, params)
        for r in rows:
            # 公司列留空或写的是文档主体全称 / 简称：属于文档主体；否则是子公司、联营企业、可比公司等其他主体
            r['is_main'] = not r['company'] or r['company'] in (r['doc_company'], r['short_name'])
        if plan.companies:
            # 文档里其他主体（合营企业、子公司等）的同名指标不能当作所问公司的数据
            wanted = set(plan.companies)
            rows = [r for r in rows if r['is_main'] or r['company'] in wanted]
        preferred = wanted_period_kinds(plan.question)
        want_parent = '母公司' in (plan.question or '')
        metric_order = {m: i for i, m in enumerate(plan.metrics)}
        # 默认合并报表口径优先于母公司报表；仅当用户明确询问“母公司”时母公司口径排前
        rows.sort(key=lambda r: ((r.get('scope') == 'parent') != want_parent,
                                 r['period_kind'] not in preferred,
                                 metric_order.get(r['metric'], len(metric_order)),
                                 -(r['year'] or 0), r['period_kind'] or ''))

        # 按主体分组：文档主体（含表内用简称或留空的行）优先，子公司、联营企业、可比公司等其他主体其后；
        # 每组内轮流各取一条，保证每家公司都有数据。
        main, other, seen = {}, {}, set()
        for row in rows:
            key = (row['company'], row['metric'], row['metric_raw'], row['period'], row['value'])
            if key in seen:
                continue
            seen.add(key)
            is_main = row.pop('is_main')
            entity = (row['doc_company'] or row['company'] or '') if is_main else row['company']
            (main if is_main else other).setdefault(entity, []).append(row)
        if plan.companies:
            rank = {c: i for i, c in enumerate(plan.companies)}
            main = dict(sorted(main.items(), key=lambda kv: rank.get(kv[0], len(rank))))
        picked = set()
        for tier in (main, other):
            for row in itertools.chain.from_iterable(itertools.zip_longest(*tier.values())):
                if len(picked) >= limit:
                    break
                if row:
                    picked.add(id(row))
        # 输出时同一主体的行放在一起，指标表更易读
        return [r for tier in (main, other) for group in tier.values() for r in group if id(r) in picked]


def _locate_in_parent(parent, child, own_locs=None):
    """在父块正文中定位命中子块的起始偏移：
    1) 先剥掉条款/问答续段开头拼上的「…（续）」前缀；
    2) 若子块合并多个短段落而不含换行（父块以换行连接），做一次忽略空白的匹配；
    3) 兜底按命中切片的位置从父块 blocks_json 中反查起始偏移。"""
    content = parent['content']
    body = child or ''
    idx = body.find('（续）')
    if 0 <= idx <= 80 and body[idx + 3:].strip():
        body = body[idx + 3:].lstrip()
    anchor = body[:40]
    if anchor:
        pos = content.find(anchor)
        if pos >= 0:
            return pos
        chars = re.sub(r'\s+', '', body)[:40]
        if chars:
            m = re.search(r'\s*'.join(re.escape(ch) for ch in chars), content)
            if m:
                return m.start()
    if own_locs:
        own_keys = {(l.get('page'), tuple(l.get('bbox') or ())) for l in own_locs if l.get('page')}
        if own_keys:
            for s, _e, locs in loads(parent.get('blocks_json'), []) or []:
                if any((l.get('page'), tuple(l.get('bbox') or ())) in own_keys for l in (locs or [])):
                    return s
    return -1


def _context_locs(parent, start, end, own):
    """父块正文 [start, end) 覆盖到的原文块位置，去掉命中切片自身的位置。"""
    seen = {(l.get('page'), tuple(l.get('bbox') or ())) for l in own}
    out = []
    for s, e, locs in loads(parent.get('blocks_json'), []) or []:
        if e <= start or s >= end:
            continue
        for loc in locs or []:
            key = (loc.get('page'), tuple(loc.get('bbox') or ()))
            if loc.get('page') and key not in seen:
                seen.add(key)
                out.append(loc)
    return out


def wanted_period_kinds(question):
    """问题提到的期间口径；未提到时默认年度口径优先（年报里同时有季度数据）。"""
    q = question or ''
    kinds = set()
    if re.search(r'前三季度|1-9月|1至9月', q):
        kinds.add('9M')
    if re.search(r'(?<!前)(?:第?[一二三四1-4]季度|Q[1-4]|单季)', q):
        kinds.update({'Q1', 'Q2', 'Q3', 'Q4'})
    if re.search(r'半年|1-6月', q):
        kinds.add('H1')
    if re.search(r'年末|期末|年初|期初|余额', q):
        kinds.add('end')
    return kinds or {'annual', 'change', 'end'}


def chunk_assets(db, chunks):
    """表格/图片切片附带原块的 HTML 与图片路径，便于前端直接展示。"""
    ids = []
    for c in chunks:
        if c['chunk_type'] in ('table', 'table_row', 'table_summary', 'image') and c['block_ids']:
            ids.append(c['block_ids'].split(',')[0])
    if not ids:
        return {}
    rows = db.query(f'SELECT id, type, html, asset, data_json FROM blocks WHERE id IN ({_placeholders(ids)})', ids)
    out = {}
    for r in rows:
        data = loads(r['data_json'], {})
        out[r['id']] = {'html': r['html'] or '', 'asset': r['asset'] or '', 'kind': data.get('kind', ''),
                        'description': data.get('description', '')}
    return out
