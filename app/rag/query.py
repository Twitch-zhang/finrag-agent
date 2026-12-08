"""查询理解：持久化结构化槽位继承、实体（公司/年份/指标）识别、否定排除、受控改写护栏与子问题拆分。"""
from dataclasses import dataclass, field
import json
import logging
import re

from app.finance.normalize import canonical_metric, find_metrics_in_text, to_halfwidth

log = logging.getLogger('finrag.query')

_FOLLOW_UP = re.compile(r'^(?:那|那么|还有|它|其|该|这|此|同期|上述|以上|分别|上一年|前一年|去年)|(?:呢|吗)[?？]?$')
_NEGATE_SPAN = re.compile(r'(?:不看|不用看|别看|不查|不要看|排除|去掉|除了)[^，。；,;！？?!]{1,24}')
_NUM_RE = re.compile(r'(?<![A-Za-z\d.])\d+(?:,\d{3})*(?:\.\d+)?%?')
_YEAR_STR_RE = re.compile(r'^(?:19|20)\d{2}$')


@dataclass
class QueryPlan:
    question: str
    rewritten: str
    sub_queries: list = field(default_factory=list)
    companies: list = field(default_factory=list)
    years: list = field(default_factory=list)
    metrics: list = field(default_factory=list)
    intent: str = 'explain'
    needs_calc: bool = False
    source: str = 'rules'
    is_followup: bool = False
    guard_dropped: int = 0

    def queries(self):
        out = [self.rewritten]
        for q in self.sub_queries:
            if q and q not in out:
                out.append(q)
        # 非指代追问时保底保留原始问题，防止 LLM 改写偏离用户原词
        orig = (self.question or '').strip()
        if not self.is_followup and orig and orig not in out and len(out) < 4:
            out.append(orig)
        return out[:4]

    def as_dict(self):
        return {k: getattr(self, k) for k in ('rewritten', 'sub_queries', 'companies', 'years', 'metrics',
                                              'intent', 'needs_calc', 'source', 'is_followup', 'guard_dropped')}


def known_companies(db, doc_ids=None, kb_id=None):
    sql = ("SELECT DISTINCT company, short_name, stock_code, report_year FROM documents "
           "WHERE status='done' AND enabled=1 AND company IS NOT NULL AND company != ''")
    params = []
    if kb_id:
        sql += ' AND kb_id=?'
        params.append(kb_id)
    if doc_ids is not None:
        ids = list(doc_ids)
        if not ids:
            return []
        if len(ids) <= 400:
            sql += f' AND id IN ({",".join("?" * len(ids))})'
            params.extend(ids)
        else:
            # 兼容旧调用方传超大 doc_ids 列表，避免超过 SQLite 参数上限
            allowed = set(ids)
            rows = db.query("SELECT id, company, short_name, stock_code, report_year FROM documents "
                            "WHERE status='done' AND enabled=1 AND company IS NOT NULL AND company != ''"
                            + (' AND kb_id=?' if kb_id else ''), [kb_id] if kb_id else [])
            seen, out = set(), []
            for r in rows:
                if r['id'] in allowed:
                    key = (r['company'], r['short_name'], r['stock_code'], r['report_year'])
                    if key not in seen:
                        seen.add(key)
                        out.append({k: r[k] for k in ('company', 'short_name', 'stock_code', 'report_year')})
            return out
    return db.query(sql, params)


def _match_companies(text, known, strip_negated=False):
    src = _NEGATE_SPAN.sub(' ', text or '') if strip_negated else (text or '')
    hits = []
    for k in known:
        names = [k['company'], k.get('short_name'), k.get('stock_code')]
        pos = [src.find(n) for n in names if n and len(n) >= 2 and n in src]
        if pos:
            hits.append((min(pos), k['company']))
    hits.sort(key=lambda x: x[0])
    out = []
    for _, company in hits:
        if company not in out:
            out.append(company)
    return out


def _years(text, latest, anchor_year=None):
    t = to_halfwidth(text)
    years = [int(y) for y in re.findall(r'((?:19|20)\d{2})\s*年?', t)]
    base = anchor_year or latest
    if base:
        if re.search(r'前一年|前年', t):
            years.append(base - 2 if '前年' in t else base - 1)
        elif re.search(r'去年|上年|上一年', t):
            years.append(base - 1)
        if re.search(r'今年|本年|报告期|本期|最新', t):
            years.append(latest or base)
        m = re.search(r'(?:近|最近|过去)\s*([两二三四五3-5])\s*年', t)
        if m:
            n = {'两': 2, '二': 2, '三': 3, '四': 4, '五': 5}.get(m.group(1)) or int(m.group(1))
            ref = latest or base
            years.extend(range(ref - n + 1, ref + 1))
    return sorted(set(years))


def _intent(text, metrics):
    if re.search(r'对比|比较|相比|差异|哪家|哪个.*(?:最|更)|排名|分别是', text):
        return 'compare'
    if re.search(r'总结|概述|概括|介绍一下|主要内容|摘要|讲了什么', text):
        return 'summary'
    if metrics or re.search(r'多少|金额|增长|下降|同比|环比|占比|比例|几|数额|规模', text):
        return 'numeric'
    return 'explain'


def _last_confirmed_plan(history, known, latest):
    """提取最近一次有效轮次的结构化槽位（支持连续多轮省略追问）；无结构化历史时回退扫描用户消息。"""
    known_names = {k['company'] for k in known}
    for m in reversed(history or ()):
        if m.get('abstained'):
            continue
        p = m.get('plan')
        if isinstance(p, dict):
            companies = [c for c in (p.get('companies') or []) if not known_names or c in known_names]
            years = sorted({int(y) for y in (p.get('years') or []) if str(y).isdigit() and 1990 <= int(y) <= 2100})
            metrics = [canonical_metric(str(x)) or str(x) for x in (p.get('metrics') or []) if x]
            if companies or years or metrics:
                return {'companies': companies, 'years': years, 'metrics': list(dict.fromkeys(metrics))}
    # 兼容仅含 role/content 的历史：自近向远补齐槽位
    companies, years, metrics = [], [], []
    for m in reversed(history or ()):
        if m.get('role') != 'user':
            continue
        content = m.get('content') or ''
        companies = companies or _match_companies(content, known, strip_negated=True)
        years = years or _years(content, latest)
        metrics = metrics or find_metrics_in_text(content)
        if companies and years and metrics:
            break
    return {'companies': companies, 'years': years, 'metrics': metrics}


def _short_for(company, known):
    for k in known:
        if k['company'] == company:
            return k.get('short_name') or company
    return company


def _extract_nums(text):
    return {m.replace(',', '') for m in _NUM_RE.findall(to_halfwidth(text or ''))}


def _is_safe_query(candidate, allowed_nums, allowed_years, allowed_companies, known):
    """改写防漂移护栏：拦截凭空新增的金额/比例/无关年份，以及跨公司串台变体。"""
    if not candidate or len(candidate) > 600:
        return False
    for num in _extract_nums(candidate):
        if num in allowed_nums:
            continue
        if _YEAR_STR_RE.match(num) and int(num) in allowed_years:
            continue
        return False
    if allowed_companies:
        mentioned = _match_companies(candidate, known, strip_negated=True)
        if any(c not in allowed_companies for c in mentioned):
            return False
    return True


def rule_plan(question, history, known):
    q = question.strip()
    last_user = next((m['content'] for m in reversed(history) if m['role'] == 'user'), '')
    latest = max((k.get('report_year') or 0 for k in known), default=0) or None
    prev = _last_confirmed_plan(history, known, latest)
    has_prev = bool(last_user or prev['companies'] or prev['years'] or prev['metrics'])

    companies = _match_companies(q, known, strip_negated=True)
    metrics = find_metrics_in_text(q)
    has_negation = bool(_NEGATE_SPAN.search(q))
    # 短问题同时自带公司与指标（例如“华友钴业负债情况”）按独立新问题处理，防止主体与指标串台；
    # 仅切换单一维度（如“归母净利润呢？”“华友钴业呢？”“那上一年呢？”）或带否定排除词时，走结构化槽位继承。
    independent = bool(companies and metrics)
    is_followup = bool(
        has_prev and not independent and (
            _FOLLOW_UP.search(q)
            or has_negation
            or (len(q) <= 16 and not companies and (not metrics or bool(prev['companies'])))
        )
    )
    anchor_year = max(prev['years']) if (is_followup and prev['years']) else None
    years = _years(q, latest, anchor_year=anchor_year)
    rewritten = q
    if is_followup:
        companies = companies or list(prev['companies'])
        metrics = metrics or list(prev['metrics'])
        years = years or list(prev['years'])
        prefix = []
        for c in companies:
            short = _short_for(c, known)
            if c not in q and short not in q:
                prefix.append(short)
        for y in years:
            if str(y) not in q:
                prefix.append(f'{y}年')
        for m in metrics:
            if m not in q:
                prefix.append(m)
        if prefix:
            rewritten = f'{" ".join(prefix)}：{q}'
        elif last_user:
            rewritten = f'{last_user}；追问：{q}'
    needs_calc = bool(re.search(r'增长率|增速|增长了多少|同比|环比|差额|相差|合计|总和|平均|复合|CAGR|占比|倍|变化', q))
    return QueryPlan(q, rewritten, [], companies, years, metrics, _intent(q, metrics), needs_calc,
                     is_followup=is_followup)


PLAN_PROMPT = """你是金融问答系统的查询分析器。根据已确认的会话槽位、对话历史和当前问题，只输出 JSON：
{{"rewritten": "把当前问题改写成不依赖上下文、包含主体/期间/指标的完整问题",
 "sub_queries": ["若问题涉及多个主体、期间或方面，拆成可分别检索的子问题，最多3个；简单问题给空数组"],
 "companies": ["涉及的公司名称"], "years": [涉及的年份整数],
 "metrics": ["涉及的财务指标规范名称，如 营业收入、归母净利润、毛利率"],
 "intent": "numeric|compare|explain|summary|other"}}
约束：
1. 若用户明确切换或排除公司（如“不看A，只看B”），companies 只保留目标公司，不要保留被排除的公司。
2. 改写和子问题不得编造原问题中没有的新金额/比例，也不得引入无关公司。
知识库中的公司：{companies}
上一轮已确认槽位：{slots}
对话历史：
{history}
当前问题：{question}"""


def understand(ctx, question, history, use_llm=True, doc_ids=None, kb_id=None):
    known = known_companies(ctx.db, doc_ids, kb_id=kb_id)
    latest = max((k.get('report_year') or 0 for k in known), default=0) or None
    prev = _last_confirmed_plan(history, known, latest)
    plan = rule_plan(question, history, known)
    if not (use_llm and ctx.llm.enabled):
        return plan
    hist = '\n'.join(f'{"用户" if m["role"] == "user" else "助手"}：{m["content"][:300]}' for m in history[-4:]) or '无'
    names = '、'.join(sorted({k['company'] for k in known})) or '暂无'
    slots = json.dumps(prev, ensure_ascii=False) if any(prev.values()) else '无'
    try:
        data = ctx.llm.chat_json([{'role': 'user', 'content': PLAN_PROMPT.format(
            companies=names, slots=slots, history=hist, question=question)}],
            model=ctx.s.fast_model or None, max_tokens=600)
    except Exception as exc:
        log.warning('查询理解失败，使用规则结果：%s', exc)
        return plan
    if not isinstance(data, dict):
        return plan

    rule_rewritten = plan.rewritten
    rule_years = list(plan.years)
    # 槽位覆写而非盲目 append：LLM 输出经库内校验有效时以 LLM 结果为准，支持“排除/切换公司”意图
    llm_companies = []
    for name in data.get('companies') or []:
        for c in _match_companies(str(name), known) or [k['company'] for k in known
                                                         if str(name) and str(name) in k['company']]:
            if c not in llm_companies:
                llm_companies.append(c)
    if llm_companies:
        plan.companies = llm_companies

    llm_years = sorted({int(y) for y in (data.get('years') or []) if str(y).isdigit() and 1990 <= int(y) <= 2100})
    if llm_years:
        plan.years = llm_years

    llm_metrics = []
    for m in data.get('metrics') or []:
        name = canonical_metric(str(m)) or str(m)
        if name and name not in llm_metrics:
            llm_metrics.append(name)
    if llm_metrics:
        plan.metrics = llm_metrics

    if data.get('intent') in ('numeric', 'compare', 'explain', 'summary', 'other'):
        plan.intent = data['intent']

    # 防漂移护栏：允许原问题数字 + 已确认年份及其同比上一年，拦截编造金额/串台公司
    allowed_nums = _extract_nums(question)
    allowed_years = set(plan.years) | {y - 1 for y in plan.years} | set(prev['years']) | set(rule_years)
    raw_rewritten = data.get('rewritten')
    if isinstance(raw_rewritten, str) and raw_rewritten.strip():
        cand = raw_rewritten.strip()
        if _is_safe_query(cand, allowed_nums, allowed_years, plan.companies, known):
            plan.rewritten = cand
        else:
            plan.guard_dropped += 1
            plan.rewritten = rule_rewritten
            log.warning('改写结果未通过防漂移护栏，回退规则改写：%s', cand[:120])

    safe_subs = []
    for s in (data.get('sub_queries') or [])[:3]:
        if not isinstance(s, str) or not s.strip():
            continue
        cand = s.strip()
        if _is_safe_query(cand, allowed_nums, allowed_years, plan.companies, known):
            safe_subs.append(cand)
        else:
            plan.guard_dropped += 1
            log.warning('子查询未通过防漂移护栏，已丢弃：%s', cand[:120])
    plan.sub_queries = safe_subs
    plan.source = 'llm'
    return plan


CRAG_PROMPT = """上一轮金融文档检索未召回有效结果（可能因为口语化表述或术语过窄）。
请将原问题改写为 2 条更贴近正式财报/招股书/公告用语的检索查询，只输出 JSON：
{{"queries": ["正式金融术语检索词1", "换角度的检索词2"]}}
约束：保留原主体与年份，不得编造新金额/比例，不得引入其他无关公司。
原问题：{question}
已识别主体：{companies}
已识别年份：{years}"""


def broaden_for_retry(ctx, plan, known=None):
    """CRAG 纠错重检改写：初检 0 命中时换用正式金融术语扩写 2 条查询（受防漂移护栏约束）。"""
    if not ctx.llm.enabled:
        return None
    known = known if known is not None else []
    try:
        data = ctx.llm.chat_json([{'role': 'user', 'content': CRAG_PROMPT.format(
            question=plan.rewritten,
            companies='、'.join(plan.companies) or '未指定',
            years='、'.join(str(y) for y in plan.years) or '未指定',
        )}], model=ctx.s.fast_model or None, max_tokens=260)
    except Exception as exc:
        log.warning('CRAG 重检改写失败：%s', exc)
        return None
    if not isinstance(data, dict):
        return None
    allowed_nums = _extract_nums(plan.question)
    allowed_years = set(plan.years) | {y - 1 for y in plan.years}
    alts = []
    for raw in (data.get('queries') or [])[:3]:
        if isinstance(raw, str) and raw.strip():
            cand = raw.strip()
            if _is_safe_query(cand, allowed_nums, allowed_years, plan.companies, known) and cand not in alts:
                alts.append(cand)
    if not alts:
        return None
    return QueryPlan(
        question=plan.question, rewritten=alts[0], sub_queries=alts[1:3],
        companies=list(plan.companies), years=list(plan.years), metrics=list(plan.metrics),
        intent=plan.intent, needs_calc=plan.needs_calc, source='crag_retry', is_followup=plan.is_followup,
    )
