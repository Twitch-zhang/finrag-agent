"""Query 改写、多轮结构化槽位追踪、否定覆写、防漂移护栏与加权 RRF 单元测试。"""
import copy
from types import SimpleNamespace

from app.db import Database
from app.rag.query import QueryPlan, rule_plan, understand
from app.rag.retriever import Retriever
from app.settings import DEFAULT_CONFIG

CXMT = '长鑫科技集团股份有限公司'
HUAYOU = '浙江华友钴业股份有限公司'
DONGFENG = '东风汽车股份有限公司'

KNOWN = [
    {'company': CXMT, 'short_name': '长鑫科技', 'stock_code': '688001', 'report_year': 2025},
    {'company': HUAYOU, 'short_name': '华友钴业', 'stock_code': '603799', 'report_year': 2025},
    {'company': DONGFENG, 'short_name': '东风股份', 'stock_code': '600006', 'report_year': 2025},
]


def test_four_turn_structured_slot_followup():
    """连续 4 轮极简省略追问：结构化槽位逐轮继承与局部覆写，不丢失公司与年份。"""
    history = []

    p1 = rule_plan('长鑫科技2025年营业收入是多少？', history, KNOWN)
    assert p1.companies == [CXMT] and p1.years == [2025] and p1.metrics == ['营业收入']
    history.extend([
        {'role': 'user', 'content': p1.question},
        {'role': 'assistant', 'content': '2025年营收为617.99亿元。', 'plan': p1.as_dict()},
    ])

    p2 = rule_plan('那上一年呢？', history, KNOWN)
    assert p2.is_followup is True
    assert p2.companies == [CXMT] and p2.years == [2024] and p2.metrics == ['营业收入']
    assert '长鑫科技' in p2.rewritten and '2024年' in p2.rewritten and '营业收入' in p2.rewritten
    history.extend([
        {'role': 'user', 'content': p2.question},
        {'role': 'assistant', 'content': '2024年营收为239.29亿元。', 'plan': p2.as_dict()},
    ])

    # 第 3 轮：上一轮原话“那上一年呢？”里已无公司名和年份，必须从结构化槽位继承
    p3 = rule_plan('归母净利润呢？', history, KNOWN)
    assert p3.is_followup is True
    assert p3.companies == [CXMT] and p3.years == [2024] and p3.metrics == ['归母净利润']
    assert '长鑫科技' in p3.rewritten and '2024年' in p3.rewritten
    history.extend([
        {'role': 'user', 'content': p3.question},
        {'role': 'assistant', 'content': '根据现有资料无法确定', 'plan': {'companies': [], 'years': [], 'metrics': []},
         'abstained': True},
    ])

    # 跳过拒答轮次，继续从最近一次有效确认的槽位继承（切换公司，保留年份和指标）
    history.append({'role': 'assistant', 'content': '2024年归母净利润为XX亿元。', 'plan': p3.as_dict()})
    p4 = rule_plan('那华友钴业呢？', history, KNOWN)
    assert p4.is_followup is True
    assert p4.companies == [HUAYOU] and p4.years == [2024] and p4.metrics == ['归母净利润']


def test_independent_short_question_does_not_leak_previous_slots():
    """自带公司和指标的短问题按独立问题处理，不串入上一轮主体和指标。"""
    history = [
        {'role': 'user', 'content': '东风股份2025年营业收入情况'},
        {'role': 'assistant', 'content': '...', 'plan': {'companies': [DONGFENG], 'years': [2025], 'metrics': ['营业收入']}},
    ]
    p = rule_plan('华友钴业总负债情况', history, KNOWN)
    assert p.is_followup is False
    assert p.companies == [HUAYOU]
    assert p.metrics == ['总负债']
    assert DONGFENG not in p.companies and '营业收入' not in p.metrics


def test_negation_and_llm_slot_replace(tmp_path):
    """否定/切换公司时，规则层排除被否定公司，LLM 层覆写而非盲目 append。"""
    db = Database(tmp_path / 'finrag.sqlite3')
    for idx, k in enumerate(KNOWN):
        db.execute("INSERT INTO documents(id, kb_id, filename, status, enabled, company, short_name, stock_code, report_year) "
                   "VALUES(?,?,?,'done',1,?,?,?,?)",
                   (f'd_{idx}', 'kb', f'{k["short_name"]}.pdf', k['company'], k['short_name'], k['stock_code'], k['report_year']))

    history = [
        {'role': 'user', 'content': '华友钴业2025年营业收入是多少？'},
        {'role': 'assistant', 'content': '...', 'plan': {'companies': [HUAYOU], 'years': [2025], 'metrics': ['营业收入']}},
    ]

    # 规则层：排除“不看华友钴业了”，只保留长鑫科技，并继承上一轮指标“营业收入”
    rp = rule_plan('不看华友钴业了，只看长鑫科技2024年的', history, KNOWN)
    assert rp.companies == [CXMT] and rp.years == [2024] and rp.metrics == ['营业收入']

    # LLM 层：即使原问题提到两家公司，LLM 确认切换为单公司时应覆写而非 append
    fake_llm = SimpleNamespace(
        enabled=True,
        chat_json=lambda *_a, **_kw: {
            'rewritten': '长鑫科技2024年营业收入是多少？',
            'sub_queries': ['长鑫科技 2024年 营业收入'],
            'companies': ['长鑫科技'],
            'years': [2024],
            'metrics': ['营业收入'],
            'intent': 'numeric',
        },
    )
    ctx = SimpleNamespace(db=db, llm=fake_llm, s=SimpleNamespace(fast_model=''))
    lp = understand(ctx, '相比华友钴业，我现在只想看长鑫科技2024年营收', history, kb_id='kb')
    assert lp.source == 'llm'
    assert lp.companies == [CXMT]
    assert lp.years == [2024]
    assert lp.guard_dropped == 0


def test_anti_drift_guardrails_block_hallucinated_numbers_and_cross_company(tmp_path):
    """防漂移护栏：拦截 LLM 编造的金额/比例和无关公司，但放行合法的同比上一年。"""
    db = Database(tmp_path / 'finrag.sqlite3')
    for idx, k in enumerate(KNOWN):
        db.execute("INSERT INTO documents(id, kb_id, filename, status, enabled, company, short_name, stock_code, report_year) "
                   "VALUES(?,?,?,'done',1,?,?,?,?)",
                   (f'd_{idx}', 'kb', f'{k["short_name"]}.pdf', k['company'], k['short_name'], k['stock_code'], k['report_year']))

    fake_llm = SimpleNamespace(
        enabled=True,
        chat_json=lambda *_a, **_kw: {
            # rewritten 编造了 999.99 亿元 -> 必须触发护栏回退到规则改写
            'rewritten': '长鑫科技2025年营业收入是否达到999.99亿元？',
            'sub_queries': [
                '长鑫科技 2025年 2024年 营业收入',          # 合法：允许同比上一年 2024
                '华友钴业 2025年 营业收入',                # 非法：跨公司串台
                '长鑫科技 2025年 营业收入同比增长58.3%',   # 非法：编造百分比数字
            ],
            'companies': ['长鑫科技'],
            'years': [2025],
            'metrics': ['营业收入'],
            'intent': 'numeric',
        },
    )
    ctx = SimpleNamespace(db=db, llm=fake_llm, s=SimpleNamespace(fast_model=''))
    plan = understand(ctx, '长鑫科技2025年营业收入同比增长多少？', [], kb_id='kb')
    assert plan.guard_dropped == 3
    assert '999.99' not in plan.rewritten
    assert plan.sub_queries == ['长鑫科技 2025年 2024年 营业收入']
    # 非追问场景保底保留原始问句
    assert '长鑫科技2025年营业收入同比增长多少？' in plan.queries()


def test_weighted_rrf_anchors_primary_query(tmp_path):
    """加权 RRF：主改写句权重 1.0，多条子查询共享归一化权重 0.6，避免拆出子查询稀释主问题。"""
    class StubVectors:
        def search(self, vec, top_k, filters):
            # 第 0 条查询命中 c_main，第 1/2/3 条子查询全部把 c_sub 排第一
            return [('c_main', 0.9)] if vec[0] == 0 else [('c_sub', 0.9)]

    class StubBM25:
        def search(self, tokens, top_k, **kw):
            return [('c_main', 10.0)] if '查询' in tokens else [('c_sub', 10.0)]

    ctx = SimpleNamespace(
        vectors=StubVectors(),
        bm25=StubBM25(),
        s=SimpleNamespace(config=copy.deepcopy(DEFAULT_CONFIG)),
    )
    retriever = Retriever(ctx)
    plan = QueryPlan('主查询', '主查询', sub_queries=['子1', '子2', '子3'])
    rrf, _ = retriever._recall(plan, {}, ['主查询', '子1', '子2', '子3'], [[0], [1], [2], [3]])
    # c_main 得 2 * 1.0 / 61；c_sub 在 3 条子查询都排第 1，归一化总权重为 2 * 0.6 / 61
    assert rrf['c_main'] > rrf['c_sub']
    assert abs(rrf['c_main'] / rrf['c_sub'] - (1.0 / 0.6)) < 1e-6
