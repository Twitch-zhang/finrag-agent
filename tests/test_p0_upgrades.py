"""P0 核心优化测试：指标事实表口径与二级列头修复、按引用编号数字绑定校验、长文档目录/通读工具。"""
import copy
from types import SimpleNamespace

from app.db import Database
from app.finance.facts import extract_facts
from app.ingest.tables import build_table
from app.models import Block
from app.rag.doc_tools import get_doc_toc, read_section
from app.rag.query import QueryPlan
from app.rag.retriever import Retriever
from app.rag.verifier import verify_answer
from app.settings import DEFAULT_CONFIG


def test_facts_subheader_ratio_separated_from_amount():
    """多级表头“2025年度/金额”与“2025年度/占比”分离，占比不再混入营业收入指标。"""
    raw_rows = [
        ['项目', '2025年度', None, '2024年度', None],
        [None, '金额', '占比', '金额', '占比'],
        ['主营业务收入', '6,127,537.21', '99.15%', '2,392,875.14', '98.80%'],
    ]
    data = build_table(raw_rows, caption='营业收入构成', unit='万元')
    facts = extract_facts(Block('table', '', 215, data=data, section_path=['第六节 财务会计信息']),
                          {'report_year': 2025, 'unit': '万元', 'company': '长鑫科技集团股份有限公司'})

    rev_facts = [f for f in facts if f['metric'] == '营业收入']
    ratio_facts = [f for f in facts if f['metric'] == '主营业务收入占比']
    assert len(rev_facts) == 2
    assert {f['year']: f['value_std'] for f in rev_facts} == {2025: 61275372100.0, 2024: 23928751400.0}
    assert all(f['unit'] == '元' and f['currency'] == 'CNY' for f in rev_facts)

    assert len(ratio_facts) == 2
    assert {f['year']: (f['value_std'], f['unit']) for f in ratio_facts} == {2025: (99.15, '%'), 2024: (98.8, '%')}
    assert all(f['metric_raw'] == '主营业务收入｜占比' for f in ratio_facts)


def test_facts_scope_consolidated_preferred_and_currency(tmp_path):
    """合并报表与母公司报表自动打标；默认合并优先，明确询问母公司时母公司排前；外币自动识别。"""
    cons_data = build_table([['项目', '2025年'], ['营业收入', '617.99']], caption='合并利润表', unit='亿元')
    parent_data = build_table([['项目', '2025年'], ['营业收入', '120.50']], caption='母公司利润表', unit='亿元')
    usd_data = build_table([['项目', '2025年'], ['营业收入', '50.00']], caption='海外收入（单位：万美元）', unit='万元')

    meta = {'report_year': 2025, 'unit': '亿元', 'company': '长鑫科技集团股份有限公司'}
    cons = extract_facts(Block('table', '', 175, data=cons_data), meta)
    parent = extract_facts(Block('table', '', 180, data=parent_data), meta)
    usd = extract_facts(Block('table', '', 190, data=usd_data), meta)

    assert cons[0]['scope'] == 'consolidated' and cons[0]['currency'] == 'CNY'
    assert parent[0]['scope'] == 'parent'
    assert usd[0]['currency'] == 'USD'

    db = Database(tmp_path / 'finrag.sqlite3')
    db.execute("INSERT INTO documents(id, kb_id, filename, status, enabled, company, short_name) "
               "VALUES('d1','kb','招股书.pdf','done',1,'长鑫科技集团股份有限公司','长鑫科技')")
    for f in parent + cons:
        f['doc_id'] = 'd1'
    db.insert_many('facts', parent + cons)
    ctx = SimpleNamespace(db=db, s=SimpleNamespace(config=copy.deepcopy(DEFAULT_CONFIG)))
    retriever = Retriever(ctx)

    # 默认优先合并报表口径
    default_rows = retriever.lookup_facts(
        QueryPlan('长鑫科技2025年营业收入', '长鑫科技2025年营业收入', companies=['长鑫科技集团股份有限公司'],
                  years=[2025], metrics=['营业收入']),
        kb_id='kb',
    )
    assert default_rows[0]['scope'] == 'consolidated'

    # 明确询问母公司时母公司排第一
    parent_rows = retriever.lookup_facts(
        QueryPlan('长鑫科技母公司2025年营业收入', '长鑫科技母公司2025年营业收入',
                  companies=['长鑫科技集团股份有限公司'], years=[2025], metrics=['营业收入']),
        kb_id='kb',
    )
    assert parent_rows[0]['scope'] == 'parent'


def test_verifier_per_citation_binding_and_extra_texts():
    """按 [n] 引用来源精准核验数字，拦截跨来源张冠李戴，并放行工具通读章节带来的数字。"""
    sources = [
        '2025年营业收入为617.99亿元。',
        '2024年营业收入为239.29亿元。',
    ]
    # 跨来源张冠李戴：239.29亿元实际在 [2]，却标了 [1]
    bad = verify_answer('2025年营业收入为239.29亿元[1]。', sources)
    assert bad['unverified'] == ['239.29亿元']
    assert bad['citation_mismatches'] == [{'raw': '239.29亿元', 'cited': [1], 'found_in': [2]}]

    # 正确标注各自来源
    good = verify_answer('2025年营业收入为617.99亿元[1]，2024年为239.29亿元[2]。', sources)
    assert good['unverified'] == [] and good['citation_mismatches'] == []

    # 通过 read_section 工具通读到的数字应放行
    via_tool = verify_answer('第四节风险因素披露前五大客户集中度达46.85%。', sources,
                             extra_texts=['前五大客户销售占比为46.85%。'])
    assert via_tool['unverified'] == []

    # 中文“同比下降 38.47%”等价匹配报表“-38.47%”，且表头“折合亿元”支持裸数字单元格换算
    decline = verify_answer(
        '归母净利润同比下降 38.47%[1]。\n| 期间 | 折合亿元 |\n|---|---|\n| 2024年 | 41.55 |[2]',
        ['归母净利润同比变动 -38.47%。', '2024年归母净利润 4,154,825,193.75 元。'],
    )
    assert decline['unverified'] == [] and decline['citation_mismatches'] == []


def test_crag_broaden_and_self_correction(tmp_path):
    """验证 CRAG 纠错重检改写护栏，以及后置 Self-Correction 仅在显著减少校验问题时采纳修正稿。"""
    from app.rag.query import broaden_for_retry
    from app.rag.service import ChatService

    known = [
        {'company': '长鑫科技集团股份有限公司', 'short_name': '长鑫科技', 'stock_code': '688001', 'report_year': 2025},
        {'company': '宇树科技股份有限公司', 'short_name': '宇树科技', 'stock_code': '688002', 'report_year': 2025},
    ]
    fake_llm = SimpleNamespace(
        enabled=True,
        chat_json=lambda *_a, **_kw: {
            'queries': ['长鑫科技 2025年 主营业务收入 合并利润表', '宇树科技 2025年 营收']  # 第二条串台应被护栏拦截
        },
    )
    ctx_q = SimpleNamespace(llm=fake_llm, s=SimpleNamespace(fast_model=''))
    plan = QueryPlan('长鑫科技去年卖货赚了多少', '长鑫科技2025年卖货赚了多少',
                     companies=['长鑫科技集团股份有限公司'], years=[2025])
    retried = broaden_for_retry(ctx_q, plan, known)
    assert retried is not None and retried.source == 'crag_retry'
    assert retried.rewritten == '长鑫科技 2025年 主营业务收入 合并利润表'
    assert retried.sub_queries == []

    # 测试 Self-Correction：初稿有引用错位（[2]写成了[1]），自纠后修正为[2]并通过校验
    db = Database(tmp_path / 'sc.sqlite3')
    db.execute("INSERT INTO knowledge_bases(id, name) VALUES('kb', 'default')")
    db.execute("INSERT INTO documents(id, kb_id, filename, status, enabled, company, short_name) "
               "VALUES('d1','kb','华电半年报.pdf','done',1,'华电新能源集团股份有限公司','华电新能源')")
    stream_calls = {'n': 0}

    def fake_stream(messages, tools=None, **_kw):
        stream_calls['n'] += 1
        if stream_calls['n'] == 1:
            # 初稿：7.80亿元 错标成了 [1]，实际在 [2]
            yield ('delta', '投资收益同比减少7.80亿元[1]。')
        else:
            # 自纠稿：修正为 [2]
            yield ('delta', '投资收益同比减少7.80亿元[2]。')

    cfg_data = copy.deepcopy(DEFAULT_CONFIG)
    ctx = SimpleNamespace(
        db=db,
        s=SimpleNamespace(config=cfg_data, fast_model='', cfg=lambda g, k: cfg_data[g][k]),
        llm=SimpleNamespace(enabled=True, chat_stream=fake_stream, chat_json=lambda *a, **kw: {}),
    )
    svc = ChatService(ctx)
    svc.retriever.retrieve = lambda *a, **kw: ([], {})
    svc.retriever.lookup_facts = lambda *a, **kw: []
    svc.build_sources = lambda *a, **kw: [
        {'n': 1, 'type': 'chunk', 'chunk_type': 'text', 'filename': '华电半年报.pdf', 'context': '2026年上半年归母净利润38.39亿元。'},
        {'n': 2, 'type': 'chunk', 'chunk_type': 'text', 'filename': '华电半年报.pdf', 'context': '联营企业投资收益同比减少7.80亿元。'},
    ]
    events = list(svc.stream('华电新能源投资收益变动多少？', kb_id='kb'))
    by_type = {e['type']: e for e in events}
    assert stream_calls['n'] == 2
    assert by_type['replace']['text'] == '投资收益同比减少7.80亿元[2]。'
    assert by_type['verify']['verify']['self_corrected'] is True
    assert by_type['verify']['verify']['unverified'] == []
    assert by_type['verify']['verify']['citation_mismatches'] == []


def test_doc_tools_toc_and_read_section_scope_isolation(tmp_path):
    """长文档目录查询与整章通读工具严格受 kb_id、doc_ids 和 enabled 隔离约束。"""
    db = Database(tmp_path / 'finrag.sqlite3')
    db.execute("INSERT INTO documents(id, kb_id, filename, status, enabled) VALUES('d_ok','kb_a','长鑫招股书.pdf','done',1)")
    db.execute("INSERT INTO documents(id, kb_id, filename, status, enabled) VALUES('d_off','kb_a','停用文档.pdf','done',0)")
    db.execute("INSERT INTO documents(id, kb_id, filename, status, enabled) VALUES('d_other','kb_b','他库文档.pdf','done',1)")
    db.insert_many('sections', [
        {'id': 's_risk', 'doc_id': 'd_ok', 'kind': 'section', 'section_path': '第四节 风险因素 > 一、技术风险',
         'content': '公司面临技术迭代与产能爬坡风险。' * 10, 'page_start': 40, 'page_end': 42, 'blocks_json': '[]'},
        {'id': 's_fin', 'doc_id': 'd_ok', 'kind': 'section', 'section_path': '第六节 财务会计信息',
         'content': '合并利润表正文。', 'page_start': 170, 'page_end': 175, 'blocks_json': '[]'},
        {'id': 's_off', 'doc_id': 'd_off', 'kind': 'section', 'section_path': '第四节 风险因素（停用）',
         'content': '停用文档机密内容。', 'page_start': 1, 'page_end': 1, 'blocks_json': '[]'},
        {'id': 's_other', 'doc_id': 'd_other', 'kind': 'section', 'section_path': '第四节 风险因素（他库）',
         'content': '其他知识库机密内容。', 'page_start': 1, 'page_end': 1, 'blocks_json': '[]'},
    ])

    toc = get_doc_toc(db, kb_id='kb_a', keyword='风险')
    assert toc['total_sections'] == 1
    assert toc['documents'][0]['sections'][0]['section_id'] == 's_risk'

    sec = read_section(db, 's_risk', kb_id='kb_a')
    assert '技术迭代' in sec['content'] and sec['filename'] == '长鑫招股书.pdf'

    # 越权访问停用文档或其他知识库必须被拒绝
    assert 'error' in read_section(db, 's_off', kb_id='kb_a')
    assert 'error' in read_section(db, 's_other', kb_id='kb_a')
    assert 'error' in read_section(db, 's_risk', kb_id='kb_a', doc_ids=['d_other'])
