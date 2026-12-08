"""多公司问题的均衡：指标事实表和检索切片都要覆盖每家所问公司，不能被资料多的公司挤掉。"""
import copy
from types import SimpleNamespace

from app.db import Database
from app.rag.query import QueryPlan
from app.rag.retriever import Hit, Retriever
from app.settings import DEFAULT_CONFIG

HUADIAN, HUAYOU, CXMT = '华电新能源集团股份有限公司', '浙江华友钴业股份有限公司', '长江存储控股股份有限公司'
SUBSIDIARIES = ['华友衢州', '华友香港', '华越公司', '印尼华飞', '广西华友新材料', '（联营企业）']


def _retriever(tmp_path):
    db = Database(tmp_path / 'finrag.sqlite3')
    for doc_id, company, short in (('d_hd', HUADIAN, '华电新能'), ('d_hy', HUAYOU, '华友钴业'), ('d_cx', CXMT, '长江存储')):
        db.execute("INSERT INTO documents(id, kb_id, filename, status, company, short_name) VALUES(?,?,?,'done',?,?)",
                   (doc_id, 'kb', f'{short}.pdf', company, short))
    facts = []

    def add(doc_id, company, n, kind='annual'):
        for i in range(n):
            facts.append({'doc_id': doc_id, 'company': company, 'metric': '营业收入', 'metric_raw': f'营业收入{i}',
                          'period': f'2025年-{kind}-{i}', 'year': 2025, 'period_kind': kind, 'value': 100 + i,
                          'unit': '万元', 'value_std': (100 + i) * 1e4})
    # 华电按名称排在最前且行数最多（季度、分部），过去会占满 40 条名额
    add('d_hd', HUADIAN, 20)
    add('d_hd', HUADIAN, 20, 'Q1')
    add('d_hy', HUAYOU, 8)
    add('d_hy', '华友钴业', 2)          # 表内用简称，仍属文档主体
    for name in SUBSIDIARIES:
        add('d_hy', name, 2)
    add('d_cx', CXMT, 3)
    db.insert_many('facts', facts)
    ctx = SimpleNamespace(db=db, s=SimpleNamespace(config=copy.deepcopy(DEFAULT_CONFIG)))
    return Retriever(ctx)


def _plan(question, companies=()):
    return QueryPlan(question, question, companies=list(companies), years=[2025], metrics=['营业收入'])


def _companies(rows):
    return [r['doc_company'] if r['company'] in ('', '华友钴业') else r['company'] for r in rows]


def test_facts_cover_every_requested_company(tmp_path):
    retriever = _retriever(tmp_path)
    rows = retriever.lookup_facts(_plan('各公司2025年营业收入对比', [HUADIAN, HUAYOU, CXMT]))
    got = _companies(rows)
    assert len(rows) == 40 and set(got) == {HUADIAN, HUAYOU, CXMT}
    assert got.count(CXMT) == 3 and got.count(HUAYOU) == 10
    # 同一公司的行连在一起，按提问顺序排列；年度口径排在季度前面
    assert got == sorted(got, key=[HUADIAN, HUAYOU, CXMT].index)
    huadian = [r['period_kind'] for r in rows if r['company'] == HUADIAN]
    assert huadian == sorted(huadian, key=lambda k: k != 'annual')


def test_facts_without_company_prefer_document_subjects(tmp_path):
    rows = _retriever(tmp_path).lookup_facts(_plan('2025年营业收入是多少'))
    got = set(_companies(rows))
    assert {HUADIAN, HUAYOU, CXMT} <= got
    assert not got & set(SUBSIDIARIES)      # 主体数据已占满名额时，子公司、联营企业不混进来


def test_facts_single_company(tmp_path):
    rows = _retriever(tmp_path).lookup_facts(_plan('长江存储2025年营业收入', [CXMT]))
    assert _companies(rows) == [CXMT] * 3


def _hits(prefix, doc_id, n, top):
    return [Hit({'id': f'{prefix}{i}', 'doc_id': doc_id, 'parent_id': f'{prefix}p{i}'}, 0, rerank=top - i / 100)
            for i in range(n)]


def test_select_reserves_quota_per_company(tmp_path):
    retriever = _retriever(tmp_path)
    retriever.cfg['final_top_k'] = 4
    hits = _hits('a', 'd_hd', 8, 0.9) + _hits('b', 'd_cx', 2, 0.2)
    assert [h.chunk['id'] for h in retriever._select(hits, {})] == ['a0', 'a1', 'a2', 'a3']
    picked = retriever._select(hits, {HUADIAN: {'d_hd'}, CXMT: {'d_cx'}})
    # 每家公司保底名额，并轮流排在前面（上下文预算按顺序分配）
    assert [h.chunk['id'] for h in picked] == ['a0', 'b0', 'a1', 'b1']
    # 某家公司没有合格切片时，空出的名额按分数补给其他公司
    picked = retriever._select(hits[:8], {HUADIAN: {'d_hd'}, CXMT: {'d_cx'}})
    assert [h.chunk['id'] for h in picked] == ['a0', 'a1', 'a2', 'a3']
