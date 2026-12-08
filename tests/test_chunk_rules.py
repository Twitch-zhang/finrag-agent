"""切片规则：几种切法、底稿类型识别、规则存储与版本、页面接口（试切、修改、恢复、按新规则重建）。"""
import time

import pytest

from app.db import Database
from app.finance.metadata import detect_metadata
from app.index.chunk_rules import FALLBACK, RuleError, RuleStore
from app.index.chunker import build_chunks
from app.models import Block
from app.settings import DEFAULT_CONFIG

BASE = dict(DEFAULT_CONFIG['chunk'], table_summary=False)
DOC = {'id': 'd1', 'filename': '样例.docx', 'doc_type': 'other'}


def _blocks(items):
    out, path = [], []
    for i, (kind, text) in enumerate(items):
        if kind == 'heading':
            path = [text]
        b = Block(kind, text, section_path=list(path), level=1 if kind == 'heading' else 0)
        b.id, b.seq = f'd1_b{i:05d}', i
        out.append(b)
    return out


def _texts(blocks, **cfg):
    return [c['content'] for c in build_chunks(DOC, blocks, dict(BASE, **cfg))[1] if c['chunk_type'] == 'text']


def test_qa_keeps_question_with_answer():
    long_answer = '答：' + '公司前五大客户均为长期合作的大型国有企业，合同期限三年并按季度结算。' * 30
    blocks = _blocks([
        ('heading', '访谈记录'),
        ('text', '问：公司前五大客户是谁？'),
        ('text', '答：主要为华东地区的电网公司。'),
        ('text', '问：是否存在关联交易？'),
        ('text', '答：不存在。'),
        ('text', '问题3：客户合同期限多长？'),
        ('text', long_answer),
    ])
    texts = _texts(blocks, strategy='qa')
    assert '问：公司前五大客户是谁？答：主要为华东地区的电网公司。' in texts
    assert '问：是否存在关联交易？答：不存在。' in texts
    pieces = [t for t in texts if '客户合同期限' in t]
    assert len(pieces) >= 2 and all(p.startswith('问题3：客户合同期限多长？') for p in pieces)
    assert '（续）' in pieces[1]


def test_article_strategy_recognizes_numbered_clauses():
    blocks = _blocks([
        ('heading', '第三章 付款'),
        ('text', '3.1 甲方应于合同签订后五个工作日内支付首期款。' + '首期款为合同总价的百分之三十。' * 8),
        ('text', '付款前乙方应开具合规发票。'),
        ('text', '3.2 尾款在项目验收合格后支付。' + '验收以双方签字的验收单为准。' * 8),
        ('text', '1.5亿元以上的追加采购另行签订补充协议。'),
    ])
    texts = _texts(blocks, strategy='article')
    first = next(t for t in texts if t.startswith('3.1'))
    assert '合规发票' in first and '3.2' not in first
    second = next(t for t in texts if t.startswith('3.2'))
    assert '1.5亿元' in second
    # 自动识别不会把数字编号当作条款（不足 3 条“第X条”），保持按字数切
    assert not any(t.startswith('3.2') for t in _texts(blocks))


def test_section_strategy_never_switches_to_articles():
    blocks = _blocks([('heading', '规则')] + [('text', f'第{n}条 ' + '具体要求说明。' * 80) for n in '一二三四'])
    auto = _texts(blocks)
    assert all(t.startswith('第') for t in auto)
    section = _texts(blocks, strategy='section')
    assert not all(t.startswith('第') for t in section)


def test_whole_strategy_short_doc_one_chunk_long_doc_falls_back():
    short = _blocks([('heading', '营业执照'), ('text', '名称：华信智能科技股份有限公司'), ('text', '注册资本：人民币壹亿元')])
    texts = _texts(short, strategy='whole', whole_max_chars=3000)
    assert len(texts) == 1 and '注册资本' in texts[0] and '营业执照' in texts[0]
    long = _blocks([('heading', '说明')] + [('text', '公司营业收入稳步增长。' * 40)] * 3)
    assert len(_texts(long, strategy='whole', whole_max_chars=500)) >= 2


def test_workpaper_types_only_from_title_zone():
    def meta(filename, *texts):
        return detect_metadata([Block('text', t) for t in texts], filename)['doc_type']

    assert meta('采购合同.pdf', '甲方：某某公司') == 'contract'
    assert meta('客户访谈记录.docx', '问：主营业务？') == 'interview'
    assert meta('关于签署合作协议的公告.pdf', '本公司董事会') == 'announcement'
    assert meta('华信智能2025年年度报告.pdf', '审计报告') == 'annual_report'
    # 正文后面才提到“合同”的普通材料不改判
    assert meta('情况说明.docx', '一、基本情况', '二、经营', '三、其他', '公司与客户签订了销售合同') == 'other'


def test_rule_store_versions_logs_and_restore(tmp_path):
    store = RuleStore(Database(tmp_path / 'r.db'), BASE)
    assert store.effective('regulation')['strategy'] == 'article'
    assert store.effective('annual_report')['doc_type'] == FALLBACK
    cfg, info = store.resolve('interview')
    assert cfg['strategy'] == 'qa' and info['rule'] == 'interview' and info['version'] == 1
    assert cfg['child_size'] == 600 and cfg['parent_size'] == 3000
    assert store.resolve('contract')[0]['child_size'] == 600
    assert store.resolve('bank_statement')[0]['table_row_max_rows'] == 2000

    with pytest.raises(RuleError, match='一半'):
        store.save('annual_report', 'section', {'child_size': 300, 'child_overlap': 200})
    with pytest.raises(RuleError, match='不使用'):
        store.save('annual_report', 'article', {'child_overlap': 50})
    with pytest.raises(RuleError, match='之间'):
        store.save('annual_report', 'section', {'child_size': 50})

    store.save('annual_report', 'section', {'child_size': 600}, note='年报小段放大')
    assert store.resolve('annual_report')[1]['version'] == 1
    store.save('annual_report', 'section', {'child_size': 800})
    assert store.resolve('annual_report')[0]['child_size'] == 800
    logs = store.logs()
    assert [lg['action'] for lg in logs[:2]] == ['update', 'create']
    store.restore(logs[1]['id'])
    rule = store.effective('annual_report')
    assert rule['params']['child_size'] == 600 and rule['version'] == 3

    store.save('annual_report', 'section', {'child_size': 800}, enabled=False)
    assert store.effective('annual_report')['doc_type'] == FALLBACK
    store.remove('annual_report')
    assert store.effective('annual_report')['doc_type'] == FALLBACK
    with pytest.raises(RuleError):
        store.remove(FALLBACK)


def _wait_done(client, doc_id, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        d = client.get(f'/api/documents/{doc_id}').json()
        if d['status'] in ('done', 'failed'):
            return d
        time.sleep(0.3)
    raise AssertionError('重新切片超时')


def test_rule_api_preview_save_rebuild(client, docs):
    data = client.get('/api/chunk-rules').json()
    assert {s['key'] for s in data['strategies']} == {'auto', 'section', 'article', 'qa', 'whole'}
    annual = next(t for t in data['types'] if t['doc_type'] == 'annual_report')
    assert annual['follows_fallback'] and annual['doc_count'] >= 1

    pdf = docs['华信智能_2025年年度报告.pdf']
    assert pdf['stats']['chunk_rule']['rule'] == FALLBACK
    res = client.post('/api/chunk-rules/preview',
                      json={'doc_id': pdf['id'], 'strategy': 'whole', 'params': {'whole_max_chars': 8000}}).json()
    assert res['current']['total'] == pdf['stats']['chunks'] and res['current']['text_count'] > 1
    assert res['preview']['text_count'] == 1
    assert res['preview']['by_type']['table'] == res['current']['by_type']['table']
    bad = client.post('/api/chunk-rules/preview', json={'doc_id': pdf['id'], 'strategy': 'nope', 'params': {}})
    assert bad.status_code == 400

    saved = client.put('/api/chunk-rules/annual_report',
                       json={'strategy': 'whole', 'params': {'whole_max_chars': 8000}, 'note': '测试'}).json()
    assert saved['version'] == 1
    annual = next(t for t in client.get('/api/chunk-rules').json()['types'] if t['doc_type'] == 'annual_report')
    assert not annual['follows_fallback'] and annual['stale_count'] == annual['doc_count']

    assert client.post('/api/chunk-rules/rebuild', json={'doc_type': 'annual_report'}).json()['queued'] >= 1
    d = _wait_done(client, pdf['id'])
    assert d['status'] == 'done'
    assert d['stats']['chunk_rule']['rule'] == 'annual_report' and d['stats']['chunks'] == res['preview']['total']
    assert d['stats']['blocks'] == pdf['stats']['blocks']
    annual = next(t for t in client.get('/api/chunk-rules').json()['types'] if t['doc_type'] == 'annual_report')
    assert annual['stale_count'] == 0

    logs = client.get('/api/chunk-rules/logs').json()['items']
    assert logs[0]['doc_type'] == 'annual_report' and logs[0]['note'] == '测试'
    assert client.delete('/api/chunk-rules/annual_report').json()['ok']
    assert client.delete(f'/api/chunk-rules/{FALLBACK}').status_code == 400
    assert client.post('/api/chunk-rules/rebuild', json={'doc_type': 'annual_report'}).json()['queued'] >= 1
    d = _wait_done(client, pdf['id'])
    assert d['stats']['chunk_rule']['rule'] == FALLBACK and d['stats']['chunks'] == pdf['stats']['chunks']


def test_reset_to_system_default(tmp_path):
    store = RuleStore(Database(tmp_path / 'r.db'), BASE)
    assert store.is_default('contract', store.effective('contract'))
    store.save('contract', 'section', {'child_size': 600})
    assert not store.is_default('contract', store.all()['contract'])
    rule = store.reset('contract')
    assert rule['strategy'] == 'article' and store.is_default('contract', rule) and store.logs()[0]['action'] == 'reset'
    # 没有内置规则的类型：恢复默认就是改回用通用规则
    store.save('annual_report', 'section', {'child_size': 600})
    assert store.reset('annual_report') is None and 'annual_report' not in store.all()
    assert store.is_default('annual_report', None)


def test_chunk_problem_flags():
    from app.chunk_rules_api import chunk_flags
    cfg = dict(BASE, strategy='section')
    text = lambda s: {'chunk_type': 'text', 'content': s}  # noqa: E731
    assert chunk_flags(text('营业收入稳步增长。' * 100), cfg) == ['long']
    assert chunk_flags(text('营业收入稳步增长。' * 100), dict(cfg, strategy='whole')) == []
    assert chunk_flags(text('不适用。'), cfg) == ['short']
    assert 'qa_split' in chunk_flags(text('答：主要客户为华东地区电网公司，合作已超过五年，每年签订框架协议。'), cfg)
    assert 'qa_split' in chunk_flags(text('问：公司主要客户有哪些？近三年变化情况如何，是否存在依赖？'), cfg)
    assert chunk_flags(text('问：公司主要客户有哪些？答：主要为华东地区电网公司，合作已超过五年。'), cfg) == []
    assert chunk_flags({'chunk_type': 'table', 'content': 'x'}, cfg) == []


def test_rule_api_reset_stale_and_compare(client, docs):
    data = client.get('/api/chunk-rules').json()
    assert data['fallback']['is_default'] and 'active_total' in data and data['flag_labels']['qa_split']
    contract = next(t for t in data['types'] if t['doc_type'] == 'contract')
    assert contract['is_default'] and contract['system_default']['strategy'] == 'article'

    pdf = docs['华信智能_2025年年度报告.pdf']
    res = client.post('/api/chunk-rules/preview', json={'doc_id': pdf['id'], 'strategy': 'whole',
                                                       'params': {'whole_max_chars': 8000}}).json()
    assert len(res['current_items']) == res['current']['total'] and set(res['preview']['flags']) == {'long', 'short', 'qa_split'}
    assert all('flags' in c for c in res['items'])

    client.put('/api/chunk-rules/annual_report', json={'strategy': 'whole', 'params': {'whole_max_chars': 8000}})
    stale = client.get('/api/chunk-rules/stale', params={'doc_type': 'annual_report'}).json()
    assert stale['total'] >= 1 and stale['items'][0]['filename'] == pdf['filename']
    assert stale['items'][0]['current']['version'] == 1 and not stale['items'][0]['active']
    annual = next(t for t in client.get('/api/chunk-rules').json()['types'] if t['doc_type'] == 'annual_report')
    assert not annual['is_default'] and annual['stale_count'] >= 1

    assert client.post('/api/chunk-rules/annual_report/reset').json()['rule'] is None
    annual = next(t for t in client.get('/api/chunk-rules').json()['types'] if t['doc_type'] == 'annual_report')
    assert annual['is_default'] and annual['follows_fallback'] and annual['stale_count'] == 0
    assert annual['log_count'] >= 2
    assert next(t for t in client.get('/api/chunk-rules').json()['types'] if t['doc_type'] == 'business_license')['log_count'] == 0
    assert client.post('/api/chunk-rules/nope/reset').status_code == 400


def test_qa_split_in_middle_of_answer():
    from app.chunk_rules_api import flag_all
    cfg = dict(BASE, strategy='section')
    text = lambda s: {'chunk_type': 'text', 'content': s}  # noqa: E731
    qa = [text('访谈时间：2026年10月12日，访谈对象为采购部负责人。'), text('问：合作多久了？答：双方自2019年开始合作，主要采购智能电表。'),
          text('如果出现质量问题，会按合同约定扣减质保金，过去五年没有发生过扣款。'),
          text('问：结算方式？答：按季度结算。问：是否继续合作？答：会继续合作。')]
    assert [('qa_split' in f) for f in flag_all(qa, cfg)] == [False, False, True, False]
    # 只偶尔出现一次“问：”的普通文件，不按问答体检查
    plain = [text('问：什么是净利润？答：扣除成本费用和税金后的利润。'), text('公司本年净利润同比增长百分之十二，主要来自新产品放量。')]
    assert all('qa_split' not in f for f in flag_all(plain, cfg))


def test_preview_doc_features():
    from app.chunk_rules_api import _doc_features
    report = _blocks([('heading', '一、主要财务数据'), ('text', '报告期内营业收入稳步增长。'),
                      ('table', '| 项目 | 金额 |\n|---|---|\n| 收入 | 100 |')])
    f = _doc_features(report)
    assert f['clause_hits'] == 0 and f['qa_hits'] == 0 and f['article_chapters'] == 0 and f['table_blocks'] == 1

    reg = _blocks([('heading', '第一章 总则'), ('text', '第一条 制定本办法。'), ('text', '第二条 适用范围。')])
    f2 = _doc_features(reg)
    assert f2['clause_hits'] == 2 and f2['article_chapters'] == 1

    qa = _blocks([('heading', '访谈'), ('text', '问：客户是谁？'), ('text', '答：电网。'), ('text', '问：金额多少？')])
    f3 = _doc_features(qa)
    assert f3['qa_hits'] == 2 and f3['clause_hits'] == 0


def test_flagged_items_include_chunks_beyond_preview_limit():
    from app.chunk_rules_api import PREVIEW_LIMIT, _flagged_items, _items
    chunks = [{'chunk_type': 'text', 'section_path': 's', 'content': '正常正文内容说明。' * 10,
               'page_start': 1, 'page_end': 1} for _ in range(PREVIEW_LIMIT + 50)]
    flags = [[] for _ in chunks]
    flags[PREVIEW_LIMIT + 10] = ['short']
    flags[PREVIEW_LIMIT + 40] = ['long']
    assert all(not x['flags'] for x in _items(chunks, flags))
    flagged = _flagged_items(chunks, flags)
    assert [x['seq'] for x in flagged] == [PREVIEW_LIMIT + 11, PREVIEW_LIMIT + 41]
    assert [x['flags'] for x in flagged] == [['short'], ['long']]


INTERVIEW_MD = '\n\n'.join(['# 客户访谈记录', '访谈对象：采购部负责人。'] + [
    f'问：第{i}个问题，合作情况怎么样？\n\n答：' + '双方合作稳定，按季度结算，没有逾期。' * 20 for i in range(1, 6)])


def test_upload_sample_preview(client):
    before = len(client.get('/api/documents').json()['items'])
    assert client.post('/api/chunk-rules/preview', json={'strategy': 'auto'}).status_code == 400
    assert client.get('/api/chunk-rules/samples/s_doesnotexist').status_code == 404
    assert client.post('/api/chunk-rules/samples', files={'file': ('a.exe', b'x')}).status_code == 400

    info = client.post('/api/chunk-rules/samples', files={'file': ('客户访谈记录.md', INTERVIEW_MD.encode())}).json()
    assert info['status'] == 'parsing' and info['id'].startswith('s_')
    deadline = time.monotonic() + 30
    while info['status'] == 'parsing' and time.monotonic() < deadline:
        time.sleep(0.2)
        info = client.get(f'/api/chunk-rules/samples/{info["id"]}').json()
    assert info['status'] == 'done' and info['meta']['doc_type'] == 'interview' and info['doc_type_label'] == '访谈问询'

    same = client.post('/api/chunk-rules/preview', json={'sample_id': info['id'], 'strategy': 'qa', 'params': {}}).json()
    assert same['doc']['sample'] and same['rule_now']['strategy'] == 'qa'
    assert same['current']['total'] == same['preview']['total'] and same['preview']['flags']['qa_split'] == 0
    other = client.post('/api/chunk-rules/preview', json={'sample_id': info['id'], 'strategy': 'section',
                                                          'params': {'child_size': 200}}).json()
    assert other['current']['total'] == same['current']['total'] and other['preview']['flags']['qa_split'] > 0
    # 只解析不入库
    assert len(client.get('/api/documents').json()['items']) == before
