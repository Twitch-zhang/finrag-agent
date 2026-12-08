"""引用出处相关：横版页眉页脚、勾选标记、跨页续段、上下文定位、半年报期间与被投资主体。"""
import json

from app.finance.facts import extract_facts
from app.finance.normalize import parse_period
from app.index.chunker import substantive
from app.ingest.pdf_parser import _clean_markers, _continues, _drop_headers_footers
from app.ingest.tables import build_table
from app.models import Block
from app.rag.retriever import _context_locs

LANDSCAPE = [(842, 595)] * 4


def _text(page, y0, y1, text, **kw):
    return {'kind': 'text', 'page': page, 'bbox': [50, y0, 790, y1], 'text': text, **kw}


def test_landscape_footer_dropped():
    # 横版页面页脚位于 y≈548，按 8.5% 算判定带只有 50pt，会漏掉
    els = []
    for p in range(1, 5):
        els.append(_text(p, 30, 42, '2025年半年度报告'))
        els.append(_text(p, 200, 220, f'第{p}页正文内容，营业收入同比下降。'))
        els.append(_text(p, 540, 552, f'{p} / 143'))
        els.append(_text(p, 525, 537, '公司负责人：周治平 主管会计工作负责人：刘涛 会计机构负责人：刘涛'))
    kept = _drop_headers_footers(els, LANDSCAPE)
    assert [e['text'] for e in kept] == [f'第{p}页正文内容，营业收入同比下降。' for p in range(1, 5)]


def test_applicable_markers():
    els = _clean_markers([_text(1, 100, 110, '√适用□不适用'), _text(1, 120, 130, '□适用√不适用'),
                          _text(1, 140, 150, '(3).重要联营企业的主要财务信息 □适用√不适用')])
    assert [e['text'] for e in els] == ['不适用', '(3).重要联营企业的主要财务信息 不适用']
    assert all(e.get('_closed') for e in els)
    assert not substantive('不适用') and not substantive('其他说明：□适用√不适用'.replace('□适用√不适用', '不适用'))
    assert substantive('营业收入50.31亿元')


def test_cross_page_continuation_needs_bottom_to_top():
    prev = _text(1, 200, 220, '公司本期营业收入下降的主要原因是', spans=[{'page': 1, 'bbox': [50, 200, 790, 220]}])
    top = _text(2, 90, 110, '轻型商用车销量减少。')
    assert not _continues(prev, top, LANDSCAPE, 10.5)       # 上一段在页面中部就结束了
    prev['spans'][-1]['bbox'] = [50, 480, 790, 500]
    assert _continues(prev, top, LANDSCAPE, 10.5)
    assert not _continues(prev, _text(2, 300, 320, '轻型商用车销量减少。'), LANDSCAPE, 10.5)


def test_context_locs_cover_parent_window():
    a = {'page': 9, 'bbox': [1, 1, 2, 2]}
    b = {'page': 9, 'bbox': [1, 3, 2, 4]}
    c = {'page': 10, 'bbox': [1, 5, 2, 6]}
    parent = {'blocks_json': json.dumps([[0, 10, [a]], [11, 30, [b]], [31, 50, [c]]])}
    assert _context_locs(parent, 0, 25, [b]) == [a]
    assert _context_locs(parent, 12, 60, [b]) == [c]


def test_relative_periods_follow_report_period():
    assert parse_period('本报告期（1－6月）', 2025, '半年度')['label'] == '2025年上半年'
    assert parse_period('上年同期', 2025, '半年度')['label'] == '2024年上半年'
    assert parse_period('本报告期末', 2025, '半年度')['label'] == '2025年6月末'
    assert parse_period('上年度末', 2025, '半年度')['label'] == '2024年末'
    assert parse_period('年初至报告期末', 2025, '第三季度')['label'] == '2025年1-9月'
    assert parse_period('本报告期比上年同期增减(%)', 2025, '半年度')['label'] == '2025年上半年同比'
    assert parse_period('期末余额', 2025, '年度')['label'] == '2025年末'
    assert parse_period('上年同期', 2025)['label'] == '2024年'


def _facts(headers, rows, caption='', meta=None):
    data = build_table([headers] + rows, caption)
    meta = meta or {'report_year': 2025, 'report_period': '半年度', 'unit': '元', 'company': '东风汽车股份有限公司'}
    return extract_facts(Block('table', '', 5, data=data), meta)


def test_semiannual_main_data():
    facts = _facts(['主要会计数据', '本报告期（1－6月）', '上年同期', '本报告期比上年同期增减(%)'],
                   [['营业收入', '5,030,980,253.51', '5,797,586,596.52', '-13.22']], '(一) 主要会计数据')
    got = {f['period']: f for f in facts}
    assert set(got) == {'2025年上半年', '2024年上半年', '2025年上半年同比变动'}
    assert got['2025年上半年']['period_kind'] == 'H1'
    assert got['2025年上半年']['company'] == '东风汽车股份有限公司'


def test_joint_venture_table_not_attributed_to_company():
    facts = _facts(['', '期末余额/本期发生额/东风康明斯发动机有限公司', '期初余额/上期发生额/东风康明斯发动机有限公司'],
                   [['资产合计', '8,682,128,876.08', '7,921,287,496.32'],
                    ['营业收入', '5,318,615,585.07', '5,539,328,214.54']], '(2).重要合营企业的主要财务信息')
    got = {(f['metric'], f['period']): f for f in facts}
    assert {f['company'] for f in facts} == {'东风康明斯发动机有限公司'}
    assert ('营业收入', '2025年上半年') in got and ('营业收入', '2024年上半年') in got
    assert ('资产合计', '2025年6月末') in got and ('资产合计', '2024年末') in got
    unnamed = _facts(['', '期末余额/本期发生额'], [['净利润', '1,000.00']], '(4).不重要的合营企业和联营企业的汇总财务信息')
    assert unnamed[0]['company'] == '（合营企业）'
