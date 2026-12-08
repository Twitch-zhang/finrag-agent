from app.finance.facts import extract_facts
from app.finance.metadata import detect_metadata
from app.ingest.tables import build_table
from app.models import Block


def _facts(headers, rows, meta=None, unit=None):
    data = build_table([headers] + rows, unit=unit)
    return extract_facts(Block('table', '', 3, data=data), meta or {'report_year': 2025, 'unit': '元'})


def test_period_header_table():
    facts = _facts(['主要会计数据', '2025年', '2024年', '本期比上年同期增减(%)'],
                   [['营业收入', '3,856,742,315.62', '3,120,456,789.10', '23.60']])
    by_period = {f['period']: f for f in facts}
    assert by_period['2025年']['metric'] == '营业收入'
    assert by_period['2025年']['value_std'] == 3856742315.62
    assert by_period['2024年']['year'] == 2024
    assert by_period['2025年同比变动']['unit'] == '%'


def test_unit_from_table_caption():
    facts = _facts(['项目', '2025年'], [['营业收入', '385,674.23']], unit='万元')
    assert facts[0]['value_std'] == 3856742300


def test_transposed_table():
    facts = _facts(['分红年度', '每10股派息数（元）', '现金分红金额（万元）', '占归母净利润比例(%)'],
                   [['2025年', '3.80', '15,200.00', '29.67'], ['2024年', '3.00', '12,000.00', '29.91']])
    got = {(f['metric'], f['year']): f for f in facts}
    assert got[('现金分红金额', 2024)]['value_std'] == 120000000
    assert got[('现金分红比例', 2025)]['unit'] == '%'


def test_entity_table():
    facts = _facts(['公司简称', '证券代码', '2025年营业收入（亿元）', '市盈率PE（倍）'],
                   [['中科睿控', '688123', '52.31', '41.2']])
    got = {f['metric']: f for f in facts}
    assert set(got) == {'营业收入', '市盈率'}
    assert got['营业收入']['company'] == '中科睿控'
    assert got['营业收入']['value_std'] == 5231000000
    assert got['市盈率']['unit'] == '倍'


def test_metadata_detection():
    blocks = [Block('heading', '华信智能科技股份有限公司', 1), Block('heading', '2025年年度报告', 1),
              Block('text', '证券代码：688888        证券简称：华信智能', 1)]
    meta = detect_metadata(blocks, '年报.pdf')
    assert meta['doc_type'] == 'annual_report'
    assert meta['company'] == '华信智能科技股份有限公司'
    assert (meta['stock_code'], meta['short_name'], meta['report_year']) == ('688888', '华信智能', 2025)
    brief = detect_metadata([Block('heading', '华信智能2025年第三季度经营简报', None)], '简报.docx')
    assert (brief['doc_type'], brief['report_period']) == ('briefing', '第三季度')
