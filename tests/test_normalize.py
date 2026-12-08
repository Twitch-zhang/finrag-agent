import pytest

from app.finance.normalize import (
    canonical_metric, detect_unit, find_metrics_in_text, format_value, parse_number, parse_period, to_standard,
)


@pytest.mark.parametrize('text, value, percent', [
    ('3,856,742,315.62', 3856742315.62, False),
    ('(1,234.50)', -1234.5, False),
    ('－2,345.67', -2345.67, False),
    ('23.60%', 23.6, True),
    ('１２３．４', 123.4, False),
])
def test_parse_number(text, value, percent):
    num = parse_number(text)
    assert num.value == pytest.approx(value)
    assert num.percent is percent


@pytest.mark.parametrize('text', ['-', '—', '不适用', '', None, '营业收入', '2025年'])
def test_parse_number_empty(text):
    assert parse_number(text) is None


def test_units():
    assert detect_unit('单位：万元  币种：人民币') == '万元'
    assert detect_unit('金额（人民币亿元）') == '亿元'
    assert to_standard(385674.23, '万元') == pytest.approx(3856742300)
    assert format_value(3856742315.62, '元') == '38.57亿元'
    assert format_value(15.23, '%') == '15.23%'


@pytest.mark.parametrize('header, label, kind', [
    ('2025年', '2025年', 'annual'),
    ('2025年12月31日', '2025年末', 'end'),
    ('2025年1-9月', '2025年1-9月', '9M'),
    ('2025年第三季度', '2025年第三季度', 'Q3'),
    ('2025年半年度', '2025年上半年', 'H1'),
    ('本期比上年同期增减(%)', '2025年同比', 'change'),
    ('上年同期', '2024年', 'annual'),
])
def test_parse_period(header, label, kind):
    p = parse_period(header, 2025)
    assert (p['label'], p['kind']) == (label, kind)


def test_metric_aliases():
    assert canonical_metric('归属于上市公司股东的净利润') == '归母净利润'
    assert canonical_metric('（一）营业总收入') == '营业收入'
    assert canonical_metric('市盈率PE') == '市盈率'
    assert find_metrics_in_text('2025年归母净利润和经营活动产生的现金流量净额') == ['经营活动现金流量净额', '归母净利润']
