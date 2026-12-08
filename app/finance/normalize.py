"""金融数值、单位、期间与科目名称的归一化。"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import yaml

UNIT_FACTORS = {
    '元': 1, '人民币元': 1, '千元': 1e3, '万元': 1e4, '人民币万元': 1e4, '百万元': 1e6,
    '千万元': 1e7, '亿元': 1e8, '人民币亿元': 1e8, '万': 1e4, '亿': 1e8,
}
CURRENCY_UNITS = set(UNIT_FACTORS)
_FULLWIDTH = str.maketrans('０１２３４５６７８９，．－（）％／：', '0123456789,.-()%/:')
_NUM_RE = re.compile(r'^[(（]?\s*[-−–+]?\s*\d[\d,]*(?:\.\d+)?\s*[)）]?$')
UNIT_RE = re.compile(r'单位\s*[:：]\s*(?:人民币|RMB)?\s*(元|千元|万元|百万元|千万元|亿元|%)')
_CJK = r'\u4e00-\u9fff'


@dataclass
class Number:
    value: float
    percent: bool = False
    suffix: str = ''          # 数字后紧跟的单位，例如 “亿元”


def to_halfwidth(text):
    return (text or '').translate(_FULLWIDTH)


def parse_number(text):
    """解析表格/正文中的数值。括号或负号表示负数，“-”“—”“/”等空值返回 None。"""
    if text is None:
        return None
    s = to_halfwidth(str(text)).strip().replace(' ', '').replace('\u3000', '')
    if not s or s in {'-', '—', '–', '--', '——', '/', 'N/A', 'n/a', '不适用', '无'}:
        return None
    percent = s.endswith('%')
    suffix = ''
    if percent:
        s = s[:-1]
    else:
        m = re.search(r'(亿元|万元|千元|百万元|元|亿|万)$', s)
        if m:
            suffix = m.group(1)
            s = s[:m.start()]
    if not _NUM_RE.match(s):
        return None
    negative = s.startswith(('(', '（')) or '-' in s[:2] or '−' in s[:2] or '–' in s[:2]
    digits = re.sub(r'[^\d.]', '', s)
    if not digits or digits.count('.') > 1:
        return None
    value = float(digits)
    return Number(-value if negative else value, percent, suffix)


def is_numeric(text):
    return parse_number(text) is not None


def detect_unit(text):
    """从“单位：万元”“（单位：人民币元）”“金额（万元）”等文字中识别金额单位。"""
    s = to_halfwidth(text or '')
    m = UNIT_RE.search(s)
    if m:
        return m.group(1)
    m = re.search(r'[(（]\s*(?:单位[:：])?\s*(?:人民币)?\s*(元|千元|万元|百万元|亿元|%)\s*[)）]', s)
    return m.group(1) if m else None


def to_standard(value, unit):
    """金额换算为“元”，其余单位原样返回。"""
    if value is None:
        return None
    factor = UNIT_FACTORS.get(unit or '')
    return value * factor if factor else value


def format_amount(value_yuan):
    if value_yuan is None:
        return ''
    v = abs(value_yuan)
    if v >= 1e8:
        return f'{value_yuan / 1e8:,.2f}亿元'
    if v >= 1e4:
        return f'{value_yuan / 1e4:,.2f}万元'
    return f'{value_yuan:,.2f}元'


def format_value(value, unit):
    if value is None:
        return ''
    if unit in CURRENCY_UNITS:
        return format_amount(to_standard(value, unit))
    if unit == '%':
        return f'{value:.2f}%'
    text = f'{value:,.4f}'.rstrip('0').rstrip('.')
    return f'{text}{unit or ""}'


# ---- 期间 ----
_YEAR_RE = re.compile(r'((?:19|20)\d{2})\s*(?:年|-|/|\.|$|\s)')
_CHANGE_RE = re.compile(r'增减|变动|同比|增长率|增幅|变化|比上年|较上年|较年初|比年初')


_REPORT_KIND = {'年度': 'annual', '半年度': 'H1', '第一季度': 'Q1', '第三季度': 'Q3'}
_END_LABEL = {'annual': '末', 'H1': '6月末', 'Q1': '3月末', 'Q3': '9月末'}
_FLOW_LABEL = {'annual': '', 'H1': '上半年', 'Q1': '第一季度', 'Q3': '第三季度', '9M': '1-9月'}
_BALANCE_RE = re.compile(r'(?<!至)(?<!至报告)(?<!至本报告)(?:期末|年末|期初|年初)(?!至)')


def _flow_period(year, kind):
    return {'label': f'{year}年{_FLOW_LABEL[kind]}', 'year': year, 'kind': kind}


def _relative_period(h, report_year, report_period):
    """“本报告期”“上年同期”“期末余额”等相对表头：按报告年度和报告期（年报/半年报/季报）换算。"""
    kind = _REPORT_KIND.get(report_period or '', 'annual')
    if re.search(r'年初至(?:本?报告期末|今)|本年累计', h):
        year = report_year - 1 if '上年' in h else report_year
        return _flow_period(year, '9M' if kind == 'Q3' else kind)
    flow = None
    if re.search(r'上年同期|上期|上年度|上年(?!末|度末)', h):
        flow = _flow_period(report_year - 1, kind)
    elif re.search(r'本报告期|本期|本年|本年度', h):
        flow = _flow_period(report_year, kind)
    end = None
    if re.search(r'上年度?末|期初|年初', h) and not re.search(r'年初至', h):
        end = {'label': f'{report_year - 1}年末', 'year': report_year - 1, 'kind': 'end'}
    elif _BALANCE_RE.search(h) or re.search(r'本报告期末|本期末', h):
        end = {'label': f'{report_year}年{_END_LABEL[kind]}', 'year': report_year, 'kind': 'end'}
    if end and flow and '发生额' in h:
        # 附注表常见“期末余额/本期发生额”合并表头：资产负债类科目取余额，损益类科目取发生额
        return dict(end, flow=flow)
    return end or flow


def parse_period(header, report_year=None, report_period=None):
    """把表头识别为期间：返回 {label, year, kind}；kind: annual/H1/Q1/Q3/9M/end/change。

    report_period 为文档的报告期（年度/半年度/第一季度/第三季度），用于换算“本报告期”“上年同期”等相对表头。"""
    h = re.sub(r'\s+', '', to_halfwidth(header or ''))
    if not h:
        return None
    if _CHANGE_RE.search(h):
        unit = '百分点' if '百分点' in h else '%'
        span = _FLOW_LABEL.get(_REPORT_KIND.get(report_period or '', 'annual'), '')
        return {'label': f'{report_year}年{span}同比' if report_year else '同比', 'year': report_year,
                'kind': 'change', 'unit': unit}
    m = _YEAR_RE.search(h + ' ')
    year = int(m.group(1)) if m else None
    if year is None:
        return _relative_period(h, report_year, report_period) if report_year else None
    if len(h) > 24:
        return None
    if re.search(r'1-6月|1—6月|1～6月|半年|上半年|6月30日|-06-30', h):
        kind = 'end' if re.search(r'6月30日|-06-30', h) else 'H1'
        return {'label': f'{year}年{"6月末" if kind == "end" else "上半年"}', 'year': year, 'kind': kind}
    if re.search(r'1-9月|1—9月|前三季度|9月30日', h):
        return {'label': f'{year}年1-9月', 'year': year, 'kind': '9M'}
    for no, (cn, months) in enumerate((('一', '1-3月'), ('二', '4-6月'), ('三', '7-9月'), ('四', '10-12月')), 1):
        if re.search(rf'第{cn}季度|{cn}季度|Q{no}|{months}', h):
            return {'label': f'{year}年第{cn}季度', 'year': year, 'kind': f'Q{no}'}
    if re.search(r'3月31日|-03-31', h):
        return {'label': f'{year}年3月末', 'year': year, 'kind': 'end'}
    if re.search(r'12月31日|-12-31|年末|末$', h):
        return {'label': f'{year}年末', 'year': year, 'kind': 'end'}
    return {'label': f'{year}年', 'year': year, 'kind': 'annual'}


# ---- 科目 ----
@lru_cache(maxsize=1)
def metric_aliases():
    data = yaml.safe_load((Path(__file__).parent / 'metrics.yaml').read_text(encoding='utf-8'))
    alias_to_canonical = {}
    for canonical, info in data.items():
        aliases = [canonical] + list((info or {}).get('aliases') or [])
        for alias in aliases:
            alias_to_canonical[clean_metric_name(alias)] = canonical
    return alias_to_canonical, data


def clean_metric_name(name):
    s = to_halfwidth(name or '')
    s = re.sub(r'\s+', '', s)
    s = re.sub(r'^(?:其中|加|减|注)[:：]', '', s)
    s = re.sub(r'^(?:[一二三四五六七八九十]+[、.]|\d+[、.](?!\d)|[(（][一二三四五六七八九十\d]+[)）])', '', s)
    s = re.sub(r'[(（](?:元|万元|亿元|千元|百万元|%|元/股|人民币元|万股|股)[)）]$', '', s)
    s = re.sub(r'[*＊※△▲]+', '', s)
    return s.strip(':：')


def canonical_metric(name):
    aliases, _ = metric_aliases()
    cleaned = clean_metric_name(name)
    if cleaned in aliases:
        return aliases[cleaned]
    return None


def metric_unit_hint(name):
    """科目自带的单位：比率类为 %，每股类为 元/股。"""
    _, data = metric_aliases()
    canonical = canonical_metric(name)
    if canonical and (data.get(canonical) or {}).get('unit'):
        return data[canonical]['unit']
    s = to_halfwidth(name or '')
    if re.search(r'[(（]倍[)）]', s):
        return '倍'
    if '%' in s or re.search(r'(?:率|比例|占比)(?:[(（].*[)）])?$', s):
        return '%'
    if '每股' in s:
        return '元/股'
    return None


def find_metrics_in_text(text):
    """在问题中查找出现的指标（最长匹配优先），返回规范名列表。"""
    aliases, _ = metric_aliases()
    s = clean_metric_name(text)
    found = []
    for alias in sorted(aliases, key=len, reverse=True):
        if len(alias) >= 2 and alias in s:
            canonical = aliases[alias]
            if canonical not in found:
                found.append(canonical)
            s = s.replace(alias, '|')
    return found


def has_cjk(text):
    return bool(re.search(f'[{_CJK}]', text or ''))
