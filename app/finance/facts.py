"""从表格中抽取“指标—期间—数值”事实，供数值类问题精确查询。

支持三种常见版式：
  1. 期间在表头（主要会计数据、资产负债表）；表体中途出现的“2025年末”等行会切换期间
  2. 期间在首列、指标在表头（分红情况等）
  3. 分部/分产品表：行为分部、列为指标，期间取报告年度
  4. 主体对比表（可比公司估值等）：行为公司、列为指标，期间取表头年份或报告年度
"""
import re

from app.finance.normalize import (
    CURRENCY_UNITS, canonical_metric, clean_metric_name, detect_unit, is_numeric,
    metric_unit_hint, parse_number, parse_period, to_standard,
)

_SKIP_ROW = re.compile(r'^(?:项目|科目|序号|注释|附注|指标|名称)$')
_CHANGE = re.compile(r'增减|变动|同比|增长率|增幅|比上年|较上年')
_ENTITY_HEADER = re.compile(r'^(?:公司|公司名称|公司简称|证券简称|股票简称|简称|证券名称|股票名称|发行人|可比公司|名称)$')
_ID_HEADER = re.compile(r'代码|编号|序号|上市日期|日期')
_YEAR_PREFIX = re.compile(r'(?:19|20)\d{2}\s*(?:年度?|E|A)?')
_ENTITY_NAME = re.compile(r'^[\u4e00-\u9fa5A-Za-z()（）·]{2,40}(?:股份有限公司|有限责任公司|有限公司|集团|合伙企业(?:[(（]有限合伙[)）])?)$')
_INVESTEE = re.compile(r'(合营企业|联营企业|子公司)')
# 损益/现金流类科目取“发生额”，其余（资产、负债、权益）取“余额”
_FLOW_ROW = re.compile(r'收入|成本|费用|利润|损益|收益|亏损|现金流|股利|税金|所得税')
# 多级表头中的派生二级列（如“2025年度/占比”“2025年度/单价”），避免与同年份“金额”列同名混杂
_SUB_QUALIFIER = re.compile(r'^(占比|比例|比重|毛利率|单价|平均单价|销售单价|采购单价|销量|销售量|产量|数量|均价|份额)(?:[(（].*[)）])?$')
_SUB_PCT = {'占比', '比例', '比重', '毛利率', '份额'}
_CURRENCY_PATTERNS = (
    ('USD', re.compile(r'美元|美金|USD|US\$', re.I)),
    ('HKD', re.compile(r'港元|港币|HKD|HK\$', re.I)),
    ('EUR', re.compile(r'欧元|EUR', re.I)),
    ('JPY', re.compile(r'日元|JPY', re.I)),
)


def _detect_scope(block):
    """识别财务表格口径：consolidated（合并报表）/ parent（母公司报表）/ 空。"""
    text = f'{(block.data or {}).get("caption") or ""} {" ".join(block.section_path or ())}'
    if '母公司' in text and '合并' not in text:
        return 'parent'
    if '合并' in text:
        return 'consolidated'
    return ''


def _detect_currency(block, unit=''):
    """识别币种：默认金额单位为 CNY，检测到外币标记时返回对应币种代码。"""
    data = block.data or {}
    text = f'{data.get("caption") or ""} {data.get("unit") or ""} {" ".join(data.get("headers") or [])} {unit or ""}'
    for code, pat in _CURRENCY_PATTERNS:
        if pat.search(text):
            return code
    return 'CNY' if unit in CURRENCY_UNITS else ''


def _period(header, meta):
    return parse_period(header, meta.get('report_year'), meta.get('report_period'))


def _default_period(meta):
    """无法从表头读出期间时，按文档报告期给出（半年报为上半年，而不是全年）。"""
    year = meta.get('report_year')
    return parse_period('本报告期', year, meta.get('report_period')) if year else None


def _investee(block, meta):
    """附注中合营/联营企业、子公司的财务信息表，数据主体不是本公司。"""
    caption = block.data.get('caption') or ''
    if not re.search(r'财务信息|主要财务', caption):
        return None
    m = _INVESTEE.search(caption)
    return m.group(1) if m else None


def _period_columns(cells, meta, investee=None):
    cols = {}
    for c, header in enumerate(cells):
        if c == 0:
            continue
        period = _period(header, meta)
        if period:
            segs = [seg.strip() for seg in re.split(r'[/|｜]', header or '') if seg.strip()]
            entity = next((p for p in segs
                           if _ENTITY_NAME.match(re.sub(r'\s+', '', p)) and p != meta.get('company')), None)
            extra = {}
            if entity or investee:
                extra['entity'] = re.sub(r'\s+', '', entity) if entity else f'（{investee}）'
            if len(segs) >= 2 and period.get('kind') != 'change':
                tail = re.sub(r'\s+', '', segs[-1])
                m = _SUB_QUALIFIER.match(tail)
                if m:
                    q = m.group(1)
                    extra['qualifier'] = q
                    extra['qualifier_unit'] = '%' if q in _SUB_PCT else (metric_unit_hint(segs[-1]) or detect_unit(segs[-1]))
            if extra:
                period = dict(period, **extra)
            cols[c] = period
    return cols


def _row_name(row):
    name = clean_metric_name(row[0] if row else '')
    if not name or is_numeric(name) or _SKIP_ROW.match(name) or len(name) > 40:
        return None
    return name


def extract_facts(block, meta):
    data = block.data or {}
    headers = data.get('headers') or []
    rows = data.get('rows') or []
    if len(headers) < 2 or not rows:
        return []
    table_unit = data.get('unit') or meta.get('unit') or '元'
    if _ENTITY_HEADER.match(clean_metric_name(headers[0])):
        return _entity_facts(block, meta, headers, rows, table_unit)
    investee = _investee(block, meta)
    period_cols = _period_columns(headers, meta, investee)
    if any(p['kind'] != 'change' for p in period_cols.values()):
        return _period_header_facts(block, meta, rows, period_cols, table_unit, investee)
    if investee:
        meta = dict(meta, company=f'（{investee}）')
    facts = _transposed_facts(block, meta, headers, rows, table_unit)
    if facts:
        return facts
    return _segment_facts(block, meta, headers, rows, table_unit)


def _period_header_facts(block, meta, rows, period_cols, table_unit, investee=None):
    facts = []
    for row in rows:
        if not any(is_numeric(v) for v in row[1:]):
            inner = _period_columns(row, meta, investee)
            if len(inner) >= 2:
                period_cols = inner
            continue
        name = _row_name(row)
        if not name:
            continue
        row_unit = metric_unit_hint(row[0]) or detect_unit(row[0])
        for c, period in period_cols.items():
            if c >= len(row):
                continue
            num = parse_number(row[c])
            if num is None:
                continue
            if period.get('flow') and _FLOW_ROW.search(name):
                period = dict(period['flow'], entity=period.get('entity'))
            q = period.get('qualifier')
            if q:
                metric_name = f'{name}{q}'
                raw_name = f'{name}｜{q}'
                col_unit = period.get('qualifier_unit') or row_unit
                # 占比/数量等二级列不继承整表的金额单位（如“万元”）
                eff_table_unit = '' if q in _SUB_PCT or col_unit else table_unit
            else:
                metric_name, raw_name, col_unit, eff_table_unit = name, name, row_unit, table_unit
            facts.append(_fact(block, meta, metric_name, raw_name, period, num, col_unit, eff_table_unit, row[c]))
    return facts


def _transposed_facts(block, meta, headers, rows, table_unit):
    """期间在第一列、指标在表头的表格。"""
    facts = []
    for row in rows:
        period = _period(row[0] if row else '', meta)
        if not period or period['kind'] == 'change':
            continue
        for c in range(1, min(len(headers), len(row))):
            name = clean_metric_name(headers[c].split('/')[-1])
            num = parse_number(row[c])
            if not name or num is None:
                continue
            unit = metric_unit_hint(headers[c]) or detect_unit(headers[c])
            facts.append(_fact(block, meta, name, name, period, num, unit, table_unit, row[c]))
    return facts


def _segment_facts(block, meta, headers, rows, table_unit):
    """行为分部（产品/地区/客户），列为指标；期间取文档报告期。"""
    year = meta.get('report_year')
    base = _default_period(meta)
    if not base:
        return []
    facts = []
    for row in rows:
        segment = clean_metric_name(row[0] if row else '')
        if not segment or is_numeric(segment) or len(segment) > 30:
            continue
        for c in range(1, min(len(headers), len(row))):
            num = parse_number(row[c])
            if num is None:
                continue
            header = headers[c].split('/')[-1]
            metric_name = clean_metric_name(header)
            if _CHANGE.search(header):
                period = {'label': f'{year}年同比', 'year': year, 'kind': 'change',
                          'unit': '百分点' if '百分点' in header else '%'}
                metric_name = clean_metric_name(_CHANGE.split(header)[0].rstrip('比较')) or metric_name
            else:
                period = base
            unit = metric_unit_hint(header) or detect_unit(header)
            facts.append(_fact(block, meta, metric_name, f'{segment}｜{header}', period, num, unit,
                               table_unit, row[c]))
    return facts


def _entity_facts(block, meta, headers, rows, table_unit):
    """首列为公司（主体）的对比表：每行一家公司，每列一个指标。"""
    facts = []
    for row in rows:
        company = clean_metric_name(row[0] if row else '')
        if not company or is_numeric(company) or len(company) > 30:
            continue
        entity_meta = dict(meta, company=company)
        for c in range(1, min(len(headers), len(row))):
            header = headers[c].split('/')[-1]
            if _ID_HEADER.search(header):
                continue
            num = parse_number(row[c])
            if num is None:
                continue
            period = _period(header, meta)
            if not period or period['kind'] == 'change':
                period = _default_period(meta)
                if not period:
                    continue
            name = clean_metric_name(re.sub(r'[(（][^)）]*[)）]', '', _YEAR_PREFIX.sub('', header, count=1)))
            if not name:
                continue
            unit = metric_unit_hint(header) or detect_unit(header) or metric_unit_hint(name)
            facts.append(_fact(block, entity_meta, name, f'{company}｜{header}', period, num, unit, table_unit, row[c]))
    return facts


def _fact(block, meta, name, raw_name, period, num, row_unit, table_unit, raw):
    if period['kind'] == 'change':
        unit = period.get('unit', '%')
    elif num.percent:
        unit = '%'
    elif num.suffix:
        unit = num.suffix if num.suffix in CURRENCY_UNITS else table_unit
    else:
        unit = row_unit or table_unit
    value = num.value
    value_std = to_standard(value, unit) if unit in CURRENCY_UNITS else value
    scope = _detect_scope(block)
    currency = _detect_currency(block, unit)
    return {
        'doc_id': block.data.get('doc_id', ''),
        'company': period.get('entity') or meta.get('company', ''),
        'metric': canonical_metric(name) or name,
        'metric_raw': raw_name,
        'period': period['label'] if period['kind'] != 'change' else f"{period['label']}变动",
        'year': period.get('year'),
        'period_kind': period['kind'],
        'value': value,
        'unit': '元' if unit in CURRENCY_UNITS else unit,
        'value_std': value_std,
        'raw': f'{raw}（{unit}）' if unit else str(raw),
        'page': block.page,
        'block_id': block.id,
        'caption': block.data.get('caption', ''),
        'scope': scope,
        'currency': currency,
    }
