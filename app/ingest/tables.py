"""表格清洗：合并单元格展开、表头识别、跨页续表合并与多格式输出。"""
import html
import re

from app.finance.normalize import CURRENCY_UNITS, detect_unit, is_numeric

_HEADERISH = re.compile(r'(?:19|20)\d{2}|本期|上期|期末|期初|金额|数值|内容|说明|情况|比例|占比|单位|名称|备注|数量|值$')
_JOIN_NO_SPACE = re.compile(r'[\u4e00-\u9fff\d,，、（）()％%.:：;；/\-]')


def clean_cell(value):
    if value is None:
        return None
    lines = [ln.strip() for ln in str(value).replace('\r', '\n').split('\n')]
    out = ''
    for ln in lines:
        if not ln:
            continue
        if out and not (_JOIN_NO_SPACE.match(out[-1]) or _JOIN_NO_SPACE.match(ln[0])):
            out += ' '
        out += ln
    return re.sub(r'[ \t\u3000]+', ' ', out).strip()


def _non_empty(row):
    return [c for c in row if c not in (None, '')]


def _numeric_ratio(row):
    cells = [c for c in row[1:] if c]
    return sum(is_numeric(c) for c in cells) / len(cells) if cells else 0.0


def detect_header_rows(rows):
    if len(rows) < 2:
        return 0
    ncol = max(len(r) for r in rows)
    n = 0
    for i, row in enumerate(rows[:3]):
        filled = len(_non_empty(row))
        if _numeric_ratio(row) >= 0.34:
            break
        if i > 0 and filled < max(2, ncol * 0.5):
            break
        n += 1
    if ncol == 2 and n and not _HEADERISH.search(rows[0][1] or ''):
        # 两列表多为“键-值”信息表（公司信息、发行概况），无表头
        return 0
    if n == len(rows) or (n and all(_numeric_ratio(r) < 0.34 for r in rows)):
        # 纯文字表：两列视为“键-值”表（无表头），多列只把首行当表头
        return 0 if ncol == 2 else 1
    return n


def build_table(raw_rows, caption='', unit=None):
    rows = [[clean_cell(c) for c in r] for r in raw_rows if r]
    if not rows:
        return None
    ncol = max(len(r) for r in rows)
    rows = [r + [None] * (ncol - len(r)) for r in rows]
    rows = [r for r in rows if _non_empty(r)]
    keep = [c for c in range(ncol) if any(r[c] not in (None, '') for r in rows)]
    rows = [[r[c] for c in keep] for r in rows]
    ncol = len(keep)
    if len(rows) < 1 or ncol < 1:
        return None
    n_header = detect_header_rows(rows)
    header_rows = []
    for i in range(n_header):
        filled = []
        for c, value in enumerate(rows[i]):
            if value is None:
                if i == 0:
                    value = filled[c - 1] if c > 0 else ''
                else:
                    value = header_rows[i - 1][c]
            filled.append(value or '')
        header_rows.append(filled)
    body = []
    for r_idx, row in enumerate(rows[n_header:]):
        filled = []
        for c, value in enumerate(row):
            if value is None and c == 0 and body:
                value = body[-1][0]
            filled.append(value or '')
        body.append(filled)
    headers = []
    for c in range(ncol):
        parts = []
        for hr in header_rows:
            v = hr[c]
            if v and (not parts or parts[-1] != v):
                parts.append(v)
        headers.append('/'.join(parts) if parts else (f'列{c + 1}' if header_rows else ''))
    if not unit:
        unit = detect_unit(caption)
    if not unit:
        # 表头里的“(%)”通常只属于某一列，只有金额单位才视为整表单位
        header_units = {detect_unit(h) for hr in header_rows for h in hr} - {None}
        unit = header_units.pop() if len(header_units) == 1 and header_units <= CURRENCY_UNITS else None
    return {'header_rows': header_rows, 'headers': headers if header_rows else [],
            'rows': body, 'ncol': ncol, 'caption': caption or '', 'unit': unit or ''}


def merge_raw_tables(first, second):
    """把下一页的续表行接到上一页表格后面：去掉重复表头，拼接被分页截断的单元格。"""
    a = [[clean_cell(c) for c in r] for r in first]
    b = [[clean_cell(c) for c in r] for r in second]
    n_header = detect_header_rows(a)
    header = a[:n_header]
    if header and b[:len(header)] == header:
        b = b[len(header):]
        second = second[len(header):]
    if b and a and not (b[0][0] or '').strip() and len(b[0]) == len(a[-1]) and _non_empty(b[0]):
        joined = []
        for x, y in zip(first[-1], second[0]):
            joined.append(((x or '') + (y or '')) or None)
        return list(first[:-1]) + [joined] + list(second[1:])
    return list(first) + list(second)


def _md_escape(text):
    return (text or '').replace('|', '\\|').replace('\n', ' ')


def table_markdown(data, rows=None):
    rows = data['rows'] if rows is None else rows
    headers = data.get('headers') or []
    ncol = data.get('ncol') or (len(rows[0]) if rows else 0)
    lines = []
    if headers:
        lines.append('| ' + ' | '.join(_md_escape(h) for h in headers) + ' |')
    else:
        lines.append('| ' + ' | '.join([' '] * ncol) + ' |')
    lines.append('|' + '---|' * ncol)
    for row in rows:
        lines.append('| ' + ' | '.join(_md_escape(c) for c in row) + ' |')
    return '\n'.join(lines)


def table_html(data):
    out = ['<table class="fin-table">']
    if data.get('header_rows'):
        out.append('<thead>')
        for hr in data['header_rows']:
            out.append('<tr>')
            c = 0
            while c < len(hr):
                span = 1
                while c + span < len(hr) and hr[c + span] == hr[c] and hr[c]:
                    span += 1
                attr = f' colspan="{span}"' if span > 1 else ''
                out.append(f'<th{attr}>{html.escape(hr[c])}</th>')
                c += span
            out.append('</tr>')
        out.append('</thead>')
    out.append('<tbody>')
    for row in data['rows']:
        cells = ''.join(
            f'<td class="{"num" if is_numeric(v) else ""}">{html.escape(v)}</td>' for v in row)
        out.append(f'<tr>{cells}</tr>')
    out.append('</tbody></table>')
    return ''.join(out)


def table_plain(data):
    lines = []
    if data.get('caption'):
        lines.append(data['caption'])
    if data.get('unit'):
        lines.append(f'单位：{data["unit"]}')
    lines.append(table_markdown(data))
    return '\n'.join(lines)
