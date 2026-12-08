"""答案数字校验：按引用编号 [n] 精准绑定核对（允许四舍五入与单位换算），拦截编造数字与跨来源张冠李戴。"""
import re

from app.finance.normalize import UNIT_FACTORS

NUM_RE = re.compile(
    r'(?<![\d.\[A-Za-z_])(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)\s*'
    r'(亿元|万元|千元|百万元|元/股|元|亿|万|%|个百分点|百分点|倍)?')
_CITE_RE = re.compile(r'\[(\d{1,3})\]')
_SENT_SPLIT = re.compile(r'(?<=[。！？!?；;])')
_DECLINE_PREFIX = re.compile(r'(?:下降|减少|下滑|降低|降幅|下跌|跌幅|亏损|净流出|缩窄|收窄|同比下降|环比下降)\s*(?:约|为|了|达|至)?\s*$')
_TABLE_UNIT_RE = re.compile(r'(亿元|万元|千元|百万元|元)')
_FACTORS = (1, 1e3, 1e4, 1e6, 1e8)
_SRC_REL_TOL = 1e-3
_PAGE_RANGE_TAIL = re.compile(r'\s*[-–—~～至]\s*\d+\s*页')


def _numbers(text):
    out = []
    for m in NUM_RE.finditer(text or ''):
        raw, unit = m.group(1), m.group(2) or ''
        try:
            value = float(raw.replace(',', ''))
        except ValueError:
            continue
        decimals = len(raw.split('.')[1]) if '.' in raw else 0
        out.append({'raw': m.group(0).strip(), 'value': value, 'unit': unit, 'decimals': decimals,
                    'start': m.start(), 'end': m.end()})
    return out


def _skip(num, text):
    after = text[num['end']:num['end'] + 1]
    before = text[max(0, num['start'] - 1):num['start']]
    if before in ('[', '第') or after == ']':
        return True
    # “第175-176页”里的起始页码
    if _PAGE_RANGE_TAIL.match(text, num['end']):
        return True
    v = num['value']
    if not num['unit'] and 1900 <= v <= 2100 and num['decimals'] == 0:
        return True
    if after in ('年', '月', '日', '季', '节', '项', '家', '名', '次', '人', '位', '条', '个', '期', '页', '号'):
        return True
    if not num['unit'] and num['decimals'] == 0 and abs(v) < 10:
        return True
    return False


def _tol(decimals):
    return 0.5 * 10 ** (-decimals) + 1e-9


def _pool(text):
    """来源数字池：金额统一换算为元；每个数字附带其书写精度对应的容差。"""
    money, plain = [], []
    for n in _numbers(text):
        tol = _tol(n['decimals'])
        if n['unit'] in UNIT_FACTORS:
            factor = UNIT_FACTORS[n['unit']]
            money.append((n['value'] * factor, tol * factor))
        plain.append((n['value'], tol))
    return money, plain


def _close(target, tol, value, src_tol):
    # 来源写得比答案粗（来源“385,674.23万元”、答案精确到元）时按来源精度判断；
    # 有效数字太少的来源（如“39亿元”）不放宽，否则答案里凭空写出的精确数字也会被当作有出处。
    if src_tol > tol and src_tol <= _SRC_REL_TOL * abs(value):
        tol = src_tol
    return abs(target - value) <= tol


def _matches_pool(num, money, plain, calc, seg='', table_units=()):
    tol = _tol(num['decimals'])
    v = num['value']
    # 中文语义“下降 38.47%”等价于报表里的“-38.47%”
    candidates = [v]
    if v > 0 and seg and _DECLINE_PREFIX.search(seg[max(0, num['start'] - 16):num['start']]):
        candidates.append(-v)

    def _money_hit(target, tol_y):
        if any(_close(target, tol_y, m, mt) for m, mt in money):
            return True
        if any(_close(target, tol_y, p * f, pt * f) for p, pt in plain for f in _FACTORS):
            return True
        # 计算器按来源原单位算出的差额 / 合计（如万元），答案换成亿元表述
        return any(abs(abs(target) - abs(c * f)) <= tol_y for c in calc for f in _FACTORS)

    def _hit(val):
        if num['unit'] in UNIT_FACTORS:
            factor = UNIT_FACTORS[num['unit']]
            if _money_hit(val * factor, tol * factor):
                return True
        else:
            if any(_close(val, tol, p, pt) for p, pt in plain):
                return True
            # Markdown 表格里单位写在表头（如“| 折合亿元 |”），单元格裸数字按表头声明的单位换算核对
            for u in table_units:
                if u in UNIT_FACTORS:
                    factor = UNIT_FACTORS[u]
                    if _money_hit(val * factor, tol * factor):
                        return True
        return any(abs(val - c) <= tol for c in calc) or any(abs(abs(val) - abs(c)) <= tol for c in calc)

    return any(_hit(val) for val in candidates)

def _segments(answer):
    """按行与句子切分回答；Markdown 表格保留当前表头声明的金额单位，便于核对裸数字单元格。"""
    out = []
    cur_table_units = ()
    for line in (answer or '').splitlines():
        s = line.strip()
        if not s:
            cur_table_units = ()
            continue
        if s.startswith('|'):
            if not re.fullmatch(r'[\|\-:\s]+', s):
                found_u = tuple(dict.fromkeys(_TABLE_UNIT_RE.findall(s)))
                if found_u and not cur_table_units:
                    cur_table_units = found_u
                elif found_u and all(ch not in s for ch in '0123456789'):
                    cur_table_units = found_u
            out.append((s, cur_table_units))
        else:
            cur_table_units = ()
            for seg in _SENT_SPLIT.split(s):
                if seg.strip():
                    out.append((seg, ()))
    return out


def verify_answer(answer, source_texts, calc_values=(), extra_texts=()):
    per_source = [_pool(t) for t in source_texts]
    extra_money, extra_plain = [], []
    for t in extra_texts or ():
        m, p = _pool(t)
        extra_money.extend(m)
        extra_plain.extend(p)
    all_money = [x for m, _ in per_source for x in m] + extra_money
    all_plain = [x for _, p in per_source for x in p] + extra_plain
    calc = list(calc_values)
    n_sources = len(source_texts)

    checked, unverified, mismatches = 0, [], []
    for seg, table_units in _segments(answer):
        cited = sorted({int(x) for x in _CITE_RE.findall(seg) if 1 <= int(x) <= n_sources})
        if cited:
            seg_money = [x for idx in cited for x in per_source[idx - 1][0]] + extra_money
            seg_plain = [x for idx in cited for x in per_source[idx - 1][1]] + extra_plain
        else:
            seg_money, seg_plain = all_money, all_plain

        for n in _numbers(seg):
            if _skip(n, seg):
                continue
            checked += 1
            if _matches_pool(n, seg_money, seg_plain, calc, seg=seg, table_units=table_units):
                continue
            unverified.append(n['raw'])
            # 若数字在标注来源 [n] 中找不到，但存在于其他未引用来源 [m]，明确标记为“引用错位”
            if cited:
                found_in = [idx for idx, (m, p) in enumerate(per_source, start=1)
                            if idx not in cited and _matches_pool(n, m, p, (), seg=seg, table_units=table_units)]
                if found_in:
                    mismatches.append({'raw': n['raw'], 'cited': cited, 'found_in': found_in})

    return {
        'checked': checked,
        'unverified': list(dict.fromkeys(unverified)),
        'citation_mismatches': mismatches,
    }


def check_citations(answer, n_sources):
    cited = {int(x) for x in _CITE_RE.findall(answer or '')}
    return sorted(cited), sorted(c for c in cited if c < 1 or c > n_sources)
