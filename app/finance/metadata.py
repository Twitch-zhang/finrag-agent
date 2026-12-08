"""文档元数据识别：文件类型（关键词有把握就定，拿不准请模型判断）、公司、代码、年份、报告期、金额单位。"""
from collections import Counter
import logging
import re

from app.finance.doc_types import DOC_TYPE_LABELS, ask_model, keyword_guess, zones
from app.finance.normalize import UNIT_RE, to_halfwidth

log = logging.getLogger('finrag.meta')
__all__ = ['DOC_TYPE_LABELS', 'detect_metadata', 'detect_period', 'short_company_name']

_COMPANY_RE = re.compile(
    r'([\u4e00-\u9fa5A-Za-z0-9()（）]{2,40}?(?:股份有限公司|有限责任公司|集团有限公司|有限公司|银行股份有限公司))')
_LEAD_NOISE = re.compile(r'^(?:关于|致|本公司|发行人|公司|根据|由|为|对|向|与|和|及|系|是|即|指|：|:)+')
_CODE_RE = re.compile(r'(?:证券代码|股票代码|A股代码|公司代码|债券代码)\s*[:：]?\s*(\d{6})')
_SHORT_RE = re.compile(r'(?:证券简称|股票简称|公司简称|A股简称)\s*[:：]?\s*([\u4e00-\u9fa5A-Za-z0-9*]{2,10})')
_YEAR_RE = re.compile(r'((?:19|20)\d{2})\s*年\s*(?:年度报告|半年度报告|第一季度报告|第三季度报告|年报|度)')


def _head_text(blocks, filename, limit=6000):
    parts = [filename or '']
    for block in blocks:
        if block.page and block.page > 4:
            break
        if block.type in ('heading', 'text'):
            parts.append(block.text)
        if sum(len(p) for p in parts) > limit:
            break
    return to_halfwidth('\n'.join(parts))


def detect_period(doc_type, blocks, filename=''):
    """报告期：年报、半年报直接定；季报和经营简报看标题里写的是哪一季。"""
    period = {'annual_report': '年度', 'semiannual_report': '半年度'}.get(doc_type)
    if doc_type in ('quarterly_report', 'briefing'):
        zone = '\n'.join([filename or ''] + [b.text for b in blocks[:12] if b.type in ('heading', 'text')])[:600]
        for pattern, label in ((r'第?[一1]季度', '第一季度'), (r'半年', '半年度'), (r'(?:前|第)?[三3]季度', '第三季度'),
                               (r'年度|全年', '年度')):
            if re.search(pattern, zone):
                return label
    return period


def detect_metadata(blocks, filename='', llm=None, rel_path='', fixed_type=None, mode='hybrid'):
    """fixed_type：人工指定的类型，不再识别。mode：hybrid（默认，关键词拿不准才问模型）/ keyword / model（每份都问模型，评测用）。"""
    head = _head_text(blocks, filename)
    meta = {}
    counts = Counter()
    for m in _COMPANY_RE.finditer(head):
        name = _LEAD_NOISE.sub('', m.group(1))
        if len(name) >= 6 and not re.search(r'本次|发行|报告|董事会|承诺|保荐|证券交易所|会计师事务所|律师事务所', name):
            counts[name] += 1
    if counts:
        meta['company'] = counts.most_common(1)[0][0]
    if m := _CODE_RE.search(head):
        meta['stock_code'] = m.group(1)
    if m := _SHORT_RE.search(head):
        meta['short_name'] = m.group(1)
    if m := _YEAR_RE.search(head[:3000]) or re.search(r'((?:19|20)\d{2})\s*年', filename or ''):
        meta['report_year'] = int(m.group(1))

    if fixed_type:
        meta.update(doc_type=fixed_type, type_source='manual', type_reason='人工指定')
        guess = None
    else:
        guess = keyword_guess(zones(blocks, filename, rel_path, head))
        meta.update(doc_type=guess['doc_type'], type_source='keyword',
                    type_reason=guess['reason'] if guess['confident'] or not guess['score'] else f'把握不大：{guess["reason"]}')
    use_model = llm is not None and llm.enabled and mode != 'keyword'
    need_type = guess is not None and (mode == 'model' or not guess['confident'])
    if use_model and (need_type or not meta.get('company')):
        data = ask_model(llm, filename, rel_path, head[:3500], guess or {'doc_type': fixed_type, 'score': 0, 'reason': ''})
        if data:
            _merge_model(meta, data, need_type)

    period = detect_period(meta['doc_type'], blocks, filename)
    if period:
        meta['report_period'] = period
    units = Counter()
    for block in blocks:
        source = block.text if block.type in ('text', 'heading') else block.data.get('caption', '')
        for m in UNIT_RE.finditer(to_halfwidth(source or '')):
            units[m.group(1)] += 1
    meta['unit'] = units.most_common(1)[0][0] if units else '元'
    if not meta.get('short_name') and meta.get('company'):
        meta['short_name'] = short_company_name(meta['company'])
    return meta


def _merge_model(meta, data, take_type):
    if take_type and data.get('doc_type') in DOC_TYPE_LABELS:
        reason = str(data.get('reason') or '').strip()[:80]
        meta.update(doc_type=data['doc_type'], type_source='model', type_reason=reason or '模型判断')
    if not meta.get('company') and isinstance(data.get('company'), str) and len(data['company']) >= 4:
        meta['company'] = data['company'].strip()
    if not meta.get('stock_code') and re.fullmatch(r'\d{6}', str(data.get('stock_code') or '')):
        meta['stock_code'] = str(data['stock_code'])
    if not meta.get('report_year') and str(data.get('report_year') or '').isdigit():
        meta['report_year'] = int(data['report_year'])


def short_company_name(name):
    s = re.sub(r'(?:股份有限公司|有限责任公司|集团股份有限公司|集团有限公司|有限公司)$', '', name or '')
    s = re.sub(r'^(?:北京|上海|天津|重庆|深圳|广州|杭州|南京|苏州|武汉|成都|西安|浙江|江苏|广东|山东|湖北|湖南|四川|福建|安徽|河南|河北)(?:市|省)?', '', s)
    return s[:6] if len(s) > 6 else s
