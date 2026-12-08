"""文件类型识别：关键词有把握就直接定，拿不准再请模型判断；人工指定的类型优先于两者。

关键词按出现位置加权：文件名 3 分、所在文件夹 2 分、开头标题区 2 分、正文开头 1 分（只算公开披露类文件，
底稿材料正文里顺带提到“合同”“流水”很常见，不作数）。“协议”“决议”这类有歧义的词只算一半分。
最高分不少于 3、领先第二名至少 2 分，并且有一处是明确的专有名称，才算“有把握”。
"""
import logging
import re

log = logging.getLogger('finrag.doctype')

# key, 中文名, 明确的专有名称, 有歧义的词, 是否公开披露类
TYPES = [
    ('bond_prospectus', '债券募集说明书', r'(?:公司债券|可转换公司债券|债券).{0,12}募集说明书|募集说明书', None, True),
    ('prospectus', '招股说明书', r'招股说明书|招股意向书', None, True),
    ('semiannual_report', '半年度报告', r'半年度报告|半年报', None, True),
    ('quarterly_report', '季度报告', r'第[一三]季度报告|季度报告', None, True),
    ('briefing', '经营简报', r'经营简报|经营情况简报|业绩快报|经营数据公告|经营情况通报', None, True),
    ('data_sheet', '数据表格', r'估值表|可比公司|数据表|统计表|明细表', None, True),
    ('annual_report', '年度报告', r'(?<!半)年度报告|(?<!半)年报', None, True),
    ('research_report', '研究报告', r'研究报告|证券研究|投资评级|目标价|买入评级|增持评级', None, True),
    ('announcement', '公告', r'(?<!经营数据)公告', None, True),
    ('regulation', '法规制度', r'(?:管理|实施|暂行)办法|细则|管理制度|条例|指引', r'办法|规定|准则|规则', True),
    ('legal_opinion', '法律意见书', r'法律意见书|律师工作报告', None, False),
    ('audit_report', '审计报告', r'审计报告|验资报告|鉴证报告|审阅报告', None, False),
    ('interview', '访谈问询', r'访谈(?:记录|纪要|笔录|提纲)|问询函?的?回复|反馈意见的?回复|问答记录|会谈纪要', r'访谈|问询', False),
    ('meeting_minutes', '会议纪要', r'会议纪要|会议记录|(?:董事会|股东(?:大)?会|监事会|总经理办公会|内核会议?)决议',
     r'决议|纪要', False),
    ('business_license', '工商资料', r'营业执照|工商登记|企业信用信息|登记通知书|准予.{0,6}登记', r'工商|章程', False),
    ('bank_statement', '银行流水', r'银行流水|交易明细|对账单|账户明细|资金流水', r'流水', False),
    ('contract', '合同协议', r'合同', r'协议', False),
]
DOC_TYPE_LABELS = {key: label for key, label, *_ in TYPES} | {'other': '其他文档'}
SOURCE_LABELS = {'keyword': '关键词', 'model': '模型', 'manual': '人工', 'pending': '待重新识别'}

_STRONG = {key: re.compile(strong) for key, _, strong, _, _ in TYPES}
_WEAK = {key: re.compile(weak) for key, _, _, weak, _ in TYPES if weak}
_PUBLIC = {key for key, *_, public in TYPES if public}
ZONES = [('文件名', 3, False), ('所在文件夹', 2, False), ('标题', 2, False), ('正文开头', 1, True)]
CONFIDENT_SCORE = 3
CONFIDENT_MARGIN = 2


def zones(blocks, filename='', rel_path='', head=''):
    """四个取证位置的文字：文件名（去扩展名）、所在文件夹、开头标题区（前部标题 + 前三段）、正文开头。"""
    texts = [b for b in blocks[:12] if b.type in ('heading', 'text')]
    title = '\n'.join([b.text for b in texts if b.type == 'heading'] + [b.text for b in texts[:3]])
    stem = re.sub(r'\.[A-Za-z0-9]{1,5}$', '', filename or '')
    return [stem, rel_path or '', title, head[:2500]]


def keyword_guess(zone_texts):
    """返回 {doc_type, score, confident, reason, scores}。"""
    scores, hits, strong_hit = {}, {}, set()
    for (where, weight, public_only), text in zip(ZONES, zone_texts):
        if not text:
            continue
        for key, *_ in TYPES:
            if public_only and key not in _PUBLIC:
                continue
            m = _STRONG[key].search(text)
            w = weight
            if not m and key in _WEAK:
                m = _WEAK[key].search(text)
                w = weight / 2
            elif m and not public_only:
                strong_hit.add(key)
            if m:
                scores[key] = scores.get(key, 0) + w
                hits.setdefault(key, []).append(f'{where}含“{m.group(0)}”')
    if not scores:
        return {'doc_type': 'other', 'score': 0, 'confident': False, 'scores': {},
                'reason': '文件名、文件夹和标题里没有能判断类型的词'}
    order = [key for key, *_ in TYPES]
    ranked = sorted(scores, key=lambda k: (-scores[k], order.index(k)))
    top = ranked[0]
    second = scores[ranked[1]] if len(ranked) > 1 else 0
    confident = scores[top] >= CONFIDENT_SCORE and scores[top] - second >= CONFIDENT_MARGIN and top in strong_hit
    reason = '；'.join(hits[top])
    if not confident and len(ranked) > 1:
        reason += f'（也像{DOC_TYPE_LABELS[ranked[1]]}：{"；".join(hits[ranked[1]])}）'
    return {'doc_type': top, 'score': scores[top], 'confident': confident, 'reason': reason, 'scores': scores}


def model_prompt(filename, rel_path, head, guess):
    options = '、'.join(f'{k}（{v}）' for k, v in DOC_TYPE_LABELS.items())
    hint = f'{DOC_TYPE_LABELS[guess["doc_type"]]}（{guess["reason"]}）' if guess['score'] else '无'
    return (
        '你在帮投行项目组给底稿文件归类，并提取基本信息。只输出 JSON：'
        '{"doc_type": 类型代码, "reason": 一句话说明依据（30字内，说文件里看到了什么）, "company": 公司全称或null, '
        '"stock_code": 6位代码或null, "report_year": 报告年份整数或null}。\n'
        f'类型代码只能从这些里选：{options}。都不像就选 other。\n'
        '判断看文件本身是什么材料，不是看它提到了什么：例如“关于签署合作协议的公告”是公告，审计报告里提到的合同仍是审计报告。\n'
        f'文件名：{filename or "无"}\n所在文件夹：{rel_path or "无"}\n关键词初判（仅供参考，可能不对）：{hint}\n'
        f'文件开头内容：\n{head[:3000]}')


def ask_model(llm, filename, rel_path, head, guess):
    """请模型判断类型并顺带补公司信息；失败返回 None，由调用方退回关键词结果。"""
    try:
        data = llm.chat_json([{'role': 'user', 'content': model_prompt(filename, rel_path, head, guess)}],
                             model=llm.s.fast_model or None, max_tokens=300)
    except Exception as exc:
        log.warning('模型识别文件类型失败：%s', exc)
        return None
    return data if isinstance(data, dict) else None
