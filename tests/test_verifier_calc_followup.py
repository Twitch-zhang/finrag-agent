"""核验器精度 / 计算结果单位换算 / 页码误报，计算类问题强制调用计算器，追问带入补全后的问题。"""
import copy
import json

import httpx

from app.db import Database
from app.llm import LLMClient
from app.rag.service import CALC_TOOL_CHOICE, ChatService, _full_question
from app.rag.verifier import verify_answer
from app.settings import DEFAULT_CONFIG, Settings


def test_answer_more_precise_than_cited_source_is_verified():
    # 引用的正文写“385,674.23万元”，答案按报表写到元：两者在来源精度内一致
    source = '2025年，公司实现营业收入385,674.23万元，同比增长23.60%。'
    result = verify_answer('营业收入为3,856,742,315.62元（约38.57亿元）[1]，同比增长23.60%[1]。', [source])
    assert result['unverified'] == [] and result['citation_mismatches'] == []


def test_low_precision_source_does_not_cover_made_up_precise_number():
    result = verify_answer('营业收入为38.6亿元[1]。', ['营业收入约39亿元。'])
    assert result['unverified'] == ['38.6亿元']


def test_calculator_result_restated_in_another_unit():
    sources = ['合并利润表营业收入 81,018,674,069.68 元；分解信息合计 81,014,701,257.71 元。']
    answer = '两者相差约397.28 万元[1]；亏损收窄 91.95 亿元。'
    result = verify_answer(answer, sources, calc_values=[3972811.97, 919489.00])
    assert result['unverified'] == []


def test_wrong_calculation_still_flagged():
    result = verify_answer('同比增长332.65%[1]。', ['2025年 169,926.93 万元，2024年 39,277.07 万元'],
                           calc_values=[332.6401])
    assert result['unverified'] == ['332.65%']


def test_page_ranges_are_not_checked_as_numbers():
    result = verify_answer('归母净利润 187,485.94 万元，见[2]（第175-176页）、第214页。',
                           ['', '归属于母公司股东的净利润 187,485.94 万元'])
    assert result['unverified'] == []


def test_full_question_only_added_when_rewritten_differs():
    assert _full_question('营业收入是多少？', '营业收入是多少？') == '营业收入是多少？'
    full = _full_question('那上一年呢？', '长鑫科技2024年营业收入是多少？')
    assert full.startswith('那上一年呢？') and '长鑫科技2024年营业收入是多少？' in full


def _service(tmp_path, fake_stream):
    from types import SimpleNamespace
    db = Database(tmp_path / 'svc.sqlite3')
    db.execute("INSERT INTO knowledge_bases(id, name) VALUES('kb', 'default')")
    db.execute("INSERT INTO documents(id, kb_id, filename, status, enabled, company, short_name) "
               "VALUES('d1','kb','宇树招股书.pdf','done',1,'宇树科技股份有限公司','宇树科技')")
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    ctx = SimpleNamespace(db=db, s=SimpleNamespace(config=cfg, fast_model='', cfg=lambda g, k: cfg[g][k]),
                          llm=SimpleNamespace(enabled=True, chat_stream=fake_stream, chat_json=lambda *a, **kw: {}))
    svc = ChatService(ctx)
    svc.retriever.retrieve = lambda *a, **kw: ([], {})
    svc.retriever.lookup_facts = lambda *a, **kw: []
    svc.build_sources = lambda *a, **kw: [
        {'n': 1, 'type': 'chunk', 'chunk_type': 'text', 'filename': '宇树招股书.pdf',
         'context': '营业收入：2025年 169,926.93 万元；2024年 39,277.07 万元。'}]
    return svc


def test_calc_question_forces_calculator_on_first_round(tmp_path):
    calls = []

    def fake_stream(messages, tools=None, tool_choice=None, **_kw):
        calls.append({'tool_choice': tool_choice, 'tools': bool(tools), 'question': messages[-1]['content']})
        if len(calls) == 1:
            yield ('tool_calls', [{'id': 'c1', 'type': 'function', 'function': {
                'name': 'calculate', 'arguments': json.dumps({'expression': 'growth(169926.93, 39277.07)'})}}])
        else:
            yield ('delta', '经计算，宇树科技2025年营业收入同比增长332.64%[1]。')

    svc = _service(tmp_path, fake_stream)
    events = list(svc.stream('宇树科技2025年营业收入同比增长率是多少？', kb_id='kb'))
    assert calls[0]['tool_choice'] == CALC_TOOL_CHOICE and calls[0]['tools']
    assert calls[1]['tool_choice'] is None
    verify = next(e for e in events if e['type'] == 'verify')['verify']
    assert verify['unverified'] == [] and verify['self_corrected'] is False


def test_non_calc_question_does_not_force_tools(tmp_path):
    seen = []

    def fake_stream(messages, tools=None, tool_choice=None, **_kw):
        seen.append(tool_choice)
        yield ('delta', '宇树科技2025年营业收入为169,926.93万元[1]。')

    list(_service(tmp_path, fake_stream).stream('宇树科技2025年营业收入是多少？', kb_id='kb'))
    assert seen == [None]


def test_tool_choice_rejected_by_provider_is_dropped_and_retried():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append('tool_choice' in body)
        if 'tool_choice' in body:
            return httpx.Response(400, json={'error': {'message': 'tool_choice is not supported'}})
        sse = 'data: ' + json.dumps({'choices': [{'delta': {'content': 'ok'}, 'finish_reason': 'stop'}]}) + '\n\n'
        return httpx.Response(200, content=(sse + 'data: [DONE]\n\n').encode())

    s = Settings()
    s.offline, s.api_key, s.base_url, s.chat_model = False, 'k', 'http://gw/v1', 'm'
    llm = LLMClient(s)
    llm._client = httpx.Client(transport=httpx.MockTransport(handler))
    out = ''.join(p for k, p in llm.chat_stream([{'role': 'user', 'content': 'q'}], tools=[{}],
                                                tool_choice=CALC_TOOL_CHOICE) if k == 'delta')
    assert out == 'ok' and seen == [True, False]
