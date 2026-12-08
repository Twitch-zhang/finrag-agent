"""客户内网网关（new-api + vLLM 部署的 Qwen3 思考模型）的兼容性：

- 关闭思考要发 chat_template_kwargs；
- 只有思考、没有正文时必须报错（问答降级为摘录），不能静默返回空回答；
- 正文里混入 <think>…</think> 时过滤掉；
- 网关偶发 5xx 时流式请求要重试；不认识的参数被点名拒绝时去掉后重试。
"""
import json

import httpx
import pytest

from app.llm import LLMClient, ModelError, _ThinkFilter, strip_think
from app.settings import Settings


def _sse(chunks):
    lines = [f'data: {json.dumps(c, ensure_ascii=False)}\n\n' for c in chunks] + ['data: [DONE]\n\n']
    return ''.join(lines).encode()


def _delta(**kw):
    return {'choices': [{'delta': kw}]}


def _finish(reason):
    return {'choices': [{'delta': {}, 'finish_reason': reason}]}


def _client(handler):
    s = Settings()
    s.offline, s.api_key, s.base_url, s.chat_model = False, 'k', 'http://gw/v1', 'Qwen3.6-35B-A3B'
    llm = LLMClient(s)
    llm._client = httpx.Client(transport=httpx.MockTransport(handler))
    return llm


def _stream_text(llm):
    return ''.join(p for k, p in llm.chat_stream([{'role': 'user', 'content': 'q'}], max_tokens=100) if k == 'delta')


def test_sends_all_disable_thinking_params():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, content=_sse([_delta(content='好的[1]'), _finish('stop')]))

    assert _stream_text(_client(handler)) == '好的[1]'
    body = seen[0]
    assert body['chat_template_kwargs'] == {'enable_thinking': False}
    assert body['enable_thinking'] is False and body['thinking'] == {'type': 'disabled'}


def test_reasoning_only_raises_clear_error():
    def handler(req):
        return httpx.Response(200, content=_sse([_delta(reasoning_content='嗯，我先想想' * 50), _finish('length')]))

    with pytest.raises(ModelError, match='只输出了思考过程.*max_tokens=100'):
        _stream_text(_client(handler))


def test_think_tags_in_content_are_filtered():
    pieces = ['<thi', 'nk>先分析一下', '资料……</th', 'ink>\n\n华友钴业负债合计', ' 986.17 亿元[1]。']

    def handler(req):
        return httpx.Response(200, content=_sse([_delta(content=p) for p in pieces] + [_finish('stop')]))

    assert _stream_text(_client(handler)) == '华友钴业负债合计 986.17 亿元[1]。'


def test_unclosed_think_raises():
    def handler(req):
        return httpx.Response(200, content=_sse([_delta(content='<think>一直在想'), _finish('length')]))

    with pytest.raises(ModelError, match='只输出了思考过程'):
        _stream_text(_client(handler))


def test_stream_retries_gateway_500(monkeypatch):
    monkeypatch.setattr('app.llm.time.sleep', lambda s: None)
    calls = []

    def handler(req):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(500, json={'error': {'message': '请求上游地址失败 (request id: x)',
                                                       'type': 'new_api_error'}})
        return httpx.Response(200, content=_sse([_delta(content='回答'), _finish('stop')]))

    assert _stream_text(_client(handler)) == '回答' and len(calls) == 2


def test_stream_500_error_message_is_readable(monkeypatch):
    monkeypatch.setattr('app.llm.time.sleep', lambda s: None)

    def handler(req):
        return httpx.Response(500, json={'error': {'message': '请求上游地址失败', 'type': 'new_api_error'}})

    with pytest.raises(ModelError) as exc:
        _stream_text(_client(handler))
    assert str(exc.value) == 'HTTP 500：请求上游地址失败'


def test_rejected_param_is_dropped_and_retried():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(set(body))
        if 'chat_template_kwargs' in body:
            return httpx.Response(400, json={'error': {'message': 'Unrecognized request argument: chat_template_kwargs'}})
        return httpx.Response(200, content=_sse([_delta(content='ok'), _finish('stop')]))

    assert _stream_text(_client(handler)) == 'ok'
    assert 'chat_template_kwargs' not in seen[-1] and 'thinking' in seen[-1]


def test_tool_call_without_text_is_not_empty_error():
    def handler(req):
        tc = {'index': 0, 'id': 'c1', 'function': {'name': 'calculate', 'arguments': '{"expression":"1+1"}'}}
        return httpx.Response(200, content=_sse([_delta(tool_calls=[tc]), _finish('tool_calls')]))

    events = list(_client(handler).chat_stream([{'role': 'user', 'content': 'q'}], tools=[{}]))
    assert events[0][0] == 'tool_calls'


def test_non_stream_chat_reasoning_only_raises():
    def handler(req):
        return httpx.Response(200, json={'choices': [{'message': {'content': '', 'reasoning_content': '思考'},
                                                      'finish_reason': 'length'}]})

    with pytest.raises(ModelError, match='只输出了思考过程'):
        _client(handler).chat([{'role': 'user', 'content': 'q'}])


def test_strip_think_and_filter_passthrough():
    assert strip_think('<think>x</think>\n{"a": 1}') == '{"a": 1}'
    assert strip_think('普通回答') == '普通回答'
    f = _ThinkFilter()
    assert f.feed('营业收入') == '营业收入' and f.feed('<think>保留</think>') == '<think>保留</think>'
    f = _ThinkFilter()
    assert f.feed('<') == '' and f.flush() == '<'


def test_chat_falls_back_to_excerpts_when_answer_empty(client, monkeypatch):
    """服务器上的现象：检索到资料但回答为空。现在应降级为带原因的检索摘录，并在 meta 里记录错误。"""
    llm = client.app.state.ctx.llm

    def only_thinking(*a, **k):
        raise ModelError('模型只输出了思考过程（800 字），没有给出回答')
        yield  # noqa

    monkeypatch.setattr(type(llm), 'enabled', property(lambda self: True))
    monkeypatch.setattr(llm, 'chat_stream', only_thinking)
    out = client.post('/api/ask', json={'question': '2025年营业收入是多少？'}).json()
    assert out['sources']
    assert out['answer'].startswith('\n\n> 大模型调用失败（模型只输出了思考过程')
    assert '离线模式' not in out['answer'] and '**' in out['answer']
    detail = client.get(f'/api/sessions/{out["session_id"]}').json()
    assert '只输出了思考过程' in detail['messages'][-1]['meta']['error']
