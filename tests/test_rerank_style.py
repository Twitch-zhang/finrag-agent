"""重排请求格式兼容：DashScope 原生（input/parameters）与平铺（query/documents）。"""
import pytest

from app.llm import DashScopeReranker, ModelError
from app.settings import Settings


class FakeLLM:
    def __init__(self, accept='flat'):
        self.accept = accept
        self.calls = []

    def _post(self, url, body, api_key=None):
        self.calls.append(body)
        nested = 'input' in body
        if self.accept == 'flat' and nested:
            raise ModelError('HTTP 400: {"error":{"message":"query is empty","code":"invalid_query"}}')
        if self.accept == 'dashscope' and not nested:
            raise ModelError('HTTP 400: {"error":{"message":"input is required"}}')
        return {'results': [{'index': 1, 'relevance_score': 0.9},
                            {'index': 0, 'relevance_score': 0.2}]}


def _settings(**kwargs):
    opts = dict(rerank_url='http://gw/v1/rerank', rerank_api_key='k',
                rerank_model='qwen3-reranker-0.6b')
    opts.update(kwargs)
    return Settings(**opts)


def test_auto_falls_back_to_flat_and_remembers():
    llm = FakeLLM(accept='flat')
    reranker = DashScopeReranker(_settings(), llm)
    assert reranker.rerank('衣服质量', ['a', 'b']) == [(1, 0.9), (0, 0.2)]
    assert len(llm.calls) == 2 and 'query' in llm.calls[-1]
    # 第二次直接走平铺，不再多打一次
    assert reranker.rerank('衣服质量', ['a', 'b']) == [(1, 0.9), (0, 0.2)]
    assert len(llm.calls) == 3 and 'query' in llm.calls[-1]


def test_auto_keeps_dashscope_when_supported():
    llm = FakeLLM(accept='dashscope')
    reranker = DashScopeReranker(_settings(), llm)
    assert reranker.rerank('q', ['a']) == [(1, 0.9), (0, 0.2)]
    assert len(llm.calls) == 1 and 'input' in llm.calls[0]


def test_forced_openai_style_sends_flat_only():
    llm = FakeLLM(accept='flat')
    reranker = DashScopeReranker(_settings(rerank_style='openai'), llm)
    reranker.rerank('q', ['a'])
    assert len(llm.calls) == 1 and llm.calls[0]['query'] == 'q'
    assert llm.calls[0]['model'] == 'qwen3-reranker-0.6b'


def test_forced_dashscope_does_not_fall_back():
    llm = FakeLLM(accept='flat')
    reranker = DashScopeReranker(_settings(rerank_style='dashscope'), llm)
    with pytest.raises(ModelError):
        reranker.rerank('q', ['a'])
    assert len(llm.calls) == 1


def test_parses_newapi_flat_response():
    """New API 平铺格式的真实返回（带 document/usage）也能解析。"""
    payload = {
        'results': [
            {'document': {'text': '衣服价格贵'}, 'index': 1, 'relevance_score': 0.9005298018455505},
            {'document': {'text': '衣服是妈买的'}, 'index': 2, 'relevance_score': 0.681726537117004},
            {'document': {'text': '衣服的品质不错'}, 'index': 0, 'relevance_score': 0.29178744455419653},
        ],
        'usage': {'prompt_tokens': 20, 'completion_tokens': 0, 'total_tokens': 20},
    }

    class FlatLLM:
        def _post(self, url, body, api_key=None):
            assert body['query'] == '衣服质量很好'
            return payload

    reranker = DashScopeReranker(_settings(rerank_style='openai'), FlatLLM())
    out = reranker.rerank('衣服质量很好', ['衣服的品质不错', '衣服价格贵', '衣服是妈买的'])
    assert [i for i, _ in out] == [1, 2, 0]
    assert abs(out[0][1] - 0.9005298018455505) < 1e-9
