"""向量维度参数兼容：网关拒绝 dimensions 时改用模型原生维度。"""
import pytest

from app.llm import DashScopeEmbedder, ModelError
from app.settings import Settings


class DimRejectingLLM:
    """模拟 Qwen3-Embedding：带 dimensions 就 400，不带则返回 1024 维。"""

    def __init__(self, native_dim=1024):
        self.native_dim = native_dim
        self.calls = []

    def _post(self, url, body, api_key=None):
        self.calls.append(dict(body))
        if 'dimensions' in body:
            raise ModelError('HTTP 400: Model "Qwen3-Embedding-0.6B" does not support '
                             'matryoshka representation, changing output dimensions will lead to poor results')
        return {'data': [{'index': i, 'embedding': [0.01 * (i + 1)] * self.native_dim}
                         for i, _ in enumerate(body['input'])]}


def _settings(dim=1024):
    return Settings(embed_provider='api', embed_base_url='http://gw/v1', embed_api_key='k',
                    embed_model='qwen3-embedding-0.6b', embed_dim=dim, embed_batch=10)


def test_falls_back_without_dimensions():
    llm = DimRejectingLLM()
    embedder = DashScopeEmbedder(_settings(), llm)
    vec = embedder.embed(['你好', '测试'])
    assert vec.shape == (2, 1024)
    assert 'dimensions' in llm.calls[0] and 'dimensions' not in llm.calls[1]
    # 第二次直接走原生维度，不再多打一次
    embedder.embed(['再试一次'])
    assert 'dimensions' not in llm.calls[-1] and len(llm.calls) == 3


def test_dimension_mismatch_gives_actionable_error():
    llm = DimRejectingLLM(native_dim=512)
    embedder = DashScopeEmbedder(_settings(dim=1024), llm)
    with pytest.raises(ModelError) as exc:
        embedder.embed(['你好'])
    assert 'FINRAG_EMBED_DIM' in str(exc.value) and '512' in str(exc.value)
