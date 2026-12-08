import numpy as np
import pytest
import sentence_transformers

from app.context import AppContext
from app.local_embed import LocalEmbedder
from app.settings import Settings


class FakeSentenceTransformer:
    instances = []

    def __init__(self, path, **kwargs):
        self.path = path
        self.kwargs = kwargs
        self.calls = []
        self.max_seq_length = 0
        FakeSentenceTransformer.instances.append(self)

    def eval(self):
        return self

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        rows = [[float(i + 1), float(len(t)), 1.0] + [0.0] * 1021 for i, t in enumerate(texts)]
        return np.asarray(rows, dtype='float32')


def _settings(tmp_path, provider, dim=1024):
    path = tmp_path / ('Qwen3-Embedding-0.6B' if provider == 'qwen' else 'bge-m3')
    path.mkdir()
    (path / 'config.json').write_text('{}')
    return Settings(data_dir=tmp_path / 'data', embed_provider=provider, embed_local_dir=tmp_path,
                    embed_device='cpu', embed_dim=dim, embed_batch=2, offline=False)


def test_qwen_local_is_lazy_and_prompts_only_queries(tmp_path, monkeypatch):
    FakeSentenceTransformer.instances = []
    monkeypatch.setattr(sentence_transformers, 'SentenceTransformer', FakeSentenceTransformer)
    embedder = LocalEmbedder(_settings(tmp_path, 'qwen'))
    assert embedder._model is None
    docs = embedder.embed(['营业收入 50.31 亿元', '公司负责人'])
    queries = embedder.embed_query(['东风股份营业收入'])
    assert docs.shape == (2, 1024) and queries.shape == (1, 1024)
    assert len(FakeSentenceTransformer.instances) == 1
    model = FakeSentenceTransformer.instances[0]
    assert model.kwargs['local_files_only'] and model.kwargs['device'] == 'cpu'
    assert 'prompt' not in model.calls[0][1]
    assert 'financial document search query' in model.calls[1][1]['prompt']
    assert embedder.signature == 'local_qwen3_embedding_0_6b_1024'


def test_bge_local_uses_no_prompt(tmp_path, monkeypatch):
    FakeSentenceTransformer.instances = []
    monkeypatch.setattr(sentence_transformers, 'SentenceTransformer', FakeSentenceTransformer)
    embedder = LocalEmbedder(_settings(tmp_path, 'bge'))
    embedder.embed_query(['东风股份营业收入'])
    model = FakeSentenceTransformer.instances[0]
    assert 'prompt' not in model.calls[0][1]
    assert model.max_seq_length == 8192
    assert embedder.signature == 'local_bge_m3_1024'


def test_context_selects_local_without_loading_model(tmp_path):
    ctx = AppContext(_settings(tmp_path, 'qwen'))
    try:
        assert isinstance(ctx.embedder, LocalEmbedder)
        assert ctx.embedder._model is None
        assert ctx.vectors.dim == 1024
    finally:
        ctx.close()


def test_partial_vector_index_requires_rebuild(tmp_path):
    ctx = AppContext(Settings(data_dir=tmp_path, offline=True))
    try:
        for cid in ('c1', 'c2'):
            ctx.db.execute("INSERT INTO chunks(id, doc_id) VALUES(?, 'd1')", (cid,))
        vectors = ctx.embedder.embed(['一', '二'])
        ctx.vectors.upsert([{'id': 'c1', 'doc_id': 'd1', 'vector': vectors[0]}])
        assert ctx.index_signature_mismatch()
        ctx.vectors.upsert([{'id': 'c2', 'doc_id': 'd1', 'vector': vectors[1]}])
        assert not ctx.index_signature_mismatch()
    finally:
        ctx.close()


def test_local_dimension_and_provider_validation(tmp_path):
    with pytest.raises(ValueError, match='固定输出 1024'):
        LocalEmbedder(_settings(tmp_path, 'bge', dim=512))
    with pytest.raises(ValueError, match='api / qwen / bge'):
        Settings(data_dir=tmp_path, embed_provider='unknown')
