"""本地向量模型：模型文件只读、本地推理，首次使用时加载。"""
import logging
from pathlib import Path
import threading

import numpy as np

log = logging.getLogger('finrag.embed')

LOCAL_MODELS = {
    'qwen': {
        'dirname': 'Qwen3-Embedding-0.6B',
        'signature': 'qwen3_embedding_0_6b',
        'max_dim': 1024,
        'max_length': 32768,
        # 官方建议只给查询加指令，文档不加；英文指令与模型训练数据更一致。
        'query_prompt': 'Instruct: Given a financial document search query, retrieve relevant passages that answer the query\nQuery:',
    },
    'bge': {
        'dirname': 'bge-m3',
        'signature': 'bge_m3',
        'max_dim': 1024,
        'max_length': 8192,
        'query_prompt': None,
    },
}


class LocalEmbedder:
    """SentenceTransformers 本地向量；embed 用于文档，embed_query 用于查询。"""

    def __init__(self, settings):
        self.provider = settings.embed_provider
        if self.provider not in LOCAL_MODELS:
            raise ValueError(f'未知本地向量模型：{self.provider}，可选 {", ".join(LOCAL_MODELS)}')
        self.spec = LOCAL_MODELS[self.provider]
        self.s = settings
        self.path = Path(settings.embed_local_dir) / self.spec['dirname']
        self.dim = settings.embed_dim
        if self.provider == 'bge' and self.dim != self.spec['max_dim']:
            raise ValueError(f'BGE-M3 固定输出 1024 维，FINRAG_EMBED_DIM 应为 1024，当前为 {self.dim}')
        if not 32 <= self.dim <= self.spec['max_dim']:
            raise ValueError(f'{self.spec["dirname"]} 支持 32～{self.spec["max_dim"]} 维，当前为 {self.dim}')
        self.signature = f'local_{self.spec["signature"]}_{self.dim}'
        self._model = None
        self._device = None
        self._lock = threading.RLock()

    def _resolve_device(self):
        import torch

        requested = self.s.embed_device
        if requested != 'auto':
            if requested == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('FINRAG_EMBED_DEVICE=cuda，但当前 PyTorch 不能使用 CUDA')
            if requested == 'mps' and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
                raise RuntimeError('FINRAG_EMBED_DEVICE=mps，但当前 PyTorch 不能使用 MPS')
            return requested
        if torch.cuda.is_available():
            return 'cuda'
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        return 'cpu'

    def _load(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            if not (self.path / 'config.json').is_file():
                raise RuntimeError(f'本地向量模型不存在或不完整：{self.path}。'
                                   f'请先运行 .venv/bin/python scripts/download_embeddings.py {self.provider}')
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError('本地向量需要 sentence-transformers，请安装 requirements-local-embed.txt') from exc
            self._device = self._resolve_device()
            kwargs = {'device': self._device, 'local_files_only': True}
            if self.provider == 'qwen' and self.dim < self.spec['max_dim']:
                kwargs['truncate_dim'] = self.dim
            log.info('加载本地向量模型 %s（%s，%d 维）', self.path, self._device, self.dim)
            model = SentenceTransformer(str(self.path), **kwargs)
            model.max_seq_length = min(self.s.embed_max_length, self.spec['max_length'])
            model.eval()
            self._model = model
        return self._model

    def _encode(self, texts, query=False):
        if not texts:
            return np.zeros((0, self.dim), dtype='float32')
        model = self._load()
        kwargs = {}
        if query and self.spec['query_prompt']:
            kwargs['prompt'] = self.spec['query_prompt']
        with self._lock:
            vectors = model.encode([(t or ' ') for t in texts], batch_size=self.s.embed_batch,
                                   show_progress_bar=False, convert_to_numpy=True,
                                   normalize_embeddings=True, **kwargs)
        return np.asarray(vectors, dtype='float32').reshape(len(texts), self.dim)

    def embed(self, texts):
        """文档切片向量。"""
        return self._encode(texts)

    def embed_query(self, texts):
        """查询向量；Qwen3 按官方建议使用检索指令。"""
        return self._encode(texts, query=True)
