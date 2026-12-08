"""运行配置：环境变量（.env）负责部署相关项，config.yaml 负责算法参数。"""
from dataclasses import dataclass, field
import json
from pathlib import Path
import os

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(os.getenv('FINRAG_ENV_FILE') or ROOT / '.env', override=False)
DASHSCOPE_URL = 'https://dashscope.aliyuncs.com/compatible-mode/v1'


def _env(name, default=''):
    value = os.getenv(name)
    return default if value is None else value.strip()


def _env_any(*names, default=''):
    """按顺序取第一个非空的环境变量（新变量名优先，兼容旧的 DASHSCOPE_*）。"""
    for name in names:
        value = (os.getenv(name) or '').strip()
        if value:
            return value
    return default


def _bool(name, default):
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in ('1', 'true', 'yes', 'on')


def _int(name, default):
    value = os.getenv(name)
    try:
        return int(value) if value and value.strip() else default
    except ValueError:
        return default


def _json_obj(name):
    """读取 JSON 对象型环境变量；留空返回空字典，格式错误直接报错，避免静默用错参数。"""
    value = _env(name)
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except ValueError as exc:
        raise ValueError(f'{name} 不是合法的 JSON：{exc}') from exc
    if not isinstance(parsed, dict):
        raise ValueError(f'{name} 应为 JSON 对象，例如 {{"M": 16}}')
    return parsed


DEFAULT_CONFIG = {
    'parse': {
        'ocr_dpi': 200,
        'image_dpi': 150,
        'min_image_side': 60,
        'min_image_area_ratio': 0.012,
        'scanned_text_chars': 30,
        'max_pages': 2000,
        'caption_concurrency': 4,
        'scan_vlm_dpi': 150,
        'scan_vlm_concurrency': 4,
        'scan_vlm_max_tokens': 8000,
    },
    'chunk': {
        'child_size': 420,
        'child_overlap': 80,
        'parent_size': 2400,
        'table_chunk_chars': 1800,
        'table_row_chunks': True,
        'table_row_max_rows': 300,
        'table_summary': True,
        'table_summary_concurrency': 4,
    },
    'retrieve': {
        'vector_top_k': 24,
        'bm25_top_k': 24,
        'rrf_k': 60,
        'rerank_candidates': 32,
        'final_top_k': 8,
        'max_children_per_parent': 2,
        'rerank_threshold': 0.08,
        'context_chars': 14000,
        'parent_window_chars': 2400,
        'facts_limit': 40,
    },
    'generate': {
        'temperature': 0.1,
        'max_tokens': 2048,
        'history_turns': 3,
        'max_tool_rounds': 3,
    },
}


def _merge(base, extra):
    out = dict(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path=None):
    path = Path(path or _env('FINRAG_CONFIG', str(ROOT / 'config.yaml')))
    data = {}
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    return _merge(DEFAULT_CONFIG, data)


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env('FINRAG_DATA_DIR', str(ROOT / '.data'))))
    host: str = field(default_factory=lambda: _env('FINRAG_HOST', '127.0.0.1'))
    port: int = field(default_factory=lambda: _int('FINRAG_PORT', 8105))
    access_token: str = field(default_factory=lambda: _env('FINRAG_ACCESS_TOKEN'))

    # ---- 模型（均为 OpenAI 兼容接口）----
    # 问答 / 查询改写 / 元数据识别 / 表格摘要
    api_key: str = field(default_factory=lambda: _env_any('FINRAG_LLM_API_KEY', 'DASHSCOPE_API_KEY'))
    base_url: str = field(default_factory=lambda: _env_any(
        'FINRAG_LLM_BASE_URL', 'DASHSCOPE_BASE_URL', default=DASHSCOPE_URL))
    chat_model: str = field(default_factory=lambda: _env('FINRAG_CHAT_MODEL', 'qwen-plus'))
    fast_model: str = field(default_factory=lambda: _env('FINRAG_FAST_MODEL', ''))
    # 扫描页转写与图片理解（多模态）；地址 / Key 留空时沿用问答模型的
    vision_base_url: str = field(default_factory=lambda: _env('FINRAG_SCAN_BASE_URL'))
    vision_api_key: str = field(default_factory=lambda: _env('FINRAG_SCAN_API_KEY'))
    vision_model: str = field(default_factory=lambda: _env_any(
        'FINRAG_SCAN_MODEL', 'FINRAG_VISION_MODEL', default='qwen-vl-max'))
    # 向量提供方：api 使用下方远程接口；qwen / bge 使用 .models 下的本地模型
    embed_provider: str = field(default_factory=lambda: _env('FINRAG_EMBED_PROVIDER', 'qwen').lower())
    embed_local_dir: Path = field(default_factory=lambda: Path(_env('FINRAG_EMBED_LOCAL_DIR', str(ROOT / '.models'))))
    embed_device: str = field(default_factory=lambda: _env('FINRAG_EMBED_DEVICE', 'auto').lower())
    embed_max_length: int = field(default_factory=lambda: _int('FINRAG_EMBED_MAX_LENGTH', 8192))
    # 向量与重排（API 接口）；api 模式未配置 Key 时使用本地哈希替身
    embed_base_url: str = field(default_factory=lambda: _env_any(
        'FINRAG_EMBED_BASE_URL', 'DASHSCOPE_BASE_URL', default=DASHSCOPE_URL))
    embed_api_key: str = field(default_factory=lambda: _env_any('FINRAG_EMBED_API_KEY', 'DASHSCOPE_API_KEY'))
    rerank_api_key: str = field(default_factory=lambda: _env('FINRAG_RERANK_API_KEY'))
    embed_model: str = field(default_factory=lambda: _env('FINRAG_EMBED_MODEL', 'text-embedding-v4'))
    embed_dim: int = field(default_factory=lambda: _int('FINRAG_EMBED_DIM', 1024))
    embed_batch: int = field(default_factory=lambda: _int('FINRAG_EMBED_BATCH', 10))
    # 向量化并发请求数（API 模式；本地模型自身串行推理，不受影响）
    embed_concurrency: int = field(default_factory=lambda: _int('FINRAG_EMBED_CONCURRENCY', 4))
    rerank_model: str = field(default_factory=lambda: _env('FINRAG_RERANK_MODEL', 'gte-rerank-v2'))
    # 重排请求格式：auto（先试 DashScope 原生，400/422 再退平铺并记住）/
    # dashscope（input+parameters）/ openai（query+documents 平铺，Cohere、Jina、vLLM、New API 风格）
    rerank_style: str = field(default_factory=lambda: _env('FINRAG_RERANK_STYLE', 'auto').lower())
    rerank_url: str = field(default_factory=lambda: _env(
        'FINRAG_RERANK_URL',
        'https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank'))
    llm_timeout: int = field(default_factory=lambda: _int('FINRAG_LLM_TIMEOUT', 120))
    disable_thinking: bool = field(default_factory=lambda: _bool('FINRAG_DISABLE_THINKING', True))
    # 强制离线：不调用任何外部模型，使用本地替身（哈希向量、词法重排、摘录式回答）。
    offline: bool = field(default_factory=lambda: _bool('FINRAG_OFFLINE', False))
    vision_enabled: bool = field(default_factory=lambda: _bool('FINRAG_VISION', True))

    # ---- 向量库 ----
    vector_backend: str = field(default_factory=lambda: _env('FINRAG_VECTOR_BACKEND', 'milvus').lower())
    milvus_uri: str = field(default_factory=lambda: _env('MILVUS_URI'))
    milvus_token: str = field(default_factory=lambda: _env('MILVUS_TOKEN'))
    milvus_num_partitions: int = field(default_factory=lambda: _int('MILVUS_NUM_PARTITIONS', 64))
    # 向量索引（仅 Standalone 生效）：AUTOINDEX / HNSW / IVF_FLAT / IVF_SQ8 / DISKANN；
    # 构建、检索参数为 JSON，留空用各类型默认值。改类型后用 POST /api/admin/vector-index/rebuild 只重建索引
    milvus_index_type: str = field(default_factory=lambda: _env('MILVUS_INDEX_TYPE', 'AUTOINDEX').upper())
    milvus_index_params: dict = field(default_factory=lambda: _json_obj('MILVUS_INDEX_PARAMS'))
    milvus_search_params: dict = field(default_factory=lambda: _json_obj('MILVUS_SEARCH_PARAMS'))

    # ---- 解析 ----
    ocr_engine: str = field(default_factory=lambda: _env('FINRAG_OCR_ENGINE', 'auto').lower())
    mineru_enabled: bool = field(default_factory=lambda: _bool('FINRAG_MINERU', False))
    mineru_cmd: str = field(default_factory=lambda: _env('FINRAG_MINERU_CMD', 'mineru'))
    mineru_backend: str = field(default_factory=lambda: _env('FINRAG_MINERU_BACKEND', 'pipeline'))
    soffice_cmd: str = field(default_factory=lambda: _env('FINRAG_SOFFICE', 'soffice'))

    # 解析并发：不同知识库按轮转调度互不阻塞。
    # workers 为同时解析的文档总数上限；kb_workers 为单个知识库同时解析的文档数上限
    # （默认 1：库内仍按上传顺序逐个解析，与原行为一致，空出的线程留给其他知识库）。
    workers: int = field(default_factory=lambda: _int('FINRAG_WORKERS', 3))
    kb_workers: int = field(default_factory=lambda: _int('FINRAG_KB_WORKERS', 1))
    max_upload_mb: int = field(default_factory=lambda: _int('FINRAG_MAX_UPLOAD_MB', 200))
    auto_resume: bool = field(default_factory=lambda: _bool('FINRAG_AUTO_RESUME', True))
    config: dict = field(default_factory=load_config)

    def __post_init__(self):
        self.data_dir = Path(self.data_dir)
        self.embed_local_dir = Path(self.embed_local_dir)
        if not self.embed_local_dir.is_absolute():
            self.embed_local_dir = ROOT / self.embed_local_dir
        if self.embed_provider not in ('api', 'qwen', 'bge'):
            raise ValueError(f'FINRAG_EMBED_PROVIDER 只支持 api / qwen / bge，当前为 {self.embed_provider}')
        if not self.milvus_uri:
            self.milvus_uri = str(self.data_dir / 'milvus.db')
        self.base_url = self.base_url.rstrip('/')
        self.vision_base_url = (self.vision_base_url or self.base_url).rstrip('/')
        self.vision_api_key = self.vision_api_key or self.api_key
        self.embed_base_url = self.embed_base_url.rstrip('/')
        self.rerank_api_key = self.rerank_api_key or self.embed_api_key

    @property
    def llm_enabled(self):
        """问答模型可用。"""
        return bool(self.api_key) and not self.offline

    @property
    def vision_llm_enabled(self):
        return bool(self.vision_api_key) and not self.offline

    @property
    def embed_enabled(self):
        return self.embed_provider == 'api' and bool(self.embed_api_key) and not self.offline

    @property
    def rerank_enabled(self):
        return bool(self.rerank_api_key) and not self.offline

    @property
    def files_dir(self):
        return self.data_dir / 'files'

    @property
    def db_path(self):
        return self.data_dir / 'finrag.sqlite3'

    def prepare(self):
        for path in (self.data_dir, self.files_dir, self.data_dir / 'cache'):
            path.mkdir(parents=True, exist_ok=True)

    def cfg(self, section, key):
        return self.config.get(section, {}).get(key, DEFAULT_CONFIG[section][key])
