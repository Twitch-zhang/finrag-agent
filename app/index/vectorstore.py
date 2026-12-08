"""向量库接口：MilvusStore（Milvus Standalone / Lite）与 FaissStore（本地备选）。

针对大几十 GB 生产知识库优化：
- Milvus Standalone（远端 http/tcp URI）启用 kb_id Partition Key 自动分区 + doc_id 标量倒排索引；
- 远端 MilvusClient 原生支持并发，去掉客户端全局互斥锁，后台批量写入不阻塞前台问答检索；
- 支持按 kb_id + enabled 字段过滤，停用文档再多也不用拼超长 doc_id not in [...] 表达式；
- 向量索引类型（AUTOINDEX / HNSW / IVF_FLAT / IVF_SQ8 / DISKANN）及构建、检索参数可配置，
  已有集合可只重建索引而不重新向量化；
- 兼容存量无 kb_id / enabled 字段的旧集合与本地 Milvus Lite 开发环境。
"""
from contextlib import nullcontext
import json
import logging
from pathlib import Path
import re
import threading
import time
import warnings

import numpy as np

log = logging.getLogger('finrag.vector')
_COUNT_TTL = 5.0
_META_BATCH = 500
# 索引类型 -> (默认构建参数, 默认检索参数)；Milvus 2.5 Standalone 支持的浮点向量索引
INDEX_DEFAULTS = {
    'AUTOINDEX': ({}, {}),
    'HNSW': ({'M': 16, 'efConstruction': 200}, {'ef': 128}),
    'IVF_FLAT': ({'nlist': 4096}, {'nprobe': 64}),
    'IVF_SQ8': ({'nlist': 4096}, {'nprobe': 64}),
    'DISKANN': ({}, {'search_list': 100}),
}
# 检索参数里须不小于 top_k 的项
_TOPK_FLOOR_PARAMS = ('ef', 'search_list')


def _sanitize(name):
    return re.sub(r'[^0-9a-zA-Z_]', '_', name)


class VectorStore:
    """records: {id, vector, doc_id, kb_id, enabled, company, year, doc_type, chunk_type}

    filters: {kb_id: str, enabled_only: bool, doc_ids: [...], exclude_doc_ids: [...],
              companies: [...], years: [...], doc_types: [...]}
    """
    has_kb_id = True
    has_enabled = False
    is_remote = False

    def upsert(self, records):
        raise NotImplementedError

    def search(self, vector, top_k=20, filters=None):
        raise NotImplementedError

    def delete_doc(self, doc_id):
        raise NotImplementedError

    def delete_docs(self, doc_ids):
        for doc_id in doc_ids:
            self.delete_doc(doc_id)

    def delete_kb(self, kb_id):
        raise NotImplementedError

    def update_doc_kb(self, doc_id, kb_id, chunk_ids=None):
        self.update_doc_meta(doc_id, chunk_ids=chunk_ids, kb_id=kb_id)

    def update_doc_meta(self, doc_id, chunk_ids=None, **changes):
        """改写某文档全部切片的 kb_id / enabled；chunk_ids 为该文档的切片 id（来自 chunks 表），用于分批读写。"""

    def index_info(self):
        return {'configured': 'FLAT', 'actual': 'FLAT'}

    def count(self):
        raise NotImplementedError

    def reset(self):
        raise NotImplementedError


class MilvusStore(VectorStore):
    backend = 'milvus'

    def __init__(self, uri, dim, signature, token='', num_partitions=64,
                 index_type='AUTOINDEX', index_params=None, search_params=None):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            from pymilvus import DataType, MilvusClient
        self.DataType = DataType
        self.uri = uri
        self.is_remote = uri.startswith(('http://', 'https://', 'tcp://'))
        self.num_partitions = max(1, int(num_partitions or 64))
        index_type = (index_type or 'AUTOINDEX').upper()
        if index_type not in INDEX_DEFAULTS:
            raise ValueError(f'不支持的向量索引类型 {index_type}，可选：{"/".join(INDEX_DEFAULTS)}')
        if not self.is_remote and index_type != 'AUTOINDEX':
            log.warning('Milvus Lite 只使用 AUTOINDEX，已忽略 MILVUS_INDEX_TYPE=%s（仅 Standalone 生效）', index_type)
            index_type, index_params, search_params = 'AUTOINDEX', None, None
        build_default, search_default = INDEX_DEFAULTS[index_type]
        self.index_type = index_type
        self.index_params = {**build_default, **(index_params or {})}
        self.search_params = {**search_default, **(search_params or {})}
        self.actual_index_type = None
        if not self.is_remote:
            Path(uri).parent.mkdir(parents=True, exist_ok=True)
        self.client = MilvusClient(uri, token=token) if token else MilvusClient(uri)
        self.dim = dim
        self.collection = _sanitize(f'chunks_{signature}')
        # 远端 Milvus Standalone 支持多线程并发，不再使用客户端全局大锁阻塞读写；
        # 仅本地嵌入式 Milvus Lite 单文件模式保留线程锁。
        self.lock = nullcontext() if self.is_remote else threading.RLock()
        self._admin_lock = threading.RLock()
        self._count_cache = None
        self._resetting = False
        self._rebuilding_index = False
        self.has_kb_id = True
        self.has_enabled = True
        self._ensure()

    def _invalidate_count(self):
        self._count_cache = None

    def _vector_index_params(self):
        index = self.client.prepare_index_params()
        kw = {'field_name': 'vector', 'index_name': 'vector', 'index_type': self.index_type, 'metric_type': 'COSINE'}
        if self.index_params:
            kw['params'] = dict(self.index_params)
        index.add_index(**kw)
        return index

    def _read_index_type(self):
        try:
            names = self.client.list_indexes(self.collection, field_name='vector') or ['vector']
            info = self.client.describe_index(self.collection, index_name=names[0]) or {}
            return str(info.get('index_type') or '').upper() or None, names[0]
        except Exception as exc:
            log.warning('读取 Milvus 向量索引信息失败：%s', exc)
            return None, 'vector'

    def _ensure(self):
        with self._admin_lock:
            if self.client.has_collection(self.collection):
                try:
                    desc = self.client.describe_collection(self.collection)
                    fields = {f.get('name') for f in (desc.get('fields') or [])}
                    self.has_kb_id = 'kb_id' in fields
                    self.has_enabled = 'enabled' in fields
                    if not self.has_kb_id or not self.has_enabled:
                        log.warning('Milvus 集合 %s 缺少 %s 字段（旧版 Schema），已自动降级兼容；'
                                    '建议在页面点“重建”向量，升级为 kb_id 分区 + 启用状态过滤',
                                    self.collection, '/'.join(f for f in ('kb_id', 'enabled') if f not in fields))
                except Exception as exc:
                    log.warning('检查 Milvus 集合字段失败：%s', exc)
                    self.has_kb_id = self.has_enabled = False
                self.actual_index_type, _ = self._read_index_type()
                if self.is_remote and self.actual_index_type and self.actual_index_type != self.index_type:
                    log.warning('Milvus 集合 %s 当前向量索引为 %s，配置为 %s；调用 POST /api/admin/vector-index/rebuild '
                                '可只重建索引（不重新向量化）', self.collection, self.actual_index_type, self.index_type)
                return
            DT = self.DataType
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field('id', DT.VARCHAR, is_primary=True, max_length=64)
            schema.add_field('vector', DT.FLOAT_VECTOR, dim=self.dim)
            schema.add_field('kb_id', DT.VARCHAR, max_length=64, is_partition_key=self.is_remote)
            schema.add_field('enabled', DT.BOOL)
            schema.add_field('doc_id', DT.VARCHAR, max_length=64)
            schema.add_field('company', DT.VARCHAR, max_length=256)
            schema.add_field('year', DT.INT64)
            schema.add_field('doc_type', DT.VARCHAR, max_length=64)
            schema.add_field('chunk_type', DT.VARCHAR, max_length=32)
            index = self._vector_index_params()
            if self.is_remote:
                index.add_index(field_name='doc_id', index_type='INVERTED')
            kwargs = {'num_partitions': self.num_partitions} if self.is_remote else {}
            self.client.create_collection(self.collection, schema=schema, index_params=index, **kwargs)
            self.has_kb_id = self.has_enabled = True
            self.actual_index_type = self.index_type
            log.info('已创建 Milvus 集合 %s（%s，kb_id_partition_key=%s，向量索引 %s %s）',
                     self.collection, 'Standalone/远程' if self.is_remote else 'Lite/本地', self.is_remote,
                     self.index_type, self.index_params or '')

    def index_info(self):
        return {'configured': self.index_type, 'actual': self.actual_index_type,
                'build_params': self.index_params, 'search_params': self.search_params}

    def rebuild_index(self):
        """按当前配置只重建向量索引（不重新向量化）。期间集合会被释放，问答检索暂不可用。"""
        if not self.is_remote:
            raise RuntimeError('Milvus Lite 不支持切换索引类型')
        with self._admin_lock:
            self._rebuilding_index = True
            try:
                _, name = self._read_index_type()
                log.info('开始重建 Milvus 向量索引：%s -> %s %s', self.actual_index_type, self.index_type, self.index_params)
                self.client.release_collection(self.collection)
                self.client.drop_index(self.collection, index_name=name)
                self.client.create_index(self.collection, self._vector_index_params())
                self.client.load_collection(self.collection)
                self.actual_index_type, _ = self._read_index_type()
                log.info('Milvus 向量索引重建完成：%s', self.actual_index_type)
                return self.index_info()
            finally:
                self._rebuilding_index = False

    def _expr(self, filters):
        parts = []
        filters = filters or {}
        if filters.get('kb_id') and self.has_kb_id:
            parts.append(f'kb_id == {json.dumps(str(filters["kb_id"]), ensure_ascii=False)}')
        if filters.get('enabled_only') and self.has_enabled:
            parts.append('enabled == true')
        if filters.get('doc_ids'):
            parts.append(f'doc_id in {json.dumps(list(filters["doc_ids"]), ensure_ascii=False)}')
        if filters.get('exclude_doc_ids'):
            parts.append(f'doc_id not in {json.dumps(list(filters["exclude_doc_ids"]), ensure_ascii=False)}')
        if filters.get('companies'):
            parts.append(f'company in {json.dumps(list(filters["companies"]), ensure_ascii=False)}')
        if filters.get('years'):
            parts.append(f'year in {json.dumps([int(y) for y in filters["years"]])}')
        if filters.get('doc_types'):
            parts.append(f'doc_type in {json.dumps(list(filters["doc_types"]))}')
        return ' and '.join(parts)

    def upsert(self, records):
        if not records:
            return
        rows = []
        for r in records:
            row = {'id': r['id'], 'vector': [float(x) for x in r['vector']], 'doc_id': r['doc_id'],
                   'company': (r.get('company') or '')[:250], 'year': int(r.get('year') or 0),
                   'doc_type': r.get('doc_type') or '', 'chunk_type': r.get('chunk_type') or ''}
            if self.has_kb_id:
                row['kb_id'] = r.get('kb_id') or ''
            if self.has_enabled:
                row['enabled'] = bool(r.get('enabled', True))
            rows.append(row)
        with self.lock:
            for i in range(0, len(rows), _META_BATCH):
                self.client.upsert(self.collection, rows[i:i + _META_BATCH])
        self._invalidate_count()

    def _search_kwargs(self, top_k):
        if not self.is_remote or not self.search_params:
            return {}
        params = dict(self.search_params)
        for key in _TOPK_FLOOR_PARAMS:
            if key in params:
                params[key] = max(int(params[key]), int(top_k))
        return {'search_params': {'metric_type': 'COSINE', 'params': params}}

    def search(self, vector, top_k=20, filters=None):
        expr = self._expr(filters)
        with self.lock:
            res = self.client.search(self.collection, [list(map(float, vector))], limit=top_k,
                                     filter=expr, output_fields=['doc_id'], **self._search_kwargs(top_k))
        return [(hit['id'], float(hit['distance'])) for hit in (res[0] if res else [])]

    def delete_doc(self, doc_id):
        with self.lock:
            self.client.delete(self.collection, filter=f'doc_id == {json.dumps(doc_id)}')
        self._invalidate_count()

    def delete_docs(self, doc_ids):
        ids = list(doc_ids)
        for i in range(0, len(ids), 200):
            with self.lock:
                self.client.delete(self.collection, filter=f'doc_id in {json.dumps(ids[i:i + 200], ensure_ascii=False)}')
        if ids:
            self._invalidate_count()

    def delete_kb(self, kb_id):
        if not kb_id or not self.has_kb_id:
            return False
        with self.lock:
            self.client.delete(self.collection, filter=f'kb_id == {json.dumps(str(kb_id), ensure_ascii=False)}')
        self._invalidate_count()
        return True

    def update_doc_meta(self, doc_id, chunk_ids=None, **changes):
        """移库 / 启停时改写该文档切片的 kb_id、enabled。Milvus 2.5 没有局部更新，只能连同向量读出再整行 upsert；
        给了 chunk_ids 时按主键分批读写（超大文档不会一次读出全部向量），只回写确有变化的行。"""
        if 'kb_id' in changes:
            changes['kb_id'] = changes['kb_id'] or ''
        if 'enabled' in changes:
            changes['enabled'] = bool(changes['enabled'])
        changes = {k: v for k, v in changes.items()
                   if (k == 'kb_id' and self.has_kb_id) or (k == 'enabled' and self.has_enabled)}
        if not doc_id or not changes:
            return
        fields = ['id', 'vector', 'doc_id', 'company', 'year', 'doc_type', 'chunk_type']
        fields += [f for f in ('kb_id', 'enabled') if getattr(self, f'has_{f}')]
        if chunk_ids is None:
            filters = [f'doc_id == {json.dumps(doc_id)}']
        else:
            ids = list(chunk_ids)
            filters = [f'id in {json.dumps(ids[i:i + _META_BATCH])}' for i in range(0, len(ids), _META_BATCH)]
        touched = False
        for flt in filters:
            with self.lock:
                rows = self.client.query(self.collection, filter=flt, output_fields=fields)
                rows = [r for r in rows if any(r.get(k) != v for k, v in changes.items())]
                for r in rows:
                    r.update(changes)
                for i in range(0, len(rows), _META_BATCH):
                    self.client.upsert(self.collection, rows[i:i + _META_BATCH])
            touched = touched or bool(rows)
        if touched:
            self._invalidate_count()

    def count(self):
        if self._resetting:
            return 0
        cache = self._count_cache
        if self._rebuilding_index:
            return cache[1] if cache else 0
        now_ts = time.monotonic()
        if cache and now_ts - cache[0] < _COUNT_TTL:
            return cache[1]
        try:
            with self.lock:
                res = self.client.query(self.collection, filter='', output_fields=['count(*)'])
        except Exception as exc:
            log.warning('查询 Milvus 集合 %s 向量数失败：%s', self.collection, exc)
            return cache[1] if cache else 0
        val = int(res[0]['count(*)']) if res else 0
        self._count_cache = (now_ts, val)
        return val

    def reset(self):
        with self._admin_lock:
            self._resetting = True
            self._invalidate_count()
            try:
                with self.lock:
                    if self.client.has_collection(self.collection):
                        self.client.drop_collection(self.collection)
                self._ensure()
            finally:
                self._invalidate_count()
                self._resetting = False


class FaissStore(VectorStore):
    """单机备选：向量矩阵常驻内存并落盘为 .npy；无过滤时用 FAISS 内积检索，有过滤时在候选子集上精确计算。"""
    backend = 'faiss'
    has_kb_id = True
    has_enabled = True
    is_remote = False

    def __init__(self, directory, dim, signature):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.base = self.dir / _sanitize(signature)
        self.lock = threading.RLock()
        try:
            import faiss
            faiss.omp_set_num_threads(1)
            self.faiss = faiss
        except ImportError:
            self.faiss = None
        self.vectors = np.zeros((0, dim), dtype='float32')
        self.meta = []
        self._index = None
        if self.base.with_suffix('.npy').exists():
            self.vectors = np.load(self.base.with_suffix('.npy'))
            self.meta = json.loads(self.base.with_suffix('.json').read_text(encoding='utf-8'))
            self.has_kb_id = (not self.meta) or ('kb_id' in self.meta[0])
            self.has_enabled = (not self.meta) or ('enabled' in self.meta[0])

    def _save(self):
        np.save(self.base.with_suffix('.npy'), self.vectors)
        self.base.with_suffix('.json').write_text(json.dumps(self.meta, ensure_ascii=False), encoding='utf-8')
        self._index = None

    def _faiss_index(self):
        if self._index is None and self.faiss is not None and len(self.meta):
            index = self.faiss.IndexFlatIP(self.dim)
            index.add(self.vectors)
            self._index = index
        return self._index

    def upsert(self, records):
        if not records:
            return
        with self.lock:
            ids = {r['id'] for r in records}
            keep = [i for i, m in enumerate(self.meta) if m['id'] not in ids]
            vecs = np.asarray([r['vector'] for r in records], dtype='float32').reshape(-1, self.dim)
            self.vectors = np.vstack([self.vectors[keep], vecs]) if keep else vecs
            self.meta = [self.meta[i] for i in keep] + [
                {'id': r['id'], 'doc_id': r['doc_id'], 'kb_id': r.get('kb_id') or '',
                 'enabled': bool(r.get('enabled', True)),
                 'company': r.get('company') or '', 'year': int(r.get('year') or 0),
                 'doc_type': r.get('doc_type') or '', 'chunk_type': r.get('chunk_type') or ''}
                for r in records]
            self.has_kb_id = True
            self.has_enabled = all('enabled' in m for m in self.meta[:1])
            self._save()

    def _mask(self, filters):
        filters = filters or {}
        mask = np.ones(len(self.meta), dtype=bool)
        if filters.get('kb_id') and self.has_kb_id:
            target = str(filters['kb_id'])
            mask &= np.array([m.get('kb_id', '') == target for m in self.meta], dtype=bool)
        if filters.get('enabled_only') and self.has_enabled:
            mask &= np.array([m.get('enabled', True) for m in self.meta], dtype=bool)
        if filters.get('exclude_doc_ids'):
            excluded = {str(v) for v in filters['exclude_doc_ids']}
            mask &= np.array([m['doc_id'] not in excluded for m in self.meta], dtype=bool)
        for key, field, cast in (('doc_ids', 'doc_id', str), ('companies', 'company', str),
                                 ('years', 'year', int), ('doc_types', 'doc_type', str)):
            if filters.get(key):
                allowed = {cast(v) for v in filters[key]}
                mask &= np.array([m[field] in allowed for m in self.meta], dtype=bool)
        return mask

    def search(self, vector, top_k=20, filters=None):
        with self.lock:
            if not self.meta:
                return []
            q = np.asarray(vector, dtype='float32').reshape(1, -1)
            mask = self._mask(filters)
            if mask.all() and self._faiss_index() is not None:
                scores, idx = self._faiss_index().search(q, min(top_k, len(self.meta)))
                return [(self.meta[i]['id'], float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]
            cand = np.flatnonzero(mask)
            if not len(cand):
                return []
            scores = self.vectors[cand] @ q[0]
            order = np.argsort(-scores)[:top_k]
            return [(self.meta[cand[i]]['id'], float(scores[i])) for i in order]

    def delete_doc(self, doc_id):
        with self.lock:
            keep = [i for i, m in enumerate(self.meta) if m['doc_id'] != doc_id]
            self.vectors = self.vectors[keep] if keep else np.zeros((0, self.dim), dtype='float32')
            self.meta = [self.meta[i] for i in keep]
            self._save()

    def delete_docs(self, doc_ids):
        drop = set(doc_ids)
        with self.lock:
            keep = [i for i, m in enumerate(self.meta) if m['doc_id'] not in drop]
            if len(keep) == len(self.meta):
                return
            self.vectors = self.vectors[keep] if keep else np.zeros((0, self.dim), dtype='float32')
            self.meta = [self.meta[i] for i in keep]
            self._save()

    def delete_kb(self, kb_id):
        if not kb_id or not self.has_kb_id:
            return False
        with self.lock:
            keep = [i for i, m in enumerate(self.meta) if m.get('kb_id', '') != kb_id]
            if len(keep) == len(self.meta):
                return True
            self.vectors = self.vectors[keep] if keep else np.zeros((0, self.dim), dtype='float32')
            self.meta = [self.meta[i] for i in keep]
            self._save()
        return True

    def update_doc_meta(self, doc_id, chunk_ids=None, **changes):
        changes = {k: (v or '') if k == 'kb_id' else bool(v) for k, v in changes.items() if k in ('kb_id', 'enabled')}
        if not doc_id or not changes:
            return
        with self.lock:
            changed = False
            for m in self.meta:
                if m['doc_id'] == doc_id and any(m.get(k) != v for k, v in changes.items()):
                    m.update(changes)
                    changed = True
            if changed:
                self._save()

    def count(self):
        return len(self.meta)

    def reset(self):
        with self.lock:
            self.vectors = np.zeros((0, self.dim), dtype='float32')
            self.meta = []
            self.has_kb_id = True
            self._save()


def create_store(settings, embedder):
    if settings.vector_backend == 'faiss':
        return FaissStore(settings.data_dir / 'faiss', embedder.dim, embedder.signature)
    return MilvusStore(settings.milvus_uri, embedder.dim, embedder.signature, settings.milvus_token,
                       num_partitions=settings.milvus_num_partitions,
                       index_type=settings.milvus_index_type,
                       index_params=settings.milvus_index_params,
                       search_params=settings.milvus_search_params)
