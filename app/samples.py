"""试切样本：上传的文件只解析、识别类型，不入库、不进知识库、不算向量；解析结果留着反复试切。

为了快，跳过表格摘要和图片描述（这两步要逐个调用模型），扫描页也只用本地 OCR。
样本最多保留 24 小时、最多 20 份，新上传时顺带清理。
"""
from dataclasses import asdict
import json
import logging
import shutil
import threading
import time

from app.db import new_id, now
from app.finance.metadata import DOC_TYPE_LABELS, detect_metadata
from app.ingest.dispatch import parse_file
from app.ingest.pdf_parser import ParseContext
from app.models import Block

log = logging.getLogger('finrag.samples')
KEEP_SECONDS = 24 * 3600
KEEP_COUNT = 20


class SampleStore:
    def __init__(self, ctx):
        self.ctx = ctx
        self.root = ctx.s.data_dir / 'samples'
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.running = threading.Semaphore(2)

    def _dir(self, sample_id):
        if not sample_id.startswith('s_') or not sample_id[2:].isalnum():
            raise KeyError(sample_id)
        return self.root / sample_id

    def _write(self, sample_id, **values):
        path = self._dir(sample_id) / 'info.json'
        with self.lock:
            info = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            info.update(values)
            path.write_text(json.dumps(info, ensure_ascii=False), encoding='utf-8')
        return info

    def info(self, sample_id):
        path = self._dir(sample_id) / 'info.json'
        if not path.exists():
            raise KeyError(sample_id)
        with self.lock:
            return json.loads(path.read_text(encoding='utf-8'))

    def cleanup(self):
        with self.lock:
            items = []
            for p in self.root.iterdir():
                if not p.is_dir():
                    continue
                try:
                    items.append((p.stat().st_mtime, p))
                except FileNotFoundError:
                    continue
            items.sort(key=lambda x: x[0], reverse=True)
            for i, (mtime, path) in enumerate(items):
                if i >= KEEP_COUNT or time.time() - mtime > KEEP_SECONDS:
                    shutil.rmtree(path, ignore_errors=True)

    def create(self, filename, ext, data):
        self.cleanup()
        sample_id = new_id('s_')
        workdir = self._dir(sample_id)
        workdir.mkdir(parents=True)
        (workdir / f'original{ext}').write_bytes(data)
        info = self._write(sample_id, id=sample_id, filename=filename, ext=ext, size=len(data), status='parsing',
                           progress=0, message='排队解析', created_at=now())
        threading.Thread(target=self._parse, args=(sample_id,), daemon=True, name=f'sample-{sample_id}').start()
        return info

    def _parse(self, sample_id):
        info = self.info(sample_id)
        workdir = self._dir(sample_id)
        try:
            with self.running:
                started = time.monotonic()
                last = [0.0]

                def progress(fraction, message):
                    if time.monotonic() - last[0] >= 0.5:
                        last[0] = time.monotonic()
                        self._write(sample_id, progress=round(min(max(fraction, 0), 1) * 0.9, 3), message=message)

                pctx = ParseContext(asset_dir=workdir / 'assets', cfg=dict(self.ctx.s.config['parse']),
                                    get_ocr=self.ctx.get_ocr, progress=progress, check=lambda: None)
                result = parse_file(workdir / f'original{info["ext"]}', info['ext'], workdir, pctx, self.ctx.s)
                for seq, b in enumerate(result.blocks):
                    b.id, b.seq = f'{sample_id}_b{seq:05d}', seq
                self._write(sample_id, progress=0.92, message='识别文件类型')
                meta = detect_metadata(result.blocks, info['filename'], self.ctx.llm)
                (workdir / 'blocks.json').write_text(json.dumps([asdict(b) for b in result.blocks], ensure_ascii=False),
                                                     encoding='utf-8')
                self._write(sample_id, status='done', progress=1, message='解析完成', meta=meta,
                            doc_type_label=DOC_TYPE_LABELS.get(meta.get('doc_type') or 'other', ''),
                            blocks=len(result.blocks), pages=len(result.pages) or None,
                            warnings=(result.warnings + pctx.warnings)[:20], seconds=round(time.monotonic() - started, 1))
        except Exception as exc:
            log.exception('试切样本解析失败：%s', info.get('filename'))
            self._write(sample_id, status='failed', message=f'解析失败：{str(exc)[:300]}')

    def blocks(self, sample_id):
        data = json.loads((self._dir(sample_id) / 'blocks.json').read_text(encoding='utf-8'))
        return [Block(**b) for b in data]

    def doc(self, sample_id):
        """给 build_chunks 用的文档信息。"""
        info = self.info(sample_id)
        return {'id': sample_id, 'filename': info['filename'], **(info.get('meta') or {})}
