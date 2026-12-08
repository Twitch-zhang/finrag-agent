"""OCR 引擎：PaddleOCR → RapidOCR（ONNX）→ Tesseract，按可用性自动选择。"""
from dataclasses import dataclass
import io
import logging
import os
import shutil
import subprocess
import threading

import numpy as np
from PIL import Image

log = logging.getLogger('finrag.ocr')
os.environ.setdefault('DISABLE_MODEL_SOURCE_CHECK', 'True')
os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')


@dataclass
class OcrLine:
    bbox: tuple      # 像素坐标 (x0, y0, x1, y1)
    text: str
    score: float = 1.0


def _image(png_bytes):
    return np.array(Image.open(io.BytesIO(png_bytes)).convert('RGB'))


class PaddleEngine:
    name = 'paddleocr'

    def __init__(self):
        from paddleocr import PaddleOCR
        self.ocr = PaddleOCR(
            lang='ch', use_doc_orientation_classify=False, use_doc_unwarping=False,
            use_textline_orientation=False,
            text_detection_model_name='PP-OCRv5_mobile_det',
            text_recognition_model_name='PP-OCRv5_mobile_rec')

    def recognize(self, png_bytes):
        out = []
        for res in self.ocr.predict(_image(png_bytes)):
            for text, score, box in zip(res['rec_texts'], res['rec_scores'], res['rec_boxes']):
                if text.strip():
                    out.append(OcrLine(tuple(float(v) for v in box[:4]), text.strip(), float(score)))
        return out


class RapidEngine:
    name = 'rapidocr'

    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self.ocr = RapidOCR()

    def recognize(self, png_bytes):
        result, _ = self.ocr(_image(png_bytes))
        out = []
        for box, text, score in result or []:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            if str(text).strip():
                out.append(OcrLine((min(xs), min(ys), max(xs), max(ys)), str(text).strip(), float(score)))
        return out


class TesseractEngine:
    name = 'tesseract'

    def __init__(self):
        if not shutil.which('tesseract'):
            raise RuntimeError('未安装 tesseract')

    def recognize(self, png_bytes):
        proc = subprocess.run(['tesseract', 'stdin', 'stdout', '-l', 'chi_sim+eng', '--psm', '6', 'tsv'],
                              input=png_bytes, capture_output=True, timeout=180)
        lines = {}
        for row in proc.stdout.decode('utf-8', 'ignore').splitlines()[1:]:
            parts = row.split('\t')
            if len(parts) < 12 or not parts[11].strip():
                continue
            key = (parts[2], parts[3], parts[4])
            x, y, w, h = (int(v) for v in parts[6:10])
            item = lines.setdefault(key, {'words': [], 'box': [x, y, x + w, y + h], 'conf': []})
            item['words'].append(parts[11])
            b = item['box']
            item['box'] = [min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)]
            item['conf'].append(float(parts[10]))
        out = []
        for item in lines.values():
            text = ''
            for word in item['words']:
                if text and (word[0].isascii() and text[-1].isascii()):
                    text += ' '
                text += word
            out.append(OcrLine(tuple(item['box']), text, sum(item['conf']) / len(item['conf']) / 100))
        out.sort(key=lambda l: (l.bbox[1], l.bbox[0]))
        return out


_ENGINES = {'paddle': PaddleEngine, 'paddleocr': PaddleEngine, 'rapid': RapidEngine,
            'rapidocr': RapidEngine, 'tesseract': TesseractEngine}
_cache = {}
_lock = threading.Lock()


class LockedEngine:
    def __init__(self, engine):
        self.engine = engine
        self.name = engine.name
        self._lock = threading.Lock()

    def recognize(self, png_bytes):
        with self._lock:
            return self.engine.recognize(png_bytes)


def get_engine(preference='auto'):
    """返回可用 OCR 引擎；全部不可用时返回 None。"""
    preference = (preference or 'auto').lower()
    if preference == 'none':
        return None
    with _lock:
        if preference in _cache:
            return _cache[preference]
        order = ['paddle', 'rapid', 'tesseract'] if preference == 'auto' else [preference]
        engine = None
        for name in order:
            try:
                engine = LockedEngine(_ENGINES[name]())
                log.info('OCR 引擎：%s', engine.name)
                break
            except Exception as exc:  # 依赖缺失/动态库加载失败时尝试下一个
                log.info('OCR 引擎 %s 不可用：%s', name, str(exc)[:200])
        _cache[preference] = engine
        return engine
