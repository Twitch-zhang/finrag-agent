"""扫描页的多模态转写：坐标换算、结构还原，以及模型失败时回退本地 OCR。"""
from pathlib import Path

import fitz
import pytest

from app.ingest import vlm_scan
from app.ingest.pdf_parser import ParseContext, parse_pdf
from app.llm import ModelError
from app.settings import DEFAULT_CONFIG

SAMPLES = Path(__file__).resolve().parents[1] / 'samples'


def test_to_elements_scales_relative_coords():
    items = [{'type': 'heading', 'level': 3, 'text': '一、主要会计数据', 'bbox': [100, 50, 500, 80]},
             {'type': 'table', 'rows': [['项目', '2025年'], ['营业收入', '1,000.00', '多出的列']],
              'bbox': [100, 100, 900, 300]},
             {'type': 'table', 'rows': [['只有一行']], 'bbox': [0, 400, 1000, 420]},
             {'type': 'text', 'text': '   ', 'bbox': [0, 0, 10, 10]},
             {'type': 'text', 'text': '坐标缺失的段落'},
             'not-a-dict']
    els = vlm_scan.to_elements(items, 3, 600, 800)
    assert [e['kind'] for e in els] == ['text', 'table', 'text', 'text']
    head, table, single, nobox = els
    assert head['bbox'] == [60.0, 40.0, 300.0, 64.0] and head['level'] == 2  # 编号规则优先于模型层级
    assert table['raw_rows'] == [['项目', '2025年', ''], ['营业收入', '1,000.00', '多出的列']]
    assert table['vlm'] and table['spans'] == [{'page': 3, 'bbox': table['bbox']}]
    assert single['text'] == '只有一行' and not single.get('level')
    assert nobox['text'] == '坐标缺失的段落' and 0 <= nobox['bbox'][1] < nobox['bbox'][3] <= 800


def test_transcribe_accepts_list_and_rejects_garbage():
    class Fake:
        def __init__(self, reply):
            self.reply = reply

        def vision(self, *_a, **kw):
            assert kw['json_mode'] and kw['require_complete']
            return self.reply

    assert vlm_scan.transcribe(Fake('[{"type": "text", "text": "a"}]'), b'') == [{'type': 'text', 'text': 'a'}]
    assert vlm_scan.transcribe(Fake('```json\n{"blocks": []}\n```'), b'') == []
    with pytest.raises(ModelError):
        vlm_scan.transcribe(Fake('无法识别'), b'')
    with pytest.raises(ModelError):
        vlm_scan.transcribe(Fake('{"text": "x"}'), b'')


def _scanned_page_pdf(tmp_path):
    src = fitz.open(str(next(SAMPLES.glob('*年度报告.pdf'))))
    out = fitz.open()
    out.insert_pdf(src, from_page=6, to_page=6)
    path = tmp_path / 'scan.pdf'
    out.save(str(path))
    return path


class _NoOcr:
    def recognize(self, _png):
        return []


def _ctx(tmp_path, reader, ocr=None):
    return ParseContext(asset_dir=tmp_path / 'assets', cfg=dict(DEFAULT_CONFIG['parse']),
                        get_ocr=lambda: ocr, scan_reader=reader)


def test_parse_pdf_uses_scan_reader(tmp_path):
    calls = []

    def reader(png):
        calls.append(png[:8])
        return [{'type': 'text', 'text': '期末持有交易性金融资产 1,234.56 元。', 'bbox': [80, 200, 920, 260]}]

    result = parse_pdf(_scanned_page_pdf(tmp_path), _ctx(tmp_path, reader, _NoOcr()))
    assert calls == [b'\x89PNG\r\n\x1a\n'] and result.scanned_pages == [1]
    assert result.parser == 'pymupdf+vlm' and not result.warnings
    assert [(b.type, b.text, b.data.get('ocr_by')) for b in result.blocks] == [
        ('text', '期末持有交易性金融资产 1,234.56 元。', 'vlm')]


@pytest.mark.parametrize('reply', ['error', 'empty'])
def test_parse_pdf_falls_back_to_local_ocr(tmp_path, reply):
    class Ocr:
        def recognize(self, _png):
            from app.ingest.ocr import OcrLine
            return [OcrLine((100, 100, 900, 140), '本地 OCR 识别的文字')]

    def reader(_png):
        if reply == 'error':
            raise ModelError('HTTP 500')
        return []

    result = parse_pdf(_scanned_page_pdf(tmp_path), _ctx(tmp_path, reader, Ocr()))
    assert result.parser == 'pymupdf'
    assert [b.text for b in result.blocks] == ['本地 OCR 识别的文字']
    assert result.blocks[0].data.get('ocr') and 'ocr_by' not in result.blocks[0].data
    assert any('改用本地 OCR' in w for w in result.warnings)
