"""可选：调用 MinerU CLI 解析复杂版面 PDF，并把 content_list.json 转为统一 Block。

MinerU 2.x 的 content_list 只给出页码（page_idx），不含坐标，因此这些块只能定位到页。
"""
import json
from pathlib import Path
import re
import shutil
import subprocess

from bs4 import BeautifulSoup
import fitz

from app.ingest.mupdf import MUPDF
from app.ingest.office_parser import html_table_rows
from app.ingest.pdf_parser import elements_to_blocks
from app.models import ParseResult


def run_mineru(pdf_path, out_dir, settings, timeout=3600):
    if not shutil.which(settings.mineru_cmd):
        raise RuntimeError(f'找不到 MinerU 命令：{settings.mineru_cmd}')
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([settings.mineru_cmd, '-p', str(pdf_path), '-o', str(out_dir),
                           '-b', settings.mineru_backend, '-l', 'ch'],
                          capture_output=True, timeout=timeout)
    found = sorted(out_dir.rglob('*_content_list.json'))
    if not found:
        detail = (proc.stderr or proc.stdout).decode('utf-8', 'ignore')[-600:]
        raise RuntimeError(f'MinerU 未生成 content_list.json：{detail}')
    return found[0]


def content_list_to_result(content_list_path, pdf_path, ctx):
    items = json.loads(Path(content_list_path).read_text(encoding='utf-8'))
    base = Path(content_list_path).parent
    with MUPDF, fitz.open(str(pdf_path)) as doc:
        pages = [[round(p.rect.width, 1), round(p.rect.height, 1)] for p in doc]
    els = []
    for n, item in enumerate(items):
        page = int(item.get('page_idx', 0)) + 1
        kind = item.get('type')
        bbox = [0, 0, 0, 0]
        if kind == 'text' or kind == 'equation':
            text = (item.get('text') or '').strip()
            if text:
                els.append({'kind': 'text', 'page': page, 'bbox': bbox, 'text': text,
                            'level': int(item.get('text_level') or 0),
                            'spans': [{'page': page, 'bbox': None}]})
        elif kind == 'table' and item.get('table_body'):
            table = BeautifulSoup(item['table_body'], 'lxml').find('table')
            rows = html_table_rows(table) if table is not None else []
            if rows:
                els.append({'kind': 'table', 'page': page, 'bbox': bbox, 'raw_rows': rows,
                            'caption': ' '.join(item.get('table_caption') or []),
                            'unit': None, 'spans': [{'page': page, 'bbox': None}]})
        elif kind == 'image' and item.get('img_path'):
            src = base / item['img_path']
            if src.exists():
                ctx.asset_dir.mkdir(parents=True, exist_ok=True)
                name = f'mineru_{n:04d}{src.suffix}'
                shutil.copy(src, ctx.asset_dir / name)
                caption = ' '.join(item.get('image_caption') or [])
                els.append({'kind': 'image', 'page': page, 'bbox': bbox, 'asset': f'assets/{name}',
                            'caption': caption, 'source': 'mineru', 'inner': []})
    from app.finance.normalize import detect_unit
    for el in els:
        if el['kind'] == 'table':
            el['unit'] = detect_unit(el.get('caption', ''))
    blocks = elements_to_blocks(els)
    for b in blocks:
        b.bbox = None
        b.data.pop('spans', None) if b.type != 'table' else None
        if b.type == 'table':
            b.data['spans'] = [{'page': s['page'], 'bbox': None} for s in b.data.get('spans', [])]
    return ParseResult(blocks, pages, parser='mineru', warnings=ctx.warnings)


def parse_with_mineru(pdf_path, ctx, settings):
    out_dir = ctx.asset_dir.parent / 'mineru'
    path = run_mineru(pdf_path, out_dir, settings)
    return content_list_to_result(path, pdf_path, ctx)


def is_tableish(text):
    return bool(re.search(r'\|.*\|', text or ''))
