"""按文件类型选择解析器。"""
from bisect import bisect_right
import logging
import re
import shutil

import fitz

from app.ingest import convert
from app.ingest.mupdf import MUPDF
from app.ingest.office_parser import parse_docx, parse_html, parse_pptx, parse_text, parse_xls, parse_xlsx
from app.ingest.pdf_parser import parse_pdf
from app.models import Block

log = logging.getLogger('finrag.parse')


def parse_file(path, ext, workdir, ctx, settings):
    """返回 ParseResult；workdir 为 files/<doc_id>/，ParseResult.source_pdf 为可预览 PDF 的相对路径。"""
    kind = convert.kind_of(ext)
    if kind is None:
        raise ValueError(f'不支持的文件类型：{ext}')
    conv_dir = workdir / 'converted'
    if kind == 'pdf':
        return _parse_pdf(path, ctx, settings, rel=path.name)
    if kind == 'word':
        if ext != '.docx':
            path = convert.soffice_convert(path, conv_dir, 'docx', settings.soffice_cmd)
        result = parse_docx(path, ctx)
        _attach_preview_pdf(result, path, conv_dir, settings)
        return result
    if kind == 'excel':
        if ext in ('.xlsx', '.xlsm'):
            return parse_xlsx(path, ctx)
        if ext == '.xls':
            return parse_xls(path, ctx)
        return parse_xlsx(convert.soffice_convert(path, conv_dir, 'xlsx', settings.soffice_cmd), ctx)
    if kind == 'ppt':
        if convert.soffice_available(settings.soffice_cmd):
            pdf = convert.soffice_convert(path, conv_dir, 'pdf', settings.soffice_cmd)
            return _parse_pdf(pdf, ctx, settings, rel=f'converted/{pdf.name}')
        if ext == '.pptx':
            return parse_pptx(path, ctx)
        raise RuntimeError('解析 PPT 需要 LibreOffice')
    if kind == 'image':
        return _parse_image(path, workdir, ctx)
    if kind == 'text':
        return parse_text(path, ctx)
    return parse_html(path, ctx)


def _parse_pdf(path, ctx, settings, rel):
    if settings.mineru_enabled:
        try:
            from app.ingest.mineru_parser import parse_with_mineru
            result = parse_with_mineru(path, ctx, settings)
            result.source_pdf = rel
            return result
        except Exception as exc:
            ctx.warn(f'MinerU 解析失败，改用内置解析：{str(exc)[:200]}')
    result = parse_pdf(path, ctx)
    result.source_pdf = rel
    return result


def _attach_preview_pdf(result, docx_path, conv_dir, settings):
    """Word 文档按原生结构解析；另转一份 PDF 只用于页面预览（失败不影响解析）。"""
    if not convert.soffice_available(settings.soffice_cmd):
        return
    try:
        pdf = convert.soffice_convert(docx_path, conv_dir, 'pdf', settings.soffice_cmd)
        result.source_pdf = f'converted/{pdf.name}'
        with MUPDF, fitz.open(str(pdf)) as doc:
            result.pages = [[round(p.rect.width, 1), round(p.rect.height, 1)] for p in doc]
            page_texts = [p.get_text('text') for p in doc]
    except Exception as exc:
        result.warnings.append(f'生成预览 PDF 失败：{str(exc)[:200]}')
        return
    try:
        assign_pages(result.blocks, page_texts)
    except Exception as exc:   # 页码只用于引用定位，失败不影响解析
        log.warning('Word 页码对应失败：%s', exc)


_WS = re.compile(r'[\s\u3000]+')


def assign_pages(blocks, page_texts, key_len=24):
    """Word 按原生结构解析没有页码：用每个块开头的文字在预览 PDF 中顺序查找，得到所在页（无坐标，只定位到页）。

    按文档顺序单调向后查找，避免目录、页眉里的同名文字把位置带偏；找不到的块沿用上一块的页码。
    """
    starts, full = [], []
    pos = 0
    for text in page_texts:
        starts.append(pos)
        norm = _WS.sub('', text)
        full.append(norm)
        pos += len(norm)
    full = ''.join(full)
    if not full:
        return 0
    cursor, last_page, found = 0, None, 0
    for b in blocks:
        if b.page:
            continue
        text = b.text if b.type != 'table' else ' '.join(str(c or '') for r in (b.data.get('rows') or [])[:2] for c in r)
        key = _WS.sub('', text or '')
        hit = -1
        for n in (key_len, 12, 6):
            if len(key) >= n:
                hit = full.find(key[:n], cursor)
                if hit >= 0:
                    break
        if hit >= 0:
            cursor = hit
            last_page = bisect_right(starts, hit)
            found += 1
        if last_page:
            b.page = last_page
    first = next((b.page for b in blocks if b.page), None)
    for b in blocks:            # 第一个能定位的块之前的内容（封面、标题）归到该页
        if b.page:
            break
        b.page = first
    return found


def _parse_image(path, workdir, ctx):
    conv_dir = workdir / 'converted'
    conv_dir.mkdir(parents=True, exist_ok=True)
    with MUPDF, fitz.open(str(path)) as img:
        pdf_bytes = img.convert_to_pdf()
    pdf_path = conv_dir / 'image.pdf'
    pdf_path.write_bytes(pdf_bytes)
    ctx.cfg = dict(ctx.cfg, scan_page_vlm=False, scanned_text_chars=10 ** 9)
    result = parse_pdf(pdf_path, ctx)
    result.source_pdf = 'converted/image.pdf'
    if not any(b.type == 'image' for b in result.blocks):
        ctx.asset_dir.mkdir(parents=True, exist_ok=True)
        target = ctx.asset_dir / f'original{path.suffix.lower()}'
        shutil.copy(path, target)
        w, h = result.pages[0] if result.pages else (0, 0)
        ocr_text = ' '.join(b.text for b in result.blocks if b.type in ('text', 'heading'))
        result.blocks.append(Block('image', path.stem, 1, [0, 0, w, h], asset=f'assets/{target.name}',
                                   data={'caption': path.stem, 'source': 'upload', 'ocr_text': ocr_text[:2000]}))
    return result
