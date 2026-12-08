"""Word / Excel / PPT / 文本 / HTML / 图片解析。"""
import csv
import datetime as dt
import io
import re

from bs4 import BeautifulSoup
from PIL import Image

from app.finance.normalize import detect_unit
from app.ingest import headings
from app.ingest.headings import SectionTracker
from app.ingest.tables import build_table, table_html, table_plain
from app.models import Block, ParseResult


def _table_block(raw_rows, tracker, caption='', unit=None, page=None, bbox=None):
    data = build_table(raw_rows, caption, unit)
    if not data or not data['rows']:
        return None
    return Block('table', table_plain(data), page, bbox, html=table_html(data), data=data,
                 section_path=tracker.path)


def _text_or_heading(text, tracker, level=0, **kw):
    text = re.sub(r'[ \t\u3000]+', ' ', (text or '').strip())
    if not text:
        return None
    if level:
        tracker.push(level, text)
        return Block('heading', text, level=level, section_path=tracker.path, **kw)
    return Block('text', text, section_path=tracker.path, **kw)


def _save_image(blob, ctx, name):
    try:
        img = Image.open(io.BytesIO(blob))
        img.load()
    except Exception:
        return None
    if min(img.size) < ctx.cfg['min_image_side']:
        return None
    if img.mode not in ('RGB', 'RGBA', 'L'):
        img = img.convert('RGB')
    ctx.asset_dir.mkdir(parents=True, exist_ok=True)
    img.save(ctx.asset_dir / f'{name}.png')
    return f'assets/{name}.png'


def _caption_from(blocks):
    """表格前面紧邻的短段落作为表题；“单位：”行只取单位。"""
    caption, unit = '', None
    for b in reversed(blocks[-2:]):
        if b.type not in ('text', 'heading') or len(b.text) > 80:
            break
        u = detect_unit(b.text)
        if u and re.match(r'^\s*[(（]?\s*(?:金额)?(?:单位|币种)', b.text):
            unit = unit or u
            continue
        caption = b.text
        unit = unit or u
        break
    return caption, unit


# ---- Word ----
def parse_docx(path, ctx):
    from docx import Document
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    tracker = SectionTracker()
    blocks = []
    n_img = 0
    children = list(doc.element.body.iterchildren())
    for idx, child in enumerate(children):
        ctx.checkpoint()
        if child.tag == qn('w:p'):
            para = Paragraph(child, doc)
            text = para.text.strip()
            level = 0
            style = (para.style.name if para.style is not None else '') or ''
            m = re.match(r'(?:Heading|标题)\s*(\d)', style)
            if m:
                level = int(m.group(1))
            elif style in ('Title', '标题'):
                level = 1
            else:
                outline = child.find(f'{qn("w:pPr")}/{qn("w:outlineLvl")}')
                if outline is not None and outline.get(qn('w:val'), '').isdigit():
                    level = int(outline.get(qn('w:val'))) + 1
            if text and not level:
                runs = [r for r in para.runs if r.text.strip()]
                bold = bool(runs) and all(r.bold for r in runs)
                level = headings.classify(text, bold=bold)
            if text:
                block = _text_or_heading(text, tracker, level if level <= 6 else 0)
                if block:
                    blocks.append(block)
            for blip in child.iter(qn('a:blip')):
                rid = blip.get(qn('r:embed'))
                part = doc.part.related_parts.get(rid) if rid else None
                if part is None:
                    continue
                n_img += 1
                asset = _save_image(part.blob, ctx, f'docx_img{n_img:03d}')
                if asset:
                    caption = text if text and len(text) <= 60 else ''
                    blocks.append(Block('image', caption, asset=asset, section_path=tracker.path,
                                        data={'caption': caption, 'source': 'docx'}))
        elif child.tag == qn('w:tbl'):
            table = Table(child, doc)
            raw, above = [], []
            for row in table.rows:
                cells = row.cells
                out, tcs = [], []
                for c, cell in enumerate(cells):
                    tc = cell._tc
                    if c > 0 and tcs and tcs[-1] is tc:
                        out.append(None)
                    elif above and c < len(above) and above[c] is tc:
                        out.append(None)
                    else:
                        out.append(cell.text)
                    tcs.append(tc)
                raw.append(out)
                above = tcs
            caption, unit = _caption_from(blocks)
            block = _table_block(raw, tracker, caption, unit)
            if block:
                blocks.append(block)
        ctx.report((idx + 1) / max(1, len(children)), '解析 Word 文档')
    captions = set()
    for i, b in enumerate(blocks[:-1]):
        nxt = blocks[i + 1]
        if (b.type == 'image' and not b.data.get('caption') and nxt.type == 'text' and len(nxt.text) <= 60
                and re.match(r'^\s*(?:图|Figure|Chart)', nxt.text)):
            b.data['caption'] = b.text = nxt.text
            captions.add(i + 1)
    blocks = [b for i, b in enumerate(blocks) if i not in captions]
    return ParseResult(blocks, parser='python-docx', warnings=ctx.warnings)


# ---- Excel ----
def _fmt_cell(value, number_format=''):
    if value is None:
        return ''
    if isinstance(value, (dt.datetime, dt.date)):
        return value.strftime('%Y-%m-%d')
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        if '%' in (number_format or ''):
            return f'{value * 100:.2f}%'
        if float(value).is_integer():
            return str(int(value))
        return f'{value:.6f}'.rstrip('0').rstrip('.')
    return str(value).strip()


def _sheet_blocks(name, grid, tracker, blocks, ctx):
    blocks.append(_text_or_heading(f'工作表：{name}', tracker, level=1))
    region = []
    regions = []
    for row in grid:
        if any(v not in (None, '') for v in row):
            region.append(row)
        elif region:
            regions.append(region)
            region = []
    if region:
        regions.append(region)
    for region in regions:
        non_empty = [[v for v in r if v not in (None, '')] for r in region]
        if len(region) >= 2 and max(len(r) for r in non_empty) >= 2:
            caption = ''
            if len(non_empty[0]) == 1 and len(region) > 2:
                caption = str(non_empty[0][0])
                region = region[1:]
            caption = caption or (blocks[-1].text if blocks and blocks[-1].type == 'text' else '')
            unit = detect_unit(caption) or detect_unit(' '.join(str(v) for r in region[:3] for v in r if v))
            block = _table_block(region, tracker, caption, unit)
            if block:
                block.data['sheet'] = name
                blocks.append(block)
        else:
            for r in non_empty:
                text = ' '.join(str(v) for v in r)
                block = _text_or_heading(text, tracker)
                if block:
                    blocks.append(block)


def parse_xlsx(path, ctx, max_rows=5000):
    import openpyxl
    wb = openpyxl.load_workbook(str(path), data_only=True)
    tracker = SectionTracker()
    blocks = []
    sheets = [ws for ws in wb.worksheets if ws.sheet_state == 'visible']
    for i, ws in enumerate(sheets):
        covered = set()
        for rng in ws.merged_cells.ranges:
            for r in range(rng.min_row, rng.max_row + 1):
                for c in range(rng.min_col, rng.max_col + 1):
                    if (r, c) != (rng.min_row, rng.min_col):
                        covered.add((r, c))
        grid = []
        if ws.max_row > max_rows:
            ctx.warn(f'工作表 {ws.title} 超过 {max_rows} 行，只解析前 {max_rows} 行')
        for row in ws.iter_rows(min_row=1, max_row=min(ws.max_row, max_rows), max_col=ws.max_column):
            grid.append([None if (cell.row, cell.column) in covered else _fmt_cell(cell.value, cell.number_format)
                         for cell in row])
        _sheet_blocks(ws.title, grid, tracker, blocks, ctx)
        ctx.report((i + 1) / max(1, len(sheets)), f'解析工作表 {ws.title}')
    return ParseResult([b for b in blocks if b], parser='openpyxl', warnings=ctx.warnings)


def parse_xls(path, ctx, max_rows=5000):
    import xlrd
    book = xlrd.open_workbook(str(path), formatting_info=True)
    tracker = SectionTracker()
    blocks = []
    for sheet in book.sheets():
        covered = set()
        for r0, r1, c0, c1 in sheet.merged_cells:
            for r in range(r0, r1):
                for c in range(c0, c1):
                    if (r, c) != (r0, c0):
                        covered.add((r, c))
        grid = []
        for r in range(min(sheet.nrows, max_rows)):
            row = []
            for c in range(sheet.ncols):
                if (r, c) in covered:
                    row.append(None)
                    continue
                cell = sheet.cell(r, c)
                if cell.ctype == xlrd.XL_CELL_DATE:
                    value = xlrd.xldate.xldate_as_datetime(cell.value, book.datemode)
                else:
                    value = cell.value
                row.append(_fmt_cell(value))
            grid.append(row)
        _sheet_blocks(sheet.name, grid, tracker, blocks, ctx)
    return ParseResult([b for b in blocks if b], parser='xlrd', warnings=ctx.warnings)


# ---- PPT（无 LibreOffice 时的兜底）----
def parse_pptx(path, ctx):
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    prs = Presentation(str(path))
    tracker = SectionTracker()
    blocks = []
    for no, slide in enumerate(prs.slides, start=1):
        title = slide.shapes.title.text.strip() if slide.shapes.title is not None and slide.shapes.title.has_text_frame else ''
        blocks.append(_text_or_heading(title or f'第{no}页', tracker, level=1, page=None))
        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = ''.join(run.text for run in para.runs).strip()
                    if text:
                        blocks.append(_text_or_heading(text, tracker))
            elif getattr(shape, 'has_table', False) and shape.has_table:
                raw = [[cell.text for cell in row.cells] for row in shape.table.rows]
                block = _table_block(raw, tracker, title)
                if block:
                    blocks.append(block)
            elif shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                asset = _save_image(shape.image.blob, ctx, f'slide{no:03d}_{shape.shape_id}')
                if asset:
                    blocks.append(Block('image', title, asset=asset, section_path=tracker.path,
                                        data={'caption': title, 'source': 'pptx'}))
    return ParseResult([b for b in blocks if b], parser='python-pptx', warnings=ctx.warnings)


# ---- 文本 / Markdown / CSV ----
def read_text(path):
    raw = path.read_bytes()
    for enc in ('utf-8-sig', 'gb18030', 'utf-16'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode('utf-8', 'ignore')


def parse_text(path, ctx):
    text = read_text(path)
    tracker = SectionTracker()
    blocks = []
    if path.suffix.lower() == '.csv':
        rows = list(csv.reader(io.StringIO(text)))
        block = _table_block(rows, tracker, path.stem)
        return ParseResult([block] if block else [], parser='csv')
    markdown = path.suffix.lower() in ('.md', '.markdown')
    lines = text.splitlines()
    para, table = [], []

    def flush_para():
        if para:
            joined = ''.join(para) if headings.has_cjk(para) else ' '.join(para)
            level = 0 if markdown else headings.classify(joined)
            block = _text_or_heading(joined, tracker, level)
            if block:
                blocks.append(block)
            para.clear()

    def flush_table():
        if table:
            rows = [[c.strip() for c in ln.strip().strip('|').split('|')] for ln in table
                    if not re.fullmatch(r'\s*\|?\s*:?-{2,}.*', ln)]
            caption, unit = _caption_from(blocks)
            block = _table_block(rows, tracker, caption, unit)
            if block:
                blocks.append(block)
            table.clear()

    for line in lines:
        s = line.strip()
        if markdown and s.startswith('|'):
            flush_para()
            table.append(s)
            continue
        flush_table()
        if markdown and (m := re.match(r'^(#{1,6})\s+(.*)', s)):
            flush_para()
            block = _text_or_heading(m.group(2), tracker, len(m.group(1)))
            if block:
                blocks.append(block)
            continue
        if not s:
            flush_para()
            continue
        if not markdown and headings.classify(s) and not para:
            block = _text_or_heading(s, tracker, headings.classify(s))
            if block:
                blocks.append(block)
            continue
        para.append(s)
    flush_para()
    flush_table()
    return ParseResult(blocks, parser='text')


# ---- HTML ----
def html_table_rows(table):
    """展开 colspan/rowspan；被合并覆盖的位置填 None（与 PyMuPDF 的表示一致）。"""
    grid = {}
    for r, tr in enumerate(table.find_all('tr')):
        c = 0
        for cell in tr.find_all(['td', 'th'], recursive=False):
            while (r, c) in grid:
                c += 1
            rs = int(cell.get('rowspan', 1) or 1)
            cs = int(cell.get('colspan', 1) or 1)
            for dr in range(rs):
                for dc in range(cs):
                    grid[(r + dr, c + dc)] = cell.get_text(' ', strip=True) if (dr, dc) == (0, 0) else None
            c += cs
    if not grid:
        return []
    nr = max(r for r, _ in grid) + 1
    nc = max(c for _, c in grid) + 1
    return [[grid.get((r, c), '') for c in range(nc)] for r in range(nr)]


def parse_html(path, ctx):
    soup = BeautifulSoup(read_text(path), 'lxml')
    for tag in soup(['script', 'style', 'noscript']):
        tag.decompose()
    tracker = SectionTracker()
    blocks = []
    wanted = ['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'li', 'table', 'pre', 'blockquote']
    for el in soup.find_all(wanted):
        if el.find_parent('table') is not None or el.find_parent(['p', 'li']) is not None:
            continue
        if el.name == 'table':
            caption_el = el.find('caption')
            caption, unit = _caption_from(blocks)
            caption = caption_el.get_text(strip=True) if caption_el else caption
            block = _table_block(html_table_rows(el), tracker, caption, unit)
        elif el.name.startswith('h'):
            block = _text_or_heading(el.get_text(' ', strip=True), tracker, int(el.name[1]))
        else:
            block = _text_or_heading(el.get_text(' ', strip=True), tracker)
        if block:
            blocks.append(block)
    return ParseResult(blocks, parser='html')
