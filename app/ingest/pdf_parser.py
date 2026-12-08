"""PDF 解析：文本层 + 表格 + 位图/矢量图表 + 扫描页 OCR，输出统一 Block 列表。

PyMuPDF 不支持多线程并发，所有 fitz 页面操作都在 MUPDF 锁内按页执行（见 app/ingest/mupdf.py）；
多模态模型转写与 OCR 识别在锁外进行。
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import re

import fitz

from app.finance.normalize import detect_unit
from app.ingest import headings, vlm_scan
from app.ingest.headings import TOC_LINE, SectionTracker
from app.ingest.mupdf import MUPDF
from app.ingest.tables import build_table, merge_raw_tables, table_html, table_plain
from app.models import Block, ParseResult

_NO_SPACE = re.compile(r'[一-鿿\d，。、；：！？（）《》“”‘’,.;:!?()%·\-/]')
TERMINAL = tuple('。！？!?；;')
PAGE_NO = re.compile(r'^[-—–\s]*(?:第\s*)?\d{1,4}(?:\s*页)?(?:\s*/\s*共?\s*\d+\s*页?)?[-—–\s]*$')
CONTINUED = re.compile(r'^\s*(?:续表|续上表|[(（]续[)）])')
# 年报常见的勾选标记：“√适用□不适用”只说明下文适用，可删；“□适用√不适用”保留为“不适用”
APPLICABLE = re.compile(r'[√☑■✓]\s*适用\s*[□☐]\s*不适用')
NOT_APPLICABLE = re.compile(r'[□☐]\s*适用\s*[√☑■✓]\s*不适用')
# 页眉页脚判定带：页面上下各 8.5%，且不少于 80pt（横版页面高度只有 595pt，按比例会把页眉页脚漏掉）
MARGIN_RATIO, MARGIN_MIN = 0.085, 80


class Cancelled(Exception):
    pass


@dataclass
class ParseContext:
    asset_dir: Path
    cfg: dict
    get_ocr: object = None          # () -> OCR 引擎或 None（延迟加载）
    progress: object = None         # (fraction, message) -> None
    check: object = None            # () -> None，取消时抛 Cancelled
    scan_reader: object = None      # (png_bytes) -> 多模态模型转写的块列表；None 表示只用本地 OCR
    warnings: list = field(default_factory=list)

    def warn(self, message):
        if message not in self.warnings:
            self.warnings.append(message)

    def report(self, fraction, message):
        if self.progress:
            self.progress(fraction, message)

    def checkpoint(self):
        if self.check:
            self.check()


def join_lines(lines):
    out = ''
    for ln in lines:
        ln = (ln or '').strip()
        if not ln:
            continue
        if out and not (_NO_SPACE.match(out[-1]) or _NO_SPACE.match(ln[0])):
            out += ' '
        out += ln
    return out


def _overlap(a, b):
    """a 与 b 相交面积占 a 面积的比例。"""
    inter = fitz.Rect(a) & fitz.Rect(b)
    area = fitz.Rect(a).get_area()
    return inter.get_area() / area if area and not inter.is_empty else 0.0


def _center_in(box, rect, pad=1.5):
    x = (box[0] + box[2]) / 2
    y = (box[1] + box[3]) / 2
    return rect[0] - pad <= x <= rect[2] + pad and rect[1] - pad <= y <= rect[3] + pad


def _r(box):
    return [round(float(v), 1) for v in box]


def _text_elements(page, pno):
    out = []
    data = page.get_text('dict', sort=True)
    for block in data.get('blocks', []):
        if block.get('type') != 0:
            continue
        groups = []
        for line in block.get('lines', []):
            spans = [s for s in line.get('spans', []) if s.get('text', '').strip()]
            if not spans:
                continue
            text = ''.join(s['text'] for s in line['spans'])
            main = max(spans, key=lambda s: len(s['text'].strip()))
            bold = all((s['flags'] & 16) or re.search(r'bold|heavy|black|黑体|hei', s.get('font', ''), re.I)
                       for s in spans)
            sig = (round(main['size'] * 2) / 2, bool(bold))
            if groups and groups[-1]['sig'] == sig:
                groups[-1]['lines'].append(text)
                groups[-1]['bbox'] = list(fitz.Rect(groups[-1]['bbox']) | fitz.Rect(line['bbox']))
            else:
                groups.append({'sig': sig, 'lines': [text], 'bbox': list(line['bbox'])})
        for g in groups:
            text = join_lines(g['lines'])
            if text:
                out.append({'kind': 'text', 'page': pno, 'bbox': _r(g['bbox']), 'text': text,
                            'size': g['sig'][0], 'bold': g['sig'][1]})
    return out


def _is_scanned(page, cfg):
    n_chars = len(re.sub(r'\s', '', page.get_text('text')))
    return n_chars < cfg['scanned_text_chars'] and bool(page.get_image_info() or page.get_drawings())


def _page_elements(page, pno, ctx):
    with MUPDF:
        scanned = _is_scanned(page, ctx.cfg)
    if scanned:
        return _ocr_page(page, pno, ctx), True
    with MUPDF:
        return _layout_elements(page, pno, ctx), False


def _layout_elements(page, pno, ctx):
    """文字层页面的版面解析；调用方持有 MUPDF。"""
    cfg = ctx.cfg
    W, H = page.rect.width, page.rect.height
    area = W * H
    infos = page.get_image_info(xrefs=True)

    tables = []
    try:
        for t in page.find_tables().tables:
            rows = t.extract()
            if len(rows) >= 2 and t.col_count >= 2:
                box = _r(t.bbox)
                tables.append({'kind': 'table', 'page': pno, 'bbox': box, 'raw_rows': rows,
                               'spans': [{'page': pno, 'bbox': box}]})
    except Exception as exc:
        ctx.warn(f'第{pno}页表格识别失败：{exc}')
    tboxes = [t['bbox'] for t in tables]

    visuals, seen = [], []
    for info in infos:
        r = fitz.Rect(info['bbox']) & page.rect
        if r.is_empty or r.width < cfg['min_image_side'] or r.height < cfg['min_image_side']:
            continue
        if r.get_area() / area < cfg['min_image_area_ratio'] or r.get_area() / area > 0.95:
            continue
        if any(_overlap(r, s) > 0.8 for s in seen) or any(_overlap(r, tb) > 0.5 for tb in tboxes):
            continue
        seen.append(r)
        visuals.append({'kind': 'image', 'page': pno, 'bbox': _r(r), 'source': 'raster', 'inner': []})
    try:
        clusters = page.cluster_drawings()
    except Exception:
        clusters = []
    if clusters:
        drawings = page.get_drawings()
        for rect in clusters:
            r = fitz.Rect(rect) & page.rect
            if r.width < 120 or r.height < 80 or r.get_area() > 0.85 * area:
                continue
            if any(_overlap(r, tb) > 0.2 for tb in tboxes) or any(_overlap(r, s) > 0.5 for s in seen):
                continue
            items = sum(len(d['items']) for d in drawings if _center_in(d['rect'], r))
            if items < 5:
                continue
            r = (r + (-10, -10, 10, 10)) & page.rect
            seen.append(r)
            visuals.append({'kind': 'image', 'page': pno, 'bbox': _r(r), 'source': 'vector', 'inner': []})

    texts = []
    for el in _text_elements(page, pno):
        if any(_center_in(el['bbox'], tb) for tb in tboxes):
            continue
        owner = next((v for v in visuals if _center_in(el['bbox'], v['bbox'], pad=0)), None)
        if owner is not None:
            owner['inner'].append(el['text'])
            continue
        texts.append(el)
    kept = []
    for v in visuals:
        if v['source'] == 'vector' and sum(len(t) for t in v['inner']) > 300:
            # 带边框的文字框，不是图表：把文字放回正文
            texts.extend({'kind': 'text', 'page': pno, 'bbox': v['bbox'], 'text': t, 'size': 0,
                          'bold': False} for t in v['inner'])
            continue
        _save_visual(page, v, ctx)
        if v.get('asset'):
            kept.append(v)
    els = texts + tables + kept
    els.sort(key=lambda e: (round(e['bbox'][1] / 3), e['bbox'][0]))
    return els


def _save_visual(page, v, ctx):
    try:
        with MUPDF:
            pix = page.get_pixmap(clip=fitz.Rect(v['bbox']), dpi=ctx.cfg['image_dpi'])
            if pix.width < 20 or pix.height < 20:
                return
            name = f'p{v["page"]:04d}_{int(v["bbox"][1])}_{int(v["bbox"][0])}.png'
            ctx.asset_dir.mkdir(parents=True, exist_ok=True)
            pix.save(str(ctx.asset_dir / name))
        v['asset'] = f'assets/{name}'
    except Exception as exc:
        ctx.warn(f'第{v["page"]}页图片提取失败：{exc}')


def _ocr_rows(boxes):
    """把 OCR 文本行按纵向中心聚成“视觉行”，每行内按横坐标排序。"""
    rows = []
    for box, text in sorted(boxes, key=lambda b: (b[0][1] + b[0][3]) / 2):
        cy, h = (box[1] + box[3]) / 2, box[3] - box[1]
        if rows and abs(cy - rows[-1]['cy']) < 0.5 * min(h, rows[-1]['h']):
            row = rows[-1]
            row['cells'].append((box, text))
            row['cy'] = (row['cy'] * (len(row['cells']) - 1) + cy) / len(row['cells'])
        else:
            rows.append({'cy': cy, 'h': h, 'cells': [(box, text)]})
    for row in rows:
        row['cells'].sort(key=lambda c: c[0][0])
    return rows


def _ocr_table(rows, pno):
    """把连续的多单元格视觉行还原为表格：以单元格最多的一行为列锚点，其余单元格按水平重叠归列。"""
    anchor = max(rows, key=lambda r: len(r['cells']))
    cols = [(c[0][0], c[0][2]) for c in anchor['cells']]
    raw = []
    for row in rows:
        out = [''] * len(cols)
        for box, text in row['cells']:
            best = max(range(len(cols)), key=lambda i: min(box[2], cols[i][1]) - max(box[0], cols[i][0])
                       - 0.01 * abs((box[0] + box[2]) / 2 - (cols[i][0] + cols[i][1]) / 2))
            out[best] = f'{out[best]} {text}'.strip()
        raw.append(out)
    x0 = min(c[0][0] for r in rows for c in r['cells'])
    x1 = max(c[0][2] for r in rows for c in r['cells'])
    y0 = min(c[0][1] for c in rows[0]['cells'])
    y1 = max(c[0][3] for c in rows[-1]['cells'])
    box = _r([x0, y0, x1, y1])
    return {'kind': 'table', 'page': pno, 'bbox': box, 'raw_rows': raw, 'ocr': True,
            'spans': [{'page': pno, 'bbox': box}]}


def _ocr_layout(boxes, pno):
    rows = _ocr_rows(boxes)
    els, run = [], []

    def flush_run():
        if len(run) >= 3:
            els.append(_ocr_table(run, pno))
        else:
            for row in run:
                els.append(_ocr_text(row, pno))
        run.clear()

    for row in rows:
        if len(row['cells']) >= 3:
            run.append(row)
            continue
        flush_run()
        els.append(_ocr_text(row, pno))
    flush_run()
    return els


def _ocr_text(row, pno):
    x0 = min(c[0][0] for c in row['cells'])
    y0 = min(c[0][1] for c in row['cells'])
    x1 = max(c[0][2] for c in row['cells'])
    y1 = max(c[0][3] for c in row['cells'])
    return {'kind': 'text', 'page': pno, 'bbox': _r([x0, y0, x1, y1]), 'text': join_lines([c[1] for c in row['cells']]),
            'size': round((y1 - y0) * 0.85 * 2) / 2, 'bold': False, 'ocr': True}


def _ocr_page(page, pno, ctx):
    dpi = ctx.cfg['ocr_dpi']
    engine = ctx.get_ocr() if ctx.get_ocr else None
    els = []
    if engine is None:
        ctx.warn(f'第{pno}页是扫描页，但没有可用的 OCR 引擎')
    else:
        with MUPDF:
            png = page.get_pixmap(dpi=dpi).tobytes('png')
        scale = 72 / dpi
        try:
            lines = engine.recognize(png)       # 识别在锁外进行，不阻塞其他文档的页面解析
        except Exception as exc:
            ctx.warn(f'第{pno}页 OCR 失败：{exc}')
            lines = []
        boxes = [([v * scale for v in line.bbox], line.text) for line in lines if line.text.strip()]
        els.extend(_ocr_layout(boxes, pno))
    if ctx.cfg.get('scan_page_vlm') or engine is None:
        with MUPDF:
            box = _r(page.rect)
        v = {'kind': 'image', 'page': pno, 'bbox': box, 'source': 'scan', 'inner': []}
        _save_visual(page, v, ctx)
        if v.get('asset'):
            els.append(v)
    return els


def _drop_headers_footers(els, pages):
    n = len(pages)
    cand = defaultdict(set)
    for el in els:
        if el['kind'] != 'text':
            continue
        h = pages[el['page'] - 1][1]
        band = max(h * MARGIN_RATIO, MARGIN_MIN)
        el['_margin'] = el['bbox'][3] < band or el['bbox'][1] > h - band
        if not el['_margin']:
            continue
        if PAGE_NO.match(el['text']):
            el['drop'] = True
            continue
        cand[re.sub(r'\d+', '#', re.sub(r'\s+', '', el['text']))].add(el['page'])
    if n >= 3:
        repeated = {k for k, pgs in cand.items() if len(pgs) >= max(2, 0.3 * n)}
        for el in els:
            if el.get('_margin') and re.sub(r'\d+', '#', re.sub(r'\s+', '', el['text'])) in repeated:
                el['drop'] = True
    return [e for e in els if not e.get('drop')]


def _mark_toc(els):
    by_page = defaultdict(list)
    for el in els:
        if el['kind'] == 'text':
            by_page[el['page']].append(el)
    for items in by_page.values():
        dotted = sum(1 for e in items if TOC_LINE.search(e['text']))
        titled = any(re.fullmatch(r'目\s*录', e['text'].strip()) for e in items)
        numbered = sum(1 for e in items if re.search(r'\s\d{1,4}$', e['text']) and headings.pattern_level(e['text']))
        if dotted >= 4 or (titled and (dotted + numbered) >= 3):
            for e in items:
                if re.fullmatch(r'目\s*录', e['text'].strip()):
                    e['level'] = 1
                else:
                    e['toc'] = True


def _body_size(els):
    sizes = Counter()
    for el in els:
        if el['kind'] == 'text' and el.get('size') and not el.get('toc'):
            sizes[el['size']] += len(el['text'])
    return sizes.most_common(1)[0][0] if sizes else 10.5


def _ncol(raw_rows):
    return max((len(r) for r in raw_rows), default=0)


def _merge_cross_page_tables(els, pages):
    out = []
    for el in els:
        if el['kind'] == 'table' and out:
            prev = out[-1]
            between = None
            if prev['kind'] == 'text' and CONTINUED.match(prev['text']) and len(out) >= 2:
                between, prev = prev, out[-2]
            if prev['kind'] == 'table':
                last = prev['spans'][-1]
                h_prev = pages[last['page'] - 1][1]
                h_cur = pages[el['page'] - 1][1]
                if (el['page'] == last['page'] + 1 and _ncol(prev['raw_rows']) == _ncol(el['raw_rows'])
                        and last['bbox'][3] > h_prev * 0.6 and el['bbox'][1] < h_cur * 0.3):
                    prev['raw_rows'] = merge_raw_tables(prev['raw_rows'], el['raw_rows'])
                    prev['spans'].extend(el['spans'])
                    if between is not None:
                        out.remove(between)
                    continue
        out.append(el)
    return out


def _continues(prev, el, pages, body):
    t = prev['text'].rstrip()
    if not t or t.endswith(TERMINAL) or t.endswith(('：', ':')) or bool(prev.get('ocr')) != bool(el.get('ocr')):
        return False
    if prev.get('_closed'):
        return False
    size_a = prev.get('size') or body
    size_b = el.get('size') or body
    if abs(size_a - size_b) > (3.0 if el.get('ocr') else 1.0):
        return False
    last = prev['spans'][-1]
    if el['page'] == last['page']:
        gap = el['bbox'][1] - last['bbox'][3]
        width = pages[el['page'] - 1][0]
        return -2 < gap < 1.3 * max(size_a, size_b) and abs(el['bbox'][0] - prev['bbox'][0]) < width * 0.35
    if el['page'] != last['page'] + 1:
        return False
    # 跨页续段：上一段须写到页面下部，下一段须从页面上部开始（中间只隔着已删除的页眉页脚）
    h_prev = pages[last['page'] - 1][1]
    h_cur = pages[el['page'] - 1][1]
    return last['bbox'][3] > h_prev * 0.7 and el['bbox'][1] < h_cur * 0.3


def _merge_paragraphs(els, pages, body):
    out = []
    for el in els:
        if el['kind'] == 'text':
            el.setdefault('spans', [{'page': el['page'], 'bbox': el['bbox']}])
            if not el.get('level') and not el.get('toc') and out:
                prev = out[-1]
                if (prev['kind'] == 'text' and not prev.get('level') and not prev.get('toc')
                        and _continues(prev, el, pages, body)):
                    prev['text'] = join_lines([prev['text'], el['text']])
                    if el['page'] == prev['spans'][-1]['page']:
                        prev['spans'][-1]['bbox'] = _r(fitz.Rect(prev['spans'][-1]['bbox']) | fitz.Rect(el['bbox']))
                        if prev['page'] == el['page']:
                            prev['bbox'] = _r(fitz.Rect(prev['bbox']) | fitz.Rect(el['bbox']))
                    else:
                        prev['spans'].append({'page': el['page'], 'bbox': el['bbox']})
                    continue
        out.append(el)
    return out


def _attach_captions(els):
    for i, el in enumerate(els):
        if el['kind'] not in ('table', 'image'):
            continue
        caption, unit = '', None
        if el['kind'] == 'image' and i + 1 < len(els):
            n = els[i + 1]
            if (n['kind'] == 'text' and n['page'] == el['page'] and len(n['text']) <= 60
                    and n['bbox'][1] - el['bbox'][3] < 30 and re.match(r'^\s*(?:图|Figure|Chart)', n['text'])):
                caption = n['text']
                n['drop'] = True
        j = i - 1
        while not caption and j >= 0 and i - j <= 2:
            p = els[j]
            if p['kind'] != 'text' or p['page'] != el['page'] or p.get('drop'):
                break
            gap = el['bbox'][1] - p['bbox'][3]
            if gap > (45 if i - j == 1 else 70) or len(p['text']) > 80:
                break
            u = detect_unit(p['text'])
            if u and len(p['text']) <= 40 and re.match(r'^\s*[(（]?\s*(?:金额)?(?:单位|币种)', p['text']):
                unit = unit or u
                p['drop'] = True
            else:
                caption = p['text']
                unit = unit or u
                # 表名已并入表格，正文里不再单独保留，避免产生只有表名的切片
                if not p.get('level') and (re.match(r'^\s*(?:图|表)\s*\d+', caption) or len(caption) <= 60):
                    p['drop'] = True
                break
            j -= 1
        el['caption'], el['unit'] = caption, unit
    return [e for e in els if not e.get('drop')]


def elements_to_blocks(els):
    tracker = SectionTracker()
    blocks = []
    for el in els:
        if el['kind'] == 'text':
            data = {}
            if len(el.get('spans') or []) > 1:
                data['spans'] = el['spans']
            if el.get('ocr'):
                data['ocr'] = True
            if el.get('vlm'):
                data['ocr_by'] = 'vlm'
            if el.get('level') and not el.get('toc'):
                tracker.push(el['level'], el['text'])
                blocks.append(Block('heading', el['text'], el['page'], el['bbox'], level=el['level'],
                                    data=data, section_path=tracker.path))
            else:
                if el.get('toc'):
                    data['toc'] = True
                blocks.append(Block('text', el['text'], el['page'], el['bbox'], data=data,
                                    section_path=tracker.path))
        elif el['kind'] == 'table':
            data = build_table(el['raw_rows'], el.get('caption', ''), el.get('unit'))
            if not data or not data['rows']:
                continue
            data['spans'] = el['spans']
            if el.get('vlm'):
                data['ocr_by'] = 'vlm'
            blocks.append(Block('table', table_plain(data), el['page'], el['bbox'], html=table_html(data),
                                data=data, section_path=tracker.path))
        elif el['kind'] == 'image':
            data = {'caption': el.get('caption', ''), 'inner_text': join_lines(el.get('inner', [])),
                    'source': el.get('source', 'raster')}
            blocks.append(Block('image', el.get('caption', ''), el['page'], el['bbox'], asset=el['asset'],
                                data=data, section_path=tracker.path))
    return blocks


def _clean_markers(els):
    out = []
    for el in els:
        if el['kind'] == 'text':
            text = NOT_APPLICABLE.sub('不适用', APPLICABLE.sub('', el['text'])).strip()
            if not text:
                continue
            if text != el['text'] and text.endswith('不适用'):
                el['_closed'] = True    # “……不适用”是完整的一句，不与下文拼接
            el['text'] = text
        out.append(el)
    return out


def postprocess(els, pages):
    els = _drop_headers_footers(els, pages)
    els = _clean_markers(els)
    _mark_toc(els)
    body = _body_size(els)
    for el in els:
        if el['kind'] == 'text' and not el.get('toc') and not el.get('level'):
            el['level'] = headings.classify(el['text'], el.get('size'), el.get('bold'), body)
    els = _merge_cross_page_tables(els, pages)
    els = _merge_paragraphs(els, pages, body)
    els = _attach_captions(els)
    return elements_to_blocks(els)


def parse_pdf(path, ctx):
    with MUPDF:
        doc = fitz.open(str(path))
    try:
        with MUPDF:
            if doc.needs_pass and not doc.authenticate(''):
                raise ValueError('PDF 已加密，无法解析')
            n = doc.page_count
        if n > ctx.cfg['max_pages']:
            raise ValueError(f'PDF 共 {n} 页，超过上限 {ctx.cfg["max_pages"]} 页')
        pages, scanned, slots = [], [], []
        pool = None
        try:
            for i in range(n):
                ctx.checkpoint()
                png = None
                with MUPDF:
                    page = doc[i]
                    pages.append([round(page.rect.width, 1), round(page.rect.height, 1)])
                    if ctx.scan_reader and _is_scanned(page, ctx.cfg):
                        png = page.get_pixmap(dpi=ctx.cfg.get('scan_vlm_dpi', 150)).tobytes('png')
                if png is not None:
                    # 扫描页交给多模态模型并发转写（锁外），页序由 slots 保持
                    if pool is None:
                        pool = ThreadPoolExecutor(max_workers=max(1, ctx.cfg.get('scan_vlm_concurrency', 4)))
                    slots.append((i + 1, pool.submit(ctx.scan_reader, png)))
                    scanned.append(i + 1)
                    continue
                page_els, is_scan = _page_elements(page, i + 1, ctx)
                if is_scan:
                    scanned.append(i + 1)
                slots.append((i + 1, page_els))
                ctx.report((i + 1) / max(n, 1), f'解析第 {i + 1}/{n} 页')
            els, n_vlm = [], 0
            for done, (pno, item) in enumerate(slots, 1):
                if not isinstance(item, list):
                    ctx.checkpoint()
                    ctx.report(done / max(n, 1), f'大模型识别扫描页 {pno}/{n}')
                    with MUPDF:
                        page = doc[pno - 1]
                    item, ok = _vlm_page(page, pno, item, ctx)
                    n_vlm += ok
                els.extend(item)
        finally:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
        blocks = postprocess(els, pages)
        parser = 'pymupdf+vlm' if n_vlm else 'pymupdf'
        return ParseResult(blocks, pages, parser=parser, warnings=ctx.warnings, scanned_pages=scanned)
    finally:
        with MUPDF:
            doc.close()


def _vlm_page(page, pno, future, ctx):
    """取多模态模型的转写结果；失败或为空时回退本地 OCR。返回 (元素列表, 是否由模型识别)。"""
    with MUPDF:
        W, H = page.rect.width, page.rect.height
        box = _r(page.rect)
    try:
        els = vlm_scan.to_elements(future.result(), pno, W, H)     # 等待模型结果时不持有锁
    except Exception as exc:
        ctx.warn(f'第{pno}页大模型识别失败，已改用本地 OCR：{str(exc)[:160]}')
        return _ocr_page(page, pno, ctx), False
    if not els:
        ctx.warn(f'第{pno}页大模型未识别出内容，已改用本地 OCR')
        return _ocr_page(page, pno, ctx), False
    if ctx.cfg.get('scan_page_vlm'):
        v = {'kind': 'image', 'page': pno, 'bbox': box, 'source': 'scan', 'inner': []}
        _save_visual(page, v, ctx)
        if v.get('asset'):
            els.append(v)
    return els, True
