"""扫描页转写：多模态大模型按阅读顺序输出带坐标的标题 / 段落 / 表格，转换为解析元素。

模型输出不可用（请求失败、被截断、JSON 无效、没有内容）时由调用方回退到本地 OCR。
"""
import re

from app.ingest.headings import classify
from app.llm import ModelError, extract_json

PROMPT = (
    '这是一页扫描的金融文档。请按阅读顺序识别页面上的所有内容块，只输出 JSON：'
    '{"blocks": [{"type": "heading|text|table", "level": 标题层级1-4（非标题为0）, '
    '"text": "块的完整文字（表格留空）", "rows": [["单元格", ...], ...]（仅表格，第一行为表头）, '
    '"bbox": [x0, y0, x1, y1]}]}。\n'
    'bbox 用 0-1000 的相对坐标（相对图片宽高）。逐字转写，不要改写、补充或省略，'
    '数字、小数点、千分位和负号必须与原文一致；看不清的字用□代替。'
    '页眉、页脚和页码也作为 text 块输出。合并单元格的内容只写在第一个单元格，其余留空。')


def transcribe(llm, png_bytes, max_tokens=8000):
    raw = llm.vision(png_bytes, PROMPT, max_tokens=max_tokens, json_mode=True, require_complete=True)
    try:
        data = extract_json(raw)
    except ValueError as exc:
        raise ModelError(f'识别结果不是有效 JSON：{exc}') from exc
    items = data.get('blocks') if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ModelError('识别结果缺少 blocks')
    return items


def _text(value):
    return re.sub(r'\s+', ' ', str(value if value is not None else '')).strip()


def _box(value, sx, sy, W, H):
    try:
        x0, y0, x1, y1 = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    box = [max(0.0, min(W, x0 * sx)), max(0.0, min(H, y0 * sy)),
           max(0.0, min(W, x1 * sx)), max(0.0, min(H, y1 * sy))]
    if box[2] - box[0] < 1 or box[3] - box[1] < 1:
        return None
    return [round(v, 1) for v in box]


def to_elements(items, pno, W, H):
    """items 的 bbox 为 0-1000 相对坐标；输出页面坐标（pt）下的 text / table 元素。"""
    items = [it for it in items if isinstance(it, dict)]
    coords = [float(v) for it in items for v in (it.get('bbox') or [])
              if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if coords and max(coords) > 1000.5:
        # 个别模型会返回像素坐标；按其最大值近似归一，避免元素落到页面外
        span = max(coords)
        sx, sy = W / span, H / span
    else:
        sx, sy = W / 1000, H / 1000
    out = []
    n = max(1, len(items))
    for i, it in enumerate(items):
        box = _box(it.get('bbox'), sx, sy, W, H) or [0.0, round(H * i / n, 1), W, round(H * (i + 1) / n, 1)]
        kind = str(it.get('type') or 'text').lower()
        rows = it.get('rows') if kind == 'table' else None
        if isinstance(rows, list):
            rows = [[_text(c) for c in r] if isinstance(r, list) else [_text(r)] for r in rows]
            rows = [r for r in rows if any(r)]
            width = max((len(r) for r in rows), default=0)
            rows = [r + [''] * (width - len(r)) for r in rows]
            if len(rows) >= 2 and width >= 2:
                out.append({'kind': 'table', 'page': pno, 'bbox': box, 'raw_rows': rows, 'ocr': True,
                            'vlm': True, 'spans': [{'page': pno, 'bbox': box}]})
                continue
            text = ' '.join(' '.join(c for c in r if c) for r in rows)
        else:
            text = _text(it.get('text'))
        if not text:
            continue
        el = {'kind': 'text', 'page': pno, 'bbox': box, 'text': text, 'size': None, 'bold': False,
              'ocr': True, 'vlm': True}
        try:
            level = int(it.get('level') or 0)
        except (TypeError, ValueError):
            level = 0
        if kind == 'heading' and len(text) <= 60:
            # 编号规则优先，与文本层页面的层级保持一致；无编号时才采用模型给的层级
            el['bold'] = True
            el['level'] = classify(text, None, True, None) or (level if 1 <= level <= 4 else 0)
        out.append(el)
    return out
