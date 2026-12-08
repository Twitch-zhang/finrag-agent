"""图片理解：多模态模型描述图表 / 截图，OCR 提取图中文字；离线时只用 OCR。"""
from concurrent.futures import ThreadPoolExecutor
import logging

from app.llm import extract_json

log = logging.getLogger('finrag.images')

PROMPT = (
    '你是金融文档分析助手。请分析这张来自金融文档的图片，只输出 JSON：\n'
    '{"kind": "chart|table|photo|logo|seal|diagram|text|other", "title": "图片标题或主题", '
    '"description": "用中文客观描述图片内容，图表需说明类型、坐标轴、趋势和关键数值", '
    '"data_markdown": "若是图表或表格，把可读出的数据整理为 Markdown 表格（保留单位和期间），否则为空"}\n'
    '要求：数值必须来自图片本身，看不清的写“无法辨认”，不要推测。{context}')


def _context_hint(block):
    parts = []
    if block.data.get('caption'):
        parts.append(f'图题：{block.data["caption"]}')
    if block.section_path:
        parts.append(f'所在章节：{" > ".join(block.section_path)}')
    return ('\n参考信息：' + '；'.join(parts)) if parts else ''


def describe_block(block, image_bytes, llm, ocr, use_vision):
    data = block.data
    if ocr is not None and not data.get('ocr_text') and data.get('source') != 'scan':
        try:
            lines = ocr.recognize(image_bytes)
            data['ocr_text'] = ' '.join(l.text for l in lines if l.score >= 0.5)[:2000]
        except Exception as exc:
            log.warning('图片 OCR 失败：%s', exc)
    if use_vision and llm.vision_enabled:
        try:
            raw = llm.vision(image_bytes, PROMPT.replace('{context}', _context_hint(block)))
            try:
                info = extract_json(raw)
            except ValueError:
                info = {'kind': 'other', 'description': raw.strip()}
            if isinstance(info, dict):
                data['kind'] = info.get('kind') or 'other'
                data['title'] = info.get('title') or ''
                data['description'] = info.get('description') or ''
                data['data_markdown'] = info.get('data_markdown') or ''
                data['described_by'] = 'vision'
        except Exception as exc:
            log.warning('图片描述失败：%s', exc)
            data['vision_error'] = str(exc)[:200]
    block.text = image_text(block)


def image_text(block):
    data = block.data
    parts = []
    title = data.get('caption') or data.get('title')
    if title:
        parts.append(f'图片：{title}')
    if data.get('description'):
        parts.append(data['description'])
    if data.get('data_markdown'):
        parts.append(data['data_markdown'])
    inner = ' '.join(t for t in (data.get('inner_text'), data.get('ocr_text')) if t)
    if inner:
        parts.append(f'图中文字：{inner[:1500]}')
    return '\n'.join(parts) or '图片'


def describe_images(blocks, files_root, llm, ocr, use_vision, concurrency=4, progress=None, check=None):
    targets = [b for b in blocks if b.type == 'image' and b.asset]
    if not targets:
        return 0
    done = 0

    def work(block):
        if check:
            check()
        describe_block(block, (files_root / block.asset).read_bytes(), llm, ocr, use_vision)

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for _ in pool.map(work, targets):
            done += 1
            if progress:
                progress(done / len(targets), f'图片理解 {done}/{len(targets)}')
    return len(targets)
