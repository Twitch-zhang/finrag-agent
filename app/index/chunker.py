"""结构化切分：章节父块 + 句子级子块；表格整表 / 分段 / 行级；图片描述块。"""
import json
import re

from app.finance.metadata import DOC_TYPE_LABELS, short_company_name
from app.finance.normalize import is_numeric
from app.index.bm25 import tokenize
from app.ingest.tables import table_markdown

_SENT = re.compile(r'(?<=[。！？!?；;])')
_NOISE = re.compile(r'不适用|其他说明|[\s\W_]+')
# 制度类文档的条文起始：“第十五条 ……”“第二十一条【应急处理】……”
ARTICLE = re.compile(r'^\s*第([一二三四五六七八九十百千零〇两\d]+)条(?![款例件])(?=[\s\u3000【（(：:]|[\u4e00-\u9fff]|$)')
ARTICLE_HEAD = re.compile(r'^\s*第[一二三四五六七八九十百千零〇两\d]+条(?:\s*【[^】]{1,30}】)?')
_CN_DIGITS = {'零': 0, '〇': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
_CN_UNITS = {'十': 10, '百': 100, '千': 1000}
# 合同、协议常用的数字条款编号：“3.2 付款方式”“4.1.2 甲方应……”；排除“1.5亿元”这类数字开头的正文
CLAUSE_NUM = re.compile(r'^\s*\d{1,2}(?:\.\d{1,2}){1,3}(?![\d.])(?![万亿元%倍个])\s*[、．]?\s*(?=[\u4e00-\u9fff【（(“"])')
# 访谈记录、问询回复的提问：“问：”“问1：”“【问】”“问题一、”“Q1：”
QUESTION = re.compile(r'^\s*(?:【问题?】|问题?\s*[\d一二三四五六七八九十]{0,3}\s*[：:]|问题\s*[\d一二三四五六七八九十]{1,3}\s*[、.．]'
                      r'|Q\s*\d{0,3}\s*[：:.．、])', re.I)
ANSWER = re.compile(r'(?:【答】|答\s*[：:]|A\s*\d{0,3}\s*[：:])')
STRATEGIES = ('auto', 'section', 'article', 'qa', 'whole')
# 年报模板勾选项：“不适用”“其他说明：无”等，以及段首的编号
_NA_SPLIT = re.compile(r'不适用|其他说明[：:]?')
_ENUM = re.compile(r'^[\s(（]*(?:\d{1,3}|[一二三四五六七八九十]{1,3})[)）]?[.、．)）]+')
_SOURCE_NOTE = re.compile(r'^\s*(?:资料|数据)来源[：:]')
_UNIT_LINE = re.compile(r'^\s*[(（]?\s*(?:金额)?(?:单位|币种)\s*[：:]')
_SEQ_HEADER = re.compile(r'^\s*(?:序号|编号|序|No\.?|NO\.?|#)\s*$')
_PLACEHOLDER_HEADER = re.compile(r'^列\d+$')


def substantive(text):
    """去掉“不适用”等勾选残留和标点后仍有实际内容。"""
    return len(_NOISE.sub('', text or '')) >= 4


def boilerplate(text):
    """年报 / 募集说明书里的模板残留：只有“不适用”“其他说明：无”和栏目名，没有实际信息；以及短的“资料来源”注释。"""
    text = (text or '').strip()
    if _SOURCE_NOTE.match(text) and len(text) < 80:
        return True
    if '不适用' not in text:
        return False
    rest = []
    for seg in _NA_SPLIT.split(text):
        seg = _ENUM.sub('', seg.strip())
        seg = re.sub(r'[：:]\s*无$', '', seg)
        seg = re.sub(r'^无|无$', '', re.sub(r'[\s\W_]+', '', seg))
        rest.append(seg)
    residual = ''.join(rest)
    # 只剩栏目名（每段都很短、没有数字）才算模板残留；“其他说明：”后面有成句的说明则保留
    return len(residual) < 50 and max(map(len, rest)) < 30 and not re.search(r'\d', residual)


def is_article(block):
    return block.type == 'text' and bool(ARTICLE.match(block.text or ''))


def _cn_to_int(text):
    if text.isdigit():
        return int(text)
    total, num = 0, 0
    for ch in text:
        if ch in _CN_DIGITS:
            num = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            total += (num or 1) * _CN_UNITS[ch]
            num = 0
        else:
            return None
    return total + num


def _article_num(text):
    m = ARTICLE.match(text or '')
    return _cn_to_int(m.group(1)) if m else None


def is_article_group(group):
    """章节级判定：该章节是否为密集且序号递进的“第X条”条文结构。
    同时结合数量（>=2）、相邻序号小跨度递增（1~3）与占比（>=25% 或连续递增 >=3 处），
    避免长篇报告里零星引用法规条文时误触发按条切分。"""
    texts = [b for b in group if b.type == 'text']
    if len(texts) < 2:
        return False
    nums = [n for b in texts if (n := _article_num(b.text)) is not None]
    if len(nums) < 2:
        return False
    steps = sum(1 for a, b in zip(nums, nums[1:]) if 1 <= b - a <= 3)
    if steps == 0:
        return False
    return len(nums) / len(texts) >= 0.25 or steps >= 3


def is_clause(block):
    return block.type == 'text' and bool(ARTICLE.match(block.text or '') or CLAUSE_NUM.match(block.text or ''))


def is_question(block):
    return block.type == 'text' and bool(QUESTION.match(block.text or ''))


def _clause_head(text):
    m = ARTICLE_HEAD.match(text) or CLAUSE_NUM.match(text)
    return m.group(0).strip() if m else ''


def _question_head(text):
    """长问答续段开头带上的问题：截到答复开始或第一个问句结束，最多 60 字。"""
    m = ANSWER.search(text)
    q = text[:m.start()] if m else text
    end = re.search(r'[？?。]', q)
    return (q[:end.end()] if end else q).strip()[:60]


def doc_label(doc):
    parts = []
    company = doc.get('short_name') or short_company_name(doc.get('company') or '')
    if company:
        parts.append(company)
    year = doc.get('report_year')
    dtype = DOC_TYPE_LABELS.get(doc.get('doc_type') or 'other', '')
    if dtype and dtype != '其他文档':
        parts.append(f'{year}年{dtype}' if year else dtype)
    parts.append(f'《{doc.get("filename", "")}》')
    return ' '.join(parts)


def _render(block, table_cap=3000):
    if block.type == 'heading':
        return block.text
    if block.type == 'table':
        return block.text[:table_cap]
    if block.type == 'image':
        return f'[{block.text}]'
    return block.text


def _units(block, child_size):
    text = block.text.strip()
    if len(text) <= child_size:
        return [text]
    parts = [p for p in _SENT.split(text) if p.strip()]
    out = []
    for p in parts:
        while len(p) > child_size * 1.5:
            out.append(p[:child_size])
            p = p[child_size:]
        out.append(p)
    return out


def _locs(blocks):
    seen, out = set(), []
    for b in blocks:
        for loc in b.locs():
            key = (loc.get('page'), tuple(loc.get('bbox') or ()))
            if key not in seen:
                seen.add(key)
                out.append(loc)
    return out


def _pages(blocks):
    pages = [loc['page'] for b in blocks for loc in b.locs() if loc.get('page')]
    return (min(pages), max(pages)) if pages else (None, None)


class ChunkBuilder:
    def __init__(self, doc, cfg):
        self.doc = doc
        self.cfg = cfg
        self.label = doc_label(doc)
        self.sections, self.chunks = [], []
        # 按条 / 按问答切时：判断某段是不是新一条（新一问）的开头，以及超长时续段带的条号（问题）
        self.unit_head = None
        self.unit_label = None
        self._seen_short = set()

    def _section(self, kind, path, parts, blocks):
        """parts 与 blocks 一一对应，父块正文为 parts 以换行连接；同时记录每个块在正文中的区间。"""
        sid = f'{self.doc["id"]}_s{len(self.sections):04d}'
        ps, pe = _pages(blocks)
        spans, pos = [], 0
        for part, b in zip(parts, blocks):
            spans.append([pos, pos + len(part), b.locs()])
            pos += len(part) + 1
        self.sections.append({'id': sid, 'doc_id': self.doc['id'], 'kind': kind, 'section_path': ' > '.join(path),
                              'content': '\n'.join(parts), 'page_start': ps, 'page_end': pe,
                              'blocks_json': json.dumps(spans, ensure_ascii=False)})
        return sid

    def _chunk(self, ctype, content, parent_id, blocks, path):
        cid = f'{self.doc["id"]}_c{len(self.chunks):05d}'
        ps, pe = _pages(blocks)
        path_text = ' > '.join(path)
        self.chunks.append({
            'id': cid, 'doc_id': self.doc['id'], 'parent_id': parent_id, 'chunk_type': ctype,
            'seq': len(self.chunks), 'section_path': path_text, 'content': content,
            'embed_text': f'{self.label}\n{path_text}\n{content}'.strip(),
            'tokens': ' '.join(tokenize(f'{path_text} {content}')),
            'page_start': ps, 'page_end': pe, 'block_ids': ','.join(b.id for b in blocks),
            'locs': _locs(blocks)})

    def build(self, blocks):
        strategy = self.cfg.get('strategy') or 'auto'
        if strategy == 'whole':
            if self._build_whole(blocks):
                return self.sections, self.chunks
            strategy = 'auto'
        if strategy == 'article':
            self.unit_head, self.unit_label = is_clause, _clause_head
        elif strategy == 'qa':
            self.unit_head, self.unit_label = is_question, _question_head
        groups, current = [], []
        for b in blocks:
            if b.data.get('toc'):
                continue
            if b.type == 'heading' and current:
                groups.append(current)
                current = []
            current.append(b)
        if current:
            groups.append(current)
        for group in groups:
            if strategy == 'auto':
                # 自动识别采用章节级局部判定：仅条文密集且序号递进的章节按条切，其余章节保持按句滑窗与重叠
                if is_article_group(group):
                    self.unit_head, self.unit_label = is_article, _clause_head
                else:
                    self.unit_head, self.unit_label = None, None
            self._build_group(group)
        return self.sections, self.chunks

    def _build_whole(self, blocks):
        """整份存一片：正文总字数不超过上限时，全部正文合成一个切片；超过上限返回 False，改按自动方式切。"""
        body = [b for b in blocks if b.type in ('heading', 'text') and not b.data.get('toc')]
        if not body or sum(len(b.text) for b in body) > int(self.cfg.get('whole_max_chars') or 3000):
            return False
        parts = [_render(b) for b in body]
        sid = self._section('section', [], parts, body)
        self._emit_text('\n'.join(p.strip() for p in parts if p.strip()), body, sid, [])
        for b in blocks:
            if b.type == 'table':
                self._table_chunks(b, b.section_path)
            elif b.type == 'image':
                self._chunk('image', b.text, sid, [b], b.section_path)
        return True

    def _build_group(self, group):
        path = group[-1].section_path if group else []
        heading_path = next((b.section_path for b in group if b.type == 'heading'), path)
        parent_size = self.cfg['parent_size']
        windows, cur, size = [], [], 0
        for b in group:
            r = _render(b)
            breakable = not self.unit_head or self.unit_head(b) or size > 2 * parent_size
            if cur and size + len(r) > parent_size and b.type != 'heading' and breakable:
                windows.append(cur)
                heads = [x for x in cur if x.type == 'heading']
                cur, size = list(heads), sum(len(x.text) for x in heads)
            cur.append(b)
            size += len(r)
        if cur:
            windows.append(cur)
        for window in windows:
            if all(b.type == 'heading' for b in window):
                continue
            sid = self._section('section', heading_path, [_render(b) for b in window], window)
            self._text_children(window, sid, heading_path)
            for b in window:
                if b.type == 'table':
                    self._table_chunks(b, heading_path)
                elif b.type == 'image':
                    self._chunk('image', b.text, sid, [b], heading_path)

    def _emit_text(self, content, blocks, sid, path):
        """输出正文切片：过滤空洞内容、模板残留，以及同一文档内重复的短切片。"""
        if not substantive(content) or boilerplate(content):
            return
        if len(content) < 120:
            key = re.sub(r'\s+', '', content)
            if key in self._seen_short:
                return
            self._seen_short.add(key)
        self._chunk('text', content, sid, blocks, path)

    def _unit_children(self, window, sid, path):
        """按条（按问答）切分：一条一个切片；很短的相邻条文合并（问答不合并）；超长的按句切开，续段带上条号（问题）。"""
        limit = self.cfg['child_size']
        hard = int(limit * 1.6)
        pack_min = 0 if self.unit_head is is_question else 150
        articles, cur = [], []
        for b in window:
            if b.type != 'text':
                continue
            if self.unit_head(b) and cur:
                articles.append(cur)
                cur = []
            cur.append(b)
        if cur:
            articles.append(cur)
        pending, pending_len = [], 0

        def flush():
            nonlocal pending, pending_len
            if pending:
                blocks = [b for _, bs in pending for b in bs]
                self._emit_text(''.join(t for t, _ in pending), blocks, sid, path)
            pending, pending_len = [], 0

        for art in articles:
            text = ''.join(b.text.strip() for b in art)
            if len(text) > hard:
                flush()
                head = self.unit_label(text) if self.unit_head(art[0]) else ''
                pieces, buf = [], ''
                for unit in _units(Block_like(text), limit):
                    if buf and len(buf) + len(unit) > limit:
                        pieces.append(buf)
                        buf = ''
                    buf += unit
                if buf:
                    if pieces and len(buf) < 60:
                        pieces[-1] += buf
                    else:
                        pieces.append(buf)
                for i, piece in enumerate(pieces):
                    content = piece if i == 0 or not head else f'{head}（续）{piece}'
                    self._emit_text(content, art, sid, path)
                continue
            if pending and (pending_len >= pack_min or pending_len + len(text) > limit):
                flush()
            pending.append((text, art))
            pending_len += len(text)
        flush()

    def _text_children(self, window, sid, path):
        if self.unit_head and any(self.unit_head(b) for b in window):
            return self._unit_children(window, sid, path)
        child_size, overlap = self.cfg['child_size'], self.cfg.get('child_overlap', 0)
        units = []
        for b in window:
            if b.type == 'text':
                units.extend((u, b) for u in _units(b, child_size))
        if not units:
            return
        groups, buf, length, fresh = [], [], 0, 0
        for unit in units:
            buf.append(unit)
            length += len(unit[0])
            fresh += len(unit[0])
            if length >= child_size:
                groups.append(buf)
                tail, tail_len = [], 0
                for u in reversed(buf[1:]):
                    if tail_len + len(u[0]) > overlap:
                        break
                    tail.insert(0, u)
                    tail_len += len(u[0])
                buf, length, fresh = tail, tail_len, 0
        if fresh:
            if groups and fresh < 60:
                groups[-1].extend(buf[-self._new_count(buf, fresh):])
            else:
                groups.append(buf)
        for g in groups:
            content = ''.join(u for u, _ in g)
            blocks = []
            for _, b in g:
                if b not in blocks:
                    blocks.append(b)
            self._emit_text(content, blocks, sid, path)

    @staticmethod
    def _new_count(buf, fresh):
        """buf 末尾有多少个单元属于“上次输出后新增”的内容。"""
        n, total = 0, 0
        for u in reversed(buf):
            if total >= fresh:
                break
            total += len(u[0])
            n += 1
        return n

    def _table_chunks(self, block, path):
        data = block.data
        content = block.text
        sid = self._section('table', path, [content[:8000]], [block])
        limit = self.cfg['table_chunk_chars']
        head = '\n'.join(x for x in (data.get('caption'), f'单位：{data["unit"]}' if data.get('unit') else '') if x)
        if len(content) <= limit:
            self._chunk('table', content, sid, [block], path)
        else:
            rows, part = data['rows'], []
            for row in rows:
                part.append(row)
                if len(table_markdown(data, part)) > limit:
                    self._chunk('table', f'{head}\n{table_markdown(data, part)}'.strip(), sid, [block], path)
                    part = []
            if part:
                self._chunk('table', f'{head}\n{table_markdown(data, part)}'.strip(), sid, [block], path)
        if data.get('summary'):
            self._chunk('table_summary', f'{head}\n表格摘要：{data["summary"]}'.strip(), sid, [block], path)
        headers = data.get('headers') or []
        if not (self.cfg['table_row_chunks'] and headers and len(data['rows']) <= self.cfg['table_row_max_rows']):
            return
        caption = data.get('caption') or ''
        # 表题只是“单位：万元”之类时，用所在章节名作行切片的标题
        title = caption if caption and not _UNIT_LINE.match(caption) else (path[-1] if path else caption or '表格')
        unit = f'（单位：{data["unit"]}）' if data.get('unit') else ''
        rows = [r for r in data['rows'] if r]
        # 首列是“序号”时，用第二列（名称）作行名
        label = 0
        if len(headers) > 2 and rows and (_SEQ_HEADER.match(headers[0] or '') or all(
                re.fullmatch(r'\s*\d{1,4}\s*', str(r[0] or '')) for r in rows)) \
                and any(str(r[1] or '').strip() for r in rows if len(r) > 1):
            label = 1
        for row in rows:
            if len(row) <= label or not any(is_numeric(v) for v in row[label + 1:]):
                continue
            pairs = '；'.join(v if _PLACEHOLDER_HEADER.match(h or '') else f'{h}：{v}'
                             for h, v in zip(headers[label + 1:], row[label + 1:]) if v)
            self._chunk('table_row', f'{title}｜{row[label]}：{pairs}{unit}', sid, [block], path)


class Block_like:
    """_units 只需要 .text。"""
    def __init__(self, text):
        self.text = text


def build_chunks(doc, blocks, cfg):
    return ChunkBuilder(doc, cfg).build(blocks)
