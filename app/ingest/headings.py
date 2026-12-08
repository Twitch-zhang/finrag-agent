"""标题识别：编号规则 + 字号/加粗。"""
import re

_CN = '一二三四五六七八九十百零〇'
PATTERNS = [
    (1, re.compile(rf'^第[{_CN}\d]+[章节篇部分](?:\s|$|[\u4e00-\u9fff])')),
    (1, re.compile(r'^(?:释\s*义|重大事项提示|重要提示|目\s*录|备查文件目录|声\s*明)$')),
    (2, re.compile(rf'^[{_CN}]+\s*[、.．](?!\d)')),
    (3, re.compile(rf'^[（(][{_CN}]+[)）]')),
    (4, re.compile(r'^\d+\.\d+(?:\.\d+)*\s*[^\d.]')),
    (4, re.compile(r'^\d+\s*[、．](?!\d)|^\d+\.(?!\d)')),
    (5, re.compile(r'^[（(]\d+[)）]')),
]
END_PUNCT = '。；;，,！？!?'
TOC_LINE = re.compile(r'(?:\.{4,}|…{2,}|·{4,}|-{6,})\s*\d+\s*$')


def pattern_level(text):
    t = (text or '').strip()
    for level, pattern in PATTERNS:
        if pattern.match(t):
            return level
    return 0


def classify(text, size=None, bold=False, body_size=None):
    """返回标题层级（1 最高），0 表示正文。"""
    t = re.sub(r'\s+', ' ', (text or '').strip())
    if len(t) < 2 or len(t) > 60 or TOC_LINE.search(t):
        return 0
    if re.fullmatch(r'[\d\s.,%（）()\-—]+', t):
        return 0
    level = pattern_level(t)
    ends_with_punct = t[-1] in END_PUNCT
    bigger = bool(size and body_size and size >= body_size + 0.8)
    if level:
        if ends_with_punct and level > 1:
            return 0
        if level <= 2 and len(t) <= 40:
            return level
        if len(t) <= 30 and (bold or bigger or len(t) <= 18):
            return level
        return 0
    if ends_with_punct or t.endswith(('：', ':')):
        return 0
    if size and body_size and size >= body_size * 1.3 and len(t) <= 40:
        return 1 if size >= body_size * 1.7 else 2
    if bold and len(t) <= 22 and not re.search(r'\d{4}', t[:4]):
        return 3
    return 0


def has_cjk(parts):
    return any(re.search(r'[\u4e00-\u9fff]', p or '') for p in parts)


class SectionTracker:
    def __init__(self):
        self.stack = []

    def push(self, level, text):
        while self.stack and self.stack[-1][0] >= level:
            self.stack.pop()
        self.stack.append((level, re.sub(r'\s+', ' ', text.strip())[:60]))

    @property
    def path(self):
        return [t for _, t in self.stack]
