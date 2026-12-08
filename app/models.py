"""解析结果的统一中间结构。"""
from dataclasses import dataclass, field


@dataclass
class Block:
    type: str                      # heading / text / table / image
    text: str = ''
    page: int | None = None        # 1 起始；Word/Excel 等无版面文档为 None
    bbox: list | None = None       # [x0, y0, x1, y1]，PDF 坐标（pt）
    level: int = 0                 # 标题层级，1 最高
    html: str = ''
    data: dict = field(default_factory=dict)
    asset: str = ''                # 图片等资源相对 files/<doc_id>/ 的路径
    section_path: list = field(default_factory=list)
    id: str = ''
    seq: int = 0

    def locs(self):
        """块在原文中的位置；跨页表格有多个位置。"""
        if self.data.get('spans'):
            return self.data['spans']
        if self.page and self.bbox:
            return [{'page': self.page, 'bbox': self.bbox}]
        return [{'page': self.page, 'bbox': None}] if self.page else []


@dataclass
class ParseResult:
    blocks: list
    pages: list = field(default_factory=list)   # [[width, height], ...]
    parser: str = ''
    warnings: list = field(default_factory=list)
    source_pdf: str = ''                        # 用于页面预览的 PDF（相对 files/<doc_id>/）
    scanned_pages: list = field(default_factory=list)
