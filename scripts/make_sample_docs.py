"""生成用于测试与演示的模拟金融文档（数据均为虚构）。

输出到 samples/：
  华信智能_2025年年度报告.pdf   文字层 + 表格 + 跨页表 + 位图/矢量图表 + 扫描页 + 页眉页脚
  华信智能_2025年三季度经营简报.docx  标题样式 + 合并单元格表格 + 图片
  可比公司估值表.xlsx            合并标题行 + 多工作表
  分红情况截图.png               表格截图（测试图片 OCR）
"""
from pathlib import Path
import io
import sys

import fitz

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'samples'
FONT = 'china-s'
_FONTFILES = ['/Library/Fonts/Arial Unicode.ttf', '/System/Library/Fonts/Supplemental/Arial Unicode.ttf']
FONTFILE = next((p for p in _FONTFILES if Path(p).exists()), None)
if FONTFILE:
    FONT = 'cjk'
    _FONT_OBJ = fitz.Font(fontfile=FONTFILE)
else:
    _FONT_OBJ = fitz.Font('china-s')


def put(page, point, text, size):
    page.insert_text(point, text, fontname=FONT, fontfile=FONTFILE, fontsize=size)
W, H = 595, 842
MARGIN = 60

REV = (3856742315.62, 3120456789.10, 2540118203.55)
NP = (512345678.90, 401234567.80, 330567890.12)
NP_DED = (468901234.56, 365432109.87, 300123456.78)
OCF = (623456789.01, 455678901.23, 390000000.00)
NA = (4512345678.90, 4023456789.01, 3701234567.89)
TA = (7234567890.12, 6345678901.23, 5678901234.56)


def money(v):
    return f'{v:,.2f}'


def pct(a, b):
    return f'{(a / b - 1) * 100:.2f}'


def text_width(s, size):
    return _FONT_OBJ.text_length(s, fontsize=size)


def wrap(text, size, width):
    lines, cur = [], ''
    for ch in text:
        if text_width(cur + ch, size) > width:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


class Writer:
    def __init__(self, doc, header):
        self.doc, self.header = doc, header
        self.page = None
        self.y = 0
        self.new_page()

    def new_page(self):
        self.page = self.doc.new_page(width=W, height=H)
        n = self.doc.page_count
        if n > 1:
            put(self.page, (MARGIN, 40), self.header, 8)
            self.page.draw_line((MARGIN, 46), (W - MARGIN, 46), width=0.5)
            label = f'{n}'
            put(self.page, ((W - text_width(label, 9)) / 2, H - 30), label, 9)
        self.y = 72

    def ensure(self, h):
        if self.y + h > H - 60:
            self.new_page()

    def heading(self, text, size=15, gap=10):
        self.ensure(size + 2 * gap)
        self.y += gap
        put(self.page, (MARGIN, self.y + size), text, size)
        self.y += size + gap

    def para(self, text, size=10.5, indent=True):
        width = W - 2 * MARGIN
        lines = wrap(('\u3000\u3000' if indent else '') + text, size, width)
        for line in lines:
            self.ensure(size * 1.7)
            put(self.page, (MARGIN, self.y + size), line, size)
            self.y += size * 1.7
        self.y += 4

    def table(self, rows, widths, size=8.5, header_rows=1, row_h=18):
        x0 = MARGIN
        scale = (W - 2 * MARGIN) / sum(widths)
        widths = [w * scale for w in widths]

        def draw_row(row, y):
            x = x0
            for i, cell in enumerate(row):
                w = widths[i]
                if cell is not None:
                    span = 1
                    while i + span < len(row) and row[i + span] is None:
                        span += 1
                    cw = sum(widths[i:i + span])
                    self.page.draw_rect(fitz.Rect(x, y, x + cw, y + row_h), width=0.6)
                    s = str(cell)
                    tw = text_width(s, size)
                    tx = x + 4 if i == 0 else x + cw - tw - 4
                    if i > 0 and header_rows and row in rows[:header_rows]:
                        tx = x + (cw - tw) / 2
                    put(self.page, (tx, y + row_h - 5.5), s, size)
                x += w

        self.ensure(row_h * (header_rows + 1))
        for idx, row in enumerate(rows):
            if self.y + row_h > H - 60:
                self.new_page()
                for hr in rows[:header_rows]:
                    draw_row(hr, self.y)
                    self.y += row_h
            draw_row(row, self.y)
            self.y += row_h
        self.y += 8

    def image(self, png, height=200, caption=None):
        self.ensure(height + 30)
        rect = fitz.Rect(MARGIN + 40, self.y, W - MARGIN - 40, self.y + height)
        self.page.insert_image(rect, stream=png, keep_proportion=True)
        self.y += height + 6
        if caption:
            put(self.page, ((W - text_width(caption, 9)) / 2, self.y + 9), caption, 9)
            self.y += 20

    def vector_chart(self, title, labels, values, height=170):
        self.ensure(height + 40)
        left, top = MARGIN + 60, self.y + 20
        right, bottom = W - MARGIN - 60, self.y + height
        p = self.page
        put(p, (left, self.y + 12), title, 9)
        p.draw_line((left, bottom), (right, bottom), width=0.8)
        p.draw_line((left, top), (left, bottom), width=0.8)
        vmax = max(values) * 1.2
        bw = (right - left) / (len(values) * 2)
        for i, (lab, v) in enumerate(zip(labels, values)):
            x = left + bw * (2 * i + 0.5)
            h = (bottom - top) * v / vmax
            p.draw_rect(fitz.Rect(x, bottom - h, x + bw, bottom), color=(0.1, 0.3, 0.6), fill=(0.2, 0.45, 0.8))
            put(p, (x, bottom - h - 4), f'{v:.2f}', 8)
            put(p, (x, bottom + 12), lab, 8)
        self.y = bottom + 30


def chart_png():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import tempfile
    font_path = Path(FONTFILE) if FONTFILE else Path(tempfile.gettempdir()) / 'finrag_cjk_font.ttf'
    if not font_path.exists():
        font_path.write_bytes(fitz.Font('china-s').buffer)
    cjk = None
    try:
        font_manager.fontManager.addfont(str(font_path))
        cjk = font_manager.FontProperties(fname=str(font_path)).get_name()
        plt.rcParams['font.sans-serif'] = [cjk]
    except Exception:
        cjk = None
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=150)
    years = ['2023', '2024', '2025']
    rev = [v / 1e8 for v in REV[::-1]]
    np_ = [v / 1e8 for v in NP[::-1]]
    ax.bar([0, 1, 2], rev, width=0.35, label='营业收入（亿元）' if cjk else 'Revenue', color='#2f6fb2')
    ax.bar([0.38, 1.38, 2.38], np_, width=0.35, label='归母净利润（亿元）' if cjk else 'Net profit', color='#f0a030')
    for x, v in zip([0, 1, 2], rev):
        ax.text(x, v + 0.5, f'{v:.2f}', ha='center', fontsize=8)
    for x, v in zip([0.38, 1.38, 2.38], np_):
        ax.text(x, v + 0.5, f'{v:.2f}', ha='center', fontsize=8)
    ax.set_xticks([0.19, 1.19, 2.19], years)
    ax.set_title('2023-2025年营业收入与归母净利润' if cjk else 'Revenue and net profit 2023-2025')
    ax.legend(fontsize=8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    return buf.getvalue()


def scanned_page_png():
    tmp = fitz.open()
    w = Writer.__new__(Writer)
    w.doc, w.header = tmp, ''
    w.page = tmp.new_page(width=W, height=H)
    w.y = 72
    w.heading('第四节 公司治理', 15)
    w.heading('一、控股股东及实际控制人情况', 12)
    w.para('公司控股股东为华信控股集团有限公司，截至报告期末持有公司股份35.62%。公司实际控制人为张明先生，'
           '张明先生通过华信控股集团有限公司间接控制公司35.62%的股份，报告期内公司实际控制人未发生变更。')
    w.heading('二、董事会运作情况', 12)
    w.para('报告期内，公司共召开董事会会议9次，审议通过议案48项。公司独立董事3名，占董事会成员的三分之一以上，'
           '独立董事对关联交易、对外担保、利润分配等事项发表了独立意见。')
    tmp.subset_fonts()
    pix = w.page.get_pixmap(dpi=150, colorspace=fitz.csGRAY)
    return pix.tobytes('png')


def build_pdf(path):
    doc = fitz.open()
    w = Writer(doc, '华信智能科技股份有限公司2025年年度报告')
    p = w.page
    put(p, (MARGIN + 60, 260), '华信智能科技股份有限公司', 26)
    put(p, (MARGIN + 110, 320), '2025年年度报告', 24)
    put(p, (MARGIN + 90, 420), '证券代码：688888        证券简称：华信智能', 12)
    put(p, (MARGIN + 170, 700), '二〇二六年三月', 12)

    w.new_page()
    w.heading('目录', 16)
    for title, no in (('第一节 重要提示', 3), ('第二节 公司简介和主要财务指标', 3), ('第三节 管理层讨论与分析', 4),
                      ('第四节 公司治理', 7), ('第五节 风险因素', 8)):
        dots = '.' * int((W - 2 * MARGIN - text_width(title, 11) - 30) / text_width('.', 11))
        put(w.page, (MARGIN, w.y + 11), f'{title}{dots}{no}', 11)
        w.y += 24

    w.new_page()
    w.heading('第一节 重要提示', 15)
    w.para('本公司董事会、监事会及董事、监事、高级管理人员保证年度报告内容的真实性、准确性、完整性，'
           '不存在虚假记载、误导性陈述或重大遗漏，并承担个别和连带的法律责任。')
    w.para('公司2025年度利润分配预案为：以实施权益分派股权登记日登记的总股本为基数，向全体股东每10股派发现金红利3.80元（含税），'
           '本年度不进行资本公积金转增股本。')
    w.heading('第二节 公司简介和主要财务指标', 15)
    w.heading('一、公司信息', 12)
    w.table([['股票简称', '华信智能'], ['股票代码', '688888'], ['公司的中文名称', '华信智能科技股份有限公司'],
             ['法定代表人', '张明'], ['注册地址', '浙江省杭州市滨江区智慧大道188号']], [1, 2.2], header_rows=0)
    w.heading('二、主要会计数据和财务指标', 12)
    put(w.page, (W - MARGIN - 120, w.y + 4), '单位：元  币种：人民币', 8.5)
    w.y += 12
    rows = [['主要会计数据', '2025年', '2024年', '本期比上年同期增减(%)', '2023年']]
    for name, vals in (('营业收入', REV), ('归属于上市公司股东的净利润', NP),
                       ('归属于上市公司股东的扣除非经常性损益的净利润', NP_DED),
                       ('经营活动产生的现金流量净额', OCF)):
        rows.append([name, money(vals[0]), money(vals[1]), pct(vals[0], vals[1]), money(vals[2])])
    rows.append(['', '2025年末', '2024年末', '本期末比上年同期末增减(%)', '2023年末'])
    for name, vals in (('归属于上市公司股东的净资产', NA), ('总资产', TA)):
        rows.append([name, money(vals[0]), money(vals[1]), pct(vals[0], vals[1]), money(vals[2])])
    w.table(rows, [2.6, 1.3, 1.3, 1.6, 1.3], size=7.5)
    w.heading('三、主要财务指标', 12)
    w.table([['主要财务指标', '2025年', '2024年', '本期比上年同期增减(%)', '2023年'],
             ['基本每股收益（元／股）', '1.28', '1.00', '28.00', '0.83'],
             ['稀释每股收益（元／股）', '1.27', '0.99', '28.28', '0.82'],
             ['加权平均净资产收益率（%）', '11.97', '10.38', '增加1.59个百分点', '9.12'],
             ['研发投入占营业收入的比例（%）', '15.23', '14.87', '增加0.36个百分点', '14.02']],
            [2.6, 1.1, 1.1, 1.6, 1.1], size=7.5)

    w.new_page()
    w.heading('第三节 管理层讨论与分析', 15)
    w.heading('一、经营情况讨论与分析', 12)
    w.para('2025年，公司实现营业收入385,674.23万元，同比增长23.60%；实现归属于上市公司股东的净利润51,234.57万元，'
           '同比增长27.69%。营业收入增长的主要原因：一是智能终端产品在新能源汽车客户中批量交付，出货量同比增长41%；'
           '二是工业软件订阅收入持续增长，订阅客户数由2024年末的1,260家增加至1,830家；三是海外市场收入同比增长56%。')
    w.para('报告期内，公司研发投入58,738.19万元，占营业收入的比例为15.23%。截至报告期末，公司研发人员1,126人，'
           '占员工总数的42.3%，累计获得发明专利312项。')
    w.heading('（一）主营业务分析', 12)
    w.image(chart_png(), height=190, caption='图1：2023-2025年营业收入与归母净利润（亿元）')
    w.heading('（二）营业收入构成', 12)
    put(w.page, (W - MARGIN - 80, w.y + 4), '单位：万元', 8.5)
    w.y += 12
    w.table([['分产品', '营业收入', '营业成本', '毛利率(%)', '营业收入比上年增减(%)'],
             ['智能终端', '216,782.45', '151,320.17', '30.20', '31.45'],
             ['工业软件', '112,356.78', '28,762.13', '74.40', '18.92'],
             ['技术服务', '56,535.00', '33,903.04', '40.03', '7.85'],
             ['合计', '385,674.23', '213,985.34', '44.52', '23.60']], [1.6, 1.3, 1.3, 1, 1.6], size=8)
    w.vector_chart('图2：各业务营业收入占比（%）', ['智能终端', '工业软件', '技术服务'], [56.21, 29.13, 14.66])
    w.heading('（三）资产、负债情况分析', 12)
    w.para('截至2025年12月31日，公司资产总额723,456.79万元，较上年末增长14.01%；资产负债率为37.63%，较上年末下降1.25个百分点。'
           '下表列示合并资产负债表主要项目。')
    put(w.page, (W - MARGIN - 110, w.y + 4), '单位：元  币种：人民币', 8.5)
    w.y += 12
    items = [('货币资金', 1856234567.12, 1523456789.01), ('交易性金融资产', 320000000.00, 450000000.00),
             ('应收票据', 45678901.23, 38765432.10), ('应收账款', 1234567890.12, 1056789012.34),
             ('应收款项融资', 67890123.45, 54321098.76), ('预付款项', 34567890.12, 29876543.21),
             ('其他应收款', 23456789.01, 19876543.21), ('存货', 987654321.09, 876543210.98),
             ('合同资产', 56789012.34, 45678901.23), ('其他流动资产', 45678901.23, 41234567.89),
             ('流动资产合计', 4672478395.71, 4136542098.73), ('长期股权投资', 123456789.01, 110000000.00),
             ('其他权益工具投资', 56789012.34, 50000000.00), ('固定资产', 1123456789.01, 987654321.09),
             ('在建工程', 234567890.12, 198765432.10), ('使用权资产', 67890123.45, 72345678.90),
             ('无形资产', 345678901.23, 312345678.90), ('开发支出', 89012345.67, 67890123.45),
             ('商誉', 156789012.34, 156789012.34), ('长期待摊费用', 23456789.01, 21098765.43),
             ('递延所得税资产', 98765432.10, 87654321.09), ('其他非流动资产', 242226410.13, 145293468.11),
             ('非流动资产合计', 2562089494.41, 2209136802.50), ('资产总计', 7234567890.12, 6345678901.23),
             ('短期借款', 456789012.34, 523456789.01), ('应付票据', 234567890.12, 210987654.32),
             ('应付账款', 876543210.98, 765432109.87), ('合同负债', 198765432.10, 176543210.98),
             ('应付职工薪酬', 156789012.34, 134567890.12), ('应交税费', 67890123.45, 56789012.34),
             ('其他应付款', 45678901.23, 41234567.89), ('一年内到期的非流动负债', 123456789.01, 98765432.10),
             ('长期借款', 345678901.23, 389012345.67), ('负债合计', 2722222211.22, 2322222112.22)]
    rows = [['项目', '2025年12月31日', '2024年12月31日']] + [[n, money(a), money(b)] for n, a, b in items]
    w.table(rows, [2.2, 1.5, 1.5], size=8, row_h=17)

    w.new_page()
    png = scanned_page_png()
    w.page.insert_image(fitz.Rect(0, 0, W, H), stream=png)
    w.new_page()
    w.heading('第五节 风险因素', 15)
    w.heading('一、技术迭代风险', 12)
    w.para('公司所处的智能终端与工业软件行业技术更新速度快，如果公司未能准确把握技术发展趋势，研发投入未能形成有竞争力的产品，'
           '将对公司经营业绩产生不利影响。')
    w.heading('二、客户集中度较高的风险', 12)
    w.para('报告期内，公司前五名客户销售额合计占营业收入的比例为46.85%，其中第一大客户占比18.32%。若主要客户经营状况或采购策略发生重大变化，'
           '可能导致公司收入波动。')
    w.heading('三、汇率波动风险', 12)
    w.para('公司海外业务收入占营业收入的比例为21.40%，主要以美元和欧元结算。人民币汇率波动可能对公司以外币计价的资产和收入造成汇兑损失。')
    doc.subset_fonts()
    doc.save(str(path), garbage=3, deflate=True)
    doc.close()


def build_docx(path, chart):
    from docx import Document
    from docx.shared import Inches
    d = Document()
    d.add_heading('华信智能2025年第三季度经营简报', level=0)
    d.add_heading('一、总体经营情况', level=1)
    d.add_paragraph('2025年1-9月，公司实现营业收入26.87亿元，同比增长21.30%；实现归属于上市公司股东的净利润3.42亿元，同比增长24.80%。'
                    '第三季度单季营业收入9.86亿元，环比增长8.20%。')
    d.add_heading('二、分季度主要财务数据', level=1)
    d.add_paragraph('单位：万元')
    t = d.add_table(rows=5, cols=4)
    t.style = 'Table Grid'
    t.cell(0, 0).merge(t.cell(1, 0)).text = '项目'
    t.cell(0, 1).merge(t.cell(0, 3)).text = '2025年'
    for c, txt in enumerate(['第一季度', '第二季度', '第三季度'], start=1):
        t.cell(1, c).text = txt
    data = [('营业收入', '78,234.12', '92,876.45', '98,612.34'), ('归属于上市公司股东的净利润', '9,876.54', '11,234.56', '13,088.90'),
            ('经营活动产生的现金流量净额', '-2,345.67', '15,678.90', '21,234.56')]
    for r, row in enumerate(data, start=2):
        for c, txt in enumerate(row):
            t.cell(r, c).text = txt
    d.add_heading('三、重点项目进展', level=1)
    d.add_paragraph('杭州智能制造基地二期项目已于2025年8月完成主体结构封顶，预计2026年二季度投产，达产后将新增智能终端产能120万台/年。')
    d.add_picture(io.BytesIO(chart), width=Inches(5))
    d.add_paragraph('图：2023-2025年营业收入与归母净利润')
    d.save(str(path))


def build_xlsx(path):
    import openpyxl
    from openpyxl.styles import Alignment, Font
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = '可比公司估值'
    ws.merge_cells('A1:F1')
    ws['A1'] = '智能终端与工业软件可比公司估值表（2025年）'
    ws['A1'].font = Font(bold=True)
    ws['A1'].alignment = Alignment(horizontal='center')
    ws.append(['公司简称', '证券代码', '2025年营业收入（亿元）', '2025年归母净利润（亿元）', '市盈率PE（倍）', '市净率PB（倍）'])
    for row in (('华信智能', '688888', 38.57, 5.12, 32.5, 3.6), ('中科睿控', '688123', 52.31, 6.08, 41.2, 4.1),
                ('联创数智', '300987', 27.45, 2.96, 28.7, 2.9), ('博远工业', '002765', 66.80, 7.35, 22.4, 2.3)):
        ws.append(list(row))
    ws2 = wb.create_sheet('说明')
    ws2['A1'] = '数据来源：各公司2025年年度报告，股价截至2026年3月31日。'
    wb.save(str(path))


def build_table_image(path):
    doc = fitz.open()
    page = doc.new_page(width=420, height=180)
    w = Writer.__new__(Writer)
    w.doc, w.header, w.page, w.y = doc, '', page, 20
    put(page, (20, 18), '近三年现金分红情况', 11)
    w.y = 28
    global MARGIN, W
    old = (MARGIN, W)
    MARGIN, W = 20, 420
    w.table([['分红年度', '每10股派息数（元）', '现金分红金额（万元）', '占归母净利润比例(%)'],
             ['2025年', '3.80', '15,200.00', '29.67'], ['2024年', '3.00', '12,000.00', '29.91'],
             ['2023年', '2.50', '10,000.00', '30.25']], [1, 1.4, 1.5, 1.5], size=8.5, row_h=22)
    MARGIN, W = old
    page.get_pixmap(dpi=170).save(str(path))
    doc.close()


def main():
    OUT.mkdir(exist_ok=True)
    chart = chart_png()
    build_pdf(OUT / '华信智能_2025年年度报告.pdf')
    build_docx(OUT / '华信智能_2025年三季度经营简报.docx', chart)
    build_xlsx(OUT / '可比公司估值表.xlsx')
    build_table_image(OUT / '分红情况截图.png')
    for p in sorted(OUT.iterdir()):
        print(p.name, p.stat().st_size)


if __name__ == '__main__':
    sys.exit(main())
