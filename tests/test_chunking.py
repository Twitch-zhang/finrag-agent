"""切片质量：制度按条切分、模板残留过滤、表格行名与表题、Word 页码对应；表格摘要与向量化并发。"""
import random
import threading
import time
from types import SimpleNamespace

from app import pipeline
from app.index.chunker import boilerplate, build_chunks
from app.ingest.dispatch import assign_pages
from app.llm import DashScopeEmbedder
from app.models import Block
from app.settings import DEFAULT_CONFIG

CFG = dict(DEFAULT_CONFIG['chunk'], table_summary=False)
DOC = {'id': 'd1', 'filename': '持续督导工作细则.docx', 'doc_type': 'regulation'}


def _blocks(items):
    out, path = [], []
    for i, (kind, text) in enumerate(items):
        if kind == 'heading':
            path = [text]
        b = Block(kind, text, section_path=list(path), level=1 if kind == 'heading' else 0)
        b.id, b.seq = f'd1_b{i:05d}', i
        out.append(b)
    return out


def _texts(chunks):
    return [c['content'] for c in chunks if c['chunk_type'] == 'text']


def test_regulation_split_by_article():
    long_article = '第四十一条【应急处理机制】' + '项目组应立即向项目负责人汇报并留痕。' * 60
    blocks = _blocks([
        ('heading', '第二章 立项操作规则'),
        ('text', '第十五条 投资银行业务人员对达成合作意向的项目，应进行初步尽职调查。' + '并开展反洗钱等合规工作。' * 12),
        ('text', '初步尽职调查后认为符合公司立项标准的，应提交如下立项申请材料：（一）立项申请报告；（二）合规审查材料。'),
        ('text', '第十六条 在公司对项目立项审议通过之前，可申请签订保密协议。'),
        ('text', '第十七条 本细则由投资银行管理总部负责解释。'),
        ('text', long_article),
        ('text', '第四十二条 项目组应于每季度结束后10个工作日内上传核查文件。' + '受托督导部每月检查。' * 10),
    ])
    texts = _texts(build_chunks(DOC, blocks, CFG)[1])
    # 每个切片都从条文开头开始，第十五条连同它的后续段落在同一切片里
    assert all(t.startswith('第') for t in texts), texts
    first = next(t for t in texts if t.startswith('第十五条'))
    assert '立项申请报告' in first and '第十六条' not in first
    # 很短的相邻条文合并
    assert any('第十六条' in t and '第十七条' in t for t in texts)
    # 超长条文按句切开，续段带条号，且没有句子被截断
    pieces = [t for t in texts if '第四十一条' in t]
    assert len(pieces) >= 3 and all(p.startswith('第四十一条【应急处理机制】') for p in pieces)
    assert all(p.endswith('。') for p in pieces)
    assert sum(1 for t in texts if t.startswith('第四十二条')) == 1


def test_non_regulation_keeps_size_based_split():
    blocks = _blocks([('heading', '经营情况')] + [('text', '公司营业收入稳步增长。' * 30)] * 3)
    texts = _texts(build_chunks(DOC, blocks, CFG)[1])
    assert len(texts) >= 2 and all(len(t) <= CFG['child_size'] * 1.6 for t in texts)


def test_auto_chapter_level_article_detection_and_overlap_fallback():
    # 混合文档：第一章为普通论述，第二章为连续条文附件；互不干扰
    prose = ''.join(f'第{i}句描述公司报告期内主营业务稳健增长及核心客户合作情况。' for i in range(1, 25))
    blocks = _blocks([
        ('heading', '第一节 经营情况讨论'),
        ('text', prose),
        ('heading', '附件一 公司章程摘录'),
        ('text', '第一条 为维护公司和股东合法权益，制定本章程。' + '公司依法享有法人财产权。' * 12),
        ('text', '第二条 公司注册资本为人民币一亿元。' + '股东以其认购股份为限承担责任。' * 12),
        ('text', '第三条 公司设董事会，对股东大会负责。' + '董事会由九名董事组成。' * 12),
    ])
    chunks = build_chunks(DOC, blocks, CFG)[1]
    prose_chunks = [c['content'] for c in chunks if c['section_path'] == '第一节 经营情况讨论']
    art_chunks = [c['content'] for c in chunks if c['section_path'] == '附件一 公司章程摘录']
    # 第一章走句子滑窗并保留重叠（相邻两片有公共句子）
    assert len(prose_chunks) >= 2
    assert any(s and s in prose_chunks[1] for s in prose_chunks[0].split('。')[-3:])
    # 第二章按“第X条”切分
    assert len(art_chunks) == 3 and [t[:3] for t in art_chunks] == ['第一条', '第二条', '第三条']


def test_auto_ignores_scattered_law_quotes():
    # 普通报告中零星引用跳号法规条文，不应误触发按条切分
    prose = ''.join(f'核查段落{i}说明发行人报告期内合规经营情况与具体核查过程。' for i in range(1, 20))
    blocks = _blocks([
        ('heading', '合规核查意见'),
        ('text', '第十八条 发行人应当依法履行信息披露义务。'),
        ('text', '第一百零五条 股东大会决议应当符合法定程序。'),
        ('text', '第二百一十条 违法行为依法承担相应责任。'),
        ('text', prose),
    ])
    chunks = build_chunks(DOC, blocks, CFG)[1]
    texts = _texts(chunks)
    assert len(texts) >= 2
    # 未被误切为无重叠条文模式：相邻切片保留重叠
    assert any(s and s in texts[1] for s in texts[0].split('。')[-3:])


def test_explicit_article_falls_back_to_overlap_on_non_clause_chapter():
    # 显式按条款切时，没有条款编号的前言章节自动回退为带重叠的句子切分
    intro = ''.join(f'背景说明句子{i}交代交易背景、各方主体资格及签署前提条件。' for i in range(1, 22))
    blocks = _blocks([
        ('heading', '前言与背景'),
        ('text', intro),
        ('heading', '第一条 交易安排'),
        ('text', '1.1 甲方向乙方采购设备。' + '交付地点为甲方指定仓库。' * 12),
        ('text', '1.2 付款周期为验收后三十日内。' + '逾期按日计收违约金。' * 12),
    ])
    chunks = build_chunks(DOC, blocks, dict(CFG, strategy='article'))[1]
    intro_chunks = [c['content'] for c in chunks if c['section_path'] == '前言与背景']
    clause_chunks = [c['content'] for c in chunks if c['section_path'] == '第一条 交易安排']
    assert len(intro_chunks) >= 2
    assert any(s and s in intro_chunks[1] for s in intro_chunks[0].split('。')[-3:])
    assert [t[:3] for t in clause_chunks] == ['1.1', '1.2']


def test_boilerplate_and_duplicates_filtered():
    for noise in ('不适用其中本期坏账准备收回或转回金额重要的：不适用其他说明：无', '投资性房地产计量模式不适用',
                  '不适用4、涉及业绩约定的，应当披露报告期内的业绩实现情况不适用',
                  '资料来源：根据财政部、国家能源局等相关政府部门网站公开信息整理'):
        assert boilerplate(noise), noise
    for keep in ('报告期内，发行人无会计估计变更。', '公司本期不适用新收入准则的情形主要为2025年度收到的政府补助123万元。',
                 '不适用其他说明：本期新增合同资产主要系公司为客户提供的设备安装服务尚未完成验收所致，预计将在未来十二个月内完成结算。'):
        assert not boilerplate(keep), keep
    blocks = _blocks([('heading', '(1)坏账'), ('text', '不适用其他说明：不适用'),
                      ('heading', '(2)核销'), ('text', '本期无核销的应收账款。'),
                      ('heading', '(3)其他'), ('text', '本期无核销的应收账款。'),
                      ('heading', '(4)说明'), ('text', '报告期内，发行人无会计估计变更。')])
    assert _texts(build_chunks(DOC, blocks, CFG)[1]) == ['本期无核销的应收账款。', '报告期内，发行人无会计估计变更。']


def _table(headers, rows, caption='', unit=None):
    from app.ingest.tables import build_table
    data = build_table([headers] + rows, caption, unit)
    return data


def test_table_row_uses_name_column_and_section_title():
    data = _table(['序号', '股东', '持股数量', '持股比例'],
                  [['1', '国芯基金', '105,207.37', '5.90%'], ['2', '上海国资', '3,277.31', '0.18%']],
                  caption='单位：万股', unit='万股')
    b = Block('table', 'x', data=data, section_path=['（一）本次发行前后股本情况'])
    b.id = 'd1_b00000'
    rows = [c['content'] for c in build_chunks(DOC, [b], CFG)[1] if c['chunk_type'] == 'table_row']
    assert rows[0].startswith('（一）本次发行前后股本情况｜国芯基金：持股数量：105,207.37')
    assert all('｜1：' not in r and '｜2：' not in r for r in rows)


def test_assign_pages_for_word_blocks():
    blocks = [Block('heading', '第一章 总则'), Block('text', '第一条 为规范持续督导工作，制定本细则。'),
              Block('text', '第二条 本细则适用于全部项目。'), Block('text', '无法匹配的文字xyz'),
              Block('text', '第三条 附则内容在第二页')]
    pages = ['第一章 总则\n第一条 为规范持续督导工作，\n制定本细则。', '第二条 本细则适用于\n全部项目。\n第三条 附则内容\n在第二页']
    assert assign_pages(blocks, pages) == 3
    assert [b.page for b in blocks] == [1, 1, 2, 2, 2]


def test_table_summaries_run_concurrently(monkeypatch):
    active, peak, lock = [0], [0], threading.Lock()

    class FakeLLM:
        def chat(self, *_a, **_k):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.05)
            with lock:
                active[0] -= 1
            return '摘要'

    blocks = []
    for i in range(12):
        data = _table(['项目', '2025年'], [['收入', '1'], ['成本', '2'], ['利润', '3']])
        blocks.append(Block('table', 't', data=data))
    s = SimpleNamespace(fast_model='', cfg=lambda sec, key: 4)
    started = time.monotonic()
    pipeline._summarize_tables(SimpleNamespace(llm=FakeLLM(), s=s), blocks, lambda: None, lambda *_: None)
    assert all(b.data['summary'] == '摘要' for b in blocks)
    assert peak[0] == 4 and time.monotonic() - started < 12 * 0.05 * 0.6


def test_embedding_batches_concurrent_and_ordered():
    calls, lock = [], threading.Lock()

    class FakeLLM:
        def _post(self, url, body, api_key=None):
            time.sleep(random.uniform(0, 0.03))
            with lock:
                calls.append(len(body['input']))
            return {'data': [{'index': i, 'embedding': [float(t.split('-')[1]), 1.0]}
                             for i, t in reversed(list(enumerate(body['input'])))]}

    s = SimpleNamespace(embed_dim=2, embed_model='m', embed_batch=3, embed_concurrency=4,
                        embed_base_url='http://x', embed_api_key='k')
    emb = DashScopeEmbedder(s, FakeLLM())
    vecs = emb.embed([f't-{i}' for i in range(20)])
    assert sorted(calls) == [2, 3, 3, 3, 3, 3, 3]
    raw = vecs[:, 0] / vecs[:, 1]          # 归一化前第一维 = 序号
    assert [round(x) for x in raw] == list(range(20))
