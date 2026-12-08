"""父块扩展：遵循文档规则里的 parent_size、兼容续段前缀与跨段换行、边界窗口左移。"""
import copy
import json
from types import SimpleNamespace

from app.db import Database, dumps
from app.index.chunker import build_chunks
from app.models import Block
from app.rag.retriever import Hit, Retriever
from app.settings import DEFAULT_CONFIG


def _setup(tmp_path):
    db = Database(tmp_path / 'finrag.sqlite3')
    ctx = SimpleNamespace(db=db, s=SimpleNamespace(config=copy.deepcopy(DEFAULT_CONFIG)))
    return db, Retriever(ctx)


def _add_doc(db, doc_id, parent_size=None, strategy='auto'):
    stats = {}
    if parent_size is not None:
        stats = {'chunk_rule': {'rule': 'contract', 'version': 2, 'strategy': strategy,
                                'params': {'child_size': 420, 'parent_size': parent_size}}}
    db.execute("INSERT INTO documents(id, kb_id, filename, status, stats_json) VALUES(?,?,?,'done',?)",
               (doc_id, 'kb', f'{doc_id}.pdf', dumps(stats)))


def _add_section(db, sid, doc_id, content, kind='section', spans=None):
    db.execute("INSERT INTO sections(id, doc_id, kind, section_path, content, page_start, page_end, blocks_json) "
               "VALUES(?,?,?,?,?,?,?,?)",
               (sid, doc_id, kind, '第一章', content, 1, 5, json.dumps(spans or [], ensure_ascii=False)))


def test_default_parent_window_matches_parent_size(tmp_path):
    db, retriever = _setup(tmp_path)
    _add_doc(db, 'd1')  # 旧文档未记录 chunk_rule，走默认 parent_window_chars=2400
    text = '甲' * 2400
    _add_section(db, 's1', 'd1', text)
    hit = Hit({'id': 'c1', 'doc_id': 'd1', 'parent_id': 's1', 'content': text[:300], 'locs_json': '[]'}, 0.1)
    retriever._expand([hit])
    assert hit.context == text


def test_expand_respects_document_rule_parent_size(tmp_path):
    db, retriever = _setup(tmp_path)
    _add_doc(db, 'd_big', parent_size=4000, strategy='section')
    big_text = ('长章节内容段落。' * 500)[:4000]
    _add_section(db, 's_big', 'd_big', big_text)
    hit = Hit({'id': 'c_big', 'doc_id': 'd_big', 'parent_id': 's_big', 'content': big_text[:300], 'locs_json': '[]'}, 0.1)
    retriever._expand([hit])
    assert hit.context == big_text

    # 规则把 parent_size 调小时，长父块也按对应窗口裁剪
    _add_doc(db, 'd_small', parent_size=1200, strategy='section')
    small_parent = ('前文' * 500) + '命中目标条款内容在这里非常明确。' + ('后文' * 500)
    _add_section(db, 's_small', 'd_small', small_parent)
    h2 = Hit({'id': 'c_small', 'doc_id': 'd_small', 'parent_id': 's_small',
              'content': '命中目标条款内容在这里非常明确。', 'locs_json': '[]'}, 0.1)
    retriever._expand([h2])
    assert len(h2.context) == 1200 and '命中目标条款内容在这里非常明确。' in h2.context


def test_expand_continuation_chunk_in_long_parent(tmp_path):
    """按问答/按条款切出的（续）子块在超长父块中应定位到真实续段位置并扩展父上下文。"""
    db, retriever = _setup(tmp_path)
    cfg = copy.deepcopy(DEFAULT_CONFIG['chunk'])
    cfg.update(strategy='qa', child_size=300, parent_size=2400)
    # 构造一个超长问答（问题超过 40 字，回答超过 4000 字，触发父块 > 2400*1.3 的窗口裁剪）
    question = '问：请发行人结合报告期内主要客户变动情况说明前五大客户合作是否稳定并给出详细依据？'
    ans_head = '答：' + ('首段背景说明内容。' * 260)
    ans_tail = '关键结论：报告期内前五大客户均为长期合作央企，续约率达到98%。' + ('补充数据明细。' * 260)
    blocks = [
        Block(id='b0', type='heading', text='一、客户稳定性核查', page=1, bbox=[0, 0, 100, 20], section_path=['一、客户稳定性核查']),
        Block(id='b1', type='text', text=question + ans_head + ans_tail, page=2, bbox=[0, 20, 100, 800],
              section_path=['一、客户稳定性核查']),
    ]
    doc = {'id': 'd_qa', 'filename': '访谈记录.pdf', 'doc_type': 'interview'}
    sections, chunks = build_chunks(doc, blocks, cfg)
    assert len(sections) == 1 and len(sections[0]['content']) > 2400 * 1.3
    cont = next(c for c in chunks if '（续）' in c['content'] and '关键结论' in c['content'])

    _add_doc(db, 'd_qa', parent_size=2400, strategy='qa')
    s = sections[0]
    _add_section(db, s['id'], 'd_qa', s['content'], spans=json.loads(s['blocks_json']))
    hit = Hit({'id': cont['id'], 'doc_id': 'd_qa', 'parent_id': s['id'],
               'content': cont['content'], 'locs_json': dumps(cont['locs'])}, 0.1)
    retriever._expand([hit])
    assert len(hit.context) == 2400
    assert '关键结论：报告期内前五大客户均为长期合作央企' in hit.context
    # 不能误定位到提问开头（否则关键结论在 2400 字之后会被裁掉）
    assert not hit.context.startswith('一、客户稳定性核查')


def test_expand_handles_cross_block_newlines_and_tail_clamping(tmp_path):
    """子块合并多个短块无换行，且靠近父块末尾时，仍能定位并向左补齐完整窗口。"""
    db, retriever = _setup(tmp_path)
    _add_doc(db, 'd_nl', parent_size=1200, strategy='section')
    prefix = '前置正文内容。' * 300  # 2100 字
    b1 = '第一项：核心结论如下'
    b2 = '发行人近三年研发费用持续增长，累计投入超过十亿元。'
    parent_content = f'{prefix}\n{b1}\n{b2}'
    _add_section(db, 's_nl', 'd_nl', parent_content)
    # chunker 合并短块时直接拼成 b1 + b2（中间无 \n）
    hit = Hit({'id': 'c_nl', 'doc_id': 'd_nl', 'parent_id': 's_nl',
               'content': b1 + b2, 'locs_json': '[]'}, 0.1)
    retriever._expand([hit])
    assert len(hit.context) == 1200
    assert b1 in hit.context and b2 in hit.context
    assert hit.context.endswith(b2)


def test_expand_table_parent_keeps_up_to_6000_chars(tmp_path):
    """宽财务报表父块展开上限为 6000 字，避免截掉报表底部合计行。"""
    db, retriever = _setup(tmp_path)
    _add_doc(db, 'd_tbl')
    table_text = ('| 科目 | 2025年 | 2024年 |\n' * 200)[:5400] + '\n| 资产总计 | 999亿元 | 888亿元 |'
    _add_section(db, 's_tbl', 'd_tbl', table_text, kind='table')
    hit = Hit({'id': 'c_tbl', 'doc_id': 'd_tbl', 'parent_id': 's_tbl',
               'content': '资产总计：2025年：999亿元', 'locs_json': '[]'}, 0.1)
    retriever._expand([hit])
    assert '资产总计' in hit.context and len(hit.context) == len(table_text)
