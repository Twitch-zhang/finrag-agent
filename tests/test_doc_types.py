"""文件类型识别：关键词加权与把握判断、拿不准时请模型、人工指定优先、页面修改类型后重新切片。"""
import time
from types import SimpleNamespace

from app.finance.metadata import detect_metadata
from app.models import Block


def _blocks(*items):
    return [Block(kind, text) for kind, text in items]


class FakeLLM:
    def __init__(self, reply=None, error=None):
        self.enabled, self.s = True, SimpleNamespace(fast_model='')
        self.reply, self.error, self.calls = reply, error, 0

    def chat_json(self, messages, model=None, max_tokens=0):
        self.calls += 1
        self.prompt = messages[0]['content']
        if self.error:
            raise self.error
        return self.reply


COMPANY = ('text', '华信智能科技股份有限公司')


def test_specific_names_beat_contained_words():
    meta = detect_metadata(_blocks(('heading', '2025年半年度报告'), COMPANY), '华信智能2025年半年度报告.pdf')
    assert (meta['doc_type'], meta['type_source']) == ('semiannual_report', 'keyword')
    assert '文件名含“半年度报告”' in meta['type_reason'] and meta['report_period'] == '半年度'
    brief = detect_metadata(_blocks(('heading', '2025年10月经营数据公告'), COMPANY), '经营数据公告.pdf')
    assert brief['doc_type'] == 'briefing' and not brief['type_reason'].startswith('把握不大')


def test_confident_keyword_does_not_call_model():
    llm = FakeLLM({'doc_type': 'contract', 'reason': '不该被采用'})
    meta = detect_metadata(_blocks(('heading', '法律意见书'), COMPANY), '关于华信智能首发上市的法律意见书.pdf', llm)
    assert meta['doc_type'] == 'legal_opinion' and meta['type_source'] == 'keyword' and llm.calls == 0


def test_ambiguous_keyword_asks_model():
    llm = FakeLLM({'doc_type': 'meeting_minutes', 'reason': '董事会审议的议案材料', 'company': '华信智能科技股份有限公司'})
    meta = detect_metadata(_blocks(('heading', '关于签署战略合作协议的议案'), ('text', '各位董事：现将有关事项报告如下')),
                           '议案2.pdf', llm)
    assert llm.calls == 1 and '关键词初判' in llm.prompt and '协议' in llm.prompt
    assert (meta['doc_type'], meta['type_source']) == ('meeting_minutes', 'model')
    assert meta['type_reason'] == '董事会审议的议案材料'
    assert meta['company'] == '华信智能科技股份有限公司'


def test_specific_name_outweighs_ambiguous_word():
    meta = detect_metadata(_blocks(('heading', '关于签署战略合作协议的公告'), COMPANY), '关于签署战略合作协议的公告.pdf')
    assert meta['doc_type'] == 'announcement' and not meta['type_reason'].startswith('把握不大')


def test_folder_path_counts():
    blocks = _blocks(('text', '甲方：国网华东电力有限公司'), ('text', '乙方：华信智能科技股份有限公司'))
    weak = detect_metadata(blocks, '附件3.pdf', rel_path='华信智能/3-法律尽调/重大合同')
    assert weak['doc_type'] == 'contract' and weak['type_reason'].startswith('把握不大：所在文件夹含“合同”')
    sure = detect_metadata(_blocks(('heading', '设备采购合同'), *[(b.type, b.text) for b in blocks]), '附件3.pdf',
                           rel_path='华信智能/3-法律尽调/重大合同')
    assert sure['doc_type'] == 'contract' and not sure['type_reason'].startswith('把握不大')


def test_model_failure_or_bad_answer_falls_back_to_keywords():
    blocks = _blocks(('heading', '战略合作协议'), COMPANY)
    for llm in (FakeLLM({'doc_type': 'nonsense'}), FakeLLM(error=RuntimeError('timeout')), FakeLLM('not a dict')):
        meta = detect_metadata(blocks, '附件.pdf', llm)
        assert llm.calls == 1 and (meta['doc_type'], meta['type_source']) == ('contract', 'keyword')


def test_nothing_found_is_other():
    meta = detect_metadata(_blocks(('text', '一、基本情况'), ('text', '二、经营'), ('text', '三、其他'),
                                   ('text', '公司与客户签订了销售合同')), '情况说明.docx')
    assert meta['doc_type'] == 'other' and meta['type_source'] == 'keyword'


def test_model_mode_and_manual_type():
    blocks = _blocks(('heading', '法律意见书'), COMPANY)
    llm = FakeLLM({'doc_type': 'legal_opinion', 'reason': '律师事务所出具'})
    assert detect_metadata(blocks, '法律意见书.pdf', llm, mode='model')['type_source'] == 'model' and llm.calls == 1
    llm = FakeLLM({'doc_type': 'contract'})
    meta = detect_metadata(blocks, '法律意见书.pdf', llm, fixed_type='audit_report')
    assert (meta['doc_type'], meta['type_source'], meta['type_reason']) == ('audit_report', 'manual', '人工指定')
    assert llm.calls == 0


def _wait_done(client, doc_id, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        d = client.get(f'/api/documents/{doc_id}').json()
        if d['status'] in ('done', 'failed'):
            return d
        time.sleep(0.3)
    raise AssertionError('处理超时')


def test_change_type_from_page(client, docs):
    xlsx = docs['可比公司估值表.xlsx']
    assert xlsx['doc_type'] == 'data_sheet' and xlsx['type_source'] == 'keyword'
    assert any(t['key'] == 'contract' for t in client.get('/api/health').json()['doc_types'])
    assert client.patch(f'/api/documents/{xlsx["id"]}', json={'doc_type': 'nope'}).status_code == 400

    d = client.patch(f'/api/documents/{xlsx["id"]}', json={'doc_type': 'contract'}).json()
    assert d['status'] == 'queued' and d['type_source'] == 'manual'
    d = _wait_done(client, xlsx['id'])
    assert (d['doc_type'], d['type_source_label']) == ('contract', '人工')
    assert d['stats']['chunk_rule']['rule'] == 'contract' and d['stats']['blocks'] == xlsx['stats']['blocks']

    client.post(f'/api/documents/{xlsx["id"]}/reparse')
    d = _wait_done(client, xlsx['id'])
    assert (d['doc_type'], d['type_source']) == ('contract', 'manual')

    assert client.patch(f'/api/documents/{xlsx["id"]}', json={'doc_type': 'auto'}).json()['type_source'] == 'pending'
    d = _wait_done(client, xlsx['id'])
    assert (d['doc_type'], d['type_source']) == ('data_sheet', 'keyword')
    assert d['stats']['chunk_rule']['rule'] == '*' and d['stats']['chunks'] == xlsx['stats']['chunks']
