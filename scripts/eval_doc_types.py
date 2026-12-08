"""文件类型识别准确率对比：只用关键词 / 关键词拿不准再问模型（默认做法）/ 每份都问模型。

用已经入库、解析完成的文件来测，不重新解析原文。步骤：
  1. 把一批真实底稿上传到一个知识库，等解析完成。
  2. 生成标注表，人工把“正确类型”一列改对（可填类型代码或中文名）：
       python scripts/eval_doc_types.py template --kb 底稿测试 --out tmp/doc_type_labels.csv
  3. 对比三种做法：
       python scripts/eval_doc_types.py run --labels tmp/doc_type_labels.csv
       python scripts/eval_doc_types.py run --labels tmp/doc_type_labels.csv --modes keyword   # 不调用模型
默认读 .env 里的数据目录和模型配置；--data-dir 可指定其他数据目录。结果明细写到 tmp/eval_doc_types.json。
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.db import Database  # noqa: E402
from app.finance.doc_types import DOC_TYPE_LABELS  # noqa: E402
from app.finance.metadata import detect_metadata  # noqa: E402
from app.llm import LLMClient  # noqa: E402
from app.pipeline import load_blocks  # noqa: E402
from app.settings import Settings  # noqa: E402

MODES = {'keyword': '只用关键词', 'hybrid': '关键词 + 拿不准问模型', 'model': '每份都问模型'}
LABEL_KEYS = {v: k for k, v in DOC_TYPE_LABELS.items()}


class CountingLLM:
    """包一层，统计调用模型的次数。"""
    def __init__(self, llm):
        self._llm, self.calls = llm, 0
        self.s, self.enabled = llm.s, llm.enabled

    def chat_json(self, *args, **kwargs):
        self.calls += 1
        return self._llm.chat_json(*args, **kwargs)


def open_db(data_dir):
    s = Settings(data_dir=Path(data_dir)) if data_dir else Settings()
    if not s.db_path.exists():
        raise SystemExit(f'找不到数据库：{s.db_path}')
    return s, Database(s.db_path)


def find_kb(db, kb):
    if not kb:
        return None
    row = db.one('SELECT id FROM knowledge_bases WHERE (id=? OR name=?) AND deleting=0', (kb, kb))
    if not row:
        raise SystemExit(f'找不到知识库：{kb}')
    return row['id']


def template(args):
    _, db = open_db(args.data_dir)
    kb_id = find_kb(db, args.kb)
    sql = "SELECT filename, rel_path, doc_type FROM documents WHERE status='done'"
    rows = db.query(sql + (' AND kb_id=?' if kb_id else '') + ' ORDER BY rel_path, filename', (kb_id,) if kb_id else ())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['文件名', '所在文件夹', '正确类型', '系统现在的类型'])
        for r in rows:
            label = DOC_TYPE_LABELS.get(r['doc_type'] or 'other', '')
            w.writerow([r['filename'], r['rel_path'] or '', label, label])
    print(f'已生成 {len(rows)} 行标注表：{out}\n请把“正确类型”一列改对后运行 run。可选类型：{"、".join(DOC_TYPE_LABELS.values())}')


def read_labels(path):
    labels = {}
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            name, value = (row.get('文件名') or '').strip(), (row.get('正确类型') or '').strip()
            if not name or not value:
                continue
            key = value if value in DOC_TYPE_LABELS else LABEL_KEYS.get(value)
            if not key:
                raise SystemExit(f'“{name}”的正确类型“{value}”不在类型清单里')
            labels[(name, (row.get('所在文件夹') or '').strip())] = key
    return labels


def run(args):
    s, db = open_db(args.data_dir)
    kb_id = find_kb(db, args.kb)
    labels = read_labels(args.labels)
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    if any(m not in MODES for m in modes):
        raise SystemExit(f'--modes 只能是 {",".join(MODES)}')
    llm = LLMClient(s)
    if any(m != 'keyword' for m in modes) and not llm.enabled:
        raise SystemExit('没有可用的模型配置（.env），只能用 --modes keyword')
    sql = "SELECT id, filename, rel_path FROM documents WHERE status='done'" + (' AND kb_id=?' if kb_id else '')
    docs = [d for d in db.query(sql, (kb_id,) if kb_id else ()) if (d['filename'], d['rel_path'] or '') in labels]
    if not docs:
        raise SystemExit('标注表里的文件在库里一个都没找到（按文件名 + 所在文件夹匹配）')
    print(f'参与对比的文件：{len(docs)} 份（标注表共 {len(labels)} 行）\n')

    details, summary = [], {}
    for mode in modes:
        counter = CountingLLM(llm)
        right, started = 0, time.monotonic()
        for d in docs:
            blocks = load_blocks(db, d['id'])
            meta = detect_metadata(blocks, d['filename'], counter if mode != 'keyword' else None,
                                   rel_path=d['rel_path'] or '', mode=mode)
            expect = labels[(d['filename'], d['rel_path'] or '')]
            ok = meta['doc_type'] == expect
            right += ok
            details.append({'mode': mode, 'filename': d['filename'], 'rel_path': d['rel_path'], 'expect': expect,
                            'got': meta['doc_type'], 'ok': ok, 'source': meta['type_source'], 'reason': meta['type_reason']})
        summary[mode] = {'accuracy': round(right / len(docs), 4), 'right': right, 'total': len(docs),
                         'model_calls': counter.calls, 'seconds': round(time.monotonic() - started, 1)}

    print(f'{"做法":<22}{"准确率":>8}{"答对":>8}{"调用模型":>10}{"耗时(秒)":>10}')
    for mode, r in summary.items():
        print(f'{MODES[mode]:<16}{r["accuracy"]:>10.1%}{r["right"]:>6}/{r["total"]:<4}{r["model_calls"]:>8}{r["seconds"]:>10}')
    for mode in modes:
        wrong = [x for x in details if x['mode'] == mode and not x['ok']]
        if wrong:
            print(f'\n【{MODES[mode]}】分错 {len(wrong)} 份：')
            for x in wrong[:args.show]:
                print(f'  {x["filename"]}：应为{DOC_TYPE_LABELS[x["expect"]]}，判成{DOC_TYPE_LABELS[x["got"]]}'
                      f'（{x["source"]}：{x["reason"]}）')
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'summary': summary, 'details': details}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n明细已写入 {out}')


def main():
    p = argparse.ArgumentParser(description='文件类型识别准确率对比')
    sub = p.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('template', help='生成标注表')
    t.add_argument('--kb', help='知识库名称或 id，不填为全部')
    t.add_argument('--out', default=str(ROOT / 'tmp' / 'doc_type_labels.csv'))
    t.add_argument('--data-dir')
    r = sub.add_parser('run', help='按标注表对比准确率')
    r.add_argument('--labels', required=True)
    r.add_argument('--kb')
    r.add_argument('--modes', default='keyword,hybrid,model')
    r.add_argument('--show', type=int, default=30, help='每种做法最多列出多少份分错的文件')
    r.add_argument('--out', default=str(ROOT / 'tmp' / 'eval_doc_types.json'))
    r.add_argument('--data-dir')
    args = p.parse_args()
    (template if args.cmd == 'template' else run)(args)


if __name__ == '__main__':
    main()
