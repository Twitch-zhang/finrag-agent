"""全链路 6 层 RAG 评测入口：入库/事实 + Query/多轮 + 检索消融(vector/bm25/rrf/rerank) + 生成/引用/拒答/延迟。

用法：
  # 1. 进程内导入 samples/ 并运行完整 6 层评测（默认读取 .env；加 --offline 强制离线）
  python scripts/eval_full.py --offline --backend faiss

  # 2. 对已入库的真实知识库直接跑评测（不重新解析）
  python scripts/eval_full.py --data-dir .data --kb kb_default --suite samples/eval_suite.yaml

  # 3. 启用 LLM-as-a-Judge 盲审（需配置 .env 大模型）
  python scripts/eval_full.py --judge
"""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import threading

# macOS 下 faiss-cpu 与 torch/paddleocr 同时加载可能触发 OpenMP 重复初始化冲突
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.context import AppContext  # noqa: E402
from app.db import new_id, now  # noqa: E402
from app.eval.pipeline_eval import format_markdown_report, run_full_evaluation  # noqa: E402
from app.ingest.convert import SUPPORTED  # noqa: E402
from app.pipeline import ingest_document  # noqa: E402
from app.settings import Settings  # noqa: E402

SAMPLES = ROOT / 'samples'


def _ingest_folder(ctx, folder, kb_id):
    for p in sorted(Path(folder).iterdir()):
        ext = p.suffix.lower()
        if ext not in SUPPORTED:
            continue
        doc_id = new_id('d_')
        workdir = ctx.doc_dir(doc_id)
        workdir.mkdir(parents=True, exist_ok=True)
        raw = p.read_bytes()
        (workdir / f'original{ext}').write_bytes(raw)
        ctx.db.execute(
            'INSERT INTO documents(id, kb_id, filename, ext, sha256, size, status, stage, progress, '
            'message, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
            (doc_id, kb_id, p.name, ext, doc_id, len(raw), 'queued', 'queued', 0, '评测导入', now(), now()),
        )
        ingest_document(ctx, doc_id, threading.Event())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--suite', default=str(SAMPLES / 'eval_suite.yaml'), help='全链路评测集 YAML')
    ap.add_argument('--docs', default=str(SAMPLES), help='进程内模式导入的文档目录')
    ap.add_argument('--data-dir', default='', help='指定已有数据目录（不重新导入文档）')
    ap.add_argument('--kb', default='', help='限定评测的知识库 ID')
    ap.add_argument('--modes', default='vector,bm25,rrf,rerank', help='消融对比模式，逗号分隔')
    ap.add_argument('--k', type=int, default=8, help='Top-K 截断')
    ap.add_argument('--backend', default='', choices=['', 'milvus', 'faiss'], help='覆盖向量库后端')
    ap.add_argument('--offline', action='store_true', help='强制离线模式')
    ap.add_argument('--judge', action='store_true', help='开启 LLM-as-a-Judge 忠实度/相关性/完整度打分')
    ap.add_argument('--out', default=str(ROOT / 'eval_full_report.json'), help='JSON 评测报告输出路径')
    ap.add_argument('--md', default=str(ROOT / 'eval_full_report.md'), help='Markdown 评测报告输出路径')
    args = ap.parse_args()

    suite = yaml.safe_load(Path(args.suite).read_text(encoding='utf-8')) or {}
    modes = tuple(m.strip() for m in args.modes.split(',') if m.strip())

    tmp = None
    if args.data_dir:
        settings = Settings(data_dir=Path(args.data_dir))
    else:
        tmp = tempfile.TemporaryDirectory(prefix='finrag_full_eval_')
        settings = Settings(data_dir=Path(tmp.name))
    if args.offline:
        settings.offline = True
    if args.backend:
        settings.vector_backend = args.backend

    ctx = AppContext(settings)
    try:
        kb_id = args.kb or ctx.default_kb()
        if not args.data_dir:
            print(f'正在进程内导入评测文档：{args.docs} ...')
            _ingest_folder(ctx, args.docs, kb_id)
        report = run_full_evaluation(ctx, suite, modes=modes, k=args.k, use_judge=args.judge, kb_id=kb_id)
        md = format_markdown_report(report)
        print('\n' + md)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        Path(args.md).write_text(md, encoding='utf-8')
        print(f'JSON 报告：{args.out}\nMarkdown 报告：{args.md}')
    finally:
        ctx.close()
        if tmp is not None:
            tmp.cleanup()


if __name__ == '__main__':
    main()
