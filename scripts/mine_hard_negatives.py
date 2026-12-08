#!/usr/bin/env python3
"""一键离线金融难负样本挖掘 + 假负样本去噪 + 按公司 Group Split 脚本。

示例：
  python3 finrag-agent/scripts/mine_hard_negatives.py --kb 46b234e9 --max-samples 600 --out finrag-agent/.data/hard_negatives
  # 可选：接入本地 Cross-Encoder 同时做神经去噪与软标签蒸馏打分
  python3 finrag-agent/scripts/mine_hard_negatives.py --kb 46b234e9 --teacher-reranker BAAI/bge-reranker-base
"""
import argparse
import json
import logging
import os
from pathlib import Path
import sys

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.db import Database
from app.index.bm25 import BM25Index
from app.settings import Settings
from app.training.hard_negatives import group_split_by_company, mine_dataset, save_jsonl


def _build_teacher_scorer(model_name, device='auto'):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from app.training.lora_train import resolve_device

    dev = resolve_device(device)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(dev)
    model.eval()

    @torch.no_grad()
    def _score(query, text):
        inputs = tok([query], [text[:1200]], padding=True, truncation=True, max_length=512, return_tensors='pt').to(dev)
        logit = model(**inputs).logits.squeeze().item()
        return float(torch.sigmoid(torch.tensor(logit)).item())

    return _score


def _render_report_md(stats, split_groups, splits, out_dir):
    if stats.get('error'):
        return f'# FinRAG 金融难负样本挖掘失败\n\n- 原因：{stats["error"]}\n'
    lines = [
        '# FinRAG 金融难负样本挖掘与去噪报告',
        '',
        '## 1. 挖掘总览',
        f'- 覆盖文档数：`{stats["documents"]}` ｜ 总切片数：`{stats["total_chunks"]}` ｜ 总事实数：`{stats["total_facts"]}`',
        f'- 去重候选事实对：`{stats["candidate_fact_pairs"]}`',
        f'- **产出高质量样本数**：`{stats["samples"]}`（平均每条 Query 配 `{stats["avg_negatives_per_query"]}` 个硬负样本）',
        f'- **假负样本去噪拦截总数**：`{stats["total_denoised"]}` 条（拦截明细：`{json.dumps(stats["denoised_counts"], ensure_ascii=False)}`）',
        '',
        '## 2. 硬负样本类型分布',
        '',
        '| 硬负样本类型 | 含义 | 数量 |',
        '|---|---|---:|',
    ]
    desc = {
        'same_company_wrong_year': '同公司不同年份/期间（如 2024 vs 2025）',
        'same_company_wrong_scope': '同公司不同报表口径（合并 <-> 母公司）',
        'wrong_company_same_metric': '同指标不同公司（主体混淆毒丸）',
        'same_company_wrong_metric': '同公司同年份不同指标/派生列',
        'bm25_hard': 'BM25 检索 Top-K 差集（Rank 3~K 高相似干扰块）',
        'online_citation_mismatch': '线上 verify_answer 错引日志回收干扰块',
    }
    for nt, cnt in sorted(stats['neg_type_counts'].items(), key=lambda x: -x[1]):
        lines.append(f'| `{nt}` | {desc.get(nt, nt)} | {cnt} |')

    lines.extend([
        '',
        '## 3. 防泄漏分组切分（Group Split by Company）',
        '',
        '| 数据集 | 样本数 | 所属公司（严格互斥，零跨公司泄漏） |',
        '|---|---:|---|',
    ])
    for part in ('train', 'val', 'test'):
        cos = '、'.join(split_groups.get(part) or []) or '-'
        lines.append(f'| `{part}.jsonl` | {len(splits.get(part) or [])} | {cos} |')

    lines.extend([
        '',
        f'数据文件目录：`{out_dir}`',
    ])
    return '\n'.join(lines) + '\n'


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    parser = argparse.ArgumentParser(description='FinRAG 离线难负样本挖掘 + 去噪 + Group Split')
    parser.add_argument('--kb', default=None, help='限定知识库 ID（留空挖掘全部知识库）')
    parser.add_argument('--out', default=str(ROOT / '.data' / 'hard_negatives'), help='输出目录')
    parser.add_argument('--max-samples', type=int, default=600, help='最大挖掘样本数')
    parser.add_argument('--max-per-doc', type=int, default=120, help='单文档最大样本数')
    parser.add_argument('--neg-per-query', type=int, default=7, help='每条 Query 保留的硬负样本数')
    parser.add_argument('--bm25-top-k', type=int, default=40, help='BM25 差集挖掘深度')
    parser.add_argument('--denoise-margin', type=float, default=0.15, help='假负样本去噪 Margin')
    parser.add_argument('--teacher-reranker', default=None, help='可选本地/HF Cross-Encoder 用于神经去噪与软标签蒸馏')
    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--test-ratio', type=float, default=0.25)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    s = Settings()
    db = Database(s.db_path)
    bm25 = BM25Index(db)
    scorer = _build_teacher_scorer(args.teacher_reranker) if args.teacher_reranker else None

    samples, stats = mine_dataset(
        db=db,
        bm25=bm25,
        kb_id=args.kb,
        max_samples=args.max_samples,
        max_per_doc=args.max_per_doc,
        neg_per_query=args.neg_per_query,
        bm25_top_k=args.bm25_top_k,
        scorer=scorer,
        denoise_margin=args.denoise_margin,
        seed=args.seed,
    )
    if args.teacher_reranker and scorer is not None:
        # 额外附带 teacher_scores，供下游 Reranker -> Embedding KL 软标签蒸馏直接使用
        for sp in samples:
            sp['teacher_scores'] = [sp['pos_score']] + [n['score'] for n in sp['negatives']]

    splits, split_groups = group_split_by_company(
        samples, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for part, recs in splits.items():
        save_jsonl(out_dir / f'{part}.jsonl', recs)

    report = {'stats': stats, 'split_groups': split_groups, 'split_sizes': {k: len(v) for k, v in splits.items()}}
    (out_dir / 'mining_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    md = _render_report_md(stats, split_groups, splits, out_dir)
    (out_dir / 'mining_report.md').write_text(md, encoding='utf-8')
    print(md)


if __name__ == '__main__':
    main()
