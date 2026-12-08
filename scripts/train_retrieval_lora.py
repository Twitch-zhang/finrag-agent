#!/usr/bin/env python3
"""一键执行 Embedding / Reranker LoRA 微调 + 未见公司留出集 A/B 对比评测脚本。

示例：
  # 1) Embedding 双塔 LoRA 微调（如 BAAI/bge-small-zh-v1.5 或本地模型目录）
  python3 finrag-agent/scripts/train_retrieval_lora.py \
      --task embed --model BAAI/bge-small-zh-v1.5 \
      --data-dir finrag-agent/.data/hard_negatives \
      --out finrag-agent/.data/ft_models/bge_small_fin_lora --epochs 2

  # 2) Reranker Cross-Encoder LoRA 微调（Listwise CE + Pointwise BCE）
  python3 finrag-agent/scripts/train_retrieval_lora.py \
      --task rerank --model BAAI/bge-reranker-base \
      --data-dir finrag-agent/.data/hard_negatives \
      --out finrag-agent/.data/ft_models/bge_reranker_fin_lora --epochs 2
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

from app.training.eval_retrieval_ft import (
    compare_before_after, evaluate_model, render_ab_markdown,
    score_sample_embed, score_sample_rerank,
)
from app.training.hard_negatives import load_jsonl
from app.training.lora_train import (
    TrainConfig, detect_pooling, resolve_device, resolve_query_instruction,
    train_embedder_lora, train_reranker_lora,
)


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    parser = argparse.ArgumentParser(description='FinRAG Embedding / Reranker LoRA 微调与离线 A/B 评测')
    parser.add_argument('--task', choices=('embed', 'rerank'), required=True, help='微调任务：embed 或 rerank')
    parser.add_argument('--model', required=True, help='底座模型名或本地目录（如 BAAI/bge-small-zh-v1.5）')
    parser.add_argument('--data-dir', default=str(ROOT / '.data' / 'hard_negatives'), help='mine_hard_negatives 输出目录')
    parser.add_argument('--out', required=True, help='微调模型与评测报告输出目录')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--grad-accum', type=int, default=2)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--num-negatives', type=int, default=5)
    parser.add_argument('--lora-r', type=int, default=8)
    parser.add_argument('--lora-alpha', type=int, default=16)
    parser.add_argument('--temperature', type=float, default=0.05)
    parser.add_argument('--mrl-dims', default='', help='可选逗号分隔 MRL 截断维度，如 256,512')
    parser.add_argument('--distill-weight', type=float, default=0.0, help='>0 时叠加 Reranker->Embedding KL 蒸馏')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--bf16', action='store_true')
    parser.add_argument('--no-merge', action='store_true', help='仅保存 LoRA adapter 不合并权重')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    train_samples = load_jsonl(data_dir / 'train.jsonl')
    test_samples = load_jsonl(data_dir / 'test.jsonl') if (data_dir / 'test.jsonl').exists() else []
    split_info = None
    if (data_dir / 'mining_report.json').exists():
        split_info = json.loads((data_dir / 'mining_report.json').read_text(encoding='utf-8')).get('split_groups')

    mrl_dims = tuple(int(x) for x in args.mrl_dims.split(',') if x.strip())
    cfg = TrainConfig(
        task=args.task,
        model_name_or_path=args.model,
        output_dir=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        num_negatives=args.num_negatives,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        temperature=args.temperature,
        mrl_dims=mrl_dims,
        distill_weight=args.distill_weight,
        device=args.device,
        bf16=args.bf16,
        merge_adapter=not args.no_merge,
        seed=args.seed,
    )

    device = resolve_device(args.device)
    pooling = detect_pooling(args.model, cfg.pooling)
    instruction = resolve_query_instruction(args.model, cfg.query_instruction)

    # 1. 微调前先测 Base 底座在 Unseen Company Hold-out 上的基线
    base_metrics = None
    if test_samples:
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        tok_base = AutoTokenizer.from_pretrained(args.model)
        if args.task == 'embed':
            m_base = AutoModel.from_pretrained(args.model).to(device)
            base_metrics = evaluate_model(
                test_samples,
                lambda s: score_sample_embed(m_base, tok_base, s, pooling=pooling,
                                             query_instruction=instruction, device=device),
            )
        else:
            m_base = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device)
            base_metrics = evaluate_model(
                test_samples,
                lambda s: score_sample_rerank(m_base, tok_base, s, device=device),
            )
        del m_base

    # 2. 执行 LoRA 微调
    if args.task == 'embed':
        ft_model, ft_tok, meta = train_embedder_lora(train_samples, cfg)
    else:
        ft_model, ft_tok, meta = train_reranker_lora(train_samples, cfg)

    # 3. 微调后评测与 Base vs Fine-Tuned A/B 对比
    if test_samples and base_metrics is not None:
        ft_model.to(device)
        if args.task == 'embed':
            ft_metrics = evaluate_model(
                test_samples,
                lambda s: score_sample_embed(ft_model, ft_tok, s, pooling=pooling,
                                             query_instruction=instruction, device=device),
            )
        else:
            ft_metrics = evaluate_model(
                test_samples,
                lambda s: score_sample_rerank(ft_model, ft_tok, s, device=device),
            )
        comparison = compare_before_after(base_metrics, ft_metrics)
        out_dir = Path(args.out)
        (out_dir / 'ab_eval_report.json').write_text(
            json.dumps(comparison, ensure_ascii=False, indent=2), encoding='utf-8',
        )
        md = render_ab_markdown(args.task, args.model, comparison, split_info=split_info)
        (out_dir / 'ab_eval_report.md').write_text(md, encoding='utf-8')
        print(md)
    else:
        print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
