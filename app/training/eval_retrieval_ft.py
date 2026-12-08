"""微调前后（Base vs Fine-Tuned）离线检索/重排 A/B 对比评测器。

在严格按公司隔离的 Unseen Company Hold-out 测试集上评估：
- Hit@1 / Hit@3 / Hit@5 / MRR@10 / NDCG@10
- 正负样本平均分差（pos_neg_margin）——衡量拒答阈值分离度
- 分硬负样本类型区分胜率（same_company_wrong_year / wrong_scope / wrong_company / wrong_metric / bm25_hard）
"""
from collections import defaultdict

import torch

from app.eval.metrics import hit_at_k, mean, mrr_at_k, ndcg_at_k
from app.training.lora_train import pool_hidden


@torch.no_grad()
def score_sample_embed(model, tokenizer, sample, pooling='cls', query_instruction='',
                       max_query_len=128, max_doc_len=512, device='cpu'):
    model.eval()
    query = f'{query_instruction}{sample["query"]}'
    docs = [sample['pos_text']] + [n['text'] for n in sample['negatives']]
    q_tok = {k: v.to(device) for k, v in tokenizer(
        [query], padding=True, truncation=True, max_length=max_query_len, return_tensors='pt').items()}
    d_tok = {k: v.to(device) for k, v in tokenizer(
        docs, padding=True, truncation=True, max_length=max_doc_len, return_tensors='pt').items()}
    q_emb = pool_hidden(model(**q_tok).last_hidden_state, q_tok['attention_mask'], pooling)
    d_emb = pool_hidden(model(**d_tok).last_hidden_state, d_tok['attention_mask'], pooling)
    scores = torch.matmul(q_emb, d_emb.T).squeeze(0).cpu().tolist()
    return float(scores[0]), [float(x) for x in scores[1:]]


@torch.no_grad()
def score_sample_rerank(model, tokenizer, sample, max_pair_len=512, device='cpu'):
    model.eval()
    docs = [sample['pos_text']] + [n['text'] for n in sample['negatives']]
    queries = [sample['query']] * len(docs)
    tok = {k: v.to(device) for k, v in tokenizer(
        queries, docs, padding=True, truncation=True, max_length=max_pair_len, return_tensors='pt').items()}
    logits = model(**tok).logits.squeeze(-1)
    probs = torch.sigmoid(logits).cpu().tolist()
    if isinstance(probs, float):
        probs = [probs]
    return float(probs[0]), [float(x) for x in probs[1:]]


def evaluate_model(samples, score_fn):
    """统一评测接口：score_fn(sample) -> (pos_score: float, neg_scores: list[float])。"""
    hit1, hit3, hit5, mrr10, ndcg10, margins = [], [], [], [], [], []
    by_neg_type = defaultdict(lambda: [0, 0])  # neg_type -> [wins, total]

    for s in samples:
        if not s.get('negatives'):
            continue
        pos_score, neg_scores = score_fn(s)
        ranked = sorted(
            [(pos_score, 1)] + [(ns, 0) for ns in neg_scores],
            key=lambda x: -x[0],
        )
        grades = [g for _, g in ranked]
        hit1.append(hit_at_k(grades, 1))
        hit3.append(hit_at_k(grades, 3))
        hit5.append(hit_at_k(grades, 5))
        mrr10.append(mrr_at_k(grades, 10))
        ndcg10.append(ndcg_at_k(grades, [1], 10))
        hardest_neg = max(neg_scores) if neg_scores else 0.0
        margins.append(pos_score - hardest_neg)

        for neg, ns in zip(s['negatives'], neg_scores):
            nt = neg.get('neg_type') or 'unknown'
            by_neg_type[nt][1] += 1
            if pos_score > ns:
                by_neg_type[nt][0] += 1

    neg_type_win_rate = {
        nt: {'win_rate': round(w / t, 4), 'wins': w, 'total': t}
        for nt, (w, t) in sorted(by_neg_type.items())
    }
    return {
        'samples': len(hit1),
        'hit@1': mean(hit1),
        'hit@3': mean(hit3),
        'hit@5': mean(hit5),
        'mrr@10': mean(mrr10),
        'ndcg@10': mean(ndcg10),
        'pos_hardest_neg_margin': mean(margins),
        'neg_type_win_rate': neg_type_win_rate,
    }


def compare_before_after(base_metrics, ft_metrics):
    keys = ('hit@1', 'hit@3', 'hit@5', 'mrr@10', 'ndcg@10', 'pos_hardest_neg_margin')
    delta = {}
    for k in keys:
        b, f = base_metrics.get(k), ft_metrics.get(k)
        delta[k] = round(f - b, 4) if (b is not None and f is not None) else None
    return {'base': base_metrics, 'fine_tuned': ft_metrics, 'delta': delta}


def render_ab_markdown(task, model_name, comparison, split_info=None):
    b, f, d = comparison['base'], comparison['fine_tuned'], comparison['delta']

    def _fmt(v, pct=True):
        if v is None:
            return '-'
        return f'{v * 100:.2f}%' if pct else f'{v:+.4f}'

    lines = [
        f'# FinRAG {task.upper()} LoRA 微调前后离线评测对比',
        '',
        f'- **底座模型**：`{model_name}`',
        f'- **测试样本数**：`{b["samples"]}`（严格按公司 Group Split 留出集）',
    ]
    if split_info:
        lines.append(f'- **测试留出公司**：`{", ".join(split_info.get("test") or [])}`')
    lines.extend([
        '',
        '## 1. 核心排序指标对比（Base vs Fine-Tuned）',
        '',
        '| 指标 | Base 底座 | Fine-Tuned (LoRA) | 净增益 (Delta) |',
        '|---|---:|---:|---:|',
        f'| Hit@1 | {_fmt(b["hit@1"])} | {_fmt(f["hit@1"])} | {_fmt(d["hit@1"], False)} |',
        f'| Hit@3 | {_fmt(b["hit@3"])} | {_fmt(f["hit@3"])} | {_fmt(d["hit@3"], False)} |',
        f'| Hit@5 | {_fmt(b["hit@5"])} | {_fmt(f["hit@5"])} | {_fmt(d["hit@5"], False)} |',
        f'| MRR@10 | {b["mrr@10"]} | {f["mrr@10"]} | {_fmt(d["mrr@10"], False)} |',
        f'| **NDCG@10** | **{b["ndcg@10"]}** | **{f["ndcg@10"]}** | **{_fmt(d["ndcg@10"], False)}** |',
        f'| 正样本-最难负样本分差 (Margin) | {b["pos_hardest_neg_margin"]} | {f["pos_hardest_neg_margin"]} | {_fmt(d["pos_hardest_neg_margin"], False)} |',
        '',
        '## 2. 按金融硬负样本类型分桶区分胜率（Positive > Negative）',
        '',
        '| 硬负样本类型 | Base 胜率 | Fine-Tuned 胜率 | 样本对数 |',
        '|---|---:|---:|---:|',
    ])
    all_types = sorted(set(b['neg_type_win_rate']) | set(f['neg_type_win_rate']))
    for nt in all_types:
        bw = b['neg_type_win_rate'].get(nt, {})
        fw = f['neg_type_win_rate'].get(nt, {})
        lines.append(
            f'| `{nt}` | {_fmt(bw.get("win_rate"))} | {_fmt(fw.get("win_rate"))} | {fw.get("total", bw.get("total", 0))} |'
        )
    return '\n'.join(lines) + '\n'
