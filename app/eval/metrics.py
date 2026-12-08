"""全链路 RAG 评测核心指标计算（IR 排序、抽取 F1、生成覆盖与 Token F1、拒答校准、延迟分位数）。"""
from collections import Counter
import math
import re
import statistics

from app.index.bm25 import tokenize


def mean(values):
    valid = [v for v in values if v is not None]
    return round(statistics.mean(valid), 4) if valid else None


def percentile(values, p):
    valid = sorted(v for v in values if v is not None)
    if not valid:
        return None
    idx = max(0, min(len(valid) - 1, math.ceil(len(valid) * p / 100.0) - 1))
    return round(valid[idx], 4)


def safe_div(num, den):
    return round(num / den, 4) if den else None


def f1_score(precision, recall):
    if precision is None or recall is None or (precision + recall) == 0:
        return 0.0 if (precision is not None and recall is not None) else None
    return round(2 * precision * recall / (precision + recall), 4)


def hit_at_k(grades, k):
    """前 k 条结果中是否至少命中 1 条相关证据（grade > 0）。"""
    return 1.0 if any(g > 0 for g in grades[:k]) else 0.0


def recall_at_k(grades, total_relevant, k):
    """前 k 条结果中命中的相关证据数 / 总相关证据数（适用于多证据题）。"""
    if not total_relevant:
        return None
    hits = sum(1 for g in grades[:k] if g > 0)
    return round(min(1.0, hits / total_relevant), 4)


def mrr_at_k(grades, k):
    """首个相关证据排名的倒数（无命中为 0）。"""
    for rank, g in enumerate(grades[:k], start=1):
        if g > 0:
            return round(1.0 / rank, 4)
    return 0.0


def ndcg_at_k(grades, ideal_grades, k):
    """分级相关性 NDCG@K，增益为 2^grade - 1，折损为 log2(rank + 1)。"""
    ideal = sorted((g for g in ideal_grades if g > 0), reverse=True)[:k]
    if not ideal:
        return None
    dcg = sum((2 ** max(g, 0) - 1) / math.log2(i + 2) for i, g in enumerate(grades[:k]))
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return round(dcg / idcg, 4) if idcg else 0.0


def token_f1(answer, reference):
    """基于金融分词的词级 F1（仅作文本重叠代理指标，金额准确性仍以结构化校验为准）。"""
    if not reference:
        return None
    a, b = Counter(tokenize(answer or '')), Counter(tokenize(reference))
    same = sum((a & b).values())
    if not a or not b:
        return 1.0 if (not a and not b) else 0.0
    p, r = same / sum(a.values()), same / sum(b.values())
    return round(2 * p * r / (p + r), 4) if same else 0.0


def fact_coverage(answer, expected_all=None, expected_any=None):
    """答案关键事实覆盖率：all 要求全部命中（按比例计分），any 要求命中其一（0 或 1）。"""
    norm = re.sub(r'[\s\u3000]+', '', answer or '')
    if expected_all:
        hits = sum(1 for x in expected_all if re.sub(r'[\s\u3000]+', '', str(x)) in norm)
        return round(hits / len(expected_all), 4), hits == len(expected_all)
    if expected_any:
        ok = any(re.sub(r'[\s\u3000]+', '', str(x)) in norm for x in expected_any)
        return (1.0 if ok else 0.0), ok
    return None, None


def abstention_metrics(pairs):
    """拒答校准指标：pairs 为 [(actual_abstained, expected_abstained), ...]。

    - precision / recall / f1: 拒答判定的精确率、召回率与 F1
    - false_abstention_rate: 误拒率（本该回答却拒答 = FP / (FP + TN)）
    - unsupported_answer_rate: 无证据强答率/幻觉率（本该拒答却强行作答 = FN / (FN + TP)）
    """
    if not pairs:
        return {'labeled': 0, 'accuracy': None, 'precision': None, 'recall': None, 'f1': None,
                'false_abstention_rate': None, 'unsupported_answer_rate': None}
    tp = sum(1 for a, e in pairs if a and e)
    fp = sum(1 for a, e in pairs if a and not e)
    fn = sum(1 for a, e in pairs if not a and e)
    tn = sum(1 for a, e in pairs if not a and not e)
    p = safe_div(tp, tp + fp)
    r = safe_div(tp, tp + fn)
    return {
        'labeled': len(pairs),
        'accuracy': safe_div(tp + tn, len(pairs)),
        'precision': p,
        'recall': r,
        'f1': f1_score(p, r),
        'false_abstention_rate': safe_div(fp, fp + tn),
        'unsupported_answer_rate': safe_div(fn, fn + tp),
    }
