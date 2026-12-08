"""全链路 6 层评测框架单元测试：验证各项 IR/抽取/拒答/延迟指标公式与端到端消融评测流程。"""
from pathlib import Path
import threading

import pytest

from app.context import AppContext
from app.db import new_id, now
from app.eval.metrics import (
    abstention_metrics, f1_score, fact_coverage, hit_at_k, mrr_at_k, ndcg_at_k,
    percentile, recall_at_k, token_f1,
)
from app.eval.pipeline_eval import format_markdown_report, run_full_evaluation
from app.pipeline import ingest_document
from app.settings import Settings


def test_ir_and_calibration_metric_formulas():
    # Recall / Hit / MRR / NDCG
    grades = [0, 2, 0, 1]
    assert hit_at_k(grades, 1) == 0.0
    assert hit_at_k(grades, 2) == 1.0
    assert mrr_at_k(grades, 4) == 0.5
    assert recall_at_k(grades, total_relevant=2, k=4) == 1.0
    assert recall_at_k(grades, total_relevant=2, k=2) == 0.5
    assert ndcg_at_k([2, 1], [2, 1], 2) == 1.0
    assert 0 < ndcg_at_k([0, 2], [2, 1], 2) < 1.0

    # Fact coverage & Token F1
    cov, ok = fact_coverage('公司面临技术迭代与汇率风险', expected_all=['技术迭代', '客户集中', '汇率'])
    assert cov == pytest.approx(2 / 3, abs=1e-3) and ok is False
    assert token_f1('营业收入为38.57亿元', '营业收入为38.57亿元') == 1.0

    # Abstention calibration: TP=2, FP=1, FN=1, TN=2
    ab = abstention_metrics([(True, True), (True, True), (True, False), (False, True), (False, False), (False, False)])
    assert ab['precision'] == pytest.approx(2 / 3, abs=1e-3)
    assert ab['recall'] == pytest.approx(2 / 3, abs=1e-3)
    assert ab['false_abstention_rate'] == pytest.approx(1 / 3, abs=1e-3)
    assert ab['unsupported_answer_rate'] == pytest.approx(1 / 3, abs=1e-3)
    assert f1_score(0.5, 1.0) == pytest.approx(2 / 3, abs=1e-3)
    assert percentile([10, 20, 30, 40, 50], 95) == 50


def test_full_six_stage_evaluation_pipeline(tmp_path):
    """使用 FAISS + 离线模式验证 6 层评测流水线（入库/事实 + Query + 4路消融 + 端到端 + Markdown 报告）。"""
    settings = Settings(data_dir=tmp_path, offline=True, vector_backend='faiss')
    ctx = AppContext(settings)
    try:
        kb_id = ctx.default_kb()
        doc_id = new_id('d_')
        workdir = ctx.doc_dir(doc_id)
        workdir.mkdir(parents=True, exist_ok=True)
        md_content = (
            '# 华信智能科技股份有限公司\n\n'
            '2025年年度报告\n\n'
            '证券代码：688888 证券简称：华信智能\n\n'
            '## 一、主要会计数据\n\n'
            '单位：亿元\n\n'
            '| 项目 | 2025年 | 2024年 |\n'
            '|---|---|---|\n'
            '| 营业收入 | 38.57 | 31.20 |\n'
            '| 归属于上市公司股东的净利润 | 5.12 | 4.01 |\n\n'
            '## 二、主要风险\n\n'
            '公司面临技术迭代风险、客户集中度较高风险和汇率波动风险。\n'
        ).encode('utf-8')
        (workdir / 'original.md').write_bytes(md_content)
        ctx.db.execute(
            'INSERT INTO documents(id, kb_id, filename, ext, sha256, size, status, stage, progress, '
            'message, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
            (doc_id, kb_id, '华信智能_2025年年度报告.md', '.md', 'sha_eval', len(md_content),
             'queued', 'queued', 0, 'ok', now(), now()),
        )
        ingest_document(ctx, doc_id, threading.Event())

        suite = {
            'ingest_facts': [
                {'doc': '年度报告', 'metric': '营业收入', 'year': 2025, 'value_std': 38.57e8, 'unit': '元'},
                {'doc': '年度报告', 'metric': '归母净利润', 'year': 2025, 'value_std': 5.12e8, 'unit': '元'},
            ],
            'query_cases': [
                {'id': 'q1', 'conversation_id': 'c1', 'question': '华信智能2025年营业收入是多少？',
                 'expected': {'companies': ['华信智能'], 'years': [2025], 'metrics': ['营业收入'], 'intent': 'numeric'}},
                {'id': 'q2', 'conversation_id': 'c1', 'is_followup': True, 'question': '那上一年呢？',
                 'expected': {'companies': ['华信智能'], 'years': [2024], 'metrics': ['营业收入']}},
            ],
            'qa_cases': [
                {'id': 'qa1', 'conversation_id': 'c_e2e', 'question': '华信智能2025年营业收入是多少？',
                 'doc': '年度报告', 'any': ['38.57'], 'should_abstain': False},
                {'id': 'qa2', 'conversation_id': 'c_e2e', 'question': '那上一年呢？',
                 'doc': '年度报告', 'any': ['31.20'], 'should_abstain': False},
                {'id': 'qa3', 'question': '公司面临哪些主要风险？',
                 'doc': '年度报告', 'all': ['技术迭代', '客户集中', '汇率'], 'should_abstain': False},
            ],
        }
        report = run_full_evaluation(ctx, suite, modes=('vector', 'bm25', 'rrf', 'rerank'), k=5, kb_id=kb_id)
        assert report['stage1_ingest_and_facts']['facts_eval']['recall'] == 1.0
        assert report['stage2_query_understanding']['joint_goal_accuracy'] == 1.0
        assert report['stage2_query_understanding']['multi_turn_followup_accuracy'] == 1.0
        assert set(report['stage3_retrieval_ablation']['modes']) == {'vector', 'bm25', 'rrf', 'rerank'}
        assert report['stage3_retrieval_ablation']['modes']['rrf']['hit@3'] == 1.0
        assert report['stage4_5_6_generation_and_e2e']['answer_accuracy'] == 1.0
        assert report['stage4_5_6_generation_and_e2e']['conversations']['multi_turn_success_rate'] == 1.0
        md = format_markdown_report(report)
        assert '多路检索与精排消融对比' in md and '拒答校准' in md
    finally:
        ctx.close()
