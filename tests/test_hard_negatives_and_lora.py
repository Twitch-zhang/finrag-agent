"""离线金融难负样本挖掘、假负样本去噪、Group Split 与 LoRA 微调/评测单元测试。"""
from pathlib import Path
import torch
from transformers import BertConfig, BertForSequenceClassification, BertModel

from app.db import Database, dumps
from app.index.bm25 import BM25Index, tokenize
from app.training.eval_retrieval_ft import (
    compare_before_after, evaluate_model, render_ab_markdown,
    score_sample_embed, score_sample_rerank,
)
from app.training.hard_negatives import group_split_by_company, mine_dataset
from app.training.lora_train import (
    TrainConfig, kl_distill_loss, masked_infonce_loss, mrl_masked_infonce_loss,
    reranker_hybrid_loss, train_embedder_lora, train_reranker_lora,
)


class _DummyTokenizer:
    """轻量可保存分词器：将字符哈希映射到词表 [2..255]，用于离线验证真实 BERT+PEFT LoRA 训练闭环。"""

    def __call__(self, texts, text_pair=None, padding=True, truncation=True, max_length=64, return_tensors='pt'):
        if isinstance(texts, str):
            texts = [texts]
        pairs = text_pair if text_pair is not None else [None] * len(texts)
        seqs = []
        for a, b in zip(texts, pairs):
            merged = f'{a} [SEP] {b}' if b is not None else a
            ids = [1] + [2 + (ord(ch) % 250) for ch in merged[:max_length - 1]]
            seqs.append(ids)
        max_l = max(len(s) for s in seqs)
        input_ids, attn = [], []
        for s in seqs:
            pad = max_l - len(s)
            input_ids.append(s + [0] * pad)
            attn.append([1] * len(s) + [0] * pad)
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attn, dtype=torch.long),
        }

    def save_pretrained(self, out_dir):
        (Path(out_dir) / 'dummy_tokenizer.txt').write_text('ok', encoding='utf-8')


def _seed_fin_db(tmp_path):
    db = Database(tmp_path / 'fin.sqlite3')
    bm25 = BM25Index(db)
    db.insert_many('knowledge_bases', [{'id': 'kb1', 'name': '金融库'}])
    db.insert_many('documents', [
        {'id': 'd_cxmt', 'kb_id': 'kb1', 'filename': '长鑫科技招股书.pdf', 'status': 'done', 'enabled': 1,
         'company': '长鑫科技集团股份有限公司', 'short_name': '长鑫科技', 'report_year': 2025},
        {'id': 'd_unitree', 'kb_id': 'kb1', 'filename': '宇树科技招股书.pdf', 'status': 'done', 'enabled': 1,
         'company': '宇树科技股份有限公司', 'short_name': '宇树科技', 'report_year': 2025},
        {'id': 'd_huayou', 'kb_id': 'kb1', 'filename': '华友钴业年报.pdf', 'status': 'done', 'enabled': 1,
         'company': '浙江华友钴业股份有限公司', 'short_name': '华友钴业', 'report_year': 2025},
        {'id': 'd_dongfeng', 'kb_id': 'kb1', 'filename': '东风股份半年报.pdf', 'status': 'done', 'enabled': 1,
         'company': '东风汽车股份有限公司', 'short_name': '东风股份', 'report_year': 2025},
    ])

    chunks = [
        # 长鑫科技 2025 合并营收（正样本）
        {'id': 'c_cxmt_rev25_con', 'doc_id': 'd_cxmt', 'parent_id': 'p_cxmt_1', 'chunk_type': 'table_row',
         'section_path': '合并利润表', 'content': '长鑫科技 2025年 合并营业收入 61,799,321,546.81 元',
         'embed_text': '长鑫科技 2025年招股书 合并利润表 长鑫科技 2025年 合并营业收入 61,799,321,546.81 元',
         'block_ids': 'b_cxmt_rev25_con'},
        # 假负样本 1：同一父块相邻切片（应被 rule_same_parent 拦截）
        {'id': 'c_cxmt_same_parent', 'doc_id': 'd_cxmt', 'parent_id': 'p_cxmt_1', 'chunk_type': 'text',
         'section_path': '合并利润表', 'content': '长鑫科技 2025年 营业收入说明及附注',
         'embed_text': '长鑫科技 2025年招股书 合并利润表 长鑫科技 2025年 营业收入说明及附注',
         'block_ids': 'b_cxmt_same_parent'},
        # 假负样本 2：摘要页同义正确数值 617.99亿元（不同父块，但含等价金额，应被 rule_same_answer_value 拦截）
        {'id': 'c_cxmt_synonym_summary', 'doc_id': 'd_cxmt', 'parent_id': 'p_cxmt_summary', 'chunk_type': 'text',
         'section_path': '主要会计数据摘要', 'content': '2025年度，长鑫科技实现营业收入约 617.99亿元，大幅增长。',
         'embed_text': '长鑫科技 2025年招股书 主要会计数据摘要 2025年度，长鑫科技实现营业收入约 617.99亿元。',
         'block_ids': 'b_cxmt_synonym'},
        # 硬负样本 1a：同公司错年份（2024）
        {'id': 'c_cxmt_rev24_con', 'doc_id': 'd_cxmt', 'parent_id': 'p_cxmt_2', 'chunk_type': 'table_row',
         'section_path': '合并利润表', 'content': '长鑫科技 2024年 合并营业收入 24,178,240,000.00 元',
         'embed_text': '长鑫科技 2025年招股书 合并利润表 长鑫科技 2024年 合并营业收入 24,178,240,000.00 元',
         'block_ids': 'b_cxmt_rev24_con'},
        # 硬负样本 1b：同公司错口径（母公司报表）
        {'id': 'c_cxmt_rev25_parent', 'doc_id': 'd_cxmt', 'parent_id': 'p_cxmt_3', 'chunk_type': 'table_row',
         'section_path': '母公司利润表', 'content': '长鑫科技 2025年 母公司营业收入 8,120,000,000.00 元',
         'embed_text': '长鑫科技 2025年招股书 母公司利润表 长鑫科技 2025年 母公司营业收入 8,120,000,000.00 元',
         'block_ids': 'b_cxmt_rev25_parent'},
        # 硬负样本 1d：同公司同年份不同指标（研发投入）
        {'id': 'c_cxmt_rd25', 'doc_id': 'd_cxmt', 'parent_id': 'p_cxmt_4', 'chunk_type': 'table_row',
         'section_path': '研发情况', 'content': '长鑫科技 2025年 研发投入 9,593,254,600.00 元',
         'embed_text': '长鑫科技 2025年招股书 研发情况 长鑫科技 2025年 研发投入 9,593,254,600.00 元',
         'block_ids': 'b_cxmt_rd25'},
        # 硬负样本 1c：其他公司同指标（宇树、华友、东风）
        {'id': 'c_unitree_rev25', 'doc_id': 'd_unitree', 'parent_id': 'p_uni_1', 'chunk_type': 'table_row',
         'section_path': '合并利润表', 'content': '宇树科技 2025年 营业收入 1,699,269,300.00 元',
         'embed_text': '宇树科技 2025年招股书 合并利润表 宇树科技 2025年 营业收入 1,699,269,300.00 元',
         'block_ids': 'b_unitree_rev25'},
        {'id': 'c_huayou_rev25', 'doc_id': 'd_huayou', 'parent_id': 'p_hy_1', 'chunk_type': 'table_row',
         'section_path': '合并利润表', 'content': '华友钴业 2025年 营业收入 81,018,674,069.68 元',
         'embed_text': '华友钴业 2025年年报 合并利润表 华友钴业 2025年 营业收入 81,018,674,069.68 元',
         'block_ids': 'b_huayou_rev25'},
        {'id': 'c_dongfeng_rev25', 'doc_id': 'd_dongfeng', 'parent_id': 'p_df_1', 'chunk_type': 'table_row',
         'section_path': '合并利润表', 'content': '东风股份 2025年 营业收入 5,030,980,253.51 元',
         'embed_text': '东风股份 2025年半年报 合并利润表 东风股份 2025年 营业收入 5,030,980,253.51 元',
         'block_ids': 'b_dongfeng_rev25'},
        # 额外 BM25 干扰块（含“长鑫科技 营业收入”但讲的是风险提示，无具体金额）
        {'id': 'c_cxmt_risk', 'doc_id': 'd_cxmt', 'parent_id': 'p_cxmt_5', 'chunk_type': 'text',
         'section_path': '风险因素', 'content': '长鑫科技提示：行业周期波动可能导致未来营业收入与毛利率存在波动风险。',
         'embed_text': '长鑫科技 2025年招股书 风险因素 长鑫科技提示：行业周期波动可能导致营业收入波动风险。',
         'block_ids': 'b_cxmt_risk'},
    ]
    db.insert_many('chunks', chunks)
    bm25.add_many([(c['id'], c['doc_id'], 'kb1', ' '.join(tokenize(c['embed_text'])), True) for c in chunks])

    db.insert_many('facts', [
        {'doc_id': 'd_cxmt', 'company': '长鑫科技集团股份有限公司', 'metric': '营业收入', 'metric_raw': '营业收入',
         'period': '2025年', 'year': 2025, 'period_kind': 'annual', 'value': 61799321546.81, 'unit': '元',
         'value_std': 61799321546.81, 'raw': '61,799,321,546.81', 'block_id': 'b_cxmt_rev25_con',
         'scope': 'consolidated', 'currency': 'CNY'},
        {'doc_id': 'd_cxmt', 'company': '长鑫科技集团股份有限公司', 'metric': '营业收入', 'metric_raw': '营业收入',
         'period': '2024年', 'year': 2024, 'period_kind': 'annual', 'value': 24178240000.0, 'unit': '元',
         'value_std': 24178240000.0, 'raw': '24,178,240,000.00', 'block_id': 'b_cxmt_rev24_con',
         'scope': 'consolidated', 'currency': 'CNY'},
        {'doc_id': 'd_cxmt', 'company': '长鑫科技集团股份有限公司', 'metric': '营业收入', 'metric_raw': '营业收入',
         'period': '2025年', 'year': 2025, 'period_kind': 'annual', 'value': 8120000000.0, 'unit': '元',
         'value_std': 8120000000.0, 'raw': '8,120,000,000.00', 'block_id': 'b_cxmt_rev25_parent',
         'scope': 'parent', 'currency': 'CNY'},
        {'doc_id': 'd_cxmt', 'company': '长鑫科技集团股份有限公司', 'metric': '研发投入', 'metric_raw': '研发投入',
         'period': '2025年', 'year': 2025, 'period_kind': 'annual', 'value': 9593254600.0, 'unit': '元',
         'value_std': 9593254600.0, 'raw': '9,593,254,600.00', 'block_id': 'b_cxmt_rd25',
         'scope': 'consolidated', 'currency': 'CNY'},
        {'doc_id': 'd_unitree', 'company': '宇树科技股份有限公司', 'metric': '营业收入', 'metric_raw': '营业收入',
         'period': '2025年', 'year': 2025, 'period_kind': 'annual', 'value': 1699269300.0, 'unit': '元',
         'value_std': 1699269300.0, 'raw': '1,699,269,300.00', 'block_id': 'b_unitree_rev25',
         'scope': 'consolidated', 'currency': 'CNY'},
        {'doc_id': 'd_huayou', 'company': '浙江华友钴业股份有限公司', 'metric': '营业收入', 'metric_raw': '营业收入',
         'period': '2025年', 'year': 2025, 'period_kind': 'annual', 'value': 81018674069.68, 'unit': '元',
         'value_std': 81018674069.68, 'raw': '81,018,674,069.68', 'block_id': 'b_huayou_rev25',
         'scope': 'consolidated', 'currency': 'CNY'},
        {'doc_id': 'd_dongfeng', 'company': '东风汽车股份有限公司', 'metric': '营业收入', 'metric_raw': '营业收入',
         'period': '2025年', 'year': 2025, 'period_kind': 'annual', 'value': 5030980253.51, 'unit': '元',
         'value_std': 5030980253.51, 'raw': '5,030,980,253.51', 'block_id': 'b_dongfeng_rev25',
         'scope': 'consolidated', 'currency': 'CNY'},
    ])

    # 模拟一条线上 citation_mismatches 日志（第 3 路来源）
    db.insert_many('sessions', [{'id': 's1', 'kb_id': 'kb1', 'title': 't'}])
    db.insert_many('messages', [{
        'id': 'm1', 'session_id': 's1', 'role': 'assistant', 'content': '2025年营业收入617.99亿元[2]',
        'sources_json': dumps([
            {'n': 1, 'type': 'chunk', 'chunk_id': 'c_cxmt_rev25_con', 'doc_id': 'd_cxmt'},
            {'n': 2, 'type': 'chunk', 'chunk_id': 'c_cxmt_risk', 'doc_id': 'd_cxmt'},
        ]),
        'meta_json': dumps({
            'plan': {'rewritten': '长鑫科技2025年合并营业收入是多少？'},
            'verify': {'citation_mismatches': [{'raw': '617.99亿元', 'cited': [2], 'found_in': [1]}]},
        }),
    }])
    return db, bm25


def test_hard_negative_mining_denoising_and_group_split(tmp_path):
    db, bm25 = _seed_fin_db(tmp_path)
    samples, stats = mine_dataset(db, bm25=bm25, kb_id='kb1', neg_per_query=7, seed=7)

    assert stats['samples'] >= 6
    assert stats['online_mismatch_hits'] == 1
    neg_types = stats['neg_type_counts']
    # 全部 4 类金融定向硬负样本 + 线上错引飞轮均被成功挖掘
    assert neg_types.get('same_company_wrong_year', 0) >= 1
    assert neg_types.get('same_company_wrong_scope', 0) >= 1
    assert neg_types.get('wrong_company_same_metric', 0) >= 1
    assert neg_types.get('same_company_wrong_metric', 0) >= 1
    assert neg_types.get('online_citation_mismatch', 0) == 1

    # 关键验证：长鑫 2025 合并营收的样本中，同父块与“617.99亿元”同义摘要页必须被去噪踢掉
    cxmt_con = next(s for s in samples if s['pos_id'] == 'c_cxmt_rev25_con' and s['source'] == 'facts_mined')
    neg_ids = {n['id'] for n in cxmt_con['negatives']}
    assert 'c_cxmt_same_parent' not in neg_ids
    assert 'c_cxmt_synonym_summary' not in neg_ids
    assert stats['total_denoised'] >= 1

    # 防泄漏 Group Split：train / val / test 公司集合两两互斥
    splits, groups = group_split_by_company(samples, val_ratio=0.25, test_ratio=0.25, seed=7)
    train_cos = {s['company'] for s in splits['train']}
    val_cos = {s['company'] for s in splits['val']}
    test_cos = {s['company'] for s in splits['test']}
    assert train_cos and test_cos
    assert train_cos.isdisjoint(test_cos)
    assert train_cos.isdisjoint(val_cos)
    assert val_cos.isdisjoint(test_cos)


def test_masked_infonce_mrl_kl_and_rerank_losses():
    torch.manual_seed(0)
    # 2 个查询、每组 1 正 + 2 负（G=3），且两个查询共享相同 collision_key
    q = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]), dim=-1)
    d = torch.nn.functional.normalize(torch.tensor([
        [0.95, 0.05, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0],
        [0.95, 0.05, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0],
    ]), dim=-1)
    loss_unmasked = masked_infonce_loss(q, d, group_size=3, collision_keys=None, temperature=0.1)
    loss_masked = masked_infonce_loss(q, d, group_size=3, collision_keys=[('长鑫', '营收', '2025')] * 2, temperature=0.1)
    # Mask 掉同 Batch 碰撞正例后，不会因为两个相同正例互相排斥产生高达 ln(2) 的虚假惩罚
    assert loss_masked.item() < loss_unmasked.item()

    loss_mrl = mrl_masked_infonce_loss(q, d, group_size=3, mrl_dims=(2,), collision_keys=[('a',)] * 2)
    assert torch.isfinite(loss_mrl)

    s_logits = torch.tensor([[2.0, 0.5, -0.5], [1.5, 0.2, -1.0]])
    t_scores = torch.tensor([[0.9, 0.2, 0.05], [0.85, 0.3, 0.1]])
    assert torch.isfinite(kl_distill_loss(s_logits, t_scores))
    assert torch.isfinite(reranker_hybrid_loss(s_logits, listwise_weight=0.7))


def test_end_to_end_embed_and_rerank_lora_training_and_ab_eval(tmp_path):
    db, bm25 = _seed_fin_db(tmp_path)
    samples, _ = mine_dataset(db, bm25=bm25, kb_id='kb1', neg_per_query=3, seed=11)
    for s in samples:
        s['teacher_scores'] = [0.92] + [0.15] * len(s['negatives'])
    splits, split_groups = group_split_by_company(samples, val_ratio=0.0, test_ratio=0.25, seed=11)
    train_s, test_s = splits['train'], splits['test']
    tok = _DummyTokenizer()

    # 1) 双塔 Embedding LoRA + MRL + KL 软标签蒸馏端到端训练与导出
    tiny_cfg = BertConfig(vocab_size=260, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                          intermediate_size=64, max_position_embeddings=128)
    base_embed = BertModel(tiny_cfg)
    base_m = evaluate_model(test_s, lambda s: score_sample_embed(base_embed, tok, s, pooling='cls'))

    embed_cfg = TrainConfig(
        task='embed', model_name_or_path='tiny-bge', output_dir=str(tmp_path / 'out_embed'),
        epochs=1, batch_size=2, grad_accum=1, lr=1e-3, num_negatives=2,
        lora_r=4, lora_alpha=8, pooling='cls', query_instruction='none',
        mrl_dims=(16,), distill_weight=0.3, device='cpu', merge_adapter=True,
    )
    ft_embed, _, meta_e = train_embedder_lora(train_s, embed_cfg, model=BertModel(tiny_cfg), tokenizer=tok)
    assert meta_e['merged'] is True and meta_e['trainable_params'] < meta_e['total_params']
    assert (tmp_path / 'out_embed' / 'finrag_train_meta.json').exists()
    ft_m = evaluate_model(test_s, lambda s: score_sample_embed(ft_embed, tok, s, pooling='cls'))
    comp_e = compare_before_after(base_m, ft_m)
    md_e = render_ab_markdown('embed', 'tiny-bge', comp_e, split_info=split_groups)
    assert 'Hit@1' in md_e and 'NDCG@10' in md_e

    # 2) Reranker Cross-Encoder LoRA（Listwise + BCE）端到端训练与导出
    cls_cfg = BertConfig(vocab_size=260, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=64, max_position_embeddings=128, num_labels=1)
    rerank_cfg = TrainConfig(
        task='rerank', model_name_or_path='tiny-reranker', output_dir=str(tmp_path / 'out_rerank'),
        epochs=1, batch_size=2, grad_accum=1, lr=1e-3, num_negatives=2,
        lora_r=4, lora_alpha=8, listwise_weight=0.7, device='cpu', merge_adapter=True,
    )
    ft_rerank, _, meta_r = train_reranker_lora(
        train_s, rerank_cfg, model=BertForSequenceClassification(cls_cfg), tokenizer=tok,
    )
    assert meta_r['task'] == 'rerank' and (tmp_path / 'out_rerank' / 'finrag_train_meta.json').exists()
    rr_m = evaluate_model(test_s, lambda s: score_sample_rerank(ft_rerank, tok, s))
    assert rr_m['samples'] == len(test_s)
