"""开源检索与重排模型（BGE / Qwen3）LoRA 微调引擎。

支持两种任务：
1. Embedding 双塔 LoRA 微调（如 BAAI/bge-small-zh-v1.5, BAAI/bge-m3, Qwen3-Embedding-0.6B）：
   - Masked InfoNCE Loss：显式金融硬负样本 + In-Batch Negatives，同时对同 Batch 内
     相同 pos_id 或相同 (company, metric, period) 的碰撞样本做 Mask，防止把正例互相推远；
   - 可选 MRL（Matryoshka Representation Learning）多维度联合损失（如 [256, 512, 768]）；
   - 可选 Reranker -> Embedding 软标签 KL 蒸馏损失（读取样本中的 teacher_scores）；
   - 严格对齐官方 query instruction 前缀与 pooling（BGE=cls, Qwen=last_token）。
2. Reranker 精排 LoRA 微调（如 BAAI/bge-reranker-base, BAAI/bge-reranker-v2-m3）：
   - Listwise Cross-Entropy (0.7) + Pointwise BCE (0.3) 混合损失：
     Listwise 把“正确年份 + 合并主表”推向 Top-1，BCE 校准绝对分值区间辅助拒答阈值。

训练完成后支持 merge_and_unload() 合并 LoRA 权重导出标准模型目录，
可直接被 FinRAG LocalEmbedder 或 CrossEncoder 无缝加载。
"""
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

log = logging.getLogger('finrag.training.lora')

# 官方检索指令前缀（保证 Train-Serve 分布一致）
DEFAULT_QUERY_INSTRUCTIONS = {
    'bge-zh': '为这个句子生成表示以用于检索相关文章：',
    'qwen': 'Instruct: Given a financial document search query, retrieve relevant passages that answer the query\nQuery:',
    'none': '',
}


@dataclass
class TrainConfig:
    task: str = 'embed'                  # embed | rerank
    model_name_or_path: str = 'BAAI/bge-small-zh-v1.5'
    output_dir: str = '.data/ft_models/bge_fin_lora'
    epochs: int = 2
    batch_size: int = 8
    grad_accum: int = 2
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_query_len: int = 128
    max_doc_len: int = 512
    max_pair_len: int = 512
    num_negatives: int = 5
    temperature: float = 0.05            # InfoNCE 温度系数
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    pooling: str = 'auto'                # auto | cls | mean | last_token
    query_instruction: str = 'auto'      # auto | bge-zh | qwen | none | 自定义字符串
    mrl_dims: tuple = ()                 # 例如 (256, 512) 启用 Matryoshka 多维损失
    distill_weight: float = 0.0          # >0 且样本含 teacher_scores 时叠加 KL 蒸馏
    distill_temp: float = 1.0
    listwise_weight: float = 0.7         # Reranker Listwise 权重（剩余给 Pointwise BCE）
    device: str = 'auto'
    bf16: bool = False
    merge_adapter: bool = True
    seed: int = 42


def resolve_device(requested='auto'):
    if requested != 'auto':
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def detect_pooling(model_name, configured='auto'):
    if configured != 'auto':
        return configured
    lower = (model_name or '').lower()
    if 'qwen' in lower:
        return 'last_token'
    if 'bge' in lower or 'bert' in lower or 'roberta' in lower or 'xlm' in lower:
        return 'cls'
    return 'mean'


def resolve_query_instruction(model_name, configured='auto'):
    if configured in DEFAULT_QUERY_INSTRUCTIONS:
        return DEFAULT_QUERY_INSTRUCTIONS[configured]
    if configured != 'auto':
        return configured
    lower = (model_name or '').lower()
    if 'qwen' in lower:
        return DEFAULT_QUERY_INSTRUCTIONS['qwen']
    if 'bge' in lower and 'zh' in lower and 'm3' not in lower:
        return DEFAULT_QUERY_INSTRUCTIONS['bge-zh']
    return ''


def detect_lora_targets(model):
    """自动识别常见 Transformer 骨干的注意力线性层名称（兼容 BERT/XLM-R/Qwen/LLaMA）。"""
    linear_names = {
        name.split('.')[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    }
    for group in (
        ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        ['query', 'key', 'value'],
        ['q_lin', 'k_lin', 'v_lin'],
    ):
        found = [g for g in group if g in linear_names]
        if len(found) >= 2:
            return found
    raise ValueError(f'无法自动识别 LoRA 目标线性层，可用线性层：{sorted(linear_names)}')


def pool_hidden(last_hidden_state, attention_mask, pooling='cls'):
    if pooling == 'cls':
        vec = last_hidden_state[:, 0]
    elif pooling == 'last_token':
        seq_lens = attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(last_hidden_state.size(0), device=last_hidden_state.device)
        vec = last_hidden_state[batch_idx, seq_lens.clamp(min=0)]
    else:
        mask = attention_mask.unsqueeze(-1).float()
        vec = (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
    return F.normalize(vec, p=2, dim=-1)


def masked_infonce_loss(q_emb, d_emb, group_size, collision_keys=None, temperature=0.05):
    """Masked InfoNCE Loss（显式硬负样本 + 防冲突 In-Batch Negatives）。

    Args:
        q_emb: [B, D] 归一化查询向量
        d_emb: [B * G, D] 归一化文档向量（每组第 0 条为正样本，其余 G-1 条为硬负样本）
        group_size: G = 1 + num_negatives
        collision_keys: 长度为 B 的语义键（如 (company, metric, period) 或 pos_id），
            同 Batch 中键相同的其他样本正例会被 mask，避免把同类金融正例互相推远。
        temperature: 缩放温度 τ
    """
    bsz = q_emb.size(0)
    logits = torch.matmul(q_emb, d_emb.T) / temperature  # [B, B * G]
    targets = torch.arange(bsz, device=q_emb.device) * group_size  # [B]

    if collision_keys is not None and len(collision_keys) == bsz:
        mask = torch.zeros_like(logits, dtype=torch.bool)
        for i in range(bsz):
            ki = collision_keys[i]
            if not ki:
                continue
            for j in range(bsz):
                if i != j and collision_keys[j] == ki:
                    # 屏蔽同 Batch 碰撞样本的整组正例（避免把同公司同指标正例当负样本）
                    mask[i, j * group_size] = True
        logits = logits.masked_fill(mask, -1e4)

    return F.cross_entropy(logits, targets)


def mrl_masked_infonce_loss(q_emb, d_emb, group_size, mrl_dims=(), collision_keys=None, temperature=0.05):
    """可选 Matryoshka 多维联合损失：同时优化截断维度与完整维度。"""
    full_dim = q_emb.size(-1)
    dims = [d for d in (mrl_dims or ()) if 0 < d < full_dim] + [full_dim]
    total = 0.0
    for dim in dims:
        q_sub = F.normalize(q_emb[:, :dim], p=2, dim=-1)
        d_sub = F.normalize(d_emb[:, :dim], p=2, dim=-1)
        total = total + masked_infonce_loss(q_sub, d_sub, group_size, collision_keys, temperature)
    return total / len(dims)


def kl_distill_loss(student_group_logits, teacher_scores, distill_temp=1.0):
    """Reranker -> Embedding 软标签 KL 散度蒸馏损失。

    Args:
        student_group_logits: [B, G] 学生模型在每组候选上的余弦相似度
        teacher_scores: [B, G] 强 Reranker 打出的连续相关性分数
    """
    s_log_probs = F.log_softmax(student_group_logits / distill_temp, dim=-1)
    t_probs = F.softmax(teacher_scores / distill_temp, dim=-1)
    return F.kl_div(s_log_probs, t_probs, reduction='batchmean') * (distill_temp ** 2)


def reranker_hybrid_loss(logits_2d, listwise_weight=0.7):
    """Reranker 混合损失：Listwise CE（排序推优）+ Pointwise BCE（校准绝对拒答阈值）。

    Args:
        logits_2d: [B, G]，每行第 0 列为正样本 logit，第 1..G-1 列为硬负样本 logit。
    """
    bsz, g = logits_2d.shape
    targets_list = torch.zeros(bsz, dtype=torch.long, device=logits_2d.device)
    loss_list = F.cross_entropy(logits_2d, targets_list)

    bce_labels = torch.zeros_like(logits_2d)
    bce_labels[:, 0] = 1.0
    # 对负样本降权以平衡正负 1:(G-1) 类别不平衡
    pos_weight = torch.tensor(float(max(1, g - 1)), device=logits_2d.device)
    loss_bce = F.binary_cross_entropy_with_logits(logits_2d, bce_labels, pos_weight=pos_weight)

    w = max(0.0, min(1.0, float(listwise_weight)))
    return w * loss_list + (1.0 - w) * loss_bce


class RetrievalTrainDataset(Dataset):
    """统一读取 mine_dataset 产出的 JSONL 样本，每条固定采满 num_negatives 个硬负样本。"""

    def __init__(self, samples, num_negatives=5, query_instruction='', seed=42):
        self.samples = [s for s in samples if s.get('pos_text') and s.get('negatives')]
        self.num_negatives = max(1, int(num_negatives))
        self.query_instruction = query_instruction or ''
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        negs = list(s['negatives'])
        if len(negs) >= self.num_negatives:
            chosen = negs[:self.num_negatives]
        else:
            chosen = list(negs)
            while len(chosen) < self.num_negatives:
                chosen.append(self.rng.choice(negs))
        docs = [s['pos_text']] + [n['text'] for n in chosen]
        teacher_scores = None
        if s.get('teacher_scores') and len(s['teacher_scores']) >= 1 + self.num_negatives:
            teacher_scores = [float(x) for x in s['teacher_scores'][:1 + self.num_negatives]]
        collision_key = (
            s.get('company') or '',
            s.get('metric') or '',
            s.get('period') or s.get('pos_id') or '',
        )
        return {
            'query': f'{self.query_instruction}{s["query"]}',
            'docs': docs,
            'collision_key': collision_key,
            'teacher_scores': teacher_scores,
        }


def _collate_groups(batch):
    return {
        'queries': [b['query'] for b in batch],
        'docs': [b['docs'] for b in batch],
        'collision_keys': [b['collision_key'] for b in batch],
        'teacher_scores': (
            [b['teacher_scores'] for b in batch]
            if all(b['teacher_scores'] is not None for b in batch)
            else None
        ),
    }


def _to_device(batch_enc, device):
    return {k: v.to(device) for k, v in batch_enc.items()}


def _apply_lora(model, cfg: TrainConfig, task_type):
    from peft import LoraConfig, get_peft_model

    targets = detect_lora_targets(model)
    lora_cfg = LoraConfig(
        task_type=task_type,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=targets,
        bias='none',
    )
    peft_model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())
    log.info('LoRA 注入完成：target=%s，可训练参数 %d / %d (%.2f%%)',
             targets, trainable, total, 100.0 * trainable / max(1, total))
    return peft_model, targets, trainable, total


def _build_scheduler(optimizer, total_steps, warmup_ratio):
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if total_steps > 2 else 0

    def lr_lambda(step):
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_embedder_lora(train_samples, cfg: TrainConfig, model=None, tokenizer=None):
    """执行双塔 Embedding LoRA 微调（支持注入本地/测试模型与 tokenizer）。"""
    from peft import TaskType
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)
    pooling = detect_pooling(cfg.model_name_or_path, cfg.pooling)
    instruction = resolve_query_instruction(cfg.model_name_or_path, cfg.query_instruction)

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    if model is None:
        dtype = torch.bfloat16 if (cfg.bf16 and device.type != 'cpu') else torch.float32
        model = AutoModel.from_pretrained(cfg.model_name_or_path, torch_dtype=dtype)

    peft_model, targets, trainable, total = _apply_lora(model, cfg, TaskType.FEATURE_EXTRACTION)
    peft_model.to(device)
    peft_model.train()

    ds = RetrievalTrainDataset(train_samples, num_negatives=cfg.num_negatives,
                               query_instruction=instruction, seed=cfg.seed)
    if len(ds) == 0:
        raise ValueError('没有可用于训练的有效样本')
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=_collate_groups)

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=cfg.lr, weight_decay=cfg.weight_decay,
    )
    total_steps = max(1, math.ceil(len(loader) / max(1, cfg.grad_accum)) * cfg.epochs)
    scheduler = _build_scheduler(optimizer, total_steps, cfg.warmup_ratio)

    group_size = 1 + cfg.num_negatives
    history = []
    optimizer.zero_grad()

    for epoch in range(1, cfg.epochs + 1):
        epoch_loss, n_steps = 0.0, 0
        for step, batch in enumerate(loader, 1):
            q_tok = _to_device(tokenizer(batch['queries'], padding=True, truncation=True,
                                         max_length=cfg.max_query_len, return_tensors='pt'), device)
            flat_docs = [d for group in batch['docs'] for d in group]
            d_tok = _to_device(tokenizer(flat_docs, padding=True, truncation=True,
                                         max_length=cfg.max_doc_len, return_tensors='pt'), device)

            q_out = peft_model(**q_tok)
            d_out = peft_model(**d_tok)
            q_emb = pool_hidden(q_out.last_hidden_state, q_tok['attention_mask'], pooling)
            d_emb = pool_hidden(d_out.last_hidden_state, d_tok['attention_mask'], pooling)

            loss = mrl_masked_infonce_loss(
                q_emb, d_emb, group_size,
                mrl_dims=cfg.mrl_dims,
                collision_keys=batch['collision_keys'],
                temperature=cfg.temperature,
            )

            if cfg.distill_weight > 0 and batch['teacher_scores'] is not None:
                bsz = q_emb.size(0)
                d_grouped = d_emb.view(bsz, group_size, -1)
                student_scores = torch.einsum('bd,bgd->bg', q_emb, d_grouped) / cfg.temperature
                t_scores = torch.tensor(batch['teacher_scores'], dtype=student_scores.dtype, device=device)
                loss = (1.0 - cfg.distill_weight) * loss + cfg.distill_weight * kl_distill_loss(
                    student_scores, t_scores, distill_temp=cfg.distill_temp
                )

            (loss / max(1, cfg.grad_accum)).backward()
            if step % max(1, cfg.grad_accum) == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            epoch_loss += float(loss.detach().cpu())
            n_steps += 1
        avg_loss = round(epoch_loss / max(1, n_steps), 5)
        history.append({'epoch': epoch, 'loss': avg_loss})
        log.info('[Embed LoRA] Epoch %d/%d | loss=%.5f', epoch, cfg.epochs, avg_loss)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.merge_adapter:
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(str(out_dir))
        exported_model = merged
    else:
        peft_model.save_pretrained(str(out_dir))
        exported_model = peft_model
    tokenizer.save_pretrained(str(out_dir))

    meta = {
        'task': 'embed',
        'base_model': cfg.model_name_or_path,
        'pooling': pooling,
        'query_instruction': instruction,
        'lora_targets': targets,
        'trainable_params': trainable,
        'total_params': total,
        'merged': cfg.merge_adapter,
        'train_samples': len(ds),
        'history': history,
    }
    (out_dir / 'finrag_train_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    return exported_model, tokenizer, meta


def train_reranker_lora(train_samples, cfg: TrainConfig, model=None, tokenizer=None):
    """执行 Cross-Encoder Reranker LoRA 微调（Listwise CE + Pointwise BCE）。"""
    from peft import TaskType
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    if model is None:
        dtype = torch.bfloat16 if (cfg.bf16 and device.type != 'cpu') else torch.float32
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name_or_path, num_labels=1, torch_dtype=dtype,
        )

    peft_model, targets, trainable, total = _apply_lora(model, cfg, TaskType.SEQ_CLS)
    peft_model.to(device)
    peft_model.train()

    ds = RetrievalTrainDataset(train_samples, num_negatives=cfg.num_negatives,
                               query_instruction='', seed=cfg.seed)
    if len(ds) == 0:
        raise ValueError('没有可用于训练的有效样本')
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=_collate_groups)

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=cfg.lr, weight_decay=cfg.weight_decay,
    )
    total_steps = max(1, math.ceil(len(loader) / max(1, cfg.grad_accum)) * cfg.epochs)
    scheduler = _build_scheduler(optimizer, total_steps, cfg.warmup_ratio)

    group_size = 1 + cfg.num_negatives
    history = []
    optimizer.zero_grad()

    for epoch in range(1, cfg.epochs + 1):
        epoch_loss, n_steps = 0.0, 0
        for step, batch in enumerate(loader, 1):
            bsz = len(batch['queries'])
            q_pairs = [q for q in batch['queries'] for _ in range(group_size)]
            d_pairs = [d for group in batch['docs'] for d in group]
            tok = _to_device(tokenizer(q_pairs, d_pairs, padding=True, truncation=True,
                                       max_length=cfg.max_pair_len, return_tensors='pt'), device)

            logits = peft_model(**tok).logits.squeeze(-1).view(bsz, group_size)
            loss = reranker_hybrid_loss(logits, listwise_weight=cfg.listwise_weight)

            (loss / max(1, cfg.grad_accum)).backward()
            if step % max(1, cfg.grad_accum) == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            epoch_loss += float(loss.detach().cpu())
            n_steps += 1
        avg_loss = round(epoch_loss / max(1, n_steps), 5)
        history.append({'epoch': epoch, 'loss': avg_loss})
        log.info('[Rerank LoRA] Epoch %d/%d | loss=%.5f', epoch, cfg.epochs, avg_loss)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.merge_adapter:
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(str(out_dir))
        exported_model = merged
    else:
        peft_model.save_pretrained(str(out_dir))
        exported_model = peft_model
    tokenizer.save_pretrained(str(out_dir))

    meta = {
        'task': 'rerank',
        'base_model': cfg.model_name_or_path,
        'lora_targets': targets,
        'trainable_params': trainable,
        'total_params': total,
        'merged': cfg.merge_adapter,
        'train_samples': len(ds),
        'history': history,
    }
    (out_dir / 'finrag_train_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    return exported_model, tokenizer, meta
