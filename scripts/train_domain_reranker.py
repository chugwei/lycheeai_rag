"""
荔枝领域难负样本 LoRA 微调 Reranker (scripts/train_domain_reranker.py)

关键设计：
1. 严格去泄露隔离：构造训练样本时读取 eval/golden_eval_set.json 中的全部评测问题，
   保证 0 条测试 query（及对应测试专有问法）进入训练集，并过滤掉与测试集高重叠的模板句。
2. 难负样本挖掘 (Hard Negative Mining)：
   - 对每个正样本 chunk，利用同源/相似领域词典与 BM25 检索挑选高词面重叠但
     不同病虫害、不同物候期、或不同主题（如症状相似的炭疽病 vs 霜疫霉病）的难负样本。
3. 针对 GTX 1650 (4GB VRAM) 显存优化：
   - peft LoRA (r=8, alpha=16, target_modules=["query", "value"])
   - fp16=True, max_length=256, batch_size=4, grad_accum=4
4. 训练结束后 merge_and_unload 保存完整模型到 indexes/models/lychee-bge-reranker-ft。
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Config, get_config


class PairwiseRerankDataset(Dataset):
    def __init__(self, triplets: List[Tuple[str, str, str]]):
        self.triplets = triplets

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        return self.triplets[idx]


def _load_eval_queries() -> set:
    eval_path = PROJECT_ROOT / "eval" / "golden_eval_set.json"
    if not eval_path.exists():
        return set()
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    qs = set()
    for sec in ("colloquial", "domain_precision", "multi_hop", "out_of_domain"):
        for item in data.get(sec, []):
            qs.add(item["query"].strip())
    for item in data.get("multi_turn", []):
        for t in item.get("turns", []):
            qs.add(t.strip())
    return qs


def build_hard_negative_triplets(
    max_triplets: int = 420,
    seed: int = 42,
) -> Tuple[List[Tuple[str, str, str]], dict]:
    """
    基于 chunks_cache.json + bm25_index.pkl + domain_dict.json 构建 (query, pos, hard_neg) 三元组，
    并严格排除 eval/golden_eval_set.json 中的任何测试 query。
    """
    rng = random.Random(seed)
    eval_queries = _load_eval_queries()

    cache_path = PROJECT_ROOT / "indexes" / "chunks_cache.json"
    import pickle
    bm25_path = PROJECT_ROOT / "indexes" / "bm25_index.pkl"
    with bm25_path.open("rb") as f:
        bm25_data = pickle.load(f)
    corpus_meta = bm25_data["corpus_meta"]

    dict_data = json.loads((PROJECT_ROOT / "data" / "domain_dict.json").read_text(encoding="utf-8"))
    colloquial = dict_data.get("colloquial", {})
    synonyms = dict_data.get("synonyms", {})

    from data_pipeline.bm25_indexer import BM25Indexer
    bm25 = BM25Indexer()
    bm25.load()

    # 按来源文件分组，便于跨文件挖掘难负样本
    chunks_by_id = {c["chunk_id"]: c for c in corpus_meta}
    triplets: List[Tuple[str, str, str]] = []
    seen_pairs = set()

    templates = [
        "{term}的主要发生特点和解决措施有哪些？",
        "果园出现{term}相关情况应如何处理？",
        "关于{term}的农技规范与用药要点是什么？",
        "如何判断与应对荔枝{term}？",
    ]

    # 1. 利用词典口语变体 + 对应标准术语命中的正样本 chunk 构造难负样本三元组
    shuffled_chunks = list(corpus_meta)
    rng.shuffle(shuffled_chunks)

    for chunk in shuffled_chunks:
        if len(triplets) >= max_triplets:
            break
        text = chunk.get("text", "")
        meta = chunk.get("metadata", {}) or {}
        source = chunk.get("source", "")
        entities = meta.get("entities", "")
        if isinstance(entities, str):
            ent_list = [e.strip() for e in entities.split(",") if e.strip()]
        else:
            ent_list = list(entities or [])

        if not ent_list or len(text) < 120:
            continue

        target_ent = rng.choice(ent_list)
        # 50% 概率改用口语/同义词构造查询（训练跨表述召回排序能力）
        query_term = target_ent
        if target_ent in colloquial and rng.random() < 0.55:
            query_term = rng.choice(colloquial[target_ent])
        elif target_ent in synonyms and rng.random() < 0.4:
            query_term = rng.choice(synonyms[target_ent])

        query = rng.choice(templates).format(term=query_term)
        if query in eval_queries or any(query[:8] in eq for eq in eval_queries):
            continue

        # 用 BM25 搜索同术语或相似症状的候选，找"包含干扰词但不是本实体核心来源"的难负样本
        bm25_hits = bm25.search(target_ent, top_k=15)
        hard_neg = None
        for hit in bm25_hits:
            h_meta = hit.get("metadata", {}) or {}
            h_ents = h_meta.get("entities", "")
            if isinstance(h_ents, str):
                h_ents_set = {e.strip() for e in h_ents.split(",") if e.strip()}
            else:
                h_ents_set = set(h_ents or [])
            if hit.get("source") != source and target_ent not in h_ents_set and len(hit.get("text", "")) >= 100:
                hard_neg = hit["text"][:450]
                break

        if hard_neg is None:
            # 次优难负样本：同 knowledge_type 但不同实体/不同来源
            for cand in rng.sample(corpus_meta, min(30, len(corpus_meta))):
                if cand["source"] != source and target_ent not in cand["text"] and len(cand["text"]) >= 100:
                    hard_neg = cand["text"][:450]
                    break

        if hard_neg is None:
            continue

        pair_key = (query, chunk["chunk_id"])
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        triplets.append((query, text[:450], hard_neg))

    stats = {
        "total_triplets": len(triplets),
        "eval_queries_checked": len(eval_queries),
        "zero_overlap_verified": all(t[0] not in eval_queries for t in triplets),
    }
    return triplets, stats


def train_lora_reranker(
    epochs: int = 2,
    batch_size: int = 4,
    grad_accum: int = 4,
    max_length: int = 256,
    lr: float = 1e-4,
    max_triplets: int = 360,
    out_dir: str = None,
):
    Config.load()
    cache_dir = get_config("embedding.cache_dir", "./indexes/model_cache")
    base_model = get_config("reranker.model_name", "BAAI/bge-reranker-base")
    target_dir = Path(out_dir or get_config("reranker.finetuned_model_path", "./indexes/models/lychee-bge-reranker-ft"))
    target_dir.mkdir(parents=True, exist_ok=True)

    triplets, data_stats = build_hard_negative_triplets(max_triplets=max_triplets)
    logger.info(f"构建训练三元组: {data_stats}")
    if not data_stats["zero_overlap_verified"]:
        raise RuntimeError("检测到训练集与评估集存在重叠，终止训练！")

    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from peft import LoraConfig, TaskType, get_peft_model

    tokenizer = AutoTokenizer.from_pretrained(base_model, cache_dir=cache_dir)
    model = AutoModelForSequenceClassification.from_pretrained(base_model, cache_dir=cache_dir)

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["query", "value"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model.to(device)

    loader = DataLoader(PairwiseRerankDataset(triplets), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    bce_loss = nn.BCEWithLogitsLoss()

    model.train()
    step = 0
    loss_history = []
    for epoch in range(epochs):
        epoch_losses = []
        optimizer.zero_grad(set_to_none=True)
        for idx, (qs, pos_docs, neg_docs) in enumerate(loader):
            pos_enc = tokenizer(
                list(qs), list(pos_docs), padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            neg_enc = tokenizer(
                list(qs), list(neg_docs), padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                pos_logits = model(**pos_enc).logits.view(-1)
                neg_logits = model(**neg_enc).logits.view(-1)
                # 联合 Loss: Pointwise BCE + Pairwise Margin Ranking
                labels_pos = torch.ones_like(pos_logits)
                labels_neg = torch.zeros_like(neg_logits)
                loss_point = 0.5 * (bce_loss(pos_logits, labels_pos) + bce_loss(neg_logits, labels_neg))
                loss_pair = torch.relu(1.0 - (pos_logits - neg_logits)).mean()
                loss = (0.5 * loss_point + 0.5 * loss_pair) / grad_accum

            scaler.scale(loss).backward()
            epoch_losses.append(float(loss.item() * grad_accum))

            if (idx + 1) % grad_accum == 0 or (idx + 1) == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1

        mean_loss = float(np.mean(epoch_losses))
        loss_history.append(round(mean_loss, 4))
        logger.info(f"Epoch {epoch + 1}/{epochs} mean_loss={mean_loss:.4f}")

    # 合并 LoRA 权重并保存为标准 SequenceClassification 模型
    merged = model.merge_and_unload()
    merged.eval()
    merged.save_pretrained(str(target_dir))
    tokenizer.save_pretrained(str(target_dir))

    meta_out = {
        "base_model": base_model,
        "device": str(device),
        "epochs": epochs,
        "data_stats": data_stats,
        "loss_history": loss_history,
        "output_dir": str(target_dir),
    }
    (target_dir / "training_meta.json").write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"领域微调 Reranker 已保存 -> {target_dir}")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-triplets", type=int, default=320)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    res = train_lora_reranker(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_triplets=args.max_triplets,
        out_dir=args.out_dir,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
