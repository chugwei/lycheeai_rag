"""
检索与精排全量消融评测脚本 (scripts/eval_ablation.py)

在去泄露黄金评测集 eval/golden_eval_set.json 上对比 6+ 种配置：
1. BM25 (Raw jieba, 无领域词典/无扩展)
2. BM25 (+ 领域词典 jieba + 口语同义词扩展)
3. Dense Vector (BAAI/bge-base-zh-v1.5)
4. Hybrid RRF (Dense + BM25)
5. Hybrid 3-Way (Dense + BM25 + KG + QueryRewriter)
6. Full Pipeline (+ Reranker: Base / ONNX INT8 / Fine-Tuned)

输出指标：Recall@5, Recall@10, MRR@10, NDCG@5（总分 + 分切片明细），
并单独对比多轮追问切片在 QueryRewriter 开启前后的 Recall@5 / MRR@10 增益。
结果保存至 reports/ablation_report.json。
"""
import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

import jieba
from langchain_core.documents import Document as LCDocument
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Config, get_config
from data_pipeline.bm25_indexer import BM25Indexer
from reranker import FlagEmbeddingReranker
from retrieval.domain_expander import DomainExpander
from retrieval.fusion import DynamicWeightAdjuster
from retrieval.kg_retriever import KGRetriever
from retrieval.query_parser import QueryParser
from retrieval.query_rewriter import QueryRewriter
from retrieval.vector_searcher import VectorSearcher
from retrievers import rrf_fusion


def _is_hit(doc: dict, expected_sources: List[str], expected_kg: List[str] = None) -> bool:
    src = doc.get("source", "") or doc.get("metadata", {}).get("source", "")
    if any(es in src for es in expected_sources):
        return True
    if expected_kg and src == "lychee_kg.json":
        text = doc.get("text", "")
        if any(ek in text for ek in expected_kg):
            return True
    return False


def compute_ranking_metrics(
    cases: List[dict],
    retrieve_fn: Callable[[dict], List[dict]],
    top_k_rerank: bool = False,
) -> dict:
    r5 = r10 = 0
    mrr10 = ndcg5 = 0.0
    latencies = []

    for case in cases:
        t0 = time.perf_counter()
        results = retrieve_fn(case)
        latencies.append((time.perf_counter() - t0) * 1000)

        exp_sources = case.get("expected_sources", [])
        exp_kg = case.get("expected_kg", [])

        # Deduplicate by (source, chunk_id/text[:60]) for fair ranking
        hits_binary = [_is_hit(d, exp_sources, exp_kg) for d in results[:10]]
        if any(hits_binary[:5]):
            r5 += 1
        if any(hits_binary[:10]):
            r10 += 1

        first_rank = next((i + 1 for i, h in enumerate(hits_binary[:10]) if h), None)
        if first_rank is not None:
            mrr10 += 1.0 / first_rank

        # Binary relevance NDCG@5 (at most 1 ideal hit per query or multi-hit normalized by min(count, 5))
        rel5 = [1.0 if h else 0.0 for h in hits_binary[:5]]
        dcg5 = sum(r / math.log2(i + 2) for i, r in enumerate(rel5))
        ideal_cnt = max(1, min(5, sum(int(h) for h in hits_binary)))
        idcg5 = sum(1.0 / math.log2(i + 2) for i in range(ideal_cnt))
        ndcg5 += (dcg5 / idcg5) if idcg5 > 0 else 0.0

    n = max(1, len(cases))
    return {
        "count": len(cases),
        "recall_at_5": round(r5 / n, 4),
        "recall_at_10": round(r10 / n, 4),
        "mrr_at_10": round(mrr10 / n, 4),
        "ndcg_at_5": round(ndcg5 / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 2),
    }


def build_raw_bm25_searcher() -> Callable[[str, int], List[dict]]:
    """构造无领域词典注入的纯原生 jieba BM25 基线（隔离词典增益）"""
    with (PROJECT_ROOT / "indexes" / "bm25_index.pkl").open("rb") as f:
        data = pickle.load(f)
    corpus_meta = data["corpus_meta"]
    raw_tok = jieba.Tokenizer()  # 全新默认词典实例，不含领域词
    stopwords = BM25Indexer.STOPWORDS
    tokenized = []
    for item in corpus_meta:
        toks = [w.strip() for w in raw_tok.lcut(item["text"]) if len(w.strip()) > 1 and w.strip() not in stopwords]
        tokenized.append(toks)
    bm25 = BM25Okapi(tokenized, k1=1.5, b=0.75)

    def _search(query: str, top_k: int = 10) -> List[dict]:
        q_toks = [w.strip() for w in raw_tok.lcut(query) if len(w.strip()) > 1 and w.strip() not in stopwords]
        if not q_toks:
            return []
        scores = bm25.get_scores(q_toks)
        import numpy as np
        idxs = np.argsort(scores)[::-1][:top_k]
        out = []
        for idx in idxs:
            if scores[idx] <= 0:
                continue
            m = corpus_meta[int(idx)]
            out.append({
                "id": m["chunk_id"],
                "text": m["text"],
                "source": m["source"],
                "score": float(scores[idx]),
                "metadata": m["metadata"],
            })
        return out

    return _search


def run_ablation(include_finetuned: bool = True, only_finetuned: bool = False) -> dict:
    Config.load()
    eval_data = json.loads((PROJECT_ROOT / "eval" / "golden_eval_set.json").read_text(encoding="utf-8"))
    slices = {
        "colloquial": eval_data["colloquial"],
        "domain_precision": eval_data["domain_precision"],
        "multi_hop": eval_data["multi_hop"],
    }
    all_single_cases = slices["colloquial"] + slices["domain_precision"] + slices["multi_hop"]

    raw_bm25_fn = build_raw_bm25_searcher()
    bm25_idx = BM25Indexer(use_domain_dict=True)
    bm25_idx.load()
    vec = VectorSearcher()
    kg = KGRetriever(top_k=12)
    expander = DomainExpander()
    parser = QueryParser()
    rewriter = QueryRewriter(parser=parser)

    def _to_lc(items: List[dict], path: str) -> List[LCDocument]:
        return [
            LCDocument(
                page_content=r["text"],
                metadata={
                    **(r.get("metadata", {}) or {}),
                    "source": r.get("source", ""),
                    "chunk_id": r.get("id", r.get("chunk_id", "")),
                    "score": r.get("score", 0.0),
                    "retrieval_paths": [path],
                },
            )
            for r in items
        ]

    def cfg_bm25_raw(case):
        return raw_bm25_fn(case["query"], top_k=10)

    def cfg_bm25_dict(case):
        q = case["query"]
        variants = expander.expand_query(q)
        seen = {}
        for v in variants:
            for r in bm25_idx.search(v, top_k=15):
                cid = r["id"]
                if cid not in seen or r["score"] > seen[cid]["score"]:
                    seen[cid] = r
        return sorted(seen.values(), key=lambda x: x["score"], reverse=True)[:10]

    def cfg_vector_only(case):
        return vec.search(case["query"], top_k=10)

    def cfg_hybrid_2way(case):
        q = case["query"]
        v_docs = _to_lc(vec.search(q, top_k=20), "vector")
        b_docs = _to_lc(cfg_bm25_dict_top20(q), "bm25")
        return rrf_fusion({"vector": v_docs, "bm25": b_docs}, weights={"vector": 1.0, "bm25": 0.85}, top_k=10)

    def cfg_bm25_dict_top20(q: str):
        variants = expander.expand_query(q)
        seen = {}
        for v in variants:
            for r in bm25_idx.search(v, top_k=20):
                cid = r["id"]
                if cid not in seen or r["score"] > seen[cid]["score"]:
                    seen[cid] = r
        return sorted(seen.values(), key=lambda x: x["score"], reverse=True)[:20]

    def _hybrid_3way_fused(q: str, top_k: int = 20):
        parsed = parser.parse(q)
        variants = expander.expand_query(q)
        has_terms = expander.has_domain_terms(q)
        weights = DynamicWeightAdjuster.adjust(
            parsed["intent"], parsed["phenology"], language=parsed["language"],
            has_domain_terms=has_terms, active_paths=["vector", "bm25", "kg"]
        )
        v_docs = _to_lc(vec.search(q, top_k=20), "vector")
        b_docs = _to_lc(cfg_bm25_dict_top20(q), "bm25")
        k_docs = _to_lc(kg.search(q, top_k=12, expansion_queries=variants[1:]), "kg")
        return rrf_fusion({"vector": v_docs, "bm25": b_docs, "kg": k_docs}, weights=weights, top_k=top_k)

    def cfg_hybrid_3way(case):
        return _hybrid_3way_fused(case["query"], top_k=10)

    def _make_rerank_fn(reranker_obj: FlagEmbeddingReranker):
        def _fn(case):
            q = case["query"]
            fused = _hybrid_3way_fused(q, top_k=14)
            lc_docs = [
                LCDocument(
                    page_content=r["text"],
                    metadata={**(r.get("metadata", {}) or {}), "rrf_score": r["rrf_score"],
                              "retrieval_paths": r["retrieval_paths"], "source": r["source"]},
                )
                for r in fused
            ]
            reranked = reranker_obj.compress_documents(lc_docs, q, enable_pruning=True)
            top_ids = {d.metadata.get("chunk_id", d.page_content[:60]) for d in reranked}
            out = [{"text": d.page_content, "source": d.metadata.get("source", ""), "metadata": d.metadata} for d in reranked]
            for r in fused:
                rid = r.get("metadata", {}).get("chunk_id", r["text"][:60])
                if rid not in top_ids:
                    out.append(r)
                if len(out) >= 10:
                    break
            return out
        return _fn

    out_path = PROJECT_ROOT / "reports" / "ablation_report.json"
    import gc
    import torch

    if only_finetuned and out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        reranker_base = FlagEmbeddingReranker(top_k=5, backend="cuda_fp16")
        configs = [
            ("1_bm25_raw", cfg_bm25_raw),
            ("2_bm25_domain_dict_exp", cfg_bm25_dict),
            ("3_dense_vector_bge", cfg_vector_only),
            ("4_hybrid_rrf_2way", cfg_hybrid_2way),
            ("5_hybrid_rrf_3way_kg", cfg_hybrid_3way),
            (f"6_full_rerank_base_{reranker_base.active_backend}", _make_rerank_fn(reranker_base)),
        ]

        report = {"overall": {}, "by_slice": {s: {} for s in slices}, "multi_turn": {}}
        for name, fn in configs:
            print(f"[ablation] running {name}...")
            report["overall"][name] = compute_ranking_metrics(all_single_cases, fn)
            for s_name, s_cases in slices.items():
                report["by_slice"][s_name][name] = compute_ranking_metrics(s_cases, fn)

        mt_cases = eval_data["multi_turn"]

        def _mt_without_rewrite(case):
            turn2 = case["turns"][-1]
            return _make_rerank_fn(reranker_base)({"query": turn2})

        def _mt_with_rewrite(case):
            turn1, turn2 = case["turns"][0], case["turns"][-1]
            t1_ents = parser.extract_entities(turn1)
            history = [{"user": turn1, "assistant": ""}]
            rewritten, _ = rewriter.rewrite(turn2, history=history, last_entities=t1_ents)
            return _make_rerank_fn(reranker_base)({"query": rewritten})

        report["multi_turn"]["without_rewriter"] = compute_ranking_metrics(mt_cases, _mt_without_rewrite)
        report["multi_turn"]["with_query_rewriter"] = compute_ranking_metrics(mt_cases, _mt_with_rewrite)

        del reranker_base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        onnx_dir = Path(get_config("reranker.onnx_dir", "./indexes/onnx_reranker"))
        if (onnx_dir / "model_int8.onnx").exists():
            reranker_onnx = FlagEmbeddingReranker(top_k=5, backend="onnx_int8")
            fn_onnx = _make_rerank_fn(reranker_onnx)
            print("[ablation] running 7_full_rerank_onnx_int8...")
            report["overall"]["7_full_rerank_onnx_int8"] = compute_ranking_metrics(all_single_cases, fn_onnx)
            for s_name, s_cases in slices.items():
                report["by_slice"][s_name]["7_full_rerank_onnx_int8"] = compute_ranking_metrics(s_cases, fn_onnx)
            del reranker_onnx
            gc.collect()

    ft_path = Path(get_config("reranker.finetuned_model_path", "./indexes/models/lychee-bge-reranker-ft"))
    if include_finetuned and ft_path.exists() and (ft_path / "config.json").exists():
        reranker_ft = FlagEmbeddingReranker(top_k=5, backend="cuda_fp16", model_path=str(ft_path))
        if reranker_ft.active_backend == "fallback":
            raise RuntimeError("微调 Reranker 加载失败进入 fallback，终止无效评测")
        fn_ft = _make_rerank_fn(reranker_ft)
        print("[ablation] running 8_full_rerank_finetuned_lora...")
        report["overall"]["8_full_rerank_finetuned_lora"] = compute_ranking_metrics(all_single_cases, fn_ft)
        for s_name, s_cases in slices.items():
            report["by_slice"][s_name]["8_full_rerank_finetuned_lora"] = compute_ranking_metrics(s_cases, fn_ft)
        del reranker_ft
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n消融报告已保存 -> {out_path}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-finetuned", action="store_true")
    ap.add_argument("--only-finetuned", action="store_true")
    args = ap.parse_args()
    res = run_ablation(include_finetuned=not args.no_finetuned, only_finetuned=args.only_finetuned)
    print(json.dumps(res["overall"], ensure_ascii=False, indent=2))
    print("Multi-turn:", json.dumps(res["multi_turn"], ensure_ascii=False, indent=2))
