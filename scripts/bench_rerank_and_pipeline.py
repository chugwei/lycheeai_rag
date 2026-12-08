"""
Reranker 多后端速度对比 & 管线端到端延迟压测 (scripts/bench_rerank_and_pipeline.py)

对比维度：
1. Reranker 20 候选精排耗时：torch_cpu (FP32) vs onnx_int8 (CPU) vs cuda_fp16 (GTX 1650)
   + 崖断剪枝后耗时 + 相对 torch_cpu 的 Spearman 排序相关性
2. 完整升级版管线端到端耗时（不含外部付费 LLM 时为本地全链路检索+精排+CRAG+忠实度+护栏）：
   Cold (use_cache=False) vs Warm (use_cache=True Semantic Cache Hit)

结果保存至 reports/latency_report.json。
"""
import json
import statistics
import sys
import time
from pathlib import Path

from langchain_core.documents import Document as LCDocument
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Config
from reranker import FlagEmbeddingReranker
from rag_chain import LangChainRAGPipeline


BENCH_QUERIES = [
    "荔枝霜疫霉病怎么防治？",
    "桂味和糯米糍哪个更好吃？",
    "现在这个季节荔枝该怎么施肥？",
    "荔枝蒂蛀虫的危害和防治方法是什么？",
    "幼果期遇到连续阴雨要注意什么？",
]


def bench_rerankers(repeat: int = 3) -> dict:
    Config.load()
    sample_query = "荔枝霜疫霉病连续阴雨高湿怎么防治？"
    candidates = [
        f"参考资料片段 {i}：" + (
            "荔枝霜疫霉病在温度20-25°C、相对湿度>85%及连续阴雨条件下极易暴发，可选用吡唑醚菌酯或精甲霜灵·锰锌喷雾。"
            if i % 3 == 0 else
            "荔枝蒂蛀虫一年发生10-11代，幼虫蛀食果蒂导致落果，成熟期需严格执行安全间隔期。"
            if i % 3 == 1 else
            "桂味荔枝6月下旬至7月上旬成熟，果肉清甜带桂花香，对铜制剂敏感应慎用波尔多液。"
        ) * 2
        for i in range(20)
    ]
    pairs = [(sample_query, c) for c in candidates]
    docs = [
        LCDocument(page_content=c, metadata={"rrf_score": 0.05 / (i + 1), "chunk_id": f"c_{i}", "source": "s.md"})
        for i, c in enumerate(candidates)
    ]

    results = {}
    ref_scores = None

    for backend in ("torch_cpu", "onnx_int8", "cuda_fp16", "cuda_fp32"):
        try:
            rr = FlagEmbeddingReranker(top_k=5, backend=backend)
            if rr.active_backend == "fallback":
                results[backend] = {"available": False}
                continue
            # 预热 1 次
            rr.score_pairs(pairs[:4])
            # 20 pairs 全量耗时
            t_full = []
            scores = None
            for _ in range(repeat):
                t0 = time.perf_counter()
                scores = rr.score_pairs(pairs)
                t_full.append((time.perf_counter() - t0) * 1000)

            # 崖断剪枝后耗时
            t_pruned = []
            for _ in range(repeat):
                t0 = time.perf_counter()
                rr.compress_documents(docs, sample_query, enable_pruning=True)
                t_pruned.append((time.perf_counter() - t0) * 1000)

            if backend == "torch_cpu":
                ref_scores = scores

            corr = 1.0
            if ref_scores is not None and scores is not None and backend != "torch_cpu":
                corr = float(spearmanr(ref_scores, scores).statistic)

            results[backend] = {
                "available": True,
                "active_backend": rr.active_backend,
                "mean_20pairs_ms": round(statistics.mean(t_full), 2),
                "mean_pruned_ms": round(statistics.mean(t_pruned), 2),
                "spearman_vs_fp32": round(corr, 4),
            }
            del rr
            import gc, torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            results[backend] = {"available": False, "error": str(exc)}

    return results


def bench_pipeline_cold_vs_warm(repeat: int = 2) -> dict:
    Config.load()
    pipe = LangChainRAGPipeline(init_models=True)
    # 预热一次
    pipe.run(BENCH_QUERIES[0], use_cache=False)
    pipe.semantic_cache.clear()

    cold_latencies = []
    stage_acc = {}
    for _ in range(repeat):
        for q in BENCH_QUERIES:
            t0 = time.perf_counter()
            res = pipe.run(q, use_cache=False)
            cold_latencies.append((time.perf_counter() - t0) * 1000)
            for k, v in (res.stage_timings or {}).items():
                stage_acc.setdefault(k, []).append(v * 1000)

    # 先写热一遍缓存，再测 Warm Hit
    pipe.semantic_cache.clear()
    for q in BENCH_QUERIES:
        pipe.run(q, use_cache=True)

    warm_latencies = []
    warm_hits = 0
    for q in BENCH_QUERIES:
        t0 = time.perf_counter()
        res = pipe.run(q, use_cache=True)
        warm_latencies.append((time.perf_counter() - t0) * 1000)
        if res.cache_hit:
            warm_hits += 1

    return {
        "llm_configured": pipe._llm_is_configured(),
        "reranker_backend": pipe.reranker.active_backend if pipe.reranker else "none",
        "cold_mean_ms": round(statistics.mean(cold_latencies), 2),
        "cold_p95_ms": round(sorted(cold_latencies)[min(len(cold_latencies) - 1, int(len(cold_latencies) * 0.95))], 2),
        "warm_mean_ms": round(statistics.mean(warm_latencies), 2),
        "warm_cache_hit_rate": round(warm_hits / len(BENCH_QUERIES), 4),
        "cold_stage_avg_ms": {k: round(statistics.mean(v), 2) for k, v in stage_acc.items()},
    }


def main():
    rr_res = bench_rerankers(repeat=3)
    pipe_res = bench_pipeline_cold_vs_warm(repeat=2)
    report = {
        "reranker_backends": rr_res,
        "pipeline_end_to_end": pipe_res,
    }
    out_path = PROJECT_ROOT / "reports" / "latency_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
