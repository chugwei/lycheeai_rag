"""
置信度计算 - 融合检索评分、活跃路径覆盖率、忠实度核验与用药安全状态
"""
from typing import List, Optional


def compute_confidence(
    docs: List[dict],
    intent: str,
    active_path_count: int = 3,
    faithfulness_score: Optional[float] = None,
    safety_passed: Optional[bool] = None,
    crag_action: str = "correct",
) -> float:
    """
    计算回答综合置信度 (0.0 - 1.0)
    """
    if crag_action == "abstain":
        return 0.15
    if not docs:
        return 0.1

    avg_score = sum(
        d.get("rerank_score", d.get("rrf_score", 0.0)) for d in docs
    ) / len(docs)

    all_paths = set()
    for d in docs:
        all_paths.update(d.get("retrieval_paths", []))
    denom = max(1, active_path_count)
    path_coverage = min(1.0, len(all_paths) / denom)

    intent_weight = {
        "knowledge_qa": 1.0,
        "agronomy_advice": 0.96,
        "relation_reasoning": 0.94,
        "pest_diagnosis": 0.92,
    }.get(intent, 0.9)

    if faithfulness_score is not None:
        base_conf = (avg_score * 0.4 + path_coverage * 0.25 + faithfulness_score * 0.35)
    else:
        base_conf = (avg_score * 0.55 + path_coverage * 0.3 + 0.15)

    confidence = base_conf * intent_weight

    if safety_passed is False:
        confidence = min(confidence, 0.65)

    return round(min(max(confidence, 0.0), 1.0), 4)
