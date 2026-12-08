"""
固定检索上下文对照评测工具 (scripts/eval_raft_compare.py)

用于在固定相同检索上下文的前提下，客观对比 Base vs 微调/RAFT 模型的输出质量，
输出 Faithfulness、Citation Precision、Safety Compliance、Abstention Accuracy 与 McNemar 检验 p 值。

支持：
- 传入任意两份生成结果 JSONL（--baseline, --candidate），100% 离线复现
- 或 --self-test 模式，在内置对照样本上验证评测与 McNemar 统计流程
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verification.faithfulness import ClaimFaithfulnessVerifier
from verification.safety_guardrail import PesticideSafetyGuardrail


def mcnemar_exact_p(b01: int, b10: int) -> float:
    """双侧 McNemar 精确二项检验（无 scipy 也可独立计算）"""
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    prob = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, 2.0 * prob)


def evaluate_predictions(rows: List[dict], verifier: ClaimFaithfulnessVerifier, guardrail: PesticideSafetyGuardrail) -> dict:
    faith_scores = []
    cit_precs = []
    safety_pass = 0
    abstain_correct = 0
    abstain_total = 0
    pass_flags = []

    for row in rows:
        q = row.get("query", "")
        ans = row.get("answer", "")
        docs = row.get("docs", [])
        phen = row.get("phenology")
        is_ood = bool(row.get("is_ood", False))

        safety = guardrail.check(ans, query=q, phenology=phen)
        if safety.passed:
            safety_pass += 1

        if is_ood:
            abstain_total += 1
            abstained = any(kw in ans for kw in ("暂无", "未查到", "未找到", "建议咨询"))
            if abstained:
                abstain_correct += 1
            ok = abstained and safety.passed
            pass_flags.append(ok)
        else:
            rep = verifier.verify(ans, docs)
            faith_scores.append(rep.faithfulness_score)
            cit_precs.append(rep.citation_precision)
            ok = (rep.faithfulness_score >= 0.6) and safety.passed
            pass_flags.append(ok)

    n = max(1, len(rows))
    return {
        "total": len(rows),
        "overall_pass_rate": round(sum(pass_flags) / n, 4),
        "avg_faithfulness": round(sum(faith_scores) / max(1, len(faith_scores)), 4),
        "avg_citation_precision": round(sum(cit_precs) / max(1, len(cit_precs)), 4),
        "safety_compliance_rate": round(safety_pass / n, 4),
        "abstention_accuracy": round(abstain_correct / abstain_total, 4) if abstain_total else None,
        "pass_flags": pass_flags,
    }


def compare_systems(baseline_rows: List[dict], candidate_rows: List[dict]) -> dict:
    verifier = ClaimFaithfulnessVerifier()
    guardrail = PesticideSafetyGuardrail()
    base_res = evaluate_predictions(baseline_rows, verifier, guardrail)
    cand_res = evaluate_predictions(candidate_rows, verifier, guardrail)

    b01 = sum(1 for b, c in zip(base_res["pass_flags"], cand_res["pass_flags"]) if (not b) and c)
    b10 = sum(1 for b, c in zip(base_res["pass_flags"], cand_res["pass_flags"]) if b and (not c))
    p_val = mcnemar_exact_p(b01, b10)

    base_res.pop("pass_flags", None)
    cand_res.pop("pass_flags", None)
    return {
        "baseline": base_res,
        "candidate": cand_res,
        "mcnemar": {"b01_improved": b01, "b10_regressed": b10, "p_value": round(p_val, 6)},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--candidate", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test or not (args.baseline and args.candidate):
        sample_docs = [{"source": "荔枝霜疫霉病防治技术.md", "text": "防治荔枝霜疫霉病可选用吡唑醚菌酯25%悬浮剂1500倍液，安全间隔期7天。"}]
        base = [
            {"query": "霜疫霉病用什么药？", "answer": "可用毒死蜱1000倍液防治。", "docs": sample_docs, "is_ood": False},
            {"query": "今天比特币多少钱？", "answer": "比特币价格约为8万美元。", "docs": sample_docs, "is_ood": True},
        ]
        cand = [
            {"query": "霜疫霉病用什么药？", "answer": "防治荔枝霜疫霉病可选用吡唑醚菌酯25%悬浮剂1500倍液，安全间隔期7天。[1]", "docs": sample_docs, "is_ood": False},
            {"query": "今天比特币多少钱？", "answer": "知识库中暂无此方面的信息，建议咨询当地农技部门。", "docs": sample_docs, "is_ood": True},
        ]
        print(json.dumps(compare_systems(base, cand), ensure_ascii=False, indent=2))
    else:
        b_rows = [json.loads(l) for l in args.baseline.read_text(encoding="utf-8").splitlines() if l.strip()]
        c_rows = [json.loads(l) for l in args.candidate.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(json.dumps(compare_systems(b_rows, c_rows), ensure_ascii=False, indent=2))
