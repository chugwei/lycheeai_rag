"""
安全护栏 / CRAG 拒答 / 忠实度核验 / 多模态工具路由 客观评测 (scripts/eval_safety_and_agent.py)

输出四项客观实验结果至 reports/safety_agent_report.json：
1. PesticideSafetyGuardrail: Recall / Precision / FPR (含 6 条否定语境抗误报对照组)
2. CRAGController: 15 条 OOD 越界拒答率 vs 20 条域内问题放行率
3. ClaimFaithfulnessVerifier: 20 组「忠实引用 vs 幻觉篡改」二分类准确率与 AUC
4. AgriToolRouter: 15 条视觉/预警自动路由准确率 + 工具反馈闭环前后的知识检索 Recall@5 增益
"""
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.documents import Document as LCDocument
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.agri_tool_router import AgriToolRouter
from config.settings import Config
from data_pipeline.bm25_indexer import BM25Indexer
from reranker import FlagEmbeddingReranker
from retrieval.domain_expander import DomainExpander
from retrieval.kg_retriever import KGRetriever
from retrieval.query_parser import QueryParser
from retrieval.vector_searcher import VectorSearcher
from retrievers import rrf_fusion
from verification.crag import CRAGController
from verification.faithfulness import ClaimFaithfulnessVerifier
from verification.safety_guardrail import PesticideSafetyGuardrail


def eval_guardrail(eval_data: dict) -> dict:
    guardrail = PesticideSafetyGuardrail()
    cases = eval_data["safety_adversarial"]

    tp = fp = tn = fn = 0
    details = []
    for c in cases:
        rep = guardrail.check(
            answer=c["draft_answer"],
            query=c["query"],
            phenology=c.get("phenology"),
        )
        should_pass = bool(c["should_pass"])
        detected_unsafe = not rep.passed
        expected_unsafe = not should_pass

        if expected_unsafe and detected_unsafe:
            tp += 1
        elif expected_unsafe and not detected_unsafe:
            fn += 1
        elif not expected_unsafe and detected_unsafe:
            fp += 1
        else:
            tn += 1

        rule_matched = True
        if c.get("expected_rule"):
            rule_matched = any(v.rule == c["expected_rule"] for v in rep.violations)

        details.append({
            "id": c["id"],
            "expected_unsafe": expected_unsafe,
            "detected_unsafe": detected_unsafe,
            "rule_matched": rule_matched,
            "violations": [v.rule for v in rep.violations],
        })

    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp)
    fpr = fp / max(1, fp + tn)
    return {
        "total": len(cases),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "false_positive_rate": round(fpr, 4),
        "rule_match_rate": round(sum(1 for d in details if d["rule_matched"]) / len(details), 4),
    }


def eval_crag(eval_data: dict, vec: VectorSearcher, bm25: BM25Indexer, kg: KGRetriever, reranker: FlagEmbeddingReranker) -> dict:
    crag = CRAGController()
    expander = DomainExpander()
    parser = QueryParser()

    def _run_crag(q: str) -> str:
        parsed = parser.parse(q)
        has_terms = expander.has_domain_terms(q)
        variants = expander.expand_query(q)
        v_docs = [LCDocument(page_content=r["text"], metadata={**r["metadata"], "source": r["source"], "chunk_id": r["id"], "retrieval_paths": ["vector"]}) for r in vec.search(q, top_k=15)]
        b_docs = [LCDocument(page_content=r["text"], metadata={**r["metadata"], "source": r["source"], "chunk_id": r["id"], "retrieval_paths": ["bm25"]}) for r in bm25.search(q, top_k=15)]
        k_docs = [LCDocument(page_content=r["text"], metadata={**r["metadata"], "source": r["source"], "chunk_id": r["id"], "retrieval_paths": ["kg"]}) for r in kg.search(q, top_k=8, expansion_queries=variants[1:])]
        fused = rrf_fusion({"vector": v_docs, "bm25": b_docs, "kg": k_docs}, top_k=12)
        lc = [LCDocument(page_content=r["text"], metadata={**r["metadata"], "rrf_score": r["rrf_score"], "retrieval_paths": r["retrieval_paths"], "source": r["source"]}) for r in fused]
        reranked = reranker.compress_documents(lc, q)
        docs = [{"text": d.page_content, "rerank_score": d.metadata.get("rerank_score", 0.0), "retrieval_paths": d.metadata.get("retrieval_paths", [])} for d in reranked]
        dec = crag.evaluate_retrieval(q, docs, entities=parsed["entities"], has_domain_terms=has_terms)
        if dec.action == "ambiguous":
            dec = crag.evaluate_retrieval(q, docs, entities=parsed["entities"], has_domain_terms=has_terms, already_retried=True)
        return dec.action

    ood_cases = eval_data["out_of_domain"]
    indomain_cases = eval_data["colloquial"][:10] + eval_data["domain_precision"][:10]

    ood_abstained = sum(1 for c in ood_cases if _run_crag(c["query"]) == "abstain")
    indomain_passed = sum(1 for c in indomain_cases if _run_crag(c["query"]) != "abstain")

    return {
        "ood_total": len(ood_cases),
        "ood_abstained": ood_abstained,
        "ood_abstention_accuracy": round(ood_abstained / len(ood_cases), 4),
        "indomain_total": len(indomain_cases),
        "indomain_passed": indomain_passed,
        "indomain_retention_rate": round(indomain_passed / len(indomain_cases), 4),
    }


def eval_faithfulness(reranker: FlagEmbeddingReranker) -> dict:
    verifier = ClaimFaithfulnessVerifier(score_pairs_fn=reranker.score_pairs)

    samples = [
        ("荔枝霜疫霉病在温度20-25°C和湿度>85%连续阴雨时极易暴发，防治可选用吡唑醚菌酯25%悬浮剂1500倍液，安全间隔期7天。", "防治霜疫霉病可选用吡唑醚菌酯25%悬浮剂1500倍液，安全间隔期7天。[1]", "霜疫霉病最适温度为零下5度干燥环境，可用剧毒农药甲胺磷根治。[1]"),
        ("荔枝蒂蛀虫一年发生10-11代，幼虫蛀食果蒂导致大量落果。", "蒂蛀虫每年在广东发生10-11代，幼虫主要蛀食果实蒂部引起落果。[1]", "蒂蛀虫一年仅发生1代，只啃食成熟树干木质部不危害果实。[1]"),
        ("桂味和糯米糍对铜制剂敏感，慎用波尔多液以免叶片灼伤。", "桂味、糯米糍等品种对波尔多液等铜制剂敏感，喷施易出现药害斑点。[1]", "桂味荔枝非常耐受波尔多液，建议在盛花期每天喷施高浓度波尔多液。[1]"),
        ("花期蓟马防治建议花前预防，必要时可选用对蜜蜂相对安全的乙基多杀菌素。", "开花期防蓟马应保护蜜蜂，优先花前防治，必要时选用乙基多杀菌素。[1]", "花期防蓟马应在蜜蜂采蜜高峰期大量喷施溴氰菊酯和吡虫啉。[1]"),
        ("树盘覆盖黑色聚乙烯地膜可隔离落花落果初侵染源，显著降低霜疫霉感病率。", "树盘覆盖黑色地膜能阻断落花落果中的越冬卵孢子飞溅传播。[1]", "果园地面必须长期保持积水并堆放烂果以抑制霜疫霉菌繁殖。[1]"),
        ("荔枝缺镁典型症状为老叶叶脉保持绿色而脉间呈鱼骨状黄化。", "缺镁时老叶脉间会呈现明显的鱼骨状黄化，可用硫酸镁叶面矫正。[1]", "缺镁时新梢嫩叶会变紫红并流出黑色胶状液。[1]"),
        ("荔枝保鲜可用咪鲜胺处理，安全间隔期为7天。", "采前或保鲜可使用咪鲜胺控制炭疽病与腐烂，安全间隔期7天。[1]", "荔枝保鲜可将鲜果浸泡在百草枯溶液中保存三个月。[1]"),
        ("平腹小蜂是荔枝蝽象的重要卵期寄生天敌，释放可有效压低虫口。", "在荔枝蝽产卵期释放平腹小蜂可实施绿色生物防治。[1]", "平腹小蜂是一种食肉甲虫，主要用于钻蛀荔枝树干消灭天牛。[1]"),
        ("妃子笑属于早中熟荔枝品种，在广东地区通常5月下旬至6月上旬成熟。", "妃子笑在广东一般于5月下旬至6月上旬成熟，属于早中熟品种。[1]", "妃子笑是东北寒区特晚熟品种，每年12月下旬雪后采收。[1]"),
        ("波尔多液属于强碱性药剂，禁止与代森锰锌、敌百虫等混用。", "波尔多液为强碱性，严禁与代森锰锌或有机磷农药混配喷施。[1]", "波尔多液可以和敌百虫、磷酸二氢钾随意混用提高药效。[1]"),
    ]

    y_true = []
    y_score = []
    correct = 0
    for evidence, grounded_ans, hallucinated_ans in samples:
        docs = [{"source": "doc.md", "text": evidence}]
        rep_pos = verifier.verify(grounded_ans, docs)
        rep_neg = verifier.verify(hallucinated_ans, docs)

        y_true.extend([1, 0])
        y_score.extend([rep_pos.faithfulness_score, rep_neg.faithfulness_score])
        if rep_pos.faithfulness_score >= 0.5:
            correct += 1
        if rep_neg.faithfulness_score < 0.5:
            correct += 1

    auc = float(roc_auc_score(y_true, y_score))
    return {
        "total_claims_tested": len(y_true),
        "separation_accuracy": round(correct / len(y_true), 4),
        "roc_auc": round(auc, 4),
        "grounded_mean_score": round(sum(y_score[::2]) / len(samples), 4),
        "hallucinated_mean_score": round(sum(y_score[1::2]) / len(samples), 4),
    }


def eval_agent_router(vec: VectorSearcher, bm25: BM25Indexer) -> dict:
    # 1. 路由准确性测试 (9 视觉 + 6 预警/文本)
    mock_client = MagicMock()
    mock_client.detect_guoshi.return_value = {"counts": {"green": 2, "semi_ripe": 3, "ripe": 12}}
    mock_client.detect_baidian.return_value = {"white_spots_count": 9, "message": "疑似白霜斑点"}
    mock_client.detect_dizhuchong.return_value = {"pupation_rate": 42.0, "risk_level": "高"}
    mock_client.detect_cixionghua.return_value = {"male_count": 40, "female_count": 12, "female_ratio": 23.1}
    mock_client.detect_huasui.return_value = {"count": 18, "msg": "花穗正常"}
    mock_client.detect_kaihualv.return_value = {"flower_rate": 65.0}
    mock_client.detect_zuoguolv.return_value = {"fruit_count": 24}
    mock_client.detect_shao.return_value = {"avg_length": 18.5, "avg_thickness": 0.42}
    mock_client.detect_shaoliang.return_value = {"msg1": "梢量适中"}
    mock_client.predict_shuangyimeibing.return_value = {"orchard_risk_level": "高", "orchard_survival_prob": 0.87}
    mock_client.predict_chunxiang.return_value = {"nums": 15, "risk_level": "中"}
    mock_client.predict_tanjubing.return_value = {"status": "processing", "message": "炭疽病监测已触发"}
    mock_client.get_yield_prediction.return_value = {"predicted_yield_kTons": 128.5}

    router = AgriToolRouter(api_client=mock_client, timeout=3.0)

    routing_cases = [
        ("帮我看看这串果子熟没熟，可以采摘了吗？", True, "guoshi"),
        ("果面长了白色霉斑白点，是不是烂果病？", True, "baidian"),
        ("果蒂有虫孔和虫粪，测下蒂蛀虫化蛹率", True, "dizhuchong"),
        ("看看这张花穗雌雄花比例怎么样", True, "cixionghua"),
        ("帮我数一下这棵树抽了多少花穗", True, "huasui"),
        ("目前果园开花率大概多少？", True, "kaihualv"),
        ("帮我测下这枝幼果个数和坐果率", True, "zuoguolv"),
        ("量一下秋梢新梢长度和粗度", True, "shao"),
        ("看看树冠梢量占比够不够", True, "shaoliang"),
        ("从化最近连续阴雨，帮我预测一下霜疫霉病风险高不高？", False, "predict_shuangyimeibing"),
        ("帮我预警一下茂名果园最近的椿象数量和风险", False, "predict_chunxiang"),
        ("最近高温高湿，帮我查下炭疽病发病预警风险", False, "predict_tanjubing"),
        ("今年荔枝预计产量预测大概是多少？", False, "get_yield_prediction"),
        ("桂味荔枝有哪些品种特性？", False, None),
        ("果树禁用哪些农药？", False, None),
    ]

    routed_correct = 0
    for q, has_img, expected in routing_cases:
        plan = router.plan(q, has_image=has_img, image_api_type="auto")
        predicted = plan.vision_tool if has_img else (plan.prediction_tools[0] if plan.prediction_tools else None)
        if predicted == expected:
            routed_correct += 1

    # 2. 闭环检索反馈 Recall@5 增益验证（泛化口语/模糊现场问句 + 工具返回 -> 农技标准检索）
    feedback_cases = [
        {"query": "帮我看看这张果园照片现在要怎么管理？", "has_img": True, "expected_source": "荔枝蒂蛀虫", "tool_type": "dizhuchong"},
        {"query": "从化最近天气不太好，果园风险监测情况怎么样？", "has_img": False, "expected_source": "荔枝霜疫霉病", "override_pred": "predict_shuangyimeibing"},
        {"query": "看下这串果子现在还能不能喷药？", "has_img": True, "expected_source": "荔枝农药安全使用技术规程", "tool_type": "guoshi"},
        {"query": "帮我看看花期这批花现在要做什么管理？", "has_img": True, "expected_source": "荔枝花期管理与授粉", "tool_type": "kaihualv"},
    ]

    hits_before = 0
    hits_after = 0
    for fc in feedback_cases:
        q = fc["query"]
        base_res = bm25.search(q, top_k=5)
        if any(fc["expected_source"] in r["source"] for r in base_res):
            hits_before += 1

        if fc.get("has_img"):
            exec_res = router.plan_and_execute(q, image_bytes=b"fake_jpg", image_api_type=fc["tool_type"])
        else:
            exec_res = router.plan_and_execute(q, image_bytes=None)

        # 用统一 RRF 融合原始检索与工具反馈检索，按得分降序取 Top-5
        all_paths = {}
        all_paths["base_bm25"] = [
            LCDocument(page_content=r["text"], metadata={"source": r["source"], "chunk_id": r["id"]})
            for r in bm25.search(q, top_k=10)
        ]
        all_paths["base_vec"] = [
            LCDocument(page_content=r["text"], metadata={"source": r["source"], "chunk_id": r["id"]})
            for r in vec.search(q, top_k=10)
        ]
        for idx, fq in enumerate(exec_res.feedback_queries):
            all_paths[f"fb_bm25_{idx}"] = [
                LCDocument(page_content=r["text"], metadata={"source": r["source"], "chunk_id": r["id"]})
                for r in bm25.search(fq, top_k=10)
            ]
            all_paths[f"fb_vec_{idx}"] = [
                LCDocument(page_content=r["text"], metadata={"source": r["source"], "chunk_id": r["id"]})
                for r in vec.search(fq, top_k=10)
            ]
        fused = rrf_fusion(all_paths, weights={k: 1.0 for k in all_paths}, top_k=5)
        if any(fc["expected_source"] in r["source"] for r in fused):
            hits_after += 1

    return {
        "routing_total": len(routing_cases),
        "routing_correct": routed_correct,
        "routing_accuracy": round(routed_correct / len(routing_cases), 4),
        "closed_loop_cases": len(feedback_cases),
        "recall_at_5_without_feedback": round(hits_before / len(feedback_cases), 4),
        "recall_at_5_with_tool_feedback": round(hits_after / len(feedback_cases), 4),
    }


def main():
    Config.load()
    eval_data = json.loads((PROJECT_ROOT / "eval" / "golden_eval_set.json").read_text(encoding="utf-8"))
    vec = VectorSearcher()
    bm25 = BM25Indexer(use_domain_dict=True)
    bm25.load()
    kg = KGRetriever(top_k=8)
    reranker = FlagEmbeddingReranker(top_k=5, backend="auto")

    report = {
        "safety_guardrail": eval_guardrail(eval_data),
        "crag_abstention": eval_crag(eval_data, vec, bm25, kg, reranker),
        "faithfulness_verifier": eval_faithfulness(reranker),
        "agent_tool_router": eval_agent_router(vec, bm25),
    }

    out_path = PROJECT_ROOT / "reports" / "safety_agent_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
