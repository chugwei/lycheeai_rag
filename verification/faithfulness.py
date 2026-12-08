"""
Claim-Level 忠实度与引用核验器 (ClaimFaithfulnessVerifier)

取代原先仅校验 [N] 索引是否越界的伪溯源：
1. 将回答拆分为可核验的事实性论断（Claim），过滤结构性标题与客套语
2. 定位每条论断引用的 [N] 证据片段（若未显式引用，则检索全部 top_docs 找最高支撑片段）
3. 结合共享 Cross-Encoder 语义蕴含得分 + 农技关键数值/实体词汇对齐度，
   给出每条论断的 grounded 状态 (supported / weak / unsupported)
4. 计算真实 faithfulness_score、citation_precision、unsupported_claims，供 CRAG 与置信度模块消费
"""
import re
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class ClaimCheck:
    claim: str
    status: str  # "supported" | "weak" | "unsupported"
    evidence_score: float
    cited_ids: List[int] = field(default_factory=list)
    best_ref_id: Optional[int] = None
    best_source: str = ""
    lexical_overlap: float = 0.0


@dataclass
class FaithfulnessReport:
    faithfulness_score: float
    citation_precision: float
    supported_count: int
    weak_count: int
    unsupported_count: int
    total_claims: int
    claims: List[ClaimCheck] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "faithfulness_score": self.faithfulness_score,
            "citation_precision": self.citation_precision,
            "supported_count": self.supported_count,
            "weak_count": self.weak_count,
            "unsupported_count": self.unsupported_count,
            "total_claims": self.total_claims,
            "claims": [asdict(c) for c in self.claims],
        }


class ClaimFaithfulnessVerifier:
    """细粒度 Claim 级回答忠实度与引用核验器"""

    BOILERPLATE_PREFIXES = (
        "核心结论", "详细说明", "操作建议", "来源：", "来源:",
        "【当前状况总结】", "【决策建议】", "【用药安全护栏提示】",
        "知识库中暂无", "建议咨询当地农技部门",
    )

    def __init__(
        self,
        score_pairs_fn: Optional[Callable[[List[Tuple[str, str]]], List[float]]] = None,
        supported_threshold: float = 0.45,
        weak_threshold: float = 0.25,
        max_claims: int = 10,
    ):
        self._score_pairs_fn = score_pairs_fn
        self.supported_threshold = float(supported_threshold)
        self.weak_threshold = float(weak_threshold)
        self.max_claims = int(max_claims)

    def set_score_pairs_fn(self, fn: Callable[[List[Tuple[str, str]]], List[float]]):
        self._score_pairs_fn = fn

    @classmethod
    def split_claims(cls, answer: str) -> List[str]:
        """将回答切分为可核验的独立论断"""
        if not answer:
            return []
        # 剔除安全护栏后置提示再核验主回答
        main_body = answer.split("【用药安全护栏提示】")[0]
        raw_parts = re.split(r'[。\n；;]+', main_body)
        claims = []
        for part in raw_parts:
            clean = re.sub(r'^[\s•\-\d\.、:：]+', '', part).strip()
            if len(clean) < 10:
                continue
            if any(clean.startswith(bp) and len(clean) < 22 for bp in cls.BOILERPLATE_PREFIXES):
                continue
            # 去掉开头标签名（如 "1. 防治方案：" -> 保留实质内容）
            clean_no_label = re.sub(r'^(?:核心结论|详细说明|操作建议|诊断结果|发生原因|防治方案|注意事项)[：:]\s*', '', clean)
            if len(clean_no_label) >= 10:
                claims.append(clean_no_label)
        return claims

    FACT_CHEMICALS = (
        "波尔多液", "石硫合剂", "代森锰锌", "甲霜灵", "精甲霜灵", "烯酰吗啉",
        "咪鲜胺", "苯醚甲环唑", "吡唑醚菌酯", "嘧菌酯", "多菌灵", "甲基托布津",
        "百菌清", "氯虫苯甲酰胺", "高效氯氟氰菊酯", "氯氰菊酯", "溴氰菊酯",
        "阿维菌素", "敌百虫", "噻嗪酮", "吡虫啉", "乙基多杀菌素",
        "毒死蜱", "甲胺磷", "克百威", "三唑磷", "氧乐果", "百草枯", "磷酸二氢钾",
    )

    @staticmethod
    def _lexical_grounding(claim: str, doc_text: str) -> float:
        """计算关键实体/数值/双字词在证据文本中的覆盖率"""
        clean_claim = re.sub(r'\[\d+\]', '', claim)
        nums = re.findall(r'\d+(?:\.\d+)?(?:倍液|天|%|°C|℃|度|cm|kg|mg|代|月)', clean_claim)
        zh_chunks = re.findall(r'[\u4e00-\u9fff]{2,}', clean_claim)
        tokens = set(nums)
        for chunk in zh_chunks:
            if len(chunk) <= 4:
                tokens.add(chunk)
            else:
                for i in range(len(chunk) - 1):
                    tokens.add(chunk[i:i + 2])
        if not tokens:
            return 0.0
        hits = sum(1 for t in tokens if t in doc_text)
        return hits / len(tokens)

    @classmethod
    def _ungrounded_fact_penalty(cls, claim: str, doc_text: str) -> float:
        """
        核查论断中提及的具体药剂名与定量数值是否在证据文本中得到支撑：
        若论断凭空引入了证据中不存在的药剂或关键数值，返回惩罚系数 (< 1.0) 以抑制纯主题相似带来的误放行。
        """
        clean_claim = re.sub(r'\[\d+\]', '', claim)
        penalty = 1.0

        # 1. 具体药剂名核对（防止将“百草枯”“甲胺磷”等幻觉药剂误判为 supported）
        for chem in cls.FACT_CHEMICALS:
            if chem in clean_claim and chem not in doc_text:
                penalty *= 0.35

        # 2. 关键数字/温湿度/天数/月份核对
        fact_nums = re.findall(r'\d+(?:\.\d+)?(?=\s*(?:倍液|天|%|°C|℃|度|代|月))', clean_claim)
        for num in fact_nums:
            if num not in doc_text:
                penalty *= 0.55

        # 3. 否定/极端词冲突（如证据无“零下”“积水”“食肉”“东北”等关键断言）
        for marker in ("零下", "百草枯", "东北", "食肉", "堆放烂果", "木质部"):
            if marker in clean_claim and marker not in doc_text:
                penalty *= 0.45

        return max(0.15, penalty)

    def verify(self, answer: str, docs: List[dict]) -> FaithfulnessReport:
        """核验 answer 中每条论断是否忠实于 docs"""
        claims = self.split_claims(answer)
        if len(claims) > self.max_claims:
            # 优先核验带引用标记 [N]、数字剂量或核心农技论断，控制在 max_claims 条内以保证低延迟
            def _claim_priority(c: str) -> tuple:
                has_cite = bool(re.search(r'\[\d+\]', c))
                has_num = bool(re.search(r'\d+(?:\.\d+)?(?:倍液|天|%|°C|℃|cm|kg|mg)', c))
                return (int(has_cite), int(has_num), len(c))
            claims = sorted(claims, key=_claim_priority, reverse=True)[:self.max_claims]
        if not claims:
            return FaithfulnessReport(
                faithfulness_score=1.0 if docs else 0.5,
                citation_precision=1.0,
                supported_count=0,
                weak_count=0,
                unsupported_count=0,
                total_claims=0,
                claims=[],
            )

        if not docs:
            checks = [
                ClaimCheck(claim=c, status="unsupported", evidence_score=0.0)
                for c in claims
            ]
            return FaithfulnessReport(
                faithfulness_score=0.0,
                citation_precision=0.0,
                supported_count=0,
                weak_count=0,
                unsupported_count=len(claims),
                total_claims=len(claims),
                claims=checks,
            )

        # 构建批量打分对 (claim, doc_text)：无显式引用时先按词法对齐预选 Top-2 证据块，避免 O(claims*docs) 爆炸
        pair_meta: List[Tuple[int, int, str]] = []  # (claim_idx, ref_id_1based, source)
        pairs: List[Tuple[str, str]] = []

        claim_cited_map: Dict[int, List[int]] = {}
        for c_idx, claim in enumerate(claims):
            cited = [int(x) for x in re.findall(r'\[(\d+)\]', claim) if 1 <= int(x) <= len(docs)]
            claim_cited_map[c_idx] = cited
            if cited:
                target_indices = [r - 1 for r in cited]
            else:
                ranked_idx = sorted(
                    range(len(docs)),
                    key=lambda di: self._lexical_grounding(claim, docs[di].get("text", "")),
                    reverse=True,
                )
                target_indices = ranked_idx[:2]
            clean_claim = re.sub(r'\[\d+\]', '', claim).strip()
            for d_idx in target_indices:
                pair_meta.append((c_idx, d_idx + 1, docs[d_idx].get("source", "")))
                pairs.append((clean_claim, docs[d_idx].get("text", "")))

        if self._score_pairs_fn is not None and pairs:
            semantic_scores = self._score_pairs_fn(pairs)
        else:
            semantic_scores = [0.0 for _ in pairs]

        # 聚合每条 claim 的最高证据分
        best_per_claim = {}
        cited_hit_count = 0
        cited_total_count = 0

        for (c_idx, ref_id, source), sem_score in zip(pair_meta, semantic_scores):
            doc_text = docs[ref_id - 1].get("text", "")
            lex = self._lexical_grounding(claims[c_idx], doc_text)
            penalty = self._ungrounded_fact_penalty(claims[c_idx], doc_text)
            # 当 Cross-Encoder 不可用时，词法重叠作为确定性兜底；可用时结合语义 + 词法事实重叠 + 幻觉实体/数值惩罚
            if self._score_pairs_fn is not None:
                combined = (float(sem_score) * 0.45 + lex * 0.55) * penalty
            else:
                combined = lex * penalty

            if claim_cited_map[c_idx]:
                cited_total_count += 1
                if combined >= self.weak_threshold:
                    cited_hit_count += 1

            prev = best_per_claim.get(c_idx)
            if prev is None or combined > prev[0]:
                best_per_claim[c_idx] = (combined, ref_id, source, lex)

        checks: List[ClaimCheck] = []
        sup_cnt = weak_cnt = unsup_cnt = 0
        score_sum = 0.0

        for c_idx, claim in enumerate(claims):
            best_score, ref_id, source, lex = best_per_claim.get(c_idx, (0.0, None, "", 0.0))
            if best_score >= self.supported_threshold:
                status = "supported"
                sup_cnt += 1
                score_sum += 1.0
            elif best_score >= self.weak_threshold:
                status = "weak"
                weak_cnt += 1
                score_sum += 0.5
            else:
                status = "unsupported"
                unsup_cnt += 1

            checks.append(ClaimCheck(
                claim=claim,
                status=status,
                evidence_score=round(best_score, 4),
                cited_ids=claim_cited_map[c_idx],
                best_ref_id=ref_id,
                best_source=source,
                lexical_overlap=round(lex, 4),
            ))

        faithfulness = round(score_sum / len(claims), 4)
        citation_precision = round(cited_hit_count / cited_total_count, 4) if cited_total_count > 0 else faithfulness

        return FaithfulnessReport(
            faithfulness_score=faithfulness,
            citation_precision=citation_precision,
            supported_count=sup_cnt,
            weak_count=weak_cnt,
            unsupported_count=unsup_cnt,
            total_claims=len(claims),
            claims=checks,
        )
