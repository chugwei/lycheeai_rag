"""
Corrective RAG (CRAG) 检索质量门控与拒答控制器

三态决策：
- correct   : 检索置信度充足，正常进入生成阶段
- ambiguous : 证据偏弱，触发一次去过滤+扩展重检（Corrective Re-retrieval）
- abstain   : 重检后仍无可靠依据或属于明显越界问题，直接安全拒答，避免大模型幻觉编造
"""
from dataclasses import dataclass
from typing import List, Optional

from config.settings import get_config


@dataclass
class CRAGDecision:
    action: str  # "correct" | "ambiguous" | "abstain"
    top1_score: float
    top3_avg: float
    reason: str


class CRAGController:
    """CRAG 检索证据门控器"""

    IN_DOMAIN_HINTS = (
        "荔枝", "果园", "果树", "果实", "花穗", "秋梢", "幼果", "坐果", "裂果",
        "霜疫", "炭疽", "酸腐", "溃疡", "煤烟", "蒂蛀虫", "蝽", "蓟马", "红蜘蛛",
        "瘿螨", "介壳虫", "天牛", "白蚁", "桂味", "糯米糍", "妃子笑", "白糖罂",
        "黑叶", "怀枝", "仙进奉", "挂绿", "物候", "授粉", "保花", "保果", "疏果",
        "环割", "施肥", "农药", "杀菌", "杀虫", "间隔期", "保鲜", "速冻", "荔枝酒",
        "缺氮", "缺磷", "缺钾", "缺钙", "缺镁", "缺铁", "缺硼", "缺锌", "lychee", "litchi",
    )

    OUT_OF_DOMAIN_HINTS = (
        "比特币", "股票", "房价", "基金", "NBA", "足球", "世界杯", "双色球",
        "Python", "Java", "C++", "红烧肉", "火锅", "苹果手机", "iPhone",
        "天气预报", "火车票", "高考", "考研", "水稻", "玉米", "小麦", "草莓",
        "番茄", "西瓜", "柑橘溃疡", "水稻稻瘟",
    )

    ABSTAIN_ANSWER = (
        "知识库中暂无与您当前问题直接相关的荔枝种植专业资料，为避免提供不准确的农技或用药建议，"
        "系统未强行生成答案。建议补充具体荔枝品种、症状部位或物候期，或咨询当地农技推广部门。"
    )

    def __init__(
        self,
        correct_threshold: float = None,
        abstain_threshold: float = None,
    ):
        self.correct_threshold = float(
            correct_threshold if correct_threshold is not None
            else get_config("verification.crag_correct_threshold", 0.45)
        )
        self.abstain_threshold = float(
            abstain_threshold if abstain_threshold is not None
            else get_config("verification.crag_abstain_threshold", 0.22)
        )

    @classmethod
    def has_domain_signal(
        cls,
        query: str,
        entities: Optional[List[dict]] = None,
        has_domain_terms: bool = False,
        has_image: bool = False,
    ) -> bool:
        if has_image or has_domain_terms or (entities and len(entities) > 0):
            return True
        q_lower = (query or "").lower()
        return any(kw in q_lower for kw in cls.IN_DOMAIN_HINTS)

    @classmethod
    def is_explicit_ood(cls, query: str) -> bool:
        q = query or ""
        has_ood = any(kw.lower() in q.lower() for kw in cls.OUT_OF_DOMAIN_HINTS)
        has_lychee = any(kw in q.lower() for kw in ("荔枝", "lychee", "litchi", "桂味", "糯米糍", "妃子笑"))
        return has_ood and not has_lychee

    def evaluate_retrieval(
        self,
        query: str,
        docs: List[dict],
        entities: Optional[List[dict]] = None,
        has_domain_terms: bool = False,
        has_image: bool = False,
        already_retried: bool = False,
    ) -> CRAGDecision:
        """评估当前检索结果质量并给出 correct / ambiguous / abstain 决策"""
        if self.is_explicit_ood(query):
            return CRAGDecision(
                action="abstain",
                top1_score=0.0,
                top3_avg=0.0,
                reason="问题明显属于荔枝种植垂直领域之外（越界拒答）",
            )

        if not docs:
            if not already_retried:
                return CRAGDecision(
                    action="ambiguous",
                    top1_score=0.0,
                    top3_avg=0.0,
                    reason="初始检索为空，触发去过滤重检",
                )
            return CRAGDecision(
                action="abstain",
                top1_score=0.0,
                top3_avg=0.0,
                reason="重检后仍无相关文档，安全拒答",
            )

        scores = [float(d.get("rerank_score", d.get("rrf_score", 0.0))) for d in docs]
        top1 = max(scores)
        top3 = sorted(scores, reverse=True)[:3]
        top3_avg = sum(top3) / len(top3)

        in_domain = self.has_domain_signal(
            query, entities=entities, has_domain_terms=has_domain_terms, has_image=has_image
        )
        has_kg_hit = any("kg" in (d.get("retrieval_paths") or []) for d in docs[:3])

        # 无领域信号且精排分偏低 → 判定越界或无关
        if not in_domain and top1 < 0.35:
            return CRAGDecision(
                action="abstain",
                top1_score=round(top1, 4),
                top3_avg=round(top3_avg, 4),
                reason=f"查询缺乏荔枝领域语义且最高分仅 {top1:.3f} < 0.35，判定域外拒答",
            )

        if top1 >= self.correct_threshold or (has_kg_hit and top1 >= self.abstain_threshold and in_domain):
            return CRAGDecision(
                action="correct",
                top1_score=round(top1, 4),
                top3_avg=round(top3_avg, 4),
                reason=f"证据充足 (top1={top1:.3f}, top3_avg={top3_avg:.3f})",
            )

        if not already_retried and top1 >= self.abstain_threshold * 0.6:
            return CRAGDecision(
                action="ambiguous",
                top1_score=round(top1, 4),
                top3_avg=round(top3_avg, 4),
                reason=f"初始证据偏弱 (top1={top1:.3f})，触发去过滤重检",
            )

        if top1 < self.abstain_threshold and not has_kg_hit:
            return CRAGDecision(
                action="abstain",
                top1_score=round(top1, 4),
                top3_avg=round(top3_avg, 4),
                reason=f"重检后证据仍不足 (top1={top1:.3f} < {self.abstain_threshold})",
            )

        return CRAGDecision(
            action="correct",
            top1_score=round(top1, 4),
            top3_avg=round(top3_avg, 4),
            reason=f"重检后保留可用证据 (top1={top1:.3f})",
        )
