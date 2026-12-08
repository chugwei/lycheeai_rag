"""
自适应复杂度分流路由器 (ExecutionModeRouter)

根据查询复杂度、是否带图、农情预警信号、用药安全敏感度以及越界特征，
在 Fast-Path RAG 与多步闭环自修正 Agent Loop 之间动态分流：
- fast_rag  : 明显域外（毫秒级拒答）、简单百科/单物候期管理、高频低成本问答
- agent_loop: 带图诊断、农情预警联动、施药/混配/安全间隔期敏感、多跳/症状排查
"""
from dataclasses import dataclass, field
from typing import Any, List, Optional

from verification.crag import CRAGController


@dataclass
class ExecutionModeDecision:
    mode: str  # "fast_rag" | "agent_loop"
    reason: str
    signals: List[str] = field(default_factory=list)


class ExecutionModeRouter:
    """Fast-Path RAG vs Agent Loop 自适应分流器"""

    PESTICIDE_SAFETY_KEYWORDS = (
        "打什么药", "用什么药", "喷什么药", "什么药", "推荐药", "用药", "施药",
        "打药", "喷药", "喷施", "杀菌剂", "杀虫剂", "药剂", "配方", "配比", "倍液",
        "混用", "混配", "复配", "禁用", "毒死蜱", "甲胺磷", "克百威", "三氯杀螨醇",
        "波尔多液", "石硫合剂", "代森锰锌", "吡唑醚菌酯", "烯酰吗啉", "咪鲜胺",
        "氯虫苯甲酰胺", "高效氯氟氰菊酯", "阿维菌素", "百菌清", "安全间隔期",
        "还有", "采摘", "采收", "摘果", "药害",
    )

    SYMPTOM_KEYWORDS = (
        "白毛", "白霜", "烂果", "黑斑", "褐斑", "虫孔", "虫屎", "虫粪",
        "卷叶", "毛毡", "焦枯", "裂果", "落果", "流水", "发黑", "枯萎",
        "煤烟", "霉层", "发霉", "长虫", "怎么回事", "什么病", "什么虫",
    )

    COMPOUND_CONNECTORS = (
        "以及", "同时", "顺便", "能不能混", "可不可以混", "还要注意", "怎么办才好",
    )

    def __init__(self, tool_router=None, crag_controller=None):
        self.tool_router = tool_router
        self.crag_controller = crag_controller or CRAGController()

    def decide(
        self,
        query: str,
        parsed: Any = None,
        has_image: bool = False,
        requested_mode: str = "auto",
    ) -> ExecutionModeDecision:
        """决定当前请求走 fast_rag 还是 agent_loop"""
        req = (requested_mode or "auto").strip().lower()
        if req in ("fast_rag", "agent_loop"):
            return ExecutionModeDecision(
                mode=req,
                reason=f"显式指定执行模式: {req}",
                signals=[f"explicit:{req}"],
            )

        q = query or ""
        if not has_image and self.crag_controller.is_explicit_ood(q):
            return ExecutionModeDecision(
                mode="fast_rag",
                reason="明显域外问题，走 Fast-Path 快速安全拒答以节省延迟与 Token",
                signals=["explicit_ood"],
            )

        signals: List[str] = []

        if has_image:
            signals.append("has_image")

        if self.tool_router is not None:
            plan = self.tool_router.plan(
                query=q,
                has_image=has_image,
                phenology=getattr(parsed, "phenology", None) if parsed else None,
            )
            if plan.prediction_tools:
                signals.append("forecast_needed")

        days_to_harvest = getattr(parsed, "days_to_harvest", None) if parsed else None
        if days_to_harvest is not None or any(kw in q for kw in self.PESTICIDE_SAFETY_KEYWORDS):
            # 区分纯定义类问题（如“什么是安全间隔期”）与具体采收/用药决策
            if not (days_to_harvest is None and "什么是" in q and "什么药" not in q and "混" not in q):
                signals.append("pesticide_safety_sensitive")

        intent = getattr(parsed, "intent", "") if parsed else ""
        entities = getattr(parsed, "entities", []) if parsed else []
        entity_types = {e.get("type") for e in entities if isinstance(e, dict) and e.get("type")}

        if intent in ("pest_diagnosis", "relation_reasoning"):
            signals.append(f"intent:{intent}")
        if any(kw in q for kw in self.SYMPTOM_KEYWORDS):
            signals.append("symptom_diagnosis")
        if len(entity_types) >= 2:
            signals.append("multi_entity_hop")
        if any(conn in q for conn in self.COMPOUND_CONNECTORS):
            signals.append("compound_query")

        if signals:
            return ExecutionModeDecision(
                mode="agent_loop",
                reason=f"命中复杂诊断/工具联动/安全校验信号: {', '.join(signals)}",
                signals=signals,
            )

        return ExecutionModeDecision(
            mode="fast_rag",
            reason="常规知识或单一物候期查询，走 Fast-Path RAG",
            signals=["simple_fact_or_agronomy"],
        )
