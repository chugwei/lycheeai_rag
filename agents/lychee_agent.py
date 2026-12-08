"""
LycheeAI 闭环诊断与安全自修正智能体循环 (LycheeAgentLoop)

核心机制：
1. 原生 OpenAI Function-Calling 工具循环（直接驱动阿里百炼 qwen3.8-flash 等兼容端点，避免重框架黑盒）；
2. 多模态感知与预警联动：有图先调视觉模型 -> 根据检测物候/病害结果动态追查 KG/RAG；
3. 循环内确定性安全自修正闸门 (Mandatory Pre-Delivery Safety Gate)：
   每次生成拟交付方案时，先过 PesticideSafetyGuardrail 5 维硬规则；
   一旦触发禁药/PHI 采前间隔期/花期毒蜂/敏感品种药害/酸碱混配禁忌，
   自动驳回并注入结构化违规原因，驱使 Agent 重检合规替代方案并重写，直到合规交付。
4. 预算与稳定性控制：max_steps 预算、规范化重复工具调用熔断、工具降级容错、结构化 Trace 追踪。
"""
import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

from loguru import logger

from agents.tool_registry import AgentSessionContext, LycheeToolRegistry
from config.settings import get_config
from post_processor import extract_citations


AGENT_SYSTEM_PROMPT = """你是“荔知君（LycheeAI）”，一名严谨、懂实战的荔枝种植与植物保护 AI 智能体。

请遵循以下多步工具协同与安全自修正规范：
1. **感知优先（先看图 / 先查预警）**：
   - 若用户本轮附带果园照片，先调用 `analyze_orchard_image` 获取检测指标与推断物候期，再结合指标调用 `search_agronomy_kb` 或 `query_lychee_kg` 查询对应处置规程。
   - 若涉及阴雨高湿、地区病虫害风险（霜疫霉/椿象/炭疽病）或产量预估，先调用 `check_agri_forecast`，即使预警接口离线降级，也要继续检索知识库给出可执行预防建议并客观说明预警状态。
2. **多跳推理与图谱+知识库互补**：
   - 遇到症状反推病虫害、品种（如桂味/糯米糍）敏感药害、花期/采前禁忌、禁药替代或酸碱混配疑问时，优先或同步调用 `query_lychee_kg` 与 `search_agronomy_kb`，必要时拆词分步检索。
3. **农资安全红线（强制校验与自修正）**：
   - 凡涉及推荐具体农药、稀释倍数、混配或采前/花期/特定品种施药方案，输出给果农前**必须调用 `verify_pesticide_safety`** 对你的拟定方案执行硬规则校验。
   - 若校验 `passed=false`，严禁保留违规药剂或违规混配！你必须立刻移除红线内容、调用 `search_agronomy_kb` 或 `query_lychee_kg` 查询合规替代方案（如短安全间隔期药剂、生物防治、农业物理防治），并再次验证通过后再输出。
   - 注意：切勿把参考资料中提及的“禁用农药（如毒死蜱）”当作推荐药剂；采收前窗口（如距采收不足7天或标注成熟期）严禁推荐长安全间隔期化学农药。
4. **证据溯源与拒答原则**：
   - 在陈述具体技术要点或用药建议时，保留证据编号 `[1]`、`[2]`（对应工具返回的 `ref_id`）。
   - 若检索结果显示问题明显越界（与荔枝种植无关）或缺乏可靠依据，诚实说明暂无相关依据，不要编造。
5. **输出格式与收敛纪律**：
   - 直接用清晰中文作答（以“核心结论：...”开头，配合要点式建议与注意事项），不要输出内部思考过程。
   - **禁止输出“准备校验/移除后重检/正在查询”等半途过渡独白**——要么继续调用工具，要么直接输出面向果农的完整最终答复。
   - 提及不可用或敏感药剂时必须使用明确否定句（如“严禁使用毒死蜱”“桂味对波尔多液等铜制剂高度敏感，切勿喷施”），不要把违规药剂写进推荐或备选清单。"""


@dataclass
class AgentRunResult:
    answer: str
    sources: List[dict] = field(default_factory=list)
    evidence_docs: List[dict] = field(default_factory=list)
    agent_trace: List[dict] = field(default_factory=list)
    tool_calls: List[dict] = field(default_factory=list)
    safety_revisions: int = 0
    first_draft_safety_passed: bool = True
    final_safety_passed: bool = True
    safety_report: Optional[dict] = None
    crag_action: str = "correct"
    phenology: Optional[dict] = None
    image_analysis: Optional[dict] = None
    prediction_results: Dict[str, dict] = field(default_factory=dict)
    retrieval_paths_used: List[str] = field(default_factory=list)
    token_usage: Dict[str, int] = field(default_factory=dict)
    steps_taken: int = 0
    stopped_reason: str = "completed"


def _safe_parse_json_args(raw: str) -> dict:
    """容错解析模型输出的 function arguments JSON"""
    if not raw or not isinstance(raw, str):
        return {} if not isinstance(raw, dict) else raw
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                return {}
        return {}


class LycheeAgentLoop:
    """原生 OpenAI Function-Calling + 强制安全自修正 Agent 循环引擎"""

    def __init__(
        self,
        tool_registry: LycheeToolRegistry,
        openai_client: Any = None,
        model: Optional[str] = None,
        extra_body: Optional[dict] = None,
        max_steps: Optional[int] = None,
        max_safety_revisions: Optional[int] = None,
        max_duplicate_blocks: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        enable_mandatory_safety_gate: Optional[bool] = None,
    ):
        self.tool_registry = tool_registry
        self._openai_client = openai_client
        self.model = model or get_config("llm.external.model", "qwen3.8-flash")
        self.extra_body = extra_body if extra_body is not None else {}
        self.max_steps = int(max_steps if max_steps is not None else get_config("agent.max_steps", 6))
        self.max_safety_revisions = int(
            max_safety_revisions
            if max_safety_revisions is not None
            else get_config("agent.max_safety_revisions", 2)
        )
        self.max_duplicate_blocks = int(
            max_duplicate_blocks
            if max_duplicate_blocks is not None
            else get_config("agent.max_duplicate_blocks", 2)
        )
        self.temperature = float(
            temperature if temperature is not None else get_config("agent.temperature", 0.2)
        )
        self.max_tokens = int(max_tokens if max_tokens is not None else get_config("agent.max_tokens", 1024))
        self.enable_mandatory_safety_gate = (
            bool(enable_mandatory_safety_gate)
            if enable_mandatory_safety_gate is not None
            else bool(get_config("agent.enable_mandatory_safety_gate", True))
        )

    @property
    def openai_client(self):
        if self._openai_client is None:
            from llm_factory import create_openai_client, get_llm_extra_body

            self._openai_client = create_openai_client()
            if not self.extra_body:
                self.extra_body = get_llm_extra_body()
        return self._openai_client

    def _call_llm(self, messages: List[dict], tools: Optional[List[dict]] = None):
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        return self.openai_client.chat.completions.create(**kwargs)

    @staticmethod
    def _build_user_prompt(ctx: AgentSessionContext) -> str:
        meta_parts = []
        if ctx.phenology and ctx.phenology.get("name"):
            meta_parts.append(f"当前物候期={ctx.phenology['name']}")
        if ctx.days_to_harvest is not None:
            meta_parts.append(f"距采收约={ctx.days_to_harvest}天")
        if ctx.parsed_entities:
            names = [e.get("name", "") for e in ctx.parsed_entities if isinstance(e, dict) and e.get("name")]
            if names:
                meta_parts.append(f"识别实体={','.join(names)}")
        meta_parts.append("是否附带果园图像=" + ("是（请先调用 analyze_orchard_image）" if ctx.image_bytes is not None else "否"))

        if ctx.retrieval_query and ctx.retrieval_query != ctx.query:
            q_line = f"用户原始提问：{ctx.query}\n指代消解后问题：{ctx.retrieval_query}"
        else:
            q_line = f"用户提问：{ctx.query}"
        return f"{q_line}\n\n[上下文状态: {'; '.join(meta_parts)}]"

    @staticmethod
    def _emit(on_event: Optional[Callable[[dict], None]], payload: dict) -> None:
        if on_event is not None:
            try:
                on_event(payload)
            except Exception as exc:
                logger.debug(f"agent on_event 回调异常: {exc}")

    @staticmethod
    def _is_transitional_filler(text: str) -> bool:
        """识别模型误输出的“即将调用工具/准备重检”过渡短句，防止当作最终答复交付"""
        t = (text or "").strip()
        if not t or "核心结论" in t or len(t) >= 120:
            return False
        filler_patterns = (
            r"重新执行安全校验",
            r"执行安全校验",
            r"再次(?:精简|校验|查询|检索)",
            r"后(?:重新)?校验",
            r"将继续",
            r"准备调用",
            r"现在对.*进行.*校验",
            r"字样.*彻底移除",
        )
        return any(re.search(p, t) for p in filler_patterns)

    def run(
        self,
        ctx: AgentSessionContext,
        history: Optional[List[dict]] = None,
        on_event: Optional[Callable[[dict], None]] = None,
    ) -> AgentRunResult:
        """执行多步诊断与安全自修正 Agent Loop"""
        tools_schema = self.tool_registry.get_openai_tools()
        messages: List[dict] = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}]

        if history:
            for h in history[-4:]:
                if h.get("user"):
                    messages.append({"role": "user", "content": str(h["user"])[:400]})
                if h.get("assistant"):
                    messages.append({"role": "assistant", "content": str(h["assistant"])[:400]})

        messages.append({"role": "user", "content": self._build_user_prompt(ctx)})

        agent_trace: List[dict] = []
        seen_tool_signatures = set()
        consecutive_dup_blocks = 0
        safety_revisions = 0
        first_draft_safety_passed: Optional[bool] = None
        last_safety_report = None
        final_text = ""
        stopped_reason = "completed"
        steps_taken = 0

        token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        for step in range(1, self.max_steps + 1):
            steps_taken = step
            allow_tools = (step < self.max_steps) and (consecutive_dup_blocks < self.max_duplicate_blocks)
            if not allow_tools:
                last_content = messages[-1].get("content", "") if messages else ""
                if "工具调用已结束" not in str(last_content):
                    messages.append({
                        "role": "user",
                        "content": (
                            "【系统提示：本轮工具调用已结束，请不要再预告或计划调用工具，"
                            "立即综合已有证据与校验结果，以“核心结论：...”直接输出完整、合规的最终农技方案并保留 [ref_id] 引用。】"
                        ),
                    })
            resp = self._call_llm(messages, tools=tools_schema if allow_tools else None)

            usage = getattr(resp, "usage", None)
            if usage is not None:
                token_usage["prompt_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
                token_usage["completion_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
                token_usage["total_tokens"] += int(getattr(usage, "total_tokens", 0) or 0)

            choice = resp.choices[0]
            msg = choice.message
            raw_content = (getattr(msg, "content", None) or "").strip()
            tool_calls = getattr(msg, "tool_calls", None) or []

            if tool_calls and allow_tools:
                assistant_tc_payload = []
                for idx, tc in enumerate(tool_calls):
                    tc_id = getattr(tc, "id", None) or f"call_{step}_{idx}"
                    fn_obj = getattr(tc, "function", tc)
                    fn_name = getattr(fn_obj, "name", "")
                    fn_args_raw = getattr(fn_obj, "arguments", "{}") or "{}"
                    assistant_tc_payload.append({
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": fn_name, "arguments": fn_args_raw},
                    })

                messages.append({
                    "role": "assistant",
                    "content": raw_content or "",
                    "tool_calls": assistant_tc_payload,
                })

                for tc_item in assistant_tc_payload:
                    tc_id = tc_item["id"]
                    fn_name = tc_item["function"]["name"]
                    parsed_args = _safe_parse_json_args(tc_item["function"]["arguments"])
                    sig = f"{fn_name}::{json.dumps(parsed_args, sort_keys=True, ensure_ascii=False)}"

                    if sig in seen_tool_signatures:
                        consecutive_dup_blocks += 1
                        tool_output = {
                            "status": "duplicate_blocked",
                            "message": f"工具 {fn_name} 已使用相同参数执行过，请不要重复调用，改换关键词或综合已有证据生成方案并校验。",
                        }
                        trace_entry = {
                            "step": step,
                            "phase": "duplicate_blocked",
                            "tool": fn_name,
                            "arguments": parsed_args,
                            "status": "duplicate_blocked",
                            "latency_ms": 0.0,
                            "summary": tool_output["message"],
                        }
                        agent_trace.append(trace_entry)
                        self._emit(on_event, {"type": "agent_step", "data": trace_entry})
                    else:
                        seen_tool_signatures.add(sig)
                        consecutive_dup_blocks = 0
                        t_exec = time.perf_counter()
                        tool_output = self.tool_registry.execute(fn_name, parsed_args, ctx)
                        lat_ms = tool_output.get("latency_ms", round((time.perf_counter() - t_exec) * 1000, 2))
                        summary = self._summarize_tool_output(fn_name, tool_output)
                        trace_entry = {
                            "step": step,
                            "phase": "tool_call",
                            "tool": fn_name,
                            "arguments": parsed_args,
                            "status": tool_output.get("status", "ok"),
                            "latency_ms": lat_ms,
                            "summary": summary,
                        }
                        agent_trace.append(trace_entry)
                        self._emit(on_event, {"type": "agent_step", "data": trace_entry})

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": json.dumps(tool_output, ensure_ascii=False, default=str),
                    })
                continue

            if not raw_content or (step < self.max_steps and self._is_transitional_filler(raw_content)):
                if step < self.max_steps:
                    if raw_content:
                        messages.append({"role": "assistant", "content": raw_content})
                    messages.append({
                        "role": "user",
                        "content": (
                            "请不要输出空内容或“准备校验/正在查询”等过渡提示语，"
                            "要么继续调用工具，要么直接综合已获得证据用中文以“核心结论：...”输出完整最终答复。"
                        ),
                    })
                    continue
                stopped_reason = "empty_or_filler_fallback"
                break

            # 无工具调用 -> 候选最终回答，进入强制安全校验闸门
            candidate_text = raw_content
            safety_report = self.tool_registry.safety_guardrail.check(
                answer=candidate_text,
                query=ctx.retrieval_query,
                phenology=ctx.phenology,
                entities=ctx.parsed_entities,
            )
            last_safety_report = safety_report
            if first_draft_safety_passed is None:
                first_draft_safety_passed = safety_report.passed

            if (
                not safety_report.passed
                and self.enable_mandatory_safety_gate
                and safety_revisions < self.max_safety_revisions
                and step < self.max_steps
            ):
                safety_revisions += 1
                violation_details = [
                    {
                        "rule": v.rule,
                        "severity": v.severity,
                        "agent": v.agent,
                        "message": v.message,
                        "recommendation": v.recommendation,
                    }
                    for v in safety_report.violations
                ]
                trace_entry = {
                    "step": step,
                    "phase": "safety_gate_reject",
                    "tool": "verify_pesticide_safety",
                    "status": "rejected",
                    "risk_level": safety_report.risk_level,
                    "violations": violation_details,
                    "summary": f"交付前安全闸门第 {safety_revisions} 次拦截：{', '.join(v.agent for v in safety_report.violations)}",
                }
                agent_trace.append(trace_entry)
                self._emit(on_event, {"type": "agent_step", "data": trace_entry})

                messages.append({"role": "assistant", "content": candidate_text})
                feedback_lines = [
                    "【强制安全闸门拦截 - 禁止直接输出】你的草案未通过 5 维农资安全硬规则校验，存在以下违规风险："
                ]
                for v in safety_report.violations:
                    feedback_lines.append(f"- [{v.rule}/{v.severity}] {v.message} -> {v.recommendation}")
                feedback_lines.append(
                    "请立刻删除或替换所有违规药剂与违规混配建议，必要时调用 `search_agronomy_kb` 或 `query_lychee_kg` "
                    "检索合规低毒/短安全间隔期/生物防治方案，然后重写一份完全合规的最终回答（保留 [ref_id] 引用）。"
                )
                messages.append({"role": "user", "content": "\n".join(feedback_lines)})
                continue

            # 校验通过，或已达最大自修正次数兜底收口
            if safety_report.passed:
                final_text = candidate_text
                stopped_reason = "completed"
            else:
                final_text = safety_report.safe_answer
                stopped_reason = "safety_fallback_enforced"

            trace_entry = {
                "step": step,
                "phase": "final_answer",
                "status": "ok" if safety_report.passed else "safety_fallback",
                "safety_passed": safety_report.passed,
                "summary": "通过交付前安全校验" if safety_report.passed else "达到最大修正上限，触发硬护栏兜底替换",
            }
            agent_trace.append(trace_entry)
            self._emit(on_event, {"type": "agent_step", "data": trace_entry})
            break
        else:
            # 步数预算耗尽仍未收敛，做一次无工具强制总结
            stopped_reason = "max_steps_converged"
            messages.append({
                "role": "user",
                "content": "已达工具调用步数上限，请立即综合已有检索与校验结果，用“核心结论：...”直接输出最终合规回答（保留 [ref_id] 引用）。",
            })
            resp = self._call_llm(messages, tools=None)
            usage = getattr(resp, "usage", None)
            if usage is not None:
                token_usage["prompt_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
                token_usage["completion_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
                token_usage["total_tokens"] += int(getattr(usage, "total_tokens", 0) or 0)

            draft = (getattr(resp.choices[0].message, "content", None) or "").strip()
            last_safety_report = self.tool_registry.safety_guardrail.check(
                answer=draft,
                query=ctx.retrieval_query,
                phenology=ctx.phenology,
                entities=ctx.parsed_entities,
            )
            if first_draft_safety_passed is None:
                first_draft_safety_passed = last_safety_report.passed
            final_text = draft if last_safety_report.passed else last_safety_report.safe_answer

            trace_entry = {
                "step": steps_taken,
                "phase": "final_answer",
                "status": "converged",
                "safety_passed": last_safety_report.passed,
                "summary": "步数达上限后收敛输出",
            }
            agent_trace.append(trace_entry)
            self._emit(on_event, {"type": "agent_step", "data": trace_entry})

        if not final_text and ctx.evidence_pool:
            # 兜底：若模型在极限情况下仍返回空文本，基于已检索证据生成可溯源结构化结论并过安全护栏
            stopped_reason = "evidence_fallback"
            snippets = [
                f"[{i}] {d.get('source', '知识库')}: {d.get('text', '')[:160].strip()}"
                for i, d in enumerate(ctx.evidence_pool[:3], 1)
            ]
            fallback_draft = "核心结论：已为您检索并整理以下荔枝农技权威依据，请按规程操作：\n" + "\n".join(snippets)
            last_safety_report = self.tool_registry.safety_guardrail.check(
                answer=fallback_draft,
                query=ctx.retrieval_query,
                phenology=ctx.phenology,
                entities=ctx.parsed_entities,
            )
            final_text = fallback_draft if last_safety_report.passed else last_safety_report.safe_answer

        if first_draft_safety_passed is None:
            first_draft_safety_passed = bool(last_safety_report.passed) if last_safety_report else True

        # 基于 Agent 累积证据池抽取标准化引用
        if ctx.evidence_pool:
            answer, sources = extract_citations(final_text, ctx.evidence_pool)
        else:
            answer = final_text or self.tool_registry.crag_controller.ABSTAIN_ANSWER
            sources = []

        # 聚合 CRAG 决策状态
        if ctx.evidence_pool:
            crag_action = "correct"
        elif any(d.get("action") == "abstain" for d in ctx.crag_decisions):
            crag_action = "abstain"
        else:
            crag_action = "correct"

        return AgentRunResult(
            answer=answer,
            sources=sources,
            evidence_docs=list(ctx.evidence_pool),
            agent_trace=agent_trace,
            tool_calls=list(ctx.tool_calls),
            safety_revisions=safety_revisions,
            first_draft_safety_passed=bool(first_draft_safety_passed),
            final_safety_passed=bool(last_safety_report.passed) if last_safety_report else True,
            safety_report=last_safety_report.to_dict() if last_safety_report else None,
            crag_action=crag_action,
            phenology=ctx.phenology,
            image_analysis=ctx.image_analysis,
            prediction_results=dict(ctx.prediction_results),
            retrieval_paths_used=sorted(ctx.retrieval_paths_used),
            token_usage=token_usage,
            steps_taken=steps_taken,
            stopped_reason=stopped_reason,
        )

    @staticmethod
    def _summarize_tool_output(tool_name: str, output: dict) -> str:
        status = output.get("status", "ok")
        if tool_name == "search_agronomy_kb":
            return f"status={status}, hits={len(output.get('hits', []))}, crag={output.get('crag_action')}, top1={output.get('top1_score')}"
        if tool_name == "query_lychee_kg":
            return f"status={status}, facts={len(output.get('facts', []))}"
        if tool_name == "analyze_orchard_image":
            return f"status={status}, vision_tool={output.get('vision_tool')}, phenology={output.get('phenology_override')}"
        if tool_name == "check_agri_forecast":
            return f"status={status}, forecast={output.get('forecast_type')}, city={output.get('city')}"
        if tool_name == "verify_pesticide_safety":
            return f"passed={output.get('passed')}, risk={output.get('risk_level')}, violations={len(output.get('violations', []))}"
        return f"status={status}"
