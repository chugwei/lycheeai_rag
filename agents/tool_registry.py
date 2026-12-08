"""
LycheeAI Agent 工具注册与分发中心 (LycheeToolRegistry)

将三路混合 RAG、知识图谱、9 路视觉检测、4 路预警预测以及确定性农药安全护栏
收口为 5 个高内聚 OpenAI Function-Calling 工具：
1. search_agronomy_kb      : 3 路混合检索 + 软过滤 + Reranker + CRAG 质量评估
2. query_lychee_kg         : NetworkX 领域知识图谱 1-hop / 2-hop 结构化推理
3. analyze_orchard_image   : 9 路果园视觉识别模型统一入口（支持 auto 路由）
4. check_agri_forecast     : 4 路气象病虫害与产量预警统一入口
5. verify_pesticide_safety : 5 维农资用药安全硬规则校验器（驱动循环自修正）
"""
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set


@dataclass
class AgentSessionContext:
    """单轮 Agent 执行的运行态上下文与可追溯证据池"""

    query: str
    retrieval_query: str
    image_bytes: Optional[bytes] = None
    image_api_type: str = "auto"
    phenology: Optional[dict] = None
    parsed_entities: List[dict] = field(default_factory=list)
    days_to_harvest: Optional[int] = None
    intent: str = "agronomy_advice"
    query_lang: str = "zh"

    # 运行态累积结果
    evidence_pool: List[dict] = field(default_factory=list)
    retrieval_paths_used: Set[str] = field(default_factory=set)
    image_analysis: Optional[dict] = None
    prediction_results: Dict[str, dict] = field(default_factory=dict)
    crag_decisions: List[dict] = field(default_factory=list)
    tool_calls: List[dict] = field(default_factory=list)
    last_safety_report: Optional[Any] = None

    def register_evidence_docs(self, docs: List[dict]) -> List[dict]:
        """将新检索/图谱文档去重并分配稳定的 1-based ref_id ([1]..[N])"""
        existing_map: Dict[str, int] = {}
        for idx, item in enumerate(self.evidence_pool, 1):
            key = item.get("id") or f"{item.get('source', '')}::{item.get('text', '')[:120]}"
            existing_map[key] = idx

        registered: List[dict] = []
        for doc in docs or []:
            key = doc.get("id") or f"{doc.get('source', '')}::{doc.get('text', '')[:120]}"
            if key in existing_map:
                ref_id = existing_map[key]
                stored = self.evidence_pool[ref_id - 1]
                # 保留更高的重排分
                new_score = float(doc.get("rerank_score", doc.get("rrf_score", 0.0)))
                if new_score > float(stored.get("rerank_score", 0.0)):
                    stored["rerank_score"] = new_score
                registered.append({"ref_id": ref_id, **stored})
            else:
                copied = dict(doc)
                self.evidence_pool.append(copied)
                ref_id = len(self.evidence_pool)
                existing_map[key] = ref_id
                registered.append({"ref_id": ref_id, **copied})
        return registered


class LycheeToolRegistry:
    """5 工具注册表与统一安全分发器"""

    def __init__(
        self,
        search_fn: Callable[..., tuple],
        kg_retriever: Any,
        tool_router: Any,
        safety_guardrail: Any,
        crag_controller: Any,
        domain_expander: Any = None,
    ):
        self.search_fn = search_fn
        self.kg_retriever = kg_retriever
        self.tool_router = tool_router
        self.safety_guardrail = safety_guardrail
        self.crag_controller = crag_controller
        self.domain_expander = domain_expander

    @classmethod
    def get_openai_tools(cls) -> List[dict]:
        """返回 5 个高内聚工具的 OpenAI Function-Calling JSON Schema"""
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_agronomy_kb",
                    "description": (
                        "检索荔枝种植与病虫害防治专业知识库（混合向量+BM25+知识图谱+精排）。"
                        "返回带有编号 [ref_id] 的权威片段及 CRAG 证据充足度。建议针对不同子问题拆词检索。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "精炼后的中文农技检索词，如 '荔枝成熟期 蒂蛀虫 低毒短间隔期 氯虫苯甲酰胺'",
                            },
                            "phenology_stage": {
                                "type": "string",
                                "description": "可选物候期过滤：秋梢萌动/秋梢老熟/花芽分化/花穗生长期/开花期/幼果期/果实膨大期/成熟期/休眠期",
                            },
                            "top_k": {
                                "type": "integer",
                                "description": "返回片段数（默认 5，最大 8）",
                                "default": 5,
                            },
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "query_lychee_kg",
                    "description": (
                        "查询荔枝农业知识图谱（1-hop/2-hop 实体关系推理）。"
                        "适用于症状->病虫害反推、品种敏感性/药害排查、药剂安全间隔期、花期禁忌、混配禁忌及禁用药替代关系。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "实体或症状组合查询词，如 '桂味 波尔多液 药害' 或 '果子长白毛 霜疫霉病'",
                            }
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "analyze_orchard_image",
                    "description": (
                        "调用荔枝果园视觉识别模型分析上传图片。仅当用户本轮附带果园照片时有效，"
                        "可检测果实成熟度(guoshi)、白点/霜疫霉(baidian)、蒂蛀虫化蛹率(dizhuchong)、"
                        "开花率(kaihualv)、坐果率(zuoguolv)、雌雄花比例(cixionghua)、花穗(huasui)、梢量(shaoliang)、新梢长度(shao)。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task_type": {
                                "type": "string",
                                "enum": [
                                    "auto", "guoshi", "baidian", "dizhuchong",
                                    "cixionghua", "huasui", "kaihualv",
                                    "zuoguolv", "shao", "shaoliang",
                                ],
                                "description": "视觉识别任务类型，不确定时传 auto 自动匹配",
                                "default": "auto",
                            }
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "check_agri_forecast",
                    "description": "查询广东/广西/福建/海南主产区实时病虫害气象风险预警或荔枝产量预测。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "forecast_type": {
                                "type": "string",
                                "enum": ["shuangyimeibing", "chunxiang", "tanjubing", "yield"],
                                "description": "shuangyimeibing=霜疫霉病预警, chunxiang=荔枝蝽象预警, tanjubing=炭疽病预警, yield=产量预测",
                            },
                            "city": {
                                "type": "string",
                                "description": "产区城市/区县名称，如 从化、增城、茂名、高州、惠州、东莞、湛江等",
                                "default": "从化",
                            },
                        },
                        "required": ["forecast_type"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "verify_pesticide_safety",
                    "description": (
                        "确定性 5 维农资用药安全硬规则校验器（禁用农药拦截、采前安全间隔期 PHI、开花期蜜蜂毒性、"
                        "敏感品种如桂味/糯米糍药害、酸碱混配禁忌）。拟定任何用药或混配建议时必须先调用此工具自检。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "draft_plan": {
                                "type": "string",
                                "description": "拟推荐给果农的完整用药方案或答复草案文本",
                            },
                            "phenology_stage": {
                                "type": "string",
                                "description": "当前物候期名称，如 开花期、幼果期、成熟期",
                            },
                            "days_to_harvest": {
                                "type": "integer",
                                "description": "距离采收天数（若明确知道，如 3）",
                            },
                            "cultivar": {
                                "type": "string",
                                "description": "荔枝品种名称（如有），如 桂味、糯米糍、妃子笑",
                            },
                        },
                        "required": ["draft_plan"],
                    },
                },
            },
        ]

    def execute(self, name: str, arguments: dict, ctx: AgentSessionContext) -> dict:
        """统一执行指定工具并更新 AgentSessionContext"""
        args = arguments if isinstance(arguments, dict) else {}
        t0 = time.perf_counter()

        try:
            if name == "search_agronomy_kb":
                res = self._exec_search_kb(args, ctx)
            elif name == "query_lychee_kg":
                res = self._exec_query_kg(args, ctx)
            elif name == "analyze_orchard_image":
                res = self._exec_vision(args, ctx)
            elif name == "check_agri_forecast":
                res = self._exec_forecast(args, ctx)
            elif name == "verify_pesticide_safety":
                res = self._exec_safety_check(args, ctx)
            else:
                res = {"status": "failed", "error": f"未知工具名称: {name}"}
        except Exception as exc:
            res = {"status": "failed", "error": str(exc)}

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        res.setdefault("latency_ms", latency_ms)
        ctx.tool_calls.append({
            "kind": "agent_tool",
            "tool": name,
            "arguments": args,
            "status": res.get("status", "ok"),
            "latency_ms": latency_ms,
        })
        return res

    def _exec_search_kb(self, args: dict, ctx: AgentSessionContext) -> dict:
        sub_query = str(args.get("query") or ctx.retrieval_query or ctx.query).strip()
        stage = args.get("phenology_stage") or (ctx.phenology or {}).get("name")
        top_k = max(1, min(8, int(args.get("top_k", 5) or 5)))

        filters = {"phenology_stage": stage} if stage else {}
        expansion_queries: List[str] = []
        has_domain_terms = False
        if self.domain_expander is not None:
            dict_variants = self.domain_expander.expand_query(sub_query)
            has_domain_terms = self.domain_expander.has_domain_terms(sub_query)
            if len(dict_variants) > 1:
                expansion_queries.extend(dict_variants[1:])

        stage_timings: dict = {}
        docs, paths_used = self.search_fn(
            retrieval_query=sub_query,
            intent=ctx.intent,
            phenology_info={"name": stage} if stage else ctx.phenology,
            query_lang=ctx.query_lang,
            has_domain_terms=has_domain_terms,
            filters=filters,
            expansion_queries=expansion_queries or None,
            stage_timings=stage_timings,
        )
        ctx.retrieval_paths_used.update(paths_used or [])

        crag_decision = None
        if self.crag_controller is not None:
            crag_decision = self.crag_controller.evaluate_retrieval(
                query=sub_query,
                docs=docs,
                entities=ctx.parsed_entities,
                has_domain_terms=has_domain_terms,
                has_image=(ctx.image_bytes is not None),
                already_retried=False,
            )
            if crag_decision.action == "ambiguous":
                retry_queries = list(dict.fromkeys(expansion_queries + [sub_query]))
                docs, retry_paths = self.search_fn(
                    retrieval_query=sub_query,
                    intent=ctx.intent,
                    phenology_info={"name": stage} if stage else ctx.phenology,
                    query_lang=ctx.query_lang,
                    has_domain_terms=True,
                    filters={},
                    expansion_queries=retry_queries,
                    stage_timings=stage_timings,
                )
                ctx.retrieval_paths_used.update(retry_paths or [])
                crag_decision = self.crag_controller.evaluate_retrieval(
                    query=sub_query,
                    docs=docs,
                    entities=ctx.parsed_entities,
                    has_domain_terms=has_domain_terms,
                    has_image=(ctx.image_bytes is not None),
                    already_retried=True,
                )

            ctx.crag_decisions.append({
                "query": sub_query,
                "action": crag_decision.action,
                "top1_score": crag_decision.top1_score,
                "top3_avg": crag_decision.top3_avg,
                "reason": crag_decision.reason,
            })

        trimmed = docs[:top_k]
        registered = ctx.register_evidence_docs(trimmed)
        crag_action = crag_decision.action if crag_decision else ("correct" if registered else "abstain")

        hits = [
            {
                "ref_id": item["ref_id"],
                "source": item.get("source", ""),
                "rerank_score": round(float(item.get("rerank_score", item.get("rrf_score", 0.0))), 4),
                "text": item.get("text", "")[:460],
            }
            for item in registered
        ]
        hint = (
            "检索证据不足或偏离核心问题，请换用更具体的农技标准术语（或查图谱）再检索一次。"
            if crag_action == "abstain"
            else "请依据以上 [ref_id] 原文片段作答，并在句末标注对应 [ref_id]。"
        )
        return {
            "status": "ok",
            "query": sub_query,
            "crag_action": crag_action,
            "top1_score": round(float(crag_decision.top1_score), 4) if crag_decision else 0.0,
            "paths_used": list(paths_used or []),
            "hits": hits,
            "hint": hint,
        }

    def _exec_query_kg(self, args: dict, ctx: AgentSessionContext) -> dict:
        kg_query = str(args.get("query") or ctx.retrieval_query or ctx.query).strip()
        if self.kg_retriever is None:
            return {"status": "unavailable", "error": "KG 检索器未初始化", "facts": []}

        raw_facts = self.kg_retriever.search(kg_query)
        docs = []
        for idx, item in enumerate(raw_facts[:5]):
            docs.append({
                "id": item.get("id") or f"kg::{idx}::{kg_query[:24]}",
                "text": item.get("text", ""),
                "source": item.get("source", "lychee_kg.graphml"),
                "page": 0,
                "score": item.get("score", 0.9),
                "rrf_score": 0.9,
                "rerank_score": 0.9,
                "retrieval_paths": ["kg"],
                "metadata": item.get("metadata", {"source": "lychee_kg.graphml"}),
            })
        if docs:
            ctx.retrieval_paths_used.add("kg")
        registered = ctx.register_evidence_docs(docs)
        facts = [
            {
                "ref_id": item["ref_id"],
                "source": item.get("source", "lychee_kg.graphml"),
                "text": item.get("text", "")[:500],
            }
            for item in registered
        ]
        return {
            "status": "ok" if facts else "empty",
            "query": kg_query,
            "facts": facts,
            "hint": "知识图谱已返回结构化实体关系，可引用其 [ref_id]，必要时再调用 search_agronomy_kb 获取详细施药操作规程。",
        }

    def _exec_vision(self, args: dict, ctx: AgentSessionContext) -> dict:
        if ctx.image_bytes is None:
            return {
                "status": "no_image",
                "message": "当前请求未附带果园照片，无法调用视觉检测模型，请改为依据用户文字描述结合图谱和知识库进行诊断。",
            }

        task_type = str(args.get("task_type") or ctx.image_api_type or "auto").strip()
        res = self.tool_router.execute_single_vision(
            vision_tool=task_type,
            image_bytes=ctx.image_bytes,
            query=ctx.retrieval_query or ctx.query,
            phenology=ctx.phenology,
        )
        ctx.image_analysis = res.get("result")
        if res.get("phenology_override"):
            if ctx.phenology is None:
                ctx.phenology = {"name": res["phenology_override"], "source": "vision_tool"}
            else:
                ctx.phenology = {**ctx.phenology, "name": res["phenology_override"], "source": "vision_tool"}

        return {
            "status": res.get("status", "unavailable"),
            "vision_tool": res.get("vision_tool"),
            "detection_result": res.get("result"),
            "phenology_override": res.get("phenology_override"),
            "recommended_followup_queries": res.get("feedback_queries", []),
            "summary": res.get("summary", ""),
            "latency_ms": res.get("latency_ms", 0.0),
        }

    def _exec_forecast(self, args: dict, ctx: AgentSessionContext) -> dict:
        forecast_type = str(args.get("forecast_type") or "shuangyimeibing").strip()
        city = str(args.get("city") or ctx.retrieval_query or "").strip()
        res = self.tool_router.execute_single_forecast(forecast_type=forecast_type, city=city)
        internal_name = res.get("internal_tool") or forecast_type
        ctx.prediction_results[internal_name] = res.get("result")

        status = res.get("status", "unavailable")
        return {
            "status": "degraded" if status in ("timeout", "unavailable") else status,
            "forecast_type": forecast_type,
            "city": res.get("city"),
            "city_code": res.get("city_code"),
            "prediction": res.get("result"),
            "recommended_followup_queries": res.get("feedback_queries", []),
            "summary": res.get("summary", ""),
            "hint": (
                "外部预警接口当前不可达或超时，请向用户客观说明实时预警暂不可用，并继续查询知识库给出通用预防建议。"
                if status != "ok"
                else "请结合预警风险等级进一步检索对应防控规程。"
            ),
            "latency_ms": res.get("latency_ms", 0.0),
        }

    def _exec_safety_check(self, args: dict, ctx: AgentSessionContext) -> dict:
        draft_plan = str(args.get("draft_plan") or "").strip()
        stage = args.get("phenology_stage") or (ctx.phenology or {}).get("name")
        days = args.get("days_to_harvest")
        if days is None:
            days = ctx.days_to_harvest
        else:
            try:
                days = int(days)
            except (TypeError, ValueError):
                days = ctx.days_to_harvest

        phenology_arg = dict(ctx.phenology or {})
        if stage:
            phenology_arg["name"] = stage
        if days is not None:
            phenology_arg["days_to_harvest"] = days

        cultivar = str(args.get("cultivar") or "").strip()
        entities = list(ctx.parsed_entities or [])
        if cultivar and not any(e.get("name") == cultivar for e in entities if isinstance(e, dict)):
            entities.append({"name": cultivar, "type": "cultivar"})

        report = self.safety_guardrail.check(
            answer=draft_plan,
            query=f"{ctx.retrieval_query} {cultivar}".strip(),
            phenology=phenology_arg or None,
            entities=entities,
        )
        ctx.last_safety_report = report

        return {
            "status": "ok",
            "passed": report.passed,
            "risk_level": report.risk_level,
            "violations": [asdict(v) for v in report.violations],
            "action_required": (
                "合规校验通过，可以直接向果农输出该方案并保留证据引用 [ref_id]。"
                if report.passed
                else "方案触发农资安全红线！请立即删除违规药剂或违规混配，必要时检索合规替代方案后重新校验。"
            ),
        }
