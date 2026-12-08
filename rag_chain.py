"""
LycheeAI RAG 核心管线 - 三路检索 + 多轮指代改写 + 多模态工具闭环 + CRAG + 忠实度与用药安全护栏
"""
import asyncio
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncGenerator, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.documents import Document as LCDocument
from loguru import logger

from agents.agri_tool_router import AgriToolRouter, ToolExecutionResult
from agents.lychee_agent import AgentRunResult, LycheeAgentLoop
from agents.mode_router import ExecutionModeRouter
from agents.tool_registry import AgentSessionContext, LycheeToolRegistry
from confidence import compute_confidence
from config.settings import get_config
from conversation.state_manager import ConversationState, StateManager
from llm_factory import create_llm, create_llm_for_expansion, create_openai_client, get_llm_extra_body
from post_processor import extract_citations
from prompts import build_chat_messages
from query_parser import parse_query
from reranker import FlagEmbeddingReranker
from retrieval.domain_expander import DomainExpander
from retrieval.domain_learner import DomainLearner
from retrieval.fusion import DynamicWeightAdjuster
from retrieval.kg_retriever import KGRetriever
from retrieval.query_rewriter import QueryRewriter
from retrieval.semantic_cache import SemanticCache
from retrievers import (
    BM25Retriever,
    MilvusMySQLRetriever,
    parallel_retrieve,
    rrf_fusion,
)
from verification.crag import CRAGController, CRAGDecision
from verification.faithfulness import ClaimFaithfulnessVerifier
from verification.safety_guardrail import PesticideSafetyGuardrail


class _LLMWrapper:
    """LangChain LLM 适配器，提供 .generate() 方法兼容 QueryExpander"""

    def __init__(self, llm):
        self._llm = llm

    def generate(self, prompt: str, temperature: float = None, max_tokens: int = None, **kwargs) -> str:
        try:
            messages = [{"role": "user", "content": prompt}]
            if temperature is not None:
                self._llm.temperature = temperature
            if max_tokens is not None:
                self._llm.max_tokens = max_tokens
            response = self._llm.invoke(messages)
            return response.content
        except Exception as e:
            logger.warning(f"LLM generate 失败: {e}")
            return ""


@dataclass
class RAGResult:
    """RAG 管线完整输出"""
    answer: str
    sources: List[dict] = field(default_factory=list)
    intent: str = ""
    confidence: float = 0.0
    conversation_id: str = ""
    retrieval_paths_used: List[str] = field(default_factory=list)
    phenology: Optional[dict] = None
    image_analysis: Optional[dict] = None
    latency: float = 0.0
    stage_timings: dict = field(default_factory=dict)
    rewritten_query: Optional[str] = None
    crag_action: str = "correct"
    verification: Optional[dict] = None
    tool_calls: List[dict] = field(default_factory=list)
    cache_hit: bool = False
    execution_mode: str = "fast_rag"
    agent_trace: List[dict] = field(default_factory=list)
    safety_revisions: int = 0
    token_usage: Optional[dict] = None


class LangChainRAGPipeline:
    """
    升级版 LycheeAI RAG 管线：
    - 检索前：多轮指代改写 + 多模态农情工具路由 + 语义缓存命中
    - 检索中：Vector + BM25 + KG 三路并行检索 + 物候期软过滤回退 + RRF 融合 + 多后端加速 Reranker
    - 检索后：CRAG 质量门控与重检/拒答 + LLM 生成 + Claim 级忠实度核验 + 农资用药安全硬护栏
    """

    def __init__(self, init_models: bool = True):
        self.llm = create_llm() if init_models else None

        vector_top_k = int(get_config("retrieval.vector_top_k", 20))
        bm25_top_k = int(get_config("retrieval.bm25_top_k", 20))
        kg_top_k = int(get_config("retrieval.kg_top_k", 12))

        self.vector_retriever = MilvusMySQLRetriever(top_k=vector_top_k)
        self.bm25_retriever = BM25Retriever(top_k=bm25_top_k)
        self.kg_retriever = KGRetriever(top_k=kg_top_k)
        self.reranker = FlagEmbeddingReranker() if init_models else None

        self.state_manager = StateManager()
        self.tool_router = AgriToolRouter()
        self.domain_expander = DomainExpander()
        self.domain_learner = DomainLearner(self.domain_expander, self.llm)

        from retrieval.query_parser import QueryParser
        self._raw_parser = QueryParser()
        self.query_rewriter = QueryRewriter(parser=self._raw_parser, llm_client=self.llm)

        # 验证与安全护栏（忠实度核验器复用同一个 Reranker 实例）
        score_fn = self.reranker.score_pairs if self.reranker is not None else None
        self.faithfulness_verifier = ClaimFaithfulnessVerifier(
            score_pairs_fn=score_fn,
            supported_threshold=float(get_config("verification.supported_threshold", 0.45)),
            weak_threshold=float(get_config("verification.weak_threshold", 0.25)),
        )
        self.crag_controller = CRAGController()
        self.safety_guardrail = PesticideSafetyGuardrail()
        self.mode_router = ExecutionModeRouter(
            tool_router=self.tool_router,
            crag_controller=self.crag_controller,
        )
        self._tool_registry: Optional[LycheeToolRegistry] = None
        self._agent_loop: Optional[LycheeAgentLoop] = None

        # 语义缓存
        self.semantic_cache = SemanticCache(
            similarity_threshold=float(get_config("cache.similarity_threshold", 0.96)),
            max_entries=int(get_config("cache.max_entries", 256)),
            ttl_seconds=float(get_config("cache.ttl_seconds", 1800)),
            embed_fn=self._encode_query_for_cache,
        )

        logger.info("LycheeAI 升级版 RAG 管线初始化完成")

    def _encode_query_for_cache(self, text: str):
        from retrievers import _get_vector_searcher
        vs = _get_vector_searcher()
        encoder = vs._get_encoder()
        return vs._get_cached_embedding(text, encoder)

    def get_tool_registry(self) -> LycheeToolRegistry:
        """惰性创建 5 工具注册表，共享同一套检索/图谱/护栏组件"""
        if self._tool_registry is None:
            self._tool_registry = LycheeToolRegistry(
                search_fn=self._retrieve_fuse_and_rerank,
                kg_retriever=self.kg_retriever,
                tool_router=self.tool_router,
                safety_guardrail=self.safety_guardrail,
                crag_controller=self.crag_controller,
                domain_expander=self.domain_expander,
            )
        return self._tool_registry

    def get_agent_loop(self) -> LycheeAgentLoop:
        """惰性创建闭环诊断与安全自修正 Agent Loop"""
        if self._agent_loop is None:
            self._agent_loop = LycheeAgentLoop(
                tool_registry=self.get_tool_registry(),
                openai_client=create_openai_client(),
                model=get_config("llm.external.model", "qwen3.8-flash"),
                extra_body=get_llm_extra_body(),
            )
        return self._agent_loop

    def _preprocess_query_and_mode(
        self,
        query: str,
        image_bytes: Optional[bytes],
        conversation_id: Optional[str],
        phenology_date: Optional[str],
        requested_mode: str = "auto",
    ) -> dict:
        """统一执行会话状态加载、意图/物候解析、多轮指代消解及执行模式决策"""
        t0 = time.perf_counter()
        state: ConversationState = self.state_manager.get_or_create(conversation_id)
        parsed = parse_query(
            query=query,
            has_image=(image_bytes is not None),
            phenology_date=phenology_date,
        )
        rewritten_query, was_rewritten = self.query_rewriter.rewrite(
            query=query,
            history=state.history,
            last_entities=state.last_entities,
            current_entities=parsed.entities,
            use_llm=False,
        )
        retrieval_query = rewritten_query if was_rewritten else query
        if was_rewritten:
            parsed = parse_query(
                query=retrieval_query,
                has_image=(image_bytes is not None),
                phenology_date=phenology_date,
            )

        state.current_intent = parsed.intent
        state.current_phenology = parsed.phenology

        decision = self.mode_router.decide(
            query=retrieval_query,
            parsed=parsed,
            has_image=(image_bytes is not None),
            requested_mode=requested_mode,
        )
        agent_enabled = bool(get_config("agent.enabled", True))
        if decision.mode == "agent_loop" and (not agent_enabled or not self._llm_is_configured()):
            effective_mode = "fast_rag"
            mode_reason = (
                "Agent 未启用或外部 LLM 未配置，降级为 fast_rag"
                if not agent_enabled or not self._llm_is_configured()
                else decision.reason
            )
        else:
            effective_mode = decision.mode
            mode_reason = decision.reason

        return {
            "state": state,
            "parsed": parsed,
            "query": query,
            "retrieval_query": retrieval_query,
            "rewritten_query": rewritten_query if was_rewritten else None,
            "effective_mode": effective_mode,
            "mode_reason": mode_reason,
            "mode_signals": decision.signals,
            "parse_latency": round(time.perf_counter() - t0, 4),
        }

    def _run_agent_mode(
        self,
        prep: dict,
        image_bytes: Optional[bytes],
        image_api_type: str,
        start_time: float,
        on_event=None,
    ) -> RAGResult:
        """执行 Agent Loop 模式并统一收口忠实度核验、词典沉淀、会话记忆与置信度"""
        state: ConversationState = prep["state"]
        parsed = prep["parsed"]
        stage_timings = {"query_parse": prep["parse_latency"]}

        ctx = AgentSessionContext(
            query=prep["query"],
            retrieval_query=prep["retrieval_query"],
            image_bytes=image_bytes,
            image_api_type=image_api_type or "auto",
            phenology=parsed.phenology,
            parsed_entities=list(parsed.entities or []),
            days_to_harvest=getattr(parsed, "days_to_harvest", None),
            intent=parsed.intent,
            query_lang=parsed.language,
        )

        t_agent = time.perf_counter()
        agent_res: AgentRunResult = self.get_agent_loop().run(
            ctx=ctx,
            history=state.history,
            on_event=on_event,
        )
        stage_timings["agent_loop"] = round(time.perf_counter() - t_agent, 4)

        t_post = time.perf_counter()
        faith_report = None
        if (
            get_config("verification.faithfulness_enabled", True)
            and agent_res.crag_action != "abstain"
            and agent_res.evidence_docs
        ):
            faith_report = self.faithfulness_verifier.verify(agent_res.answer, agent_res.evidence_docs)
        stage_timings["post_process"] = round(time.perf_counter() - t_post, 4)

        state.last_retrieved_docs = list(agent_res.evidence_docs)
        if parsed.entities:
            state.last_entities = parsed.entities
        self.state_manager.update(state, prep["query"], agent_res.answer)

        if agent_res.crag_action != "abstain" and agent_res.evidence_docs:
            learn_llm = self.llm if self._llm_is_configured() else None
            self.domain_learner.llm = learn_llm
            threading.Thread(
                target=self.domain_learner.maybe_learn,
                args=(prep["query"], parsed.entities, agent_res.answer, agent_res.evidence_docs),
                daemon=True,
            ).start()

        t_conf = time.perf_counter()
        confidence = compute_confidence(
            agent_res.evidence_docs,
            parsed.intent,
            active_path_count=max(1, len(agent_res.retrieval_paths_used)),
            faithfulness_score=faith_report.faithfulness_score if faith_report else None,
            safety_passed=agent_res.final_safety_passed,
            crag_action=agent_res.crag_action,
        )
        stage_timings["confidence"] = round(time.perf_counter() - t_conf, 4)

        verification_payload = {
            "crag": {"action": agent_res.crag_action, "decisions": ctx.crag_decisions},
            "faithfulness": faith_report.to_dict() if faith_report else None,
            "safety": agent_res.safety_report,
            "mode_routing": {"mode": "agent_loop", "reason": prep["mode_reason"], "signals": prep["mode_signals"]},
            "first_draft_safety_passed": agent_res.first_draft_safety_passed,
            "final_safety_passed": agent_res.final_safety_passed,
            "stopped_reason": agent_res.stopped_reason,
        }

        return RAGResult(
            answer=agent_res.answer,
            sources=agent_res.sources,
            intent=parsed.intent,
            confidence=confidence,
            conversation_id=state.conversation_id,
            retrieval_paths_used=agent_res.retrieval_paths_used,
            phenology=agent_res.phenology,
            image_analysis=agent_res.image_analysis,
            latency=round(time.time() - start_time, 4),
            stage_timings=stage_timings,
            rewritten_query=prep["rewritten_query"],
            crag_action=agent_res.crag_action,
            verification=verification_payload,
            tool_calls=agent_res.tool_calls,
            cache_hit=False,
            execution_mode="agent_loop",
            agent_trace=agent_res.agent_trace,
            safety_revisions=agent_res.safety_revisions,
            token_usage=agent_res.token_usage,
        )

    def _llm_is_configured(self) -> bool:
        if self.llm is None:
            return False
        key = getattr(self.llm, "openai_api_key", None)
        if hasattr(key, "get_secret_value"):
            key = key.get_secret_value()
        key_str = str(key or get_config("llm.external.api_key", "") or "")
        return bool(key_str and not key_str.startswith("sk-unconfigured"))

    def _retrieve_fuse_and_rerank(
        self,
        retrieval_query: str,
        intent: str,
        phenology_info: Optional[dict],
        query_lang: str,
        has_domain_terms: bool,
        filters: dict,
        expansion_queries: Optional[List[str]],
        stage_timings: dict,
    ) -> Tuple[List[dict], List[str]]:
        """执行三路检索 + 软过滤回退 + RRF 融合 + 崖断剪枝与精排"""
        active_paths = ["vector", "bm25", "kg"]
        weights = DynamicWeightAdjuster.adjust(
            intent,
            phenology_info,
            language=query_lang,
            has_domain_terms=has_domain_terms,
            active_paths=active_paths,
        )

        _retrieval_timings: dict = {}
        t_ret = time.perf_counter()
        all_results = parallel_retrieve(
            query=retrieval_query,
            vector_retriever=self.vector_retriever,
            bm25_retriever=self.bm25_retriever,
            kg_retriever=self.kg_retriever,
            filters=filters,
            expansion_queries=expansion_queries,
            language=query_lang,
            timings=_retrieval_timings,
            enable_kg=True,
        )
        stage_timings["retrieval"] = round(stage_timings.get("retrieval", 0.0) + (time.perf_counter() - t_ret), 4)
        for p in ("vector", "bm25", "kg"):
            if _retrieval_timings.get(p) is not None:
                stage_timings[f"retrieval_{p}"] = round(_retrieval_timings[p], 4)

        t_fuse = time.perf_counter()
        fused_results = rrf_fusion(
            all_results,
            weights=weights,
            k=int(get_config("retrieval.rrf_k", 60)),
            top_k=20,
        )

        # 软过滤兜底：若物候期强过滤后不足 min_docs，则放开过滤重检并合并（保留物候期匹配温和加分）
        min_docs = int(get_config("retrieval.soft_filter_min_docs", 3))
        if filters and len(fused_results) < min_docs:
            logger.info(f"物候期过滤结果仅 {len(fused_results)} 条 (<{min_docs})，触发软过滤兜底重检")
            unfiltered = parallel_retrieve(
                query=retrieval_query,
                vector_retriever=self.vector_retriever,
                bm25_retriever=self.bm25_retriever,
                kg_retriever=self.kg_retriever,
                filters=None,
                expansion_queries=expansion_queries,
                language=query_lang,
                enable_kg=True,
            )
            unfiltered_fused = rrf_fusion(
                unfiltered,
                weights=weights,
                k=int(get_config("retrieval.rrf_k", 60)),
                top_k=20,
            )
            # 对原本满足物候期过滤的文档给予温和加分并合并去重
            matched_ids = {r.get("metadata", {}).get("chunk_id", r["text"][:80]) for r in fused_results}
            for item in unfiltered_fused:
                cid = item.get("metadata", {}).get("chunk_id", item["text"][:80])
                if cid in matched_ids:
                    item["rrf_score"] *= 1.15
            fused_results = sorted(unfiltered_fused, key=lambda x: x["rrf_score"], reverse=True)[:20]
            all_results = unfiltered

        stage_timings["rrf_fusion"] = round(stage_timings.get("rrf_fusion", 0.0) + (time.perf_counter() - t_fuse), 4)

        t_rerank = time.perf_counter()
        fused_docs = [
            LCDocument(
                page_content=r["text"],
                metadata={
                    **(r.get("metadata", {}) or {}),
                    "rrf_score": r["rrf_score"],
                    "retrieval_paths": r["retrieval_paths"],
                    "source": r["source"],
                },
            )
            for r in fused_results
        ]
        if self.reranker is not None:
            reranked_docs = self.reranker.compress_documents(fused_docs, retrieval_query)
        else:
            reranked_docs = fused_docs[:int(get_config("reranker.top_k", 5))]
        stage_timings["rerank"] = round(stage_timings.get("rerank", 0.0) + (time.perf_counter() - t_rerank), 4)

        top_docs = [
            {
                "id": doc.metadata.get("chunk_id", ""),
                "text": doc.page_content,
                "source": doc.metadata.get("source", ""),
                "page": doc.metadata.get("page", 0),
                "score": doc.metadata.get("score", 0),
                "rrf_score": doc.metadata.get("rrf_score", 0),
                "rerank_score": doc.metadata.get("rerank_score", doc.metadata.get("rrf_score", 0)),
                "retrieval_paths": doc.metadata.get("retrieval_paths", []),
                "metadata": doc.metadata,
            }
            for doc in reranked_docs
        ]
        paths_used = [k for k, v in all_results.items() if v]
        return top_docs, paths_used

    def _prepare_context_and_retrieve(
        self,
        query: str,
        image_bytes: Optional[bytes],
        image_api_type: str,
        conversation_id: Optional[str],
        phenology_date: Optional[str],
        use_query_expansion: bool,
        use_cache: bool,
    ) -> dict:
        """run() 与 run_stream() 共享的检索与 CRAG 门控前序阶段"""
        stage_timings: dict = {}
        t0 = time.perf_counter()

        state: ConversationState = self.state_manager.get_or_create(conversation_id)

        # 1. 初始查询解析
        parsed = parse_query(
            query=query,
            has_image=(image_bytes is not None),
            phenology_date=phenology_date,
        )

        # 2. 多轮指代消解与查询改写
        rewritten_query, was_rewritten = self.query_rewriter.rewrite(
            query=query,
            history=state.history,
            last_entities=state.last_entities,
            current_entities=parsed.entities,
            use_llm=False,
        )
        retrieval_query = rewritten_query if was_rewritten else query
        if was_rewritten:
            parsed = parse_query(
                query=retrieval_query,
                has_image=(image_bytes is not None),
                phenology_date=phenology_date,
            )

        intent = parsed.intent
        phenology_info = parsed.phenology
        query_lang = parsed.language
        state.current_intent = intent
        state.current_phenology = phenology_info
        stage_timings["query_parse"] = round(time.perf_counter() - t0, 4)

        # 3. 语义缓存快速命中（仅对纯文本、无新多轮改写或常规查询开启）
        cache_enabled = bool(use_cache and get_config("cache.semantic_enabled", True))
        tool_sig = ""
        if cache_enabled and image_bytes is None:
            plan_preview = self.tool_router.plan(retrieval_query, has_image=False, phenology=phenology_info)
            tool_sig = ",".join(sorted(plan_preview.prediction_tools))
            cached = self.semantic_cache.get(
                query=retrieval_query,
                intent=intent,
                phenology_stage=(phenology_info or {}).get("name"),
                has_image=False,
                tool_signature=tool_sig,
            )
            if cached is not None:
                stage_timings["cache_lookup"] = round(time.perf_counter() - t0, 4)
                return {
                    "cache_hit": True,
                    "cached_result": cached,
                    "state": state,
                    "stage_timings": stage_timings,
                }

        # 4. 多模态农情工具路由与并行执行
        t_tool = time.perf_counter()
        tool_exec: ToolExecutionResult = self.tool_router.plan_and_execute(
            query=retrieval_query,
            image_bytes=image_bytes,
            image_api_type=image_api_type,
            phenology=phenology_info,
        )
        if tool_exec.tool_calls:
            stage_timings["tool_router"] = round(time.perf_counter() - t_tool, 4)

        # 若视觉工具识别结果反推了更精确的物候期，则修正之
        if tool_exec.phenology_override:
            if phenology_info is None:
                phenology_info = {"name": tool_exec.phenology_override, "source": "vision_tool"}
            else:
                phenology_info = {**phenology_info, "name": tool_exec.phenology_override, "source": "vision_tool"}

        # 5. 查询扩展（词典扩展 + 工具检索反馈词 + 可选 LLM 改写）
        t_prep = time.perf_counter()
        dict_variants = self.domain_expander.expand_query(retrieval_query)
        has_domain_terms = self.domain_expander.has_domain_terms(retrieval_query)
        expansion_queries: List[str] = list(dict_variants[1:]) if len(dict_variants) > 1 else []
        if tool_exec.feedback_queries:
            expansion_queries.extend(tool_exec.feedback_queries)
        if use_query_expansion and self._llm_is_configured():
            llm_rewrites = self._expand_query(retrieval_query)
            if llm_rewrites:
                expansion_queries.extend(llm_rewrites)

        # 6. 构建过滤条件（修复旧版写错 "agronomy" 导致永不触发的 bug）
        filters = {}
        if phenology_info and intent in ("agronomy_advice", "agronomy"):
            filters["phenology_stage"] = phenology_info["name"]
        stage_timings["query_prep"] = round(time.perf_counter() - t_prep, 4)

        # 7. 三路检索 + 融合 + 精排
        top_docs, paths_used = self._retrieve_fuse_and_rerank(
            retrieval_query=retrieval_query,
            intent=intent,
            phenology_info=phenology_info,
            query_lang=query_lang,
            has_domain_terms=has_domain_terms,
            filters=filters,
            expansion_queries=expansion_queries or None,
            stage_timings=stage_timings,
        )

        # 8. CRAG 检索质量门控（ambiguous 时自动触发一次去过滤+词典全开重检）
        crag_decision: CRAGDecision = CRAGDecision(action="correct", top1_score=1.0, top3_avg=1.0, reason="disabled")
        if get_config("verification.crag_enabled", True):
            crag_decision = self.crag_controller.evaluate_retrieval(
                query=retrieval_query,
                docs=top_docs,
                entities=parsed.entities,
                has_domain_terms=has_domain_terms,
                has_image=(image_bytes is not None),
                already_retried=False,
            )
            if crag_decision.action == "ambiguous":
                logger.info(f"CRAG 触发重检: {crag_decision.reason}")
                retry_queries = list(dict.fromkeys(expansion_queries + [retrieval_query]))
                top_docs, paths_used = self._retrieve_fuse_and_rerank(
                    retrieval_query=retrieval_query,
                    intent=intent,
                    phenology_info=phenology_info,
                    query_lang=query_lang,
                    has_domain_terms=True,
                    filters={},  # 放弃过严过滤
                    expansion_queries=retry_queries,
                    stage_timings=stage_timings,
                )
                crag_decision = self.crag_controller.evaluate_retrieval(
                    query=retrieval_query,
                    docs=top_docs,
                    entities=parsed.entities,
                    has_domain_terms=has_domain_terms,
                    has_image=(image_bytes is not None),
                    already_retried=True,
                )

        state.last_retrieved_docs = top_docs
        if parsed.entities:
            state.last_entities = parsed.entities

        return {
            "cache_hit": False,
            "state": state,
            "parsed": parsed,
            "query": query,
            "retrieval_query": retrieval_query,
            "rewritten_query": rewritten_query if was_rewritten else None,
            "intent": intent,
            "phenology_info": phenology_info,
            "tool_exec": tool_exec,
            "tool_sig": tool_sig,
            "top_docs": top_docs,
            "paths_used": paths_used,
            "crag_decision": crag_decision,
            "stage_timings": stage_timings,
            "cache_enabled": cache_enabled,
        }

    def _finalize_postprocess(
        self,
        ctx: dict,
        raw_llm_text: str,
        start_time: float,
    ) -> RAGResult:
        """run() 与 run_stream() 共享的后处理：引用提取 + Claim 忠实度核验 + 用药安全护栏 + 词典沉淀 + 缓存"""
        stage_timings = ctx["stage_timings"]
        top_docs = ctx["top_docs"]
        intent = ctx["intent"]
        phenology_info = ctx["phenology_info"]
        parsed = ctx["parsed"]
        state: ConversationState = ctx["state"]
        crag_decision: CRAGDecision = ctx["crag_decision"]
        tool_exec: ToolExecutionResult = ctx["tool_exec"]

        t_post = time.perf_counter()
        if crag_decision.action == "abstain":
            answer = self.crag_controller.ABSTAIN_ANSWER
            sources = []
        else:
            answer, sources = extract_citations(raw_llm_text, top_docs)

        # Claim 级忠实度核验
        faith_report = None
        if get_config("verification.faithfulness_enabled", True) and crag_decision.action != "abstain":
            faith_report = self.faithfulness_verifier.verify(answer, top_docs)

        # 农资用药安全硬护栏
        safety_report = None
        if get_config("verification.safety_guardrail_enabled", True) and crag_decision.action != "abstain":
            safety_report = self.safety_guardrail.check(
                answer=answer,
                query=ctx["retrieval_query"],
                phenology=phenology_info,
                entities=parsed.entities,
            )
            if not safety_report.passed:
                answer = safety_report.safe_answer

        stage_timings["post_process"] = round(time.perf_counter() - t_post, 4)

        # 异步触发领域词典沉淀（仅当非拒答时）
        if crag_decision.action != "abstain":
            learn_llm = self.llm if self._llm_is_configured() else None
            self.domain_learner.llm = learn_llm
            threading.Thread(
                target=self.domain_learner.maybe_learn,
                args=(ctx["query"], parsed.entities, answer, top_docs),
                daemon=True,
            ).start()

        self.state_manager.update(state, ctx["query"], answer)

        t_conf = time.perf_counter()
        confidence = compute_confidence(
            top_docs,
            intent,
            active_path_count=3,
            faithfulness_score=faith_report.faithfulness_score if faith_report else None,
            safety_passed=safety_report.passed if safety_report else None,
            crag_action=crag_decision.action,
        )
        stage_timings["confidence"] = round(time.perf_counter() - t_conf, 4)

        verification_payload = {
            "crag": {
                "action": crag_decision.action,
                "top1_score": crag_decision.top1_score,
                "top3_avg": crag_decision.top3_avg,
                "reason": crag_decision.reason,
            },
            "faithfulness": faith_report.to_dict() if faith_report else None,
            "safety": safety_report.to_dict() if safety_report else None,
        }

        latency = round(time.time() - start_time, 4)
        result = RAGResult(
            answer=answer,
            sources=sources,
            intent=intent,
            confidence=confidence,
            conversation_id=state.conversation_id,
            retrieval_paths_used=ctx["paths_used"],
            phenology=phenology_info,
            image_analysis=tool_exec.image_analysis,
            latency=latency,
            stage_timings=stage_timings,
            rewritten_query=ctx["rewritten_query"],
            crag_action=crag_decision.action,
            verification=verification_payload,
            tool_calls=tool_exec.tool_calls,
            cache_hit=False,
        )

        # 写入语义缓存（仅缓存高忠实度、非拒答、无图片且工具未出错的结果）
        if (
            ctx.get("cache_enabled")
            and tool_exec.image_analysis is None
            and crag_decision.action != "abstain"
            and (faith_report is None or faith_report.faithfulness_score >= 0.4)
        ):
            self.semantic_cache.put(
                query=ctx["retrieval_query"],
                intent=intent,
                phenology_stage=(phenology_info or {}).get("name"),
                value=result,
                has_image=False,
                tool_signature=ctx["tool_sig"],
            )

        return result

    def run(
        self,
        query: str,
        image_bytes: bytes = None,
        image_api_type: str = "auto",
        conversation_id: str = None,
        phenology_date: str = None,
        use_query_expansion: bool = False,
        use_cache: bool = True,
        mode: str = "auto",
    ) -> RAGResult:
        """RAG / Agent 双路径同步主入口"""
        start_time = time.time()
        prep = self._preprocess_query_and_mode(
            query=query,
            image_bytes=image_bytes,
            conversation_id=conversation_id,
            phenology_date=phenology_date,
            requested_mode=mode,
        )
        if prep["effective_mode"] == "agent_loop":
            return self._run_agent_mode(
                prep=prep,
                image_bytes=image_bytes,
                image_api_type=image_api_type,
                start_time=start_time,
            )

        ctx = self._prepare_context_and_retrieve(
            query=query,
            image_bytes=image_bytes,
            image_api_type=image_api_type,
            conversation_id=prep["state"].conversation_id,
            phenology_date=phenology_date,
            use_query_expansion=use_query_expansion,
            use_cache=use_cache,
        )

        if ctx.get("cache_hit"):
            cached: RAGResult = ctx["cached_result"]
            latency = round(time.time() - start_time, 4)
            return RAGResult(
                answer=cached.answer,
                sources=cached.sources,
                intent=cached.intent,
                confidence=cached.confidence,
                conversation_id=ctx["state"].conversation_id,
                retrieval_paths_used=cached.retrieval_paths_used,
                phenology=cached.phenology,
                image_analysis=cached.image_analysis,
                latency=latency,
                stage_timings=ctx["stage_timings"],
                rewritten_query=cached.rewritten_query,
                crag_action=cached.crag_action,
                verification=cached.verification,
                tool_calls=cached.tool_calls,
                cache_hit=True,
            )

        crag_decision: CRAGDecision = ctx["crag_decision"]
        top_docs = ctx["top_docs"]
        tool_exec: ToolExecutionResult = ctx["tool_exec"]

        t_gen = time.perf_counter()
        if crag_decision.action == "abstain":
            llm_response = self.crag_controller.ABSTAIN_ANSWER
        elif not self._llm_is_configured():
            llm_response = self._fallback_response(ctx["retrieval_query"], top_docs, ctx["intent"])
        else:
            messages = build_chat_messages(
                query=ctx["retrieval_query"],
                docs=top_docs,
                intent=ctx["intent"],
                phenology=ctx["phenology_info"],
                image_analysis=tool_exec.image_analysis,
                history=ctx["state"].history,
                prediction_results=tool_exec.prediction_results,
            )
            try:
                response = self.llm.invoke(messages)
                llm_response = response.content
            except Exception as e:
                logger.error(f"LLM 生成失败: {e}")
                llm_response = self._fallback_response(ctx["retrieval_query"], top_docs, ctx["intent"])

        ctx["stage_timings"]["llm_generate"] = round(time.perf_counter() - t_gen, 4)
        return self._finalize_postprocess(ctx, llm_response, start_time)

    async def run_stream(
        self,
        query: str,
        image_bytes: bytes = None,
        image_api_type: str = "auto",
        conversation_id: str = None,
        phenology_date: str = None,
        use_query_expansion: bool = False,
        use_cache: bool = True,
        mode: str = "auto",
    ) -> AsyncGenerator[dict, None]:
        """RAG / Agent 双路径流式输出（SSE），兼容既有前端协议并新增 agent_step 事件"""
        start_time = time.time()
        try:
            prep = await asyncio.to_thread(
                self._preprocess_query_and_mode,
                query,
                image_bytes,
                conversation_id,
                phenology_date,
                mode,
            )

            if prep["effective_mode"] == "agent_loop":
                event_q: queue.Queue = queue.Queue()

                def _emit_step(ev: dict):
                    event_q.put(ev)

                def _agent_worker():
                    try:
                        res = self._run_agent_mode(
                            prep=prep,
                            image_bytes=image_bytes,
                            image_api_type=image_api_type,
                            start_time=start_time,
                            on_event=_emit_step,
                        )
                        event_q.put({"type": "__RESULT__", "data": res})
                    except Exception as exc:
                        event_q.put({"type": "error", "data": {"message": str(exc)}})
                    finally:
                        event_q.put(None)

                threading.Thread(target=_agent_worker, daemon=True).start()
                agent_result: Optional[RAGResult] = None
                while True:
                    ev = await asyncio.to_thread(event_q.get)
                    if ev is None:
                        break
                    if ev.get("type") == "__RESULT__":
                        agent_result = ev["data"]
                    elif ev.get("type") == "error":
                        yield ev
                        return
                    else:
                        yield ev

                if agent_result is not None:
                    yield {
                        "type": "sources",
                        "data": [
                            {
                                "ref_id": s.get("ref_id", i + 1),
                                "source": s.get("source", ""),
                                "chunk_id": s.get("chunk_id", ""),
                                "rerank_score": s.get("rerank_score", 0),
                            }
                            for i, s in enumerate(agent_result.sources)
                        ],
                    }
                    yield {"type": "chunk", "data": {"text": agent_result.answer}}
                    yield {
                        "type": "done",
                        "data": {
                            "intent": agent_result.intent,
                            "confidence": agent_result.confidence,
                            "conversation_id": agent_result.conversation_id,
                            "retrieval_paths_used": agent_result.retrieval_paths_used,
                            "phenology": agent_result.phenology,
                            "image_analysis": agent_result.image_analysis,
                            "latency": agent_result.latency,
                            "stage_timings": agent_result.stage_timings,
                            "sources": agent_result.sources,
                            "rewritten_query": agent_result.rewritten_query,
                            "crag_action": agent_result.crag_action,
                            "verification": agent_result.verification,
                            "tool_calls": agent_result.tool_calls,
                            "cache_hit": False,
                            "execution_mode": "agent_loop",
                            "agent_trace": agent_result.agent_trace,
                            "safety_revisions": agent_result.safety_revisions,
                            "token_usage": agent_result.token_usage,
                        },
                    }
                return

            ctx = await asyncio.to_thread(
                self._prepare_context_and_retrieve,
                query,
                image_bytes,
                image_api_type,
                prep["state"].conversation_id,
                phenology_date,
                use_query_expansion,
                use_cache,
            )

            if ctx.get("cache_hit"):
                cached: RAGResult = ctx["cached_result"]
                yield {
                    "type": "sources",
                    "data": [
                        {
                            "ref_id": s.get("ref_id", i + 1),
                            "source": s.get("source", ""),
                            "chunk_id": s.get("chunk_id", ""),
                            "rerank_score": s.get("rerank_score", 0),
                        }
                        for i, s in enumerate(cached.sources)
                    ],
                }
                yield {"type": "chunk", "data": {"text": cached.answer}}
                yield {
                    "type": "done",
                    "data": {
                        "intent": cached.intent,
                        "confidence": cached.confidence,
                        "conversation_id": ctx["state"].conversation_id,
                        "retrieval_paths_used": cached.retrieval_paths_used,
                        "phenology": cached.phenology,
                        "image_analysis": cached.image_analysis,
                        "latency": round(time.time() - start_time, 4),
                        "stage_timings": ctx["stage_timings"],
                        "sources": cached.sources,
                        "rewritten_query": cached.rewritten_query,
                        "crag_action": cached.crag_action,
                        "verification": cached.verification,
                        "tool_calls": cached.tool_calls,
                        "cache_hit": True,
                    },
                }
                return

            top_docs = ctx["top_docs"]
            crag_decision: CRAGDecision = ctx["crag_decision"]
            tool_exec: ToolExecutionResult = ctx["tool_exec"]

            sources_for_client = [
                {
                    "ref_id": i + 1,
                    "source": doc.get("source", ""),
                    "chunk_id": doc.get("id", ""),
                    "rerank_score": doc.get("rerank_score", 0),
                }
                for i, doc in enumerate(top_docs)
            ]
            yield {"type": "sources", "data": sources_for_client}

            t_gen = time.perf_counter()
            full_text = ""
            if crag_decision.action == "abstain":
                full_text = self.crag_controller.ABSTAIN_ANSWER
                yield {"type": "chunk", "data": {"text": full_text}}
            elif not self._llm_is_configured():
                full_text = self._fallback_response(ctx["retrieval_query"], top_docs, ctx["intent"])
                yield {"type": "chunk", "data": {"text": full_text}}
            else:
                messages = build_chat_messages(
                    query=ctx["retrieval_query"],
                    docs=top_docs,
                    intent=ctx["intent"],
                    phenology=ctx["phenology_info"],
                    image_analysis=tool_exec.image_analysis,
                    history=ctx["state"].history,
                    prediction_results=tool_exec.prediction_results,
                )
                try:
                    q: queue.Queue = queue.Queue()
                    max_retries = 2

                    def _stream_worker():
                        for attempt in range(max_retries):
                            try:
                                for chunk in self.llm.stream(messages):
                                    q.put(chunk.content)
                                q.put(None)
                                return
                            except Exception as e:
                                if attempt < max_retries - 1:
                                    while not q.empty():
                                        q.get()
                                    continue
                                q.put(f"__ERROR__:{e}")
                                q.put(None)

                    threading.Thread(target=_stream_worker, daemon=True).start()
                    while True:
                        token = await asyncio.to_thread(q.get)
                        if token is None:
                            break
                        if isinstance(token, str) and token.startswith("__ERROR__:"):
                            raise Exception(token[9:])
                        full_text += token
                        yield {"type": "chunk", "data": {"text": token}}
                except Exception as e:
                    logger.error(f"[stream] LLM 生成失败: {e}")
                    full_text = self._fallback_response(ctx["retrieval_query"], top_docs, ctx["intent"])
                    yield {"type": "chunk", "data": {"text": full_text}}

            ctx["stage_timings"]["llm_generate"] = round(time.perf_counter() - t_gen, 4)

            result = await asyncio.to_thread(self._finalize_postprocess, ctx, full_text, start_time)
            # 若安全护栏追加了拦截提示，流式末段补发安全横幅给前端
            safety_info = (result.verification or {}).get("safety") or {}
            if safety_info and not safety_info.get("passed", True) and "【用药安全护栏提示】" in result.answer:
                banner_idx = result.answer.find("【用药安全护栏提示】")
                yield {"type": "chunk", "data": {"text": "\n\n" + result.answer[banner_idx:]}}

            yield {
                "type": "done",
                "data": {
                    "intent": result.intent,
                    "confidence": result.confidence,
                    "conversation_id": result.conversation_id,
                    "retrieval_paths_used": result.retrieval_paths_used,
                    "phenology": result.phenology,
                    "image_analysis": result.image_analysis,
                    "latency": result.latency,
                    "stage_timings": result.stage_timings,
                    "sources": result.sources,
                    "rewritten_query": result.rewritten_query,
                    "crag_action": result.crag_action,
                    "verification": result.verification,
                    "tool_calls": result.tool_calls,
                    "cache_hit": result.cache_hit,
                },
            }
        except Exception as e:
            logger.error(f"[stream] 管线异常: {e}")
            yield {"type": "error", "data": {"message": str(e)}}

    def _expand_query(self, query: str) -> Optional[List[str]]:
        try:
            from retrieval.query_expansion import QueryExpander
            expander = QueryExpander(_LLMWrapper(create_llm_for_expansion()))
            return expander.expand(query, strategy="rewrite")
        except Exception as e:
            logger.warning(f"查询扩展失败: {e}")
            return None

    def _fallback_response(self, query: str, docs: List[dict], intent: str) -> str:
        """LLM 未配置或不可用时的可溯源结构化降级响应"""
        if not docs:
            return self.crag_controller.ABSTAIN_ANSWER

        parts = ["核心结论：已基于知识库检索到以下权威参考依据（当前为离线检索模式）。\n"]
        for i, doc in enumerate(docs, 1):
            source = doc.get("source", "未知来源")
            text = doc.get("text", "")[:400].strip()
            parts.append(f"[{i}] 来源：{source}\n{text}")
        parts.append("\n来源：" + "".join(f"[{i}]" for i in range(1, len(docs) + 1)))
        return "\n".join(parts)


_pipeline: Optional[LangChainRAGPipeline] = None


def get_pipeline() -> LangChainRAGPipeline:
    """获取 RAG 管线单例"""
    global _pipeline
    if _pipeline is None:
        _pipeline = LangChainRAGPipeline()
    return _pipeline
