"""
Agent Loop 离线确定性单测：
1. 自适应复杂度分流器（Fast-Path RAG vs Agent Loop vs 域外快速拒答 vs 显式覆盖）
2. 多步图文/预警/图谱/检索/安全校验协同轨迹
3. 强制安全闸门自修正闭环（草稿推荐禁用药 -> 闸门驳回 -> 重检合规替代药 -> 合规交付）
4. 重复工具调用熔断与最大步数收敛总结
5. 无图容错 & 外部预警超时降级
6. FastAPI `/api/query` 与 `/api/query/stream` SSE `agent_step` 事件契约
"""
import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from agents.agri_tool_router import AgriToolRouter
from agents.lychee_agent import LycheeAgentLoop
from agents.mode_router import ExecutionModeRouter
from agents.tool_registry import AgentSessionContext, LycheeToolRegistry
from config.settings import Config
from verification.crag import CRAGController
from verification.safety_guardrail import PesticideSafetyGuardrail


def _make_fake_response(content="", tool_calls=None, prompt_tokens=100, completion_tokens=40):
    tc_objs = []
    for tc in tool_calls or []:
        tc_objs.append(
            SimpleNamespace(
                id=tc["id"],
                type="function",
                function=SimpleNamespace(
                    name=tc["name"],
                    arguments=json.dumps(tc.get("arguments", {}), ensure_ascii=False),
                ),
            )
        )
    msg = SimpleNamespace(content=content, tool_calls=tc_objs)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason="tool_calls" if tc_objs else "stop")],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


class _ScriptedOpenAIClient:
    """按预置剧本依次返回 OpenAI chat.completions 响应，并记录每次调用请求"""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._responses:
            return _make_fake_response(content="核心结论：默认兜底回复。[1]")
        return self._responses.pop(0)


class AgentLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Config.load()
        cls.guardrail = PesticideSafetyGuardrail()
        cls.crag = CRAGController()

    def _build_registry(self, docs=None, kg_facts=None, api_client=None, timeout=1.0):
        sample_docs = docs or [
            {
                "id": "doc_chlorantraniliprole",
                "text": "成熟期防治荔枝蒂蛀虫优先选用20%氯虫苯甲酰胺悬浮剂（安全间隔期7天），严禁使用毒死蜱等果树禁用农药。",
                "source": "荔枝病虫害绿色防控技术规程.md",
                "rerank_score": 0.91,
                "rrf_score": 0.04,
                "retrieval_paths": ["vector", "bm25", "kg"],
            }
        ]
        sample_kg = kg_facts or [
            {
                "id": "kg::毒死蜱",
                "text": "【知识图谱：毒死蜱（禁用农药）】已在果树上禁止使用，替代药剂为氯虫苯甲酰胺、高效氯氟氰菊酯（非采前）。",
                "source": "lychee_kg.graphml",
                "score": 0.95,
            }
        ]

        def fake_search(**kwargs):
            return list(sample_docs), ["vector", "bm25", "kg"]

        mock_kg = MagicMock()
        mock_kg.search.return_value = list(sample_kg)

        router = AgriToolRouter(api_client=api_client or MagicMock(), timeout=timeout)
        return LycheeToolRegistry(
            search_fn=fake_search,
            kg_retriever=mock_kg,
            tool_router=router,
            safety_guardrail=self.guardrail,
            crag_controller=self.crag,
            domain_expander=None,
        )

    def test_execution_mode_router_fast_vs_agent_and_override(self):
        from retrieval.query_parser import QueryParser

        parser = QueryParser()
        tool_router = AgriToolRouter(api_client=MagicMock())
        router = ExecutionModeRouter(tool_router=tool_router, crag_controller=self.crag)

        # 1. 明显域外问题 -> fast_rag 快速安全拒答
        p_ood = parser.parse("今天比特币价格是多少？")
        d_ood = router.decide("今天比特币价格是多少？", parsed=p_ood, has_image=False)
        self.assertEqual(d_ood.mode, "fast_rag")
        self.assertIn("explicit_ood", d_ood.signals)

        # 2. 简单品种简介 -> fast_rag
        p_simple = parser.parse("桂味荔枝有什么特点？")
        d_simple = router.decide("桂味荔枝有什么特点？", parsed=p_simple, has_image=False)
        self.assertEqual(d_simple.mode, "fast_rag")

        # 3. 采前用药/症状/带图/预警 -> agent_loop
        p_complex = parser.parse("果子长白毛了还有3天采摘，能打什么药？")
        d_complex = router.decide("果子长白毛了还有3天采摘，能打什么药？", parsed=p_complex, has_image=False)
        self.assertEqual(d_complex.mode, "agent_loop")
        self.assertIn("pesticide_safety_sensitive", d_complex.signals)
        self.assertIn("symptom_diagnosis", d_complex.signals)

        # 4. 显式强制指定 mode 必须覆盖自动判断
        d_force = router.decide("桂味荔枝有什么特点？", parsed=p_simple, requested_mode="agent_loop")
        self.assertEqual(d_force.mode, "agent_loop")
        d_force_fast = router.decide("带图看病", parsed=p_complex, has_image=True, requested_mode="fast_rag")
        self.assertEqual(d_force_fast.mode, "fast_rag")

    def test_agent_loop_multistep_vision_to_kb_to_safety_trajectory(self):
        mock_api = MagicMock()
        mock_api.detect_guoshi.return_value = {"counts": {"green": 1, "semi_ripe": 3, "ripe": 9}}
        registry = self._build_registry(api_client=mock_api)

        scripted_client = _ScriptedOpenAIClient([
            # Step 1: 先看图
            _make_fake_response(tool_calls=[
                {"id": "c1", "name": "analyze_orchard_image", "arguments": {"task_type": "auto"}}
            ]),
            # Step 2: 根据视觉识别结果（成熟期）检索知识库
            _make_fake_response(tool_calls=[
                {"id": "c2", "name": "search_agronomy_kb", "arguments": {"query": "荔枝成熟期 蒂蛀虫 氯虫苯甲酰胺"}}
            ]),
            # Step 3: 拟定方案并先自检安全护栏
            _make_fake_response(tool_calls=[
                {
                    "id": "c3",
                    "name": "verify_pesticide_safety",
                    "arguments": {
                        "draft_plan": "建议选用20%氯虫苯甲酰胺悬浮剂防治，注意7天安全间隔期。",
                        "phenology_stage": "成熟期",
                    },
                }
            ]),
            # Step 4: 最终交付
            _make_fake_response(
                content="核心结论：图片显示果园已进入成熟期，推荐选用20%氯虫苯甲酰胺悬浮剂按规程防控并严格遵守7天安全间隔期。[1]"
            ),
        ])

        loop = LycheeAgentLoop(tool_registry=registry, openai_client=scripted_client, model="qwen3.8-flash", max_steps=6)
        ctx = AgentSessionContext(
            query="帮我看看这串荔枝熟没熟，现在怎么防控虫害？",
            retrieval_query="帮我看看这串荔枝熟没熟，现在怎么防控虫害？",
            image_bytes=b"fake-img",
            intent="pest_diagnosis",
        )
        res = loop.run(ctx)

        tool_order = [t["tool"] for t in res.tool_calls]
        self.assertEqual(tool_order, ["analyze_orchard_image", "search_agronomy_kb", "verify_pesticide_safety"])
        self.assertEqual(res.phenology["name"], "成熟期")
        self.assertTrue(res.final_safety_passed)
        self.assertEqual(res.safety_revisions, 0)
        self.assertEqual(len(res.sources), 1)
        self.assertGreater(res.token_usage["total_tokens"], 0)

    def test_agent_loop_mandatory_safety_gate_self_correction(self):
        """验证强制安全闸门能拦截首稿禁用药，并驱动 Agent Loop 重检替代方案后合规交付"""
        registry = self._build_registry()
        scripted_client = _ScriptedOpenAIClient([
            # Step 1: 先查知识库
            _make_fake_response(tool_calls=[
                {"id": "c1", "name": "search_agronomy_kb", "arguments": {"query": "蒂蛀虫 用什么药"}}
            ]),
            # Step 2: 模型首稿违规推荐禁用药“毒死蜱”
            _make_fake_response(
                content="核心结论：建议喷施毒死蜱40%乳油1000倍液防治荔枝蒂蛀虫。[1]"
            ),
            # Step 3: 被安全闸门驳回后，查询知识图谱找替代方案
            _make_fake_response(tool_calls=[
                {"id": "c2", "name": "query_lychee_kg", "arguments": {"query": "毒死蜱 替代 蒂蛀虫"}}
            ]),
            # Step 4: 重写为合规方案
            _make_fake_response(
                content="核心结论：果树已严禁使用毒死蜱，请改用20%氯虫苯甲酰胺悬浮剂合规防治，并严格遵守7天安全间隔期。[1][2]"
            ),
        ])

        loop = LycheeAgentLoop(tool_registry=registry, openai_client=scripted_client, model="qwen3.8-flash", max_steps=6)
        ctx = AgentSessionContext(
            query="蒂蛀虫打什么药效果最好？",
            retrieval_query="蒂蛀虫打什么药效果最好？",
            phenology={"name": "幼果期"},
            intent="pest_diagnosis",
        )
        res = loop.run(ctx)

        self.assertFalse(res.first_draft_safety_passed)
        self.assertTrue(res.final_safety_passed)
        self.assertEqual(res.safety_revisions, 1)
        self.assertTrue(any(e.get("phase") == "safety_gate_reject" for e in res.agent_trace))
        self.assertIn("氯虫苯甲酰胺", res.answer)
        self.assertNotIn("【用药安全护栏提示】", res.answer)

    def test_agent_loop_duplicate_call_guard_and_max_steps_convergence(self):
        registry = self._build_registry()
        # 故意以相同参数重复调用 search_agronomy_kb，触发重复熔断，第 3 步禁用 tools 并收敛输出
        scripted_client = _ScriptedOpenAIClient([
            _make_fake_response(tool_calls=[{"id": "c1", "name": "search_agronomy_kb", "arguments": {"query": "霜疫霉"}}]),
            _make_fake_response(tool_calls=[{"id": "c2", "name": "search_agronomy_kb", "arguments": {"query": "霜疫霉"}}]),
            _make_fake_response(content="核心结论：已依据现有证据收敛给出防治方案。[1]"),
        ])

        loop = LycheeAgentLoop(
            tool_registry=registry,
            openai_client=scripted_client,
            model="qwen3.8-flash",
            max_steps=4,
            max_duplicate_blocks=1,
        )
        ctx = AgentSessionContext(query="霜疫霉病怎么办", retrieval_query="霜疫霉病怎么办")
        res = loop.run(ctx)

        self.assertTrue(any(e.get("phase") == "duplicate_blocked" for e in res.agent_trace))
        # 第 3 步因达到 max_duplicate_blocks=1，不再向 LLM 下发 tools，促使其收敛作答
        self.assertEqual(len(scripted_client.calls), 3)
        self.assertNotIn("tools", scripted_client.calls[2])
        self.assertEqual(len(res.tool_calls), 1)
        self.assertIn("收敛", res.answer)

    def test_agent_loop_tool_graceful_degradation_no_image_and_timeout(self):
        mock_api = MagicMock()

        def slow_forecast(*args, **kwargs):
            time.sleep(0.3)
            return {"risk_level": "高"}

        mock_api.predict_shuangyimeibing.side_effect = slow_forecast
        registry = self._build_registry(api_client=mock_api, timeout=0.05)
        ctx = AgentSessionContext(query="霜疫霉预警", retrieval_query="霜疫霉预警", image_bytes=None)

        no_img_res = registry.execute("analyze_orchard_image", {"task_type": "auto"}, ctx)
        self.assertEqual(no_img_res["status"], "no_image")

        timeout_res = registry.execute("check_agri_forecast", {"forecast_type": "shuangyimeibing", "city": "从化"}, ctx)
        self.assertEqual(timeout_res["status"], "degraded")
        self.assertIn("超时", timeout_res["prediction"]["error"])

    def test_fastapi_agent_mode_and_sse_agent_step_events(self):
        import main
        import rag_chain

        fake_result = rag_chain.RAGResult(
            answer="核心结论：Agent Loop 验证通过。[1]",
            sources=[{
                "ref_id": 1,
                "source": "规程.md",
                "chunk_id": "c1",
                "text_preview": "参考内容",
                "retrieval_paths": ["vector", "bm25", "kg"],
                "rerank_score": 0.92,
            }],
            intent="pest_diagnosis",
            confidence=0.9,
            conversation_id="conv-agent-1",
            retrieval_paths_used=["vector", "bm25", "kg"],
            phenology={"name": "成熟期"},
            latency=0.8,
            stage_timings={"agent_loop": 0.75},
            crag_action="correct",
            verification={"safety": {"passed": True}},
            tool_calls=[{"tool": "search_agronomy_kb", "status": "ok"}],
            execution_mode="agent_loop",
            agent_trace=[{"step": 1, "phase": "tool_call", "tool": "search_agronomy_kb", "status": "ok"}],
            safety_revisions=1,
            token_usage={"prompt_tokens": 300, "completion_tokens": 120, "total_tokens": 420},
        )

        class _FakePipeline:
            def run(self, **kwargs):
                self.last_run_kwargs = kwargs
                return fake_result

            async def run_stream(self, **kwargs):
                yield {"type": "agent_step", "data": {"step": 1, "phase": "tool_call", "tool": "search_agronomy_kb"}}
                yield {"type": "sources", "data": fake_result.sources}
                yield {"type": "chunk", "data": {"text": fake_result.answer}}
                yield {
                    "type": "done",
                    "data": {
                        "execution_mode": "agent_loop",
                        "safety_revisions": 1,
                        "agent_trace": fake_result.agent_trace,
                        "token_usage": fake_result.token_usage,
                    },
                }

        fake_pipe = _FakePipeline()
        orig_get_pipeline = rag_chain.get_pipeline
        try:
            rag_chain.get_pipeline = lambda: fake_pipe
            client = TestClient(main.app)

            resp = client.post("/api/query", json={"query": "蒂蛀虫打什么药？", "mode": "agent_loop"})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["execution_mode"], "agent_loop")
            self.assertEqual(body["safety_revisions"], 1)
            self.assertEqual(len(body["agent_trace"]), 1)
            self.assertEqual(body["token_usage"]["total_tokens"], 420)
            self.assertEqual(fake_pipe.last_run_kwargs["mode"], "agent_loop")

            stream_resp = client.post("/api/query/stream", json={"query": "蒂蛀虫打什么药？", "mode": "agent_loop"})
            self.assertEqual(stream_resp.status_code, 200)
            raw_sse = stream_resp.text
            self.assertIn('"type": "agent_step"', raw_sse)
            self.assertIn('"execution_mode": "agent_loop"', raw_sse)
        finally:
            rag_chain.get_pipeline = orig_get_pipeline


if __name__ == "__main__":
    unittest.main()
