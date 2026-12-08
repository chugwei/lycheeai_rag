"""
Phase 4 & API 契约测试：多模态工具路由、超时降级、语义缓存隔离、FastAPI 端点契约
"""
import time
import unittest
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

from agents.agri_tool_router import AgriToolRouter
from config.settings import Config
from retrieval.semantic_cache import SemanticCache


class AgentRouterAndAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Config.load()

    def test_vision_and_prediction_auto_routing(self):
        mock_client = MagicMock()
        mock_client.detect_guoshi.return_value = {"counts": {"green": 1, "semi_ripe": 2, "ripe": 10}}
        mock_client.predict_shuangyimeibing.return_value = {"orchard_risk_level": "高", "orchard_survival_prob": 0.88}

        router = AgriToolRouter(api_client=mock_client, timeout=2.0)
        res = router.plan_and_execute(
            query="从化最近连续阴雨，帮我看看这串果子熟没熟以及霜疫霉病风险高不高？",
            image_bytes=b"img_bytes",
            image_api_type="auto",
        )
        self.assertEqual(res.plan.vision_tool, "guoshi")
        self.assertIn("predict_shuangyimeibing", res.plan.prediction_tools)
        self.assertEqual(res.plan.city_code, "440117")
        self.assertEqual(res.phenology_override, "成熟期")
        self.assertTrue(any("霜疫霉病" in q for q in res.feedback_queries))
        self.assertTrue(any("安全间隔期" in q for q in res.feedback_queries))

    def test_tool_router_timeout_graceful_degradation(self):
        mock_client = MagicMock()

        def slow_api(*args, **kwargs):
            time.sleep(0.5)
            return {"orchard_risk_level": "高"}

        mock_client.predict_shuangyimeibing.side_effect = slow_api
        router = AgriToolRouter(api_client=mock_client, timeout=0.05)
        res = router.plan_and_execute("最近连续阴雨霜疫霉病风险高吗？", image_bytes=None)
        self.assertEqual(len(res.tool_calls), 1)
        self.assertEqual(res.tool_calls[0]["status"], "timeout")
        self.assertIn("超时", res.prediction_results["predict_shuangyimeibing"]["error"])

    def test_semantic_cache_hits_and_isolates_by_phenology(self):
        def fake_embed(text: str):
            # 构造相同语义的高相似向量与不同句子的正交向量
            if "霜疫" in text:
                return np.array([1.0, 0.05, 0.0], dtype=np.float32)
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)

        cache = SemanticCache(similarity_threshold=0.95, max_entries=16, ttl_seconds=60, embed_fn=fake_embed)
        cache.put("荔枝霜疫霉病怎么防治", intent="pest_diagnosis", phenology_stage="幼果期", value="A_幼果")

        # 同物候期高度相似问题命中
        self.assertEqual(
            cache.get("霜疫霉病如何防治？", intent="pest_diagnosis", phenology_stage="幼果期"),
            "A_幼果",
        )
        # 不同物候期必须严格隔离，不能误命中！
        self.assertIsNone(
            cache.get("霜疫霉病如何防治？", intent="pest_diagnosis", phenology_stage="成熟期")
        )

    def test_fastapi_endpoints_backward_compatible_and_new_fields(self):
        import main
        import rag_chain

        fake_result = rag_chain.RAGResult(
            answer="核心结论：测试回答。[1]",
            sources=[{
                "ref_id": 1,
                "source": "荔枝霜疫霉病防治技术.md",
                "chunk_id": "c1",
                "text_preview": "测试片段",
                "retrieval_paths": ["vector", "bm25", "kg"],
                "rerank_score": 0.91,
            }],
            intent="pest_diagnosis",
            confidence=0.88,
            conversation_id="conv-1",
            retrieval_paths_used=["vector", "bm25", "kg"],
            phenology={"name": "幼果期"},
            latency=0.25,
            stage_timings={"retrieval": 0.1},
            rewritten_query="霜疫霉病 开花期能打吗？",
            crag_action="correct",
            verification={"crag": {"action": "correct"}, "safety": {"passed": True}},
            tool_calls=[{"kind": "vision", "tool": "guoshi", "status": "ok"}],
            cache_hit=False,
        )
        fake_pipe = MagicMock()
        fake_pipe.run.return_value = fake_result

        orig_get_pipeline = rag_chain.get_pipeline
        try:
            rag_chain.get_pipeline = lambda: fake_pipe
            # TestClient 不触发重模型预加载 lifespan，只测试路由与序列化契约
            client = TestClient(main.app)

            resp = client.post("/api/query", json={"query": "霜疫霉病怎么治？"})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["crag_action"], "correct")
            self.assertIn("verification", body)
            self.assertEqual(body["sources"][0]["chunk_id"], "c1")

            resp_img = client.post(
                "/api/query/image",
                data={"query": "看看熟没熟"},
                files={"image": ("test.jpg", b"fakejpg", "image/jpeg")},
            )
            self.assertEqual(resp_img.status_code, 200)
            self.assertEqual(fake_pipe.run.call_args.kwargs["image_api_type"], "auto")
        finally:
            rag_chain.get_pipeline = orig_get_pipeline


if __name__ == "__main__":
    unittest.main()
