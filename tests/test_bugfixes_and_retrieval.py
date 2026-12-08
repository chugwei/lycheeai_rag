"""
Phase 1 & 2 测试：核心 Bug 修复、物候期过滤与软回退、jieba 领域分词、
KG 子图检索、DomainLearner 暂存晋升闭环、以及多轮 QueryRewriter。
"""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from config.settings import Config
from data_pipeline.bm25_indexer import BM25Indexer
from data_pipeline.models import Chunk
from retrieval.domain_expander import DomainExpander
from retrieval.domain_learner import DomainLearner
from retrieval.fusion import DynamicWeightAdjuster
from retrieval.kg_retriever import KGRetriever
from retrieval.query_parser import QueryParser
from retrieval.query_rewriter import QueryRewriter
from retrievers import BM25Retriever


class BugfixAndRetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Config.load()

    def test_explicit_query_phenology_overrides_system_date(self):
        parser = QueryParser()
        # 无论系统日期是几月，显式提问“开花期”与“还有3天采摘”都必须优先于 date.today()
        res1 = parser.parse("开花期荔枝怎么管理？", phenology_date="2026-12-05")
        self.assertEqual(res1["phenology"]["name"], "开花期")
        self.assertEqual(res1["phenology"]["source"], "query")
        self.assertEqual(res1["intent"], "agronomy_advice")

        res2 = parser.parse("还有3天采摘，蒂蛀虫严重打什么药？", phenology_date="2026-03-15")
        self.assertEqual(res2["days_to_harvest"], 3)
        self.assertEqual(res2["phenology"]["name"], "成熟期")

    def test_agronomy_advice_triggers_phenology_filter_and_soft_fallback(self):
        from rag_chain import LangChainRAGPipeline
        pipe = LangChainRAGPipeline(init_models=False)
        # 模拟过滤条件下仅 1 条结果 (<3)，验证自动触发软过滤回退并放宽至 >=3 条
        call_filters = []

        def fake_retrieve(query, vector_retriever, bm25_retriever, kg_retriever=None, filters=None, **kwargs):
            call_filters.append(dict(filters or {}))
            from langchain_core.documents import Document as LCDoc
            if filters:
                return {"vector": [LCDoc(page_content="过滤后仅1条", metadata={"chunk_id": "f1", "source": "a.md"})], "bm25": [], "kg": []}
            return {
                "vector": [
                    LCDoc(page_content="过滤后仅1条", metadata={"chunk_id": "f1", "source": "a.md"}),
                    LCDoc(page_content="未过滤补充2", metadata={"chunk_id": "u2", "source": "b.md"}),
                    LCDoc(page_content="未过滤补充3", metadata={"chunk_id": "u3", "source": "c.md"}),
                ],
                "bm25": [],
                "kg": [],
            }

        import rag_chain
        orig = rag_chain.parallel_retrieve
        try:
            rag_chain.parallel_retrieve = fake_retrieve
            docs, _ = pipe._retrieve_fuse_and_rerank(
                retrieval_query="开花期荔枝怎么施肥",
                intent="agronomy_advice",
                phenology_info={"name": "开花期"},
                query_lang="zh",
                has_domain_terms=True,
                filters={"phenology_stage": "开花期"},
                expansion_queries=None,
                stage_timings={},
            )
            self.assertEqual(len(call_filters), 2)
            self.assertEqual(call_filters[0].get("phenology_stage"), "开花期")
            self.assertEqual(call_filters[1], {})
            self.assertGreaterEqual(len(docs), 3)
        finally:
            rag_chain.parallel_retrieve = orig

    def test_jieba_domain_dict_preserves_domain_terms(self):
        bm25 = BM25Indexer(use_domain_dict=True)
        tokens = bm25._tokenize("桂味荔枝感染霜疫霉病可用吡唑醚菌酯，禁用毒死蜱", language="zh")
        self.assertIn("霜疫霉病", tokens)
        self.assertIn("吡唑醚菌酯", tokens)
        self.assertIn("毒死蜱", tokens)

    def test_bm25_retriever_deduplicates_identical_queries(self):
        mock_idx = MagicMock()
        mock_idx.search.return_value = [{"id": "c1", "text": "t1", "source": "s.md", "score": 2.0, "metadata": {}}]
        import retrievers
        orig = retrievers._bm25_indexer
        try:
            retrievers._bm25_indexer = mock_idx
            ret = BM25Retriever(top_k=10)
            ret._get_relevant_documents("霜疫霉病", expansion_queries=["霜疫霉病", "荔枝霜疫霉"])
            called_queries = [c.kwargs["query"] for c in mock_idx.search.call_args_list]
            self.assertEqual(called_queries, ["霜疫霉病", "荔枝霜疫霉"])
        finally:
            retrievers._bm25_indexer = orig

    def test_dynamic_weights_normalized_over_active_paths(self):
        w = DynamicWeightAdjuster.adjust(
            "relation_reasoning",
            phenology_info={"name": "开花期"},
            has_domain_terms=True,
            active_paths=["vector", "bm25", "kg"],
        )
        self.assertEqual(set(w.keys()), {"vector", "bm25", "kg"})
        self.assertAlmostEqual(sum(w.values()), 3.0, places=2)
        self.assertGreater(w["kg"], w["vector"])

    def test_kg_retriever_colloquial_and_2hop(self):
        kg = KGRetriever(top_k=8)
        docs = kg.search("果子长白毛了怎么回事？用什么药？")
        self.assertTrue(len(docs) >= 1)
        self.assertTrue(any("霜疫霉病" in d["text"] for d in docs))
        self.assertTrue(any("安全间隔期" in d["text"] for d in docs))

    def test_domain_learner_staging_promotion_and_invoke_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            dict_file = Path(tmp) / "domain_dict.json"
            dict_file.write_text(
                json.dumps({"synonyms": {}, "colloquial": {"霜疫霉病": ["叶子长白毛"]}, "abbreviations": {}, "stage_aliases": {}, "learned": {}}),
                encoding="utf-8",
            )
            staging_file = Path(tmp) / "staging.json"
            expander = DomainExpander(dict_path=str(dict_file))
            # 模拟 LangChain ChatOpenAI 的 .invoke() 接口
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = MagicMock(
                content='{"match": true, "standard": "霜疫霉病", "confidence": 0.91}'
            )
            learner = DomainLearner(expander, llm_client=mock_llm, staging_path=str(staging_file))

            # 纯口语 query（query 本身不含标准病害名，但检索文档包含霜疫霉病）
            docs = [{"text": "霜疫霉病危害果实", "metadata": {"entities": ["霜疫霉病"]}}]
            learner.maybe_learn("果皮起白霜烂掉了怎么治", [], "建议防治霜疫霉病", retrieved_docs=docs)
            # 第 1 次命中仅进入暂存，尚未晋升
            self.assertTrue(staging_file.exists())
            self.assertEqual(expander.learned.get("霜疫霉病", []), [])

            # 第 2 次命中达到 auto_promote_min_hits=2，自动晋升至 domain_dict.json['learned']
            learner.maybe_learn("果皮起白霜烂掉了怎么治", [], "建议防治霜疫霉病", retrieved_docs=docs)
            self.assertTrue(len(expander.learned.get("霜疫霉病", [])) >= 1)

    def test_domain_expander_thread_safe_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            dict_file = Path(tmp) / "domain_dict.json"
            dict_file.write_text(
                json.dumps({"synonyms": {}, "colloquial": {}, "abbreviations": {}, "stage_aliases": {}, "learned": {}}),
                encoding="utf-8",
            )
            expander = DomainExpander(dict_path=str(dict_file))

            def worker(idx):
                expander.learn_term(f"q_{idx}", f"俗称{idx}", "霜疫霉病", 0.9)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            saved = json.loads(dict_file.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["learned"]["霜疫霉病"]), 10)

    def test_multi_turn_query_rewriter(self):
        parser = QueryParser()
        rewriter = QueryRewriter(parser=parser)
        history = [{"user": "荔枝霜疫霉病怎么防治？", "assistant": "可选用吡唑醚菌酯。"}]
        last_ents = parser.extract_entities("荔枝霜疫霉病怎么防治？")

        rewritten, changed = rewriter.rewrite("那开花期能打吗？", history=history, last_entities=last_ents)
        self.assertTrue(changed)
        self.assertIn("霜疫霉病", rewritten)
        self.assertIn("开花期", rewritten)

        rewritten2, changed2 = rewriter.rewrite("它能和波尔多液混用吗？", history=history, last_entities=last_ents)
        self.assertTrue(changed2)
        self.assertIn("霜疫霉病", rewritten2)


if __name__ == "__main__":
    unittest.main()
