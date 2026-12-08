"""
自定义 Retriever - 向量 + BM25 + 知识图谱三路并行检索与 RRF 融合

封装 VectorSearcher、BM25Indexer、KGRetriever 为 LangChain BaseRetriever。
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document as LCDocument
from langchain_core.retrievers import BaseRetriever
from loguru import logger

# 模块级单例（Pydantic BaseRetriever 不允许 _ 开头的字段）
_vector_searcher = None
_bm25_indexer = None
_kg_retriever = None


def _get_vector_searcher():
    global _vector_searcher
    if _vector_searcher is None:
        from retrieval.vector_searcher import VectorSearcher
        _vector_searcher = VectorSearcher()
    return _vector_searcher


def _get_bm25_indexer():
    global _bm25_indexer
    if _bm25_indexer is None:
        from data_pipeline.bm25_indexer import BM25Indexer
        _bm25_indexer = BM25Indexer()
        _bm25_indexer.load()
    return _bm25_indexer


def _get_kg_retriever():
    global _kg_retriever
    if _kg_retriever is None:
        from retrieval.kg_retriever import KGRetriever
        _kg_retriever = KGRetriever()
    return _kg_retriever


class MilvusMySQLRetriever(BaseRetriever):
    """向量检索器（封装 VectorSearcher：支持 Chroma / Milvus / Milvus+MySQL）"""
    top_k: int = 20

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
        filters: Optional[dict] = None,
        expansion_queries: Optional[List[str]] = None,
    ) -> List[LCDocument]:
        try:
            results = _get_vector_searcher().search(
                query=query,
                top_k=self.top_k,
                filters=filters,
            )
            return self._to_langchain_docs(results)
        except Exception as e:
            logger.warning(f"向量检索失败: {e}")
            return []

    @staticmethod
    def _to_langchain_docs(results: List[dict]) -> List[LCDocument]:
        docs = []
        for r in results:
            metadata = {
                "source": r.get("source", ""),
                "page": r.get("page", 0),
                "score": r.get("score", 0),
                "chunk_id": r.get("id", ""),
                "retrieval_paths": ["vector"],
            }
            if "metadata" in r:
                metadata.update(r["metadata"])
            docs.append(LCDocument(
                page_content=r.get("text", ""),
                metadata=metadata,
            ))
        return docs


class BM25Retriever(BaseRetriever):
    """BM25 关键词检索器（封装 BM25Indexer + 自动查询去重）"""
    top_k: int = 20
    language: str = "auto"

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
        filters: Optional[dict] = None,
        expansion_queries: Optional[List[str]] = None,
    ) -> List[LCDocument]:
        try:
            # 保序去重：避免 expansion_queries 已含原始 query 时重复检索
            queries = []
            seen_q = set()
            for q in [query] + list(expansion_queries or []):
                q_norm = (q or "").strip()
                if q_norm and q_norm not in seen_q:
                    seen_q.add(q_norm)
                    queries.append(q_norm)

            all_results = []
            for q in queries:
                results = _get_bm25_indexer().search(
                    query=q,
                    top_k=self.top_k,
                    filters=filters,
                    language=self.language,
                )
                all_results.extend(results)

            seen = {}
            for r in all_results:
                cid = r.get("chunk_id", r.get("id", ""))
                if cid not in seen or r.get("score", 0) > seen[cid].get("score", 0):
                    seen[cid] = r

            deduplicated = sorted(seen.values(), key=lambda x: x.get("score", 0), reverse=True)
            return self._to_langchain_docs(deduplicated[:self.top_k])
        except Exception as e:
            logger.warning(f"BM25 检索失败: {e}")
            return []

    @staticmethod
    def _to_langchain_docs(results: List[dict]) -> List[LCDocument]:
        docs = []
        for r in results:
            metadata = {
                "source": r.get("source", ""),
                "page": r.get("page", 0),
                "score": r.get("score", 0),
                "chunk_id": r.get("id", ""),
                "retrieval_paths": ["bm25"],
            }
            if "metadata" in r:
                metadata.update(r["metadata"])
            docs.append(LCDocument(
                page_content=r.get("text", ""),
                metadata=metadata,
            ))
        return docs


def parallel_retrieve(
    query: str,
    vector_retriever: MilvusMySQLRetriever,
    bm25_retriever: BM25Retriever,
    kg_retriever=None,
    filters: Optional[dict] = None,
    expansion_queries: Optional[List[str]] = None,
    language: str = "zh",
    timings: Optional[dict] = None,
    enable_kg: bool = True,
) -> Dict[str, List[LCDocument]]:
    """
    并行执行 向量 + BM25 + 知识图谱 三路检索
    """
    results = {}

    def _vector_search():
        t0 = time.perf_counter()
        try:
            res = vector_retriever._get_relevant_documents(
                query, filters=filters, expansion_queries=expansion_queries
            )
        except Exception as e:
            logger.warning(f"向量检索失败: {e}")
            res = []
        if timings is not None:
            timings["vector"] = time.perf_counter() - t0
        return res

    def _bm25_search():
        t0 = time.perf_counter()
        try:
            res = bm25_retriever._get_relevant_documents(
                query, filters=filters, expansion_queries=expansion_queries
            )
        except Exception as e:
            logger.warning(f"BM25 检索失败: {e}")
            res = []
        if timings is not None:
            timings["bm25"] = time.perf_counter() - t0
        return res

    def _kg_search():
        t0 = time.perf_counter()
        try:
            retriever = kg_retriever or _get_kg_retriever()
            res = retriever._get_relevant_documents(
                query, filters=filters, expansion_queries=expansion_queries
            )
        except Exception as e:
            logger.warning(f"KG 检索失败: {e}")
            res = []
        if timings is not None:
            timings["kg"] = time.perf_counter() - t0
        return res

    workers = 3 if enable_kg else 2
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_vec = executor.submit(_vector_search)
        future_bm25 = executor.submit(_bm25_search)
        future_kg = executor.submit(_kg_search) if enable_kg else None
        results["vector"] = future_vec.result()
        results["bm25"] = future_bm25.result()
        if future_kg is not None:
            results["kg"] = future_kg.result()

    return results


def rrf_fusion(
    all_results: Dict[str, List[LCDocument]],
    weights: Optional[Dict[str, float]] = None,
    k: int = 60,
    top_k: int = 20,
) -> List[dict]:
    """
    RRF (Reciprocal Rank Fusion) 多路融合排序
    """
    if weights is None:
        weights = {"vector": 1.0, "bm25": 0.85, "kg": 1.1}

    doc_map: Dict[str, dict] = {}

    for path_name, docs in all_results.items():
        weight = weights.get(path_name, 1.0)
        for rank, doc in enumerate(docs):
            text = doc.page_content if hasattr(doc, "page_content") else doc.get("text", "")
            meta = doc.metadata if hasattr(doc, "metadata") else doc.get("metadata", {})
            source = meta.get("source", "") if isinstance(meta, dict) else ""
            chunk_id = meta.get("chunk_id", "") if isinstance(meta, dict) else ""
            doc_id = chunk_id or f"{source}::{hash(text[:200])}"

            if doc_id not in doc_map:
                doc_map[doc_id] = {
                    "text": text,
                    "source": source,
                    "page": meta.get("page", 0) if isinstance(meta, dict) else 0,
                    "metadata": meta if isinstance(meta, dict) else {},
                    "rrf_score": 0.0,
                    "retrieval_paths": [],
                }

            doc_map[doc_id]["rrf_score"] += weight / (k + rank + 1)
            if path_name not in doc_map[doc_id]["retrieval_paths"]:
                doc_map[doc_id]["retrieval_paths"].append(path_name)

    sorted_docs = sorted(doc_map.values(), key=lambda x: x["rrf_score"], reverse=True)
    return sorted_docs[:top_k]
