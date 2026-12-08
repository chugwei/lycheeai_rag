"""
语义缓存 (SemanticCache) — 降低高频相似问答延迟，按上下文键严格隔离

缓存隔离键：(intent, phenology_stage, has_image, tool_signature)
只有上下文隔离键一致且 Query 归一化向量余弦相似度 >= 0.96 且未过 TTL 才命中。
"""
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np


@dataclass
class _CacheEntry:
    key_tuple: Tuple[str, str, bool, str]
    query: str
    embedding: np.ndarray
    value: Any
    created_at: float
    last_access: float


class SemanticCache:
    """线程安全的轻量余弦相似度 LRU + TTL 缓存"""

    def __init__(
        self,
        similarity_threshold: float = 0.96,
        max_entries: int = 256,
        ttl_seconds: float = 1800.0,
        embed_fn: Optional[Callable[[str], np.ndarray]] = None,
    ):
        self.similarity_threshold = float(similarity_threshold)
        self.max_entries = int(max_entries)
        self.ttl_seconds = float(ttl_seconds)
        self._embed_fn = embed_fn
        self._entries: Dict[str, _CacheEntry] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def set_embed_fn(self, embed_fn: Callable[[str], np.ndarray]):
        self._embed_fn = embed_fn

    def _encode(self, query: str) -> Optional[np.ndarray]:
        if self._embed_fn is None:
            return None
        vec = np.asarray(self._embed_fn(query), dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def get(
        self,
        query: str,
        intent: str,
        phenology_stage: Optional[str],
        has_image: bool = False,
        tool_signature: str = "",
    ) -> Optional[Any]:
        """尝试从语义缓存命中历史结果"""
        if not query or self._embed_fn is None:
            self.misses += 1
            return None

        ctx_key = (intent or "", phenology_stage or "", bool(has_image), tool_signature or "")
        q_emb = self._encode(query)
        if q_emb is None:
            self.misses += 1
            return None

        now = time.time()
        with self._lock:
            expired = [k for k, e in self._entries.items() if now - e.created_at > self.ttl_seconds]
            for k in expired:
                del self._entries[k]

            best_key = None
            best_sim = -1.0
            for k, entry in self._entries.items():
                if entry.key_tuple != ctx_key:
                    continue
                sim = float(np.dot(q_emb, entry.embedding))
                if sim >= self.similarity_threshold and sim > best_sim:
                    best_sim = sim
                    best_key = k

            if best_key is not None:
                entry = self._entries[best_key]
                entry.last_access = now
                self.hits += 1
                return entry.value

            self.misses += 1
            return None

    def put(
        self,
        query: str,
        intent: str,
        phenology_stage: Optional[str],
        value: Any,
        has_image: bool = False,
        tool_signature: str = "",
    ):
        """写入缓存（LRU 淘汰）"""
        if not query or self._embed_fn is None:
            return
        q_emb = self._encode(query)
        if q_emb is None:
            return

        ctx_key = (intent or "", phenology_stage or "", bool(has_image), tool_signature or "")
        cache_id = f"{ctx_key}::{query[:120]}"
        now = time.time()
        with self._lock:
            if len(self._entries) >= self.max_entries and cache_id not in self._entries:
                oldest_key = min(self._entries, key=lambda k: self._entries[k].last_access)
                del self._entries[oldest_key]
            self._entries[cache_id] = _CacheEntry(
                key_tuple=ctx_key,
                query=query,
                embedding=q_emb,
                value=value,
                created_at=now,
                last_access=now,
            )

    def clear(self):
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0
