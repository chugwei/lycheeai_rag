"""
多后端加速 Reranker - 封装为 LangChain BaseDocumentCompressor

支持后端:
- cuda_fp16 : PyTorch + CUDA FP16（GTX 1650 实测 < 0.25s）
- onnx_int8 : ONNX Runtime 动态 INT8 量化（CPU 场景比 Torch FP32 快 5-15x）
- torch_cpu : PyTorch CPU FP32（兜底）
- auto      : CUDA 可用选 cuda_fp16，否则优先加载已导出的 onnx_int8，再兜底 torch_cpu

同时提供：
- prune_candidates() : RRF 分数崖断动态剪枝，减少精排候选冗余计算
- score_pairs()      : 暴露批量打分接口供 FaithfulnessVerifier 复用同一模型实例
"""
import math
import os
import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document as LCDocument
from langchain_core.documents.compressor import BaseDocumentCompressor
from loguru import logger

from config.settings import get_config


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


class FlagEmbeddingReranker(BaseDocumentCompressor):
    """
    多后端交叉编码器精排组件（兼容原 FlagEmbeddingReranker 类名与 BaseDocumentCompressor 接口）
    """

    model: Any = None
    tokenizer: Any = None
    ort_session: Any = None
    active_backend: str = "uninitialized"
    active_model_name: str = ""
    top_k: int = 5
    max_length: int = 384
    batch_size: int = 16
    _available: bool = True

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, top_k: int = None, backend: str = None, model_path: str = None, **kwargs):
        super().__init__(**kwargs)
        self.top_k = top_k or int(get_config("reranker.top_k", 5))
        self.max_length = int(get_config("reranker.max_length", 384))
        self.batch_size = int(get_config("reranker.batch_size", 16))
        requested_backend = backend or get_config("reranker.backend", "auto")
        self._load_model(requested_backend=requested_backend, override_model_path=model_path)

    def _resolve_model_source(self, override_model_path: Optional[str] = None) -> str:
        if override_model_path:
            return override_model_path
        if get_config("reranker.use_finetuned", False):
            ft_path = Path(get_config("reranker.finetuned_model_path", "./indexes/models/lychee-bge-reranker-ft"))
            if ft_path.exists() and (ft_path / "config.json").exists():
                return str(ft_path)
        return get_config("reranker.model_name", "BAAI/bge-reranker-base")

    def _load_tokenizer(self, model_source: str, cache_dir: Optional[str]):
        from transformers import AutoTokenizer
        try:
            return AutoTokenizer.from_pretrained(model_source, cache_dir=cache_dir, local_files_only=True)
        except Exception as local_exc:
            if os.environ.get("HF_HUB_OFFLINE") == "1":
                raise local_exc
            logger.info(f"本地未缓存分词器，下载中: {model_source}")
            return AutoTokenizer.from_pretrained(model_source, cache_dir=cache_dir, local_files_only=False)

    def _load_torch_model(self, model_source: str, cache_dir: Optional[str], use_cuda: bool, use_fp16: bool):
        import torch
        from transformers import AutoModelForSequenceClassification

        try:
            mdl = AutoModelForSequenceClassification.from_pretrained(
                model_source, cache_dir=cache_dir, local_files_only=True
            )
        except Exception as local_exc:
            if os.environ.get("HF_HUB_OFFLINE") == "1":
                raise local_exc
            logger.info(f"本地未缓存 Reranker 权重，下载中: {model_source}")
            mdl = AutoModelForSequenceClassification.from_pretrained(
                model_source, cache_dir=cache_dir, local_files_only=False
            )

        mdl.eval()
        if use_cuda:
            mdl = mdl.to("cuda:0")
            if use_fp16:
                mdl = mdl.half()
        return mdl

    def _load_model(self, requested_backend: str = "auto", override_model_path: Optional[str] = None):
        try:
            import torch
            from utils.device import get_device

            model_source = self._resolve_model_source(override_model_path)
            self.active_model_name = model_source
            cache_dir = get_config("embedding.cache_dir", "./indexes/model_cache")
            onnx_dir = Path(get_config("reranker.onnx_dir", "./indexes/onnx_reranker"))
            int8_path = onnx_dir / "model_int8.onnx"
            fp32_onnx_path = onnx_dir / "model.onnx"

            cuda_ok = (get_device() == "cuda") and torch.cuda.is_available()

            if requested_backend == "auto":
                if cuda_ok:
                    gpu_name = torch.cuda.get_device_name(0).upper()
                    cap = torch.cuda.get_device_capability(0)
                    # GTX 16xx (TU116/TU117) 与 Pascal 无 FP16 Tensor Core，实测 FP32 比 FP16 快 3.2x
                    if "GTX 16" in gpu_name or cap[0] < 7:
                        target = "cuda_fp32"
                    else:
                        target = "cuda_fp16"
                elif int8_path.exists():
                    target = "onnx_int8"
                else:
                    target = "torch_cpu"
            else:
                target = requested_backend

            if target == "onnx_int8":
                onnx_file = int8_path if int8_path.exists() else fp32_onnx_path
                if not onnx_file.exists():
                    raise FileNotFoundError(f"ONNX Reranker 文件不存在: {onnx_file}")
                import onnxruntime as ort
                tok_src = str(onnx_dir) if (onnx_dir / "tokenizer.json").exists() else model_source
                self.tokenizer = self._load_tokenizer(tok_src, cache_dir)
                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                intra_threads = max(1, min(8, (os.cpu_count() or 4)))
                sess_opts.intra_op_num_threads = intra_threads
                self.ort_session = ort.InferenceSession(
                    str(onnx_file), sess_options=sess_opts, providers=["CPUExecutionProvider"]
                )
                self.model = None
                self.active_backend = "onnx_int8" if onnx_file == int8_path else "onnx_fp32"
                logger.info(f"Reranker 已加载 ({self.active_backend}): {onnx_file}")
                return

            use_cuda = target in ("cuda_fp16", "cuda_fp32") and cuda_ok
            use_fp16 = bool(target == "cuda_fp16" and use_cuda and get_config("reranker.use_fp16", True))
            self.tokenizer = self._load_tokenizer(model_source, cache_dir)
            self.model = self._load_torch_model(model_source, cache_dir, use_cuda=use_cuda, use_fp16=use_fp16)
            self.ort_session = None
            if use_cuda:
                self.active_backend = "cuda_fp16" if use_fp16 else "cuda_fp32"
            else:
                self.active_backend = "torch_cpu"
            logger.info(f"Reranker 已加载 ({self.active_backend}): {model_source}")
        except Exception as e:
            logger.warning(f"Reranker 模型加载失败，将使用简化排序: {e}")
            self._available = False
            self.model = None
            self.ort_session = None
            self.active_backend = "fallback"

    def _enrich_for_rerank(self, doc: LCDocument) -> str:
        """丰富文档文本，帮助 Reranker 理解物候期与知识类型上下文"""
        parts = []
        metadata = doc.metadata or {}

        if metadata.get("phenology_stages"):
            stages = metadata["phenology_stages"]
            if isinstance(stages, str):
                stages = [s.strip() for s in stages.split(",") if s.strip()]
            if stages:
                parts.append(f"[物候期: {', '.join(stages)}]")

        if metadata.get("knowledge_type"):
            parts.append(f"[类型: {metadata['knowledge_type']}]")

        parts.append(doc.page_content)
        return " ".join(parts)

    def prune_candidates(self, documents: Sequence[LCDocument]) -> List[LCDocument]:
        """
        RRF 分数崖断动态剪枝：
        保留至少 prune_min_keep 条；超出部分当 rrf_score < top1 * ratio 时截断，并限制最大数量。
        """
        docs = list(documents)
        min_keep = int(get_config("reranker.prune_min_keep", 8))
        max_cand = int(get_config("reranker.prune_max_candidates", 14))
        ratio = float(get_config("reranker.prune_score_ratio", 0.45))

        if len(docs) <= min_keep:
            return docs

        top1 = docs[0].metadata.get("rrf_score", 0.0) if docs else 0.0
        if top1 <= 0:
            return docs[:max_cand]

        kept = []
        for idx, doc in enumerate(docs):
            if idx >= max_cand:
                break
            score = doc.metadata.get("rrf_score", 0.0)
            if idx < min_keep or score >= top1 * ratio:
                kept.append(doc)
            else:
                break
        return kept

    def score_pairs(self, pairs: List[Tuple[str, str]], normalize: bool = True) -> List[float]:
        """批量计算 (text_a, text_b) 相关度/蕴含分数，供精排与忠实度核验复用"""
        if not pairs:
            return []
        if not self._available or (self.model is None and self.ort_session is None):
            return [0.5 for _ in pairs]

        all_scores: List[float] = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i:i + self.batch_size]
            queries = [p[0] for p in batch]
            passages = [p[1] for p in batch]

            if self.ort_session is not None:
                enc = self.tokenizer(
                    queries,
                    passages,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="np",
                )
                ort_inputs = {}
                valid_names = {inp.name for inp in self.ort_session.get_inputs()}
                for k, v in enc.items():
                    if k in valid_names:
                        ort_inputs[k] = v.astype(np.int64)
                logits = self.ort_session.run(None, ort_inputs)[0]
                logits = np.asarray(logits).reshape(-1)
            else:
                import torch
                enc = self.tokenizer(
                    queries,
                    passages,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                device = next(self.model.parameters()).device
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.no_grad():
                    outputs = self.model(**enc)
                    logits = outputs.logits.view(-1).float().cpu().numpy()

            vals = _sigmoid(logits) if normalize else logits
            all_scores.extend(float(x) for x in vals)

        return all_scores

    def compress_documents(
        self,
        documents: Sequence[LCDocument],
        query: str,
        callbacks: Optional[CallbackManagerForRetrieverRun] = None,
        enable_pruning: bool = True,
    ) -> List[LCDocument]:
        """对候选文档进行精排，返回 top_k 文档"""
        if not documents:
            return []

        docs = self.prune_candidates(documents) if enable_pruning else list(documents)

        if not self._available or (self.model is None and self.ort_session is None):
            return self._fallback_rerank(docs)

        try:
            pairs = [(query, self._enrich_for_rerank(doc)) for doc in docs]
            scores = self.score_pairs(pairs, normalize=True)

            ranked = []
            for idx in np.argsort(scores)[::-1][:self.top_k]:
                doc = docs[int(idx)]
                new_metadata = {**doc.metadata, "rerank_score": float(scores[int(idx)])}
                ranked.append(LCDocument(
                    page_content=doc.page_content,
                    metadata=new_metadata,
                ))

            logger.info(f"Rerank 完成 ({self.active_backend}): {len(documents)}→{len(docs)}→{len(ranked)}")
            return ranked
        except Exception as e:
            logger.error(f"Rerank 失败，使用降级排序: {e}")
            return self._fallback_rerank(docs)

    def _fallback_rerank(self, docs: List[LCDocument]) -> List[LCDocument]:
        """降级排序：按 RRF 分数排序"""
        sorted_docs = sorted(
            docs,
            key=lambda x: x.metadata.get("rrf_score", x.metadata.get("score", 0)),
            reverse=True,
        )
        for doc in sorted_docs[:self.top_k]:
            doc.metadata["rerank_score"] = doc.metadata.get(
                "rrf_score", doc.metadata.get("score", 0)
            )
        return sorted_docs[:self.top_k]
