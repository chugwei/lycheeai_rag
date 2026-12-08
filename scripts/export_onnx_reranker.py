"""
将 bge-reranker-base（或领域微调模型）导出为 ONNX 并执行 INT8 动态量化
"""
import argparse
import sys
from pathlib import Path

import torch
from loguru import logger
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Config, get_config


def export_reranker_onnx(model_source: str = None, out_dir: str = None, max_length: int = 384):
    Config.load()
    cache_dir = get_config("embedding.cache_dir", "./indexes/model_cache")
    src = model_source or get_config("reranker.model_name", "BAAI/bge-reranker-base")
    target_dir = Path(out_dir or get_config("reranker.onnx_dir", "./indexes/onnx_reranker"))
    target_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = target_dir / "model.onnx"
    int8_path = target_dir / "model_int8.onnx"

    logger.info(f"加载源模型: {src}")
    tokenizer = AutoTokenizer.from_pretrained(src, cache_dir=cache_dir)
    model = AutoModelForSequenceClassification.from_pretrained(src, cache_dir=cache_dir)
    model.eval()
    tokenizer.save_pretrained(str(target_dir))

    dummy = tokenizer(
        ["荔枝霜疫霉病怎么防治？"],
        ["防治荔枝霜疫霉病可选用吡唑醚菌酯或精甲霜灵·锰锌。"],
        padding="max_length",
        truncation=True,
        max_length=min(128, max_length),
        return_tensors="pt",
    )

    input_names = ["input_ids", "attention_mask"]
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }
    args = (dummy["input_ids"], dummy["attention_mask"])

    logger.info(f"导出 ONNX FP32 -> {fp32_path}")
    torch.onnx.export(
        model,
        args,
        str(fp32_path),
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
    )

    logger.info(f"执行 ONNX INT8 动态量化 -> {int8_path}")
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        extra_options={"MatMulConstBOnly": True},
    )

    logger.info(
        f"导出完成: FP32={fp32_path.stat().st_size / 1e6:.1f}MB, "
        f"INT8={int8_path.stat().st_size / 1e6:.1f}MB"
    )
    return fp32_path, int8_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    export_reranker_onnx(model_source=args.model, out_dir=args.out_dir)
