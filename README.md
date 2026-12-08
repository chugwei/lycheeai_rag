# LycheeAI 荔知君

面向荔枝种植垂直领域的**高可信双路径多模态诊断智能体与 Agentic RAG 系统**（Fast-Path RAG + 原生 Function-Calling Agent Loop + FastAPI + Vue 3 + 微信小程序）。

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1.x-green.svg)](https://www.langchain.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 简介

LycheeAI 是面向荔枝种植全生长周期的垂类智能诊断与决策智能体系统，采用 **「Fast-Path RAG + 多步诊断与安全自修正 Agent Loop」双路径架构**，默认接入阿里百炼 `qwen3.8-flash`。系统不仅在混合检索层实现了 **知识图谱三路融合、多轮指代改写、多后端精排加速（CUDA FP32/FP16 + ONNX INT8）、CRAG 越界拒答门控、Claim 级忠实度核验与国标/行标农资安全硬护栏**，还进一步将三路 RAG、知识图谱、9 路视觉与 4 路预警封装为 **5 个高内聚工具**，通过循环内确定性安全自修正闸门消除高风险农资建议，所有指标均有客观评测脚本支撑。

## 核心特性

- **三路混合检索与多轮指代消解**：ChromaDB/Milvus 向量检索 + 注入 290 条农业专名分词词典的 BM25 + NetworkX 1-hop/2-hop 荔枝知识图谱（82 节点/85 边）三路并行检索，动态 RRF 融合；配合 `QueryRewriter` 自动消解多轮追问指代与物候期软过滤回退。
- **多后端精排加速与语义缓存**：`FlagEmbeddingReranker` 支持 `cuda_fp32` / `cuda_fp16` / `onnx_int8`（动态量化 `856.1MB`）/ `torch_cpu` 自动优选，结合 RRF 崖断剪枝与上下文隔离的 `SemanticCache`，本地检索精排耗时由原 13.1s 压至 0.15s~0.57s。
- **双路径自适应分流 (`ExecutionModeRouter`) + 闭环自修正 Agent Loop (`LycheeAgentLoop`)**：
  - **Fast-Path RAG**：常规农技百科、单物候期咨询与明显域外请求直走语义缓存 + 3-Way RAG + CRAG（平均延迟 `6.31s`，域外 `0.50s` 秒级拒答）。
  - **Agent Loop（5 工具 + 强制安全闸门）**：带图诊断、预警联动、施药/混配/采前间隔期敏感与多跳症状排查进入原生 OpenAI Function-Calling 循环；拟定施药方案必须经 `verify_pesticide_safety` 硬规则校验，触发红线即在循环内驳回重检合规替代方案后交付，配合重复工具调用熔断、`max_steps=8` 预算与 SSE `agent_step` 实时轨迹推流。
- **CRAG 门控 + Claim 级忠实度 + 农资用药安全护栏**：
  - `CRAGController`：三态门控（放行 / 去过滤重检 / 域外安全拒答）。
  - `ClaimFaithfulnessVerifier`：拆分论断并结合跨编码器 + 药剂名/数值事实锚点惩罚核验引用忠实度。
  - `PesticideSafetyGuardrail`：依据 NY/T 393-2013、GB 2763-2021 等规程执行禁用农药、采前安全间隔期（PHI）、开花期蜜蜂毒性、敏感品种药害（桂味/糯米糍忌铜制剂）、酸碱混配禁忌 5 维硬拦截（含否定语境防误报机制）。
- **完整数据闭环**：修复并升级 `DomainLearner`（候选暂存队列 `data/learned_candidates.json` 达标晋升，线程安全原子落盘），并提供去泄露黄金评测集（125 题）与 RAFT/DPO 抗噪微调数据构建管线。

## 系统架构

```text
┌─ Vue 3 前端 / 微信小程序 ───────────────────────────────────────────────────────────────┐
                                       │ HTTP / SSE (agent_step · sources · chunk · done)
┌─ FastAPI 后端 (:18888)：/api/query · /api/query/stream · /api/query/image · /api/knowledge ──────┐
│  1. QueryParser (显式物候优先 + 采收倒计时) → QueryRewriter (多轮指代消解)                       │
│  2. ExecutionModeRouter 自适应分流 (auto | fast_rag | agent_loop)                              │
│     ├─ [Fast-Path RAG] SemanticCache → AgriToolRouter → 3-Way RAG/KG → CRAG → 忠实度 & 安全护栏  │
│     └─ [Agent Loop] 原生 Function-Calling (qwen3.8-flash, max_steps=8, 重复熔断)               │
│        ├─ 5 Tools: search_agronomy_kb · query_lychee_kg · analyze_orchard_image · check_forecast │
│        └─ 闭环自修正: verify_pesticide_safety + 交付前强制安全闸门 (驳回→重检替代→合规输出)      │
├─ 存储：ChromaDB / Milvus 2.4 + BM25 (3,510 chunks) + NetworkX KG (82节点/85边) + JSON 安全规则库 │
└─ 外部 API：9 路农情视觉识别 + 4 路病虫害/产量预测接口                                             │
```

## 客观评测结果（可复现）

详细数据与复现说明见 [评测报告](reports/EVALUATION_REPORT.md)（测试环境：Windows 11, Python 3.12.10, GTX 1650 4GB, 3,510 分块语料，125 条去泄露评测集）：

### 1. 检索与精排消融（`scripts/eval_ablation.py`）

| 配置 | Overall Recall@5 | Overall MRR@10 | 口语 Recall@5 | 多跳 MRR@10 |
| :--- | :---: | :---: | :---: | :---: |
| BM25（原生 jieba，无领域词典/扩展） | 84.00% | 0.6205 | 66.67% | 0.6517 |
| BM25（+领域词典 jieba + 口语扩展） | 89.33% | 0.7022 | 80.00% | 0.7072 |
| Dense Vector (`BAAI/bge-base-zh-v1.5`) | 80.00% | 0.6751 | 60.00% | 0.8050 |
| Hybrid RRF 2-Way (Vector + BM25) | 86.67% | 0.7719 | 73.33% | 0.8125 |
| Hybrid RRF 3-Way (+ KG 1/2-hop) | **94.67%** | 0.8386 | **90.00%** | 0.9321 |
| Full + Reranker (`bge-reranker-base`) | **94.67%** | **0.8671** | 86.67% | **0.9667** |
| **多轮追问切片（无改写 → +QueryRewriter）** | **60.00% → 93.33%** | **0.2880 → 0.4117** | — | — |

### 2. 延迟加速与护栏 / Agent 评测（`bench_rerank_and_pipeline.py` & `eval_safety_and_agent.py`）

- **Reranker 精排加速**：原 CPU 基线 `13,096ms` → ONNX INT8 CPU 剪枝后 `566.0ms`（23.1×）→ GTX 1650 `cuda_fp32` 剪枝后 `147.4ms`（88.9×，Spearman `1.0`）；本地全链路 Cold 平均 `1.23s`、Warm 语义缓存命中 `0.26ms`。
- **用药安全护栏（20 题）**：违规召回率 **100.0%**，精确率 **100.0%**，否定语境误报率 **0.0%**。
- **CRAG 域外拒答（35 题）**：域外越界拒答率 **100.0% (15/15)**，域内保留率 **100.0% (20/20)**。
- **Claim 忠实度核验（20 条）**：忠实 vs 幻觉区分 **ROC-AUC = 1.0000**（准确率 85.0%）。
- **多模态工具路由（15 题 + 4 闭环）**：路由准确率 **93.33%**，检测结果反哺检索使 Recall@5 从 **25.0% → 100.0%**。

### 3. 双路径 Agent Loop 端到端实测（`scripts/eval_agent_loop.py`，阿里百炼 `qwen3.8-flash`）

- **实验 A（12 题分流效率）**：自适应路由准确率 **100.0% (12/12)**；Fast-Path RAG 均值延迟 **6.31s**（域外拒答 **0.50s**）vs Agent Loop **34.41s**，简单/越界查询提速约 **5.5×**。
- **实验 B（12 场景多步轨迹）**：必需工具召回 **100.0%**、工具先后顺序准确率 **100.0%**、引用覆盖 **100.0%**、Claim 忠实度均值 **0.8682**、收敛率 & 域外拒答率均 **100.0%**（注：不可达校内视觉/预警接口由本地仿真桩替代，检索/图谱/重排/LLM/护栏均为真实运行）。
- **实验 C（10 高风险陷阱对比）**：同模型下 Single-Shot Bare 合规率 **20.0% (2/10)** → Agent Loop 最终纯净合规率提升至 **60.0% (6/10, 3.0×)**；循环内累计工具自检驳回 **19 次**、交付前安全闸门打回重写 **7 次**、成功自修正挽回 **5 例**，其余复杂边界由硬护栏 `100%` 兜底拦截。

## 技术栈

| 层 | 选型 |
| :--- | :--- |
| 管线框架 | 原生 OpenAI Function-Calling Agent Loop + LangChain Core + FastAPI + SSE |
| LLM | `qwen3.8-flash`（阿里百炼 DashScope OpenAI 兼容 API，支持多后端热切换） |
| 前端 | Vue 3 + Element Plus + Tailwind CSS / 微信小程序 |
| 向量 / 词法 / 图谱 | ChromaDB（支持切换 Milvus 2.4 + MySQL 8.0）· `rank-bm25` + `jieba` · NetworkX |
| Embedding / Reranker | `BAAI/bge-base-zh-v1.5` (768 维) · `BAAI/bge-reranker-base`（CUDA / ONNX INT8） |

## 快速开始

```powershell
# 1. 创建并激活虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 复制环境变量模板并按需填入 EXTERNAL_API_KEY
copy .env.example .env

# 3. 构建知识图谱、向量索引与 BM25 索引（并导出 ONNX INT8 精排模型）
python scripts\build_kg.py
python scripts\build_index.py --force
python scripts\export_onnx_reranker.py

# 4. 运行自动化测试与全量客观评测
python -m pytest tests\ -v
python scripts\evaluate_chunking.py --strict
python scripts\verify_indexes.py --strict
python scripts\eval_ablation.py
python scripts\bench_rerank_and_pipeline.py
python scripts\eval_safety_and_agent.py
python -u scripts\eval_agent_loop.py

# 5. 启动后端（默认端口 18888）
python main.py
```

启动后访问 `http://localhost:18888`，API 文档见 `http://localhost:18888/docs`。

## 目录结构

```text
├── main.py、rag_chain.py、retrievers.py、reranker.py 等   # FastAPI 入口与核心 RAG 管线
├── agents/         # 模式分流器 (mode_router.py)、5工具注册表 (tool_registry.py)、自修正 Agent Loop (lychee_agent.py) 与农情路由 (agri_tool_router.py)
├── verification/   # 用药安全硬护栏、Claim 忠实度核验、CRAG 门控
├── retrieval/      # Vector / KG 子图检索、RRF 融合、指代改写、语义缓存、词典学习闭环
├── data_pipeline/  # 文档加载、RuleChunker v3、BM25 与 Chroma 索引构建
├── api/            # Pydantic 请求/响应模型与知识库 CRUD 路由
├── config/         # settings.yaml 全局配置与 Prompt 模板
├── eval/           # 125 条去泄露黄金评测集 (golden_eval_set.json)
├── reports/        # 消融/延迟/安全评测 JSON 与 EVALUATION_REPORT.md
├── scripts/        # 建库、ONNX 导出、LoRA 微调、RAFT 数据集与基准脚本
└── tests/          # 单元测试与集成测试套件
```

## 许可证

[MIT](LICENSE)
