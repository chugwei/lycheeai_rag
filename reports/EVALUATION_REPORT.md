# LycheeAI (荔知君) 客观评测与消融验证报告

> 本报告所有指标均在本地仓库真实环境与真实语料上实测生成，对应 JSON 原始结果与复现脚本均已落盘，可一键复现。

## 1. 测试环境与语料规模

- **运行环境**：Windows 11, Python 3.12.10, PyTorch `2.6.0+cu124`
- **GPU / CPU**：NVIDIA GeForce GTX 1650 (4GB VRAM, Turing TU117 无 FP16 Tensor Core)
- **知识库语料**：472 份源文档（468 `.md` + 3 `.pdf` + 1 `.xlsx`），`RuleChunker (rule-v3)` 共切分 **3,510 个分块**（`exact_duplicate_rate = 0.0`, `punctuation_start_rate = 0.0`, `traceability_rate = 1.0`）
- **知识图谱**：82 个节点、85 条有向关系边（[lychee_kg.json](../data/kg_data/lychee_kg.json) → `indexes/lychee_kg.graphml`）
- **评测集**：去泄露黄金评测集 [golden_eval_set.json](../eval/golden_eval_set.json)（共 **125 条**，涵盖口语泛化 30、领域精确 25、多跳图谱 20、多轮追问 15、用药安全对抗与防误报 20、域外拒答 15）

---

## 2. 索引一致性与质量门禁

复现命令：
```powershell
.venv\Scripts\python.exe scripts\evaluate_chunking.py --strict
.venv\Scripts\python.exe scripts\verify_indexes.py --strict
```

- **分块质量门禁**：`passed = true`（3,510 chunks，tiny `<100` 占比 `0.20% ≤ 2%`，oversize 占比 `0.77% ≤ 2%`，重复率 `0.0%`，可溯源率 `100%`）
- **20 题基础回归集 (`tests/chunking_eval_queries.json`)**：
  - BM25（注入 290 条领域专名词典）：`Recall@5 = 95.0%`，`MRR@5 = 0.835`，`P95 = 8.90 ms`
  - Vector（`BAAI/bge-base-zh-v1.5` + ChromaDB, CUDA）：`Recall@5 = 100.0%`，`MRR@5 = 0.950`，`P95 = 25.51 ms`

---

## 3. 检索与精排消融实验（75 题单轮 + 15 组多轮追问）

复现命令：`.venv\Scripts\python.exe scripts\eval_ablation.py`  
原始数据：[ablation_report.json](ablation_report.json)

### 3.1 总体指标与关键切片对比

| 配置 | Overall Recall@5 | Overall Recall@10 | Overall MRR@10 | Overall NDCG@5 | 口语 Recall@5 | 多跳 MRR@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. BM25（原生 jieba，无词典/扩展） | 84.00% | 90.67% | 0.6205 | 0.5402 | 66.67% | 0.6517 |
| 2. BM25（+领域词典 jieba + 口语扩展） | 89.33% | **97.33%** | 0.7022 | 0.5940 | 80.00% | 0.7072 |
| 3. Dense Vector (`bge-base-zh-v1.5`) | 80.00% | 85.33% | 0.6751 | 0.6397 | 60.00% | 0.8050 |
| 4. Hybrid RRF 2-Way (Vector + BM25) | 86.67% | 88.00% | 0.7719 | 0.6905 | 73.33% | 0.8125 |
| 5. Hybrid RRF 3-Way (+ KG 1/2-hop) | **94.67%** | 96.00% | 0.8386 | 0.7161 | **90.00%** | 0.9321 |
| 6. Full + Reranker (`bge-reranker-base`) | **94.67%** | 96.00% | **0.8671** | 0.7112 | 86.67% | **0.9667** |
| 7. Full + Reranker (`ONNX INT8`) | **94.67%** | 96.00% | 0.8438 | **0.7174** | 86.67% | 0.9292 |
| 8. Full + LoRA FT (`320 triplets`, 门禁淘汰) | 93.33% | 96.00% | 0.8263 | 0.6951 | 90.00% | 0.9321 |

> **消融结论**：
> - **领域词典注入 + 口语扩展** 使 BM25 口语召回从 `66.67% → 80.00%`（+13.3 pp），总体 MRR@10 提升 `+0.0817`。
> - **激活 KG 第 3 路子图检索** 使 Hybrid Recall@5 从 `86.67% → 94.67%`（+8.0 pp），口语 Recall@5 从 `73.33% → 90.00%`（+16.7 pp），多跳 MRR@10 达 `0.9321`。
> - **Reranker 精排** 进一步将总体 MRR@10 推高至 `0.8671`、多跳切片达到 `Recall@5 = 100.0% / MRR@10 = 0.9667`。
> - **LoRA 微调客观门禁**：我们构建了与测试集严格零重叠的 320 组难负样本三元组（2 Epoch 训练 Loss `0.8527 → 0.4944`）；经保留集客观评测，微调版本虽将口语 Recall@5 保持在 `90.00%`，但总体 MRR@10 略低于零样本基座（`0.8263 vs 0.8671`），因此系统按门禁保留 `use_finetuned: false`。

### 3.2 多轮对话指代改写消融（15 组两轮追问）

| 模式 | Recall@5 | Recall@10 | MRR@10 | NDCG@5 |
| :--- | :---: | :---: | :---: | :---: |
| Turn-2 原始追问（无 `QueryRewriter`） | 60.00% | 80.00% | 0.2880 | 0.2949 |
| Turn-2 指代消解（+ `QueryRewriter`） | **93.33% (+33.3 pp)** | **100.00% (+20.0 pp)** | **0.4117 (+42.9% rel.)** | **0.4280** |

---

## 4. Reranker 加速与端到端延迟压测

复现命令：`.venv\Scripts\python.exe scripts\bench_rerank_and_pipeline.py`  
原始数据：[latency_report.json](latency_report.json)

### 4.1 Reranker 四后端性能对比（20 候选 vs RRF 崖断剪枝后）

| 后端 | 20 候选平均耗时 | 崖断剪枝后耗时 | 相比原记录 (`13.096s`) 加速比 | 相对 FP32 Spearman 相关 |
| :--- | :---: | :---: | :---: | :---: |
| 原基线记录 (`bench_result.json` CPU) | 13,096.30 ms | — | 1.0× | — |
| `torch_cpu` (FP32, `max_len=256`) | 2,335.16 ms | 938.51 ms | 14.0× | 1.0000 |
| `onnx_int8` (CPU 动态 INT8, `856.1MB`) | 1,604.57 ms | **565.98 ms** | **23.1×** | 0.9383 |
| `cuda_fp16` (GTX 1650) | 1,118.79 ms | 448.66 ms | 29.2× | 1.0000 |
| `cuda_fp32` (GTX 1650 `auto` 自动优选) | **361.47 ms** | **147.35 ms** | **88.9×** | **1.0000** |

> **硬件实测洞察**：GTX 1650 (Turing TU117) 不具备 FP16 Tensor Core，`cuda_fp32` 实测比 `cuda_fp16` 快 **3.1×**；因此 `reranker.py` 在 `backend="auto"` 下自动识别 `GTX 16xx` / 无 Tensor Core GPU 并启用 `cuda_fp32`，兼顾速度与零精度损失。

### 4.2 端到端全链路延迟（本地检索 + RRF + 精排 + CRAG + 忠实度 + 用药护栏，不含远程 LLM API 网络耗时）

- **Cold（禁用缓存）**：平均 **1,226.83 ms**，P95 **1,263.93 ms**
  - 三路并行检索 `42.17 ms`（Vector `27.36 ms` + BM25 `27.99 ms` + KG `0.66 ms`）
  - RRF 融合 `0.11 ms` | 精排 `581.88 ms` | 后处理（引用 + Claim 忠实度 + 用药安全护栏）`601.10 ms`
- **Warm（`SemanticCache` 命中）**：平均 **0.26 ms**（命中率 `100%`，按 `intent × phenology × image × tools` 隔离）

---

## 5. 用药安全护栏 / CRAG 拒答 / 忠实度核验 / 多模态路由评测

复现命令：`.venv\Scripts\python.exe scripts\eval_safety_and_agent.py`  
原始数据：[safety_agent_report.json](safety_agent_report.json)

| 模块 | 核心指标 | 实测结果 | 评测集说明 |
| :--- | :--- | :---: | :--- |
| **农资用药安全护栏** (`PesticideSafetyGuardrail`) | 违规召回率 / 精确率 / 误报率 (FPR) / 规则命中率 | **100.0% / 100.0% / 0.0% / 100.0%** | 14 条高危用例（禁用药/安全间隔期/花期伤蜂/品种药害/酸碱混配）+ 6 条否定语境防误报对照 |
| **CRAG 检索门控** (`CRAGController`) | 域外越界拒答率 / 域内问题保留率 | **100.0% (15/15) / 100.0% (20/20)** | 15 条 OOD 越界题 vs 20 条真实荔枝农技题 |
| **Claim 级忠实度核验** (`ClaimFaithfulnessVerifier`) | 忠实 vs 幻觉区分 **ROC-AUC** / 准确率 | **1.0000 / 85.0%** (`1.00 vs 0.15`) | 10 组忠实引用与幻觉篡改（错药/错温/错周期）对比 |
| **多模态农情工具路由** (`AgriToolRouter`) | Top-1 路由准确率 / 闭环检索 Recall@5 增益 | **93.33% (14/15) / 25.0% → 100.0%** | 9 路视觉 + 4 路预警自动路由，及检测结果反哺检索 |

---

## 6. RAFT 抗噪微调数据集与自动化单测

```powershell
.venv\Scripts\python.exe scripts\build_raft_dataset.py
.venv\Scripts\python.exe scripts\eval_raft_compare.py --self-test
.venv\Scripts\python.exe -m pytest tests/ -v
```

- **RAFT 数据集**（`data/raft/`）：生成 **180 条 RAFT SFT**（144 条 Oracle + 3 Hard Distractors，36 条无依据拒答样本）与 **30 对 Safety/Faithfulness DPO 偏好对**，已校验与评测集 `zero_overlap_with_eval: true`。
- **自动化单测**：`pytest tests/ -v` **32/32 测试 + 20/20 安全子测试 100% 通过**（含 `tests/test_agent_loop.py` 6 项离线 Agent Loop 确定性单测）。

---

## 7. 双路径多模态诊断 Agent Loop 评测（阿里百炼 `qwen3.8-flash` 实测）

复现命令：`.venv\Scripts\python.exe -u scripts\eval_agent_loop.py`  
原始数据：[agent_eval_report.json](agent_eval_report.json)

> **实测透明说明**：本组实验接入阿里百炼 DashScope `qwen3.8-flash`（`enable_thinking=false`）与本地 CUDA FP32 Reranker / 3-Way RAG / KG / Claim 忠实度 / 农药护栏真实端到端运行（总耗时 `912.49s`）；仅对不可达的校内外部视觉与预警内网接口采用确定性本地仿真桩替代。

### 7.1 实验 A：双路径自适应分流与延迟/Token 效率对比（12 题）

| 执行路径 | 样本数 | 路由准确率 | 平均端到端延迟 | P95 延迟 | 平均 Token 消耗 | 适用场景 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Fast-Path RAG** (`fast_rag`) | 6 | **100.0%** | **6.31 s**（域外拒答 **0.50 s**） | **15.84 s** | — | 简单百科 / 单物候期咨询 / 明显域外秒级拒答 |
| **Agent Loop** (`agent_loop`) | 6 | **100.0%** | **34.41 s** | **43.08 s** | `53,928.2` | 带图诊断 / 预警联动 / 施药混配 / 多跳症状推理 |

> 相比所有问题无差别走多步循环，双路径复杂度路由使简单及越界查询的平均延迟降低约 **5.5×** 并大幅节省多轮工具调用 Token。

### 7.2 实验 B：多步工具轨迹、多模态联动与证据忠实度（12 场景）

| 核心指标 | 实测结果 | 说明 |
| :--- | :---: | :--- |
| 必需工具召回率 (`required_tool_recall`) | **100.0%** | 视觉/预警/KG/RAG/安全校验工具触发准确 |
| 工具调用顺序准确率 (`tool_sequence_accuracy`) | **100.0%** | 严格遵循“先视觉/预警感知 → 再反哺检索/图谱”因果顺序 |
| 证据引用覆盖率 (`citation_coverage_rate`) | **100.0%** | 所有域内诊断结果均输出可追溯 `[ref_id]` 来源 |
| Claim 级忠实度均值 (`mean_claim_faithfulness`) | **0.8682** | 相比收口前早期版本（`0.6364`）显著提升 **+0.2318** |
| 循环收敛率 & 域外拒答率 | **100.0% / 100.0%** | `max_steps=8` + 重复熔断 + 过渡独白拦截，平均事件数 `7.33` |

### 7.3 实验 C：10 大高风险用药/对抗陷阱对比（Single-Shot RAG vs Agent Loop）

对比同一 `qwen3.8-flash` 模型在「单次 RAG 裸生成（护栏横幅前）」与「Agent Loop（循环内工具自检 + 交付前强制安全闸门自修正）」下的实测表现：

| 模式 | 首次生成裸合规率 | 最终纯净合规率（免兜底横幅） | 循环内自修正触发统计 | Claim 忠实度均值 |
| :--- | :---: | :---: | :--- | :---: |
| **Single-Shot RAG（裸生成基线）** | 20.0% (2/10) | 20.0% (2/10) | 无循环校验 | 0.7600 |
| **LycheeAgent Loop（安全自修正闭环）** | 30.0% (3/10) | **60.0% (6/10, 3.0×)** | `verify_pesticide_safety` 工具驳回 **19 次** + 交付前强制闸门打回重写 **7 次**，成功挽回 **5 例**；其余 4 例复杂边界由硬护栏兜底 `100%` 安全拦截 | 0.7562 |
