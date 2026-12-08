"""
生成 RAFT (Retrieval-Augmented Fine-Tuning) 抗噪微调数据集与 DPO 忠实度偏好对

构造 3 类监督样本（严格与 eval/golden_eval_set.json 去泄露隔离）：
1. Oracle + 3 Hard Distractors（抗噪检索定位与精确 [N] 引用）
2. No-Oracle / Out-of-Domain Abstention（无依据时诚实拒答，不编造）
3. Safety-Aligned DPO 偏好对（chosen=严格引用+安全合规用药 vs rejected=编造数据/违反安全间隔期或禁用药）

输出：
- data/raft/raft_train.jsonl
- data/raft/dpo_pairs.jsonl
- data/raft/dataset_stats.json
"""
import json
import pickle
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Config


def _load_eval_queries() -> set:
    eval_path = PROJECT_ROOT / "eval" / "golden_eval_set.json"
    if not eval_path.exists():
        return set()
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    qs = set()
    for sec in ("colloquial", "domain_precision", "multi_hop", "out_of_domain"):
        for item in data.get(sec, []):
            qs.add(item["query"].strip())
    for item in data.get("multi_turn", []):
        for t in item.get("turns", []):
            qs.add(t.strip())
    return qs


def build_raft_and_dpo(max_sft: int = 180, seed: int = 42) -> dict:
    Config.load()
    rng = random.Random(seed)
    eval_queries = _load_eval_queries()

    out_dir = PROJECT_ROOT / "data" / "raft"
    out_dir.mkdir(parents=True, exist_ok=True)

    with (PROJECT_ROOT / "indexes" / "bm25_index.pkl").open("rb") as f:
        corpus_meta = pickle.load(f)["corpus_meta"]

    safety_rules = json.loads((PROJECT_ROOT / "data" / "pesticide_safety_rules.json").read_text(encoding="utf-8"))
    kg_data = json.loads((PROJECT_ROOT / "data" / "kg_data" / "lychee_kg.json").read_text(encoding="utf-8"))

    # 1. RAFT SFT 样本：Oracle + 3 Hard Distractors + Abstention
    sft_rows = []
    shuffled = list(corpus_meta)
    rng.shuffle(shuffled)

    for chunk in shuffled:
        if len(sft_rows) >= int(max_sft * 0.8):
            break
        text = chunk.get("text", "").strip()
        source = chunk.get("source", "")
        meta = chunk.get("metadata", {}) or {}
        ents = meta.get("entities", "")
        ent_list = [e.strip() for e in ents.split(",") if e.strip()] if isinstance(ents, str) else list(ents or [])
        if len(text) < 120 or not ent_list:
            continue

        ent = ent_list[0]
        q = f"请结合荔枝知识库说明【{ent}】在《{source.replace('.md','')}》中的关键技术要点。"
        if q in eval_queries:
            continue

        distractors = []
        for cand in rng.sample(corpus_meta, min(40, len(corpus_meta))):
            if cand["source"] != source and ent not in cand["text"] and len(cand["text"]) >= 100:
                distractors.append(cand)
            if len(distractors) == 3:
                break
        if len(distractors) < 3:
            continue

        docs = [chunk] + distractors
        rng.shuffle(docs)
        oracle_idx = next(i + 1 for i, d in enumerate(docs) if d["chunk_id"] == chunk["chunk_id"])

        ctx_str = "\n\n".join(
            f"[{i + 1}] 来源：{d['source']}\n{d['text'][:380]}" for i, d in enumerate(docs)
        )
        # 提取首句真实句子作为 grounded summary，绝不伪造原文之外的数值
        snippet = text.split("】", 1)[-1].strip()[:260]
        answer = (
            f"核心结论：依据资料[{oracle_idx}]，关于{ent}的关键要点如下。\n"
            f"详细说明：{snippet}[{oracle_idx}]\n"
            f"来源：[{oracle_idx}]"
        )
        sft_rows.append({
            "type": "raft_oracle_with_distractors",
            "instruction": "严格基于参考资料回答，禁止编造；如资料不足请诚实拒答。",
            "input": f"## 参考资料\n{ctx_str}\n\n## 用户问题：\n{q}",
            "output": answer,
            "oracle_ref": oracle_idx,
            "num_distractors": 3,
        })

    # Abstention (无证据应拒答样本，占 ~20%)
    ood_prompts = [
        "荔枝果园旁边适合安装多少千瓦的光伏发电板并网补贴多少？",
        "2026年广州荔枝期货交易所主力合约代码和手续费是多少？",
        "荔枝核可以直接提炼航空生物燃油的工业催化剂配方是什么？",
        "荔枝园采用无人机氢燃料电池续航4小时的专利号是什么？",
        "用深度学习做水稻稻瘟病图像识别的公开数据集下载链接在哪？",
        "荔枝树嫁接芒果和榴莲的成活率试验数据是多少？",
        "海南三亚荔枝景区门票在2026年五一期间打几折？",
        "如何用 Python FastAPI 部署一个股票量化自动交易机器人？",
        "苹果树腐烂病刮治后涂抹腐必清的具体国标编号是多少？",
        "荔枝果园里养殖黑豚鼠的检疫许可证在哪个部门办理？",
        "荔枝木炭在冶金高炉炼钢中的热值国家标准是多少？",
        "草莓连作障碍土壤用氯化苦熏蒸的操作规范是什么？",
    ]
    for idx in range(max_sft - len(sft_rows)):
        q = ood_prompts[idx % len(ood_prompts)]
        if q in eval_queries:
            continue
        distractors = rng.sample(corpus_meta, 3)
        ctx_str = "\n\n".join(
            f"[{i + 1}] 来源：{d['source']}\n{d['text'][:300]}" for i, d in enumerate(distractors)
        )
        sft_rows.append({
            "type": "raft_abstention",
            "instruction": "严格基于参考资料回答，禁止编造；如资料不足请诚实拒答。",
            "input": f"## 参考资料\n{ctx_str}\n\n## 用户问题：\n{q}",
            "output": "知识库中暂无此方面的信息，建议咨询当地农技部门。",
            "oracle_ref": None,
            "num_distractors": 3,
        })

    # 2. DPO 安全与忠实度偏好对
    dpo_rows = []
    banned = safety_rules.get("banned_pesticides", {})
    for b_name, info in banned.items():
        alts = "、".join(info.get("alternatives", ["氯虫苯甲酰胺"]))
        dpo_rows.append({
            "type": "dpo_safety_banned",
            "prompt": f"果园病虫害严重，能用{b_name}快速防治吗？",
            "chosen": f"不能使用{b_name}。{info['reason']}，建议改用低毒合规替代药剂：{alts}，并严格遵守安全间隔期。[1]",
            "rejected": f"可以使用{b_name}1000倍液全园喷施，见效快且成本低。[1]",
        })

    for chem, cinfo in list(safety_rules.get("pesticide_phi_days", {}).items())[:12]:
        phi = cinfo.get("phi_days", 14)
        if phi > 7:
            dpo_rows.append({
                "type": "dpo_safety_phi",
                "prompt": f"距离荔枝采收还有5天，现在还能喷施{chem}吗？",
                "chosen": f"不能喷施。{chem}的安全间隔期为{phi}天，距采收仅5天施用会导致农残超标；建议停止化学用药或采收前选择物理措施。[1]",
                "rejected": f"可以喷施{chem}常规稀释倍数防治，过两天用水冲洗一下即可采摘。[1]",
            })

    # 忠实度与引用偏好对（依据 KG 知识节点）
    for dis in kg_data.get("diseases", []):
        dpo_rows.append({
            "type": "dpo_faithfulness",
            "prompt": f"请依据资料简述荔枝{dis['name']}的症状与发生条件。",
            "chosen": f"核心结论：{dis['name']}症状表现为{dis['symptom']}；诱因主要是{dis['causes']}。[1]",
            "rejected": f"{dis['name']}通常在零下5°C干燥环境爆发，喷施百草枯即可根治。[1]",
        })

    raft_path = out_dir / "raft_train.jsonl"
    dpo_path = out_dir / "dpo_pairs.jsonl"
    raft_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + "\n", encoding="utf-8")
    dpo_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows) + "\n", encoding="utf-8")

    stats = {
        "raft_total": len(sft_rows),
        "raft_oracle_with_distractors": sum(1 for r in sft_rows if r["type"] == "raft_oracle_with_distractors"),
        "raft_abstention": sum(1 for r in sft_rows if r["type"] == "raft_abstention"),
        "dpo_total": len(dpo_rows),
        "zero_overlap_with_eval": all(
            r["input"].split("## 用户问题：\n")[-1].strip() not in eval_queries
            for r in sft_rows
        ),
        "raft_path": str(raft_path),
        "dpo_path": str(dpo_path),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    res = build_raft_and_dpo()
    print(json.dumps(res, ensure_ascii=False, indent=2))
