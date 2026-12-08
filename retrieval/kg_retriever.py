"""
知识图谱检索器 (KGRetriever) — 激活第 3 路结构化图谱检索

功能：
1. 从 indexes/lychee_kg.graphml 加载荔枝领域知识图谱（缺失时自动从 lychee_kg.json 构建）
2. 结合 DomainExpander 将农户口语/别名映射为图谱标准节点
3. 执行 1-hop 与 2-hop 子图遍历，生成结构化可溯源知识片段（chunk_id=kg::<entity>）
4. 支持按物候期、实体关系（如药剂安全间隔期、花期禁忌、品种敏感性、缺素矫正）补充精确推理依据
"""
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document as LCDocument
from langchain_core.retrievers import BaseRetriever
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_config


REL_ZH_MAP = {
    "SUSCEPTIBLE_PERIOD": "易发/高发物候期",
    "ACTIVE_IN": "活跃/发生物候期",
    "CAUSED_BY": "诱因/传播因素",
    "HAS_SYMPTOM": "典型症状",
    "USE_CHEMICAL": "推荐药剂",
    "TREATED_BY": "防治方式",
    "AFFECT_VARIETY": "易感品种",
    "PHYTOTOXIC_TO": "易产生药害品种",
    "INCOMPATIBLE_WITH": "混用禁忌",
    "ALTERNATIVE_TO": "禁用后替代药剂",
    "RELATED_TO": "关联特性",
}


class KGRetriever(BaseRetriever):
    """基于 NetworkX 知识图谱的 1-hop / 2-hop 子图检索器"""

    top_k: int = 12
    graph: Optional[object] = None
    _expander: Optional[object] = None

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, top_k: int = None, **kwargs):
        super().__init__(**kwargs)
        self.top_k = top_k or int(get_config("retrieval.kg_top_k", 12))
        self._load_graph()

    def _load_graph(self):
        graphml_path = Path(get_config("knowledge_graph.graphml_path", "./indexes/lychee_kg.graphml"))
        if not graphml_path.exists():
            try:
                from scripts.build_kg import build_kg_graph
                self.graph = build_kg_graph(graphml_out=graphml_path)
                return
            except Exception as exc:
                logger.warning(f"自动构建 KG 失败: {exc}")
                self.graph = nx.DiGraph()
                return
        try:
            self.graph = nx.read_graphml(str(graphml_path))
            # 确保与新版 lychee_kg.json 同步：若 json 节点显著更多则自动刷新
            kg_json = Path(get_config("paths.kg_data_path", "./data/kg_data/lychee_kg.json"))
            if kg_json.exists() and kg_json.stat().st_mtime > graphml_path.stat().st_mtime:
                from scripts.build_kg import build_kg_graph
                self.graph = build_kg_graph(kg_json_path=kg_json, graphml_out=graphml_path)
        except Exception as exc:
            logger.warning(f"读取 KG GraphML 失败: {exc}")
            self.graph = nx.DiGraph()

    def _get_expander(self):
        if self._expander is None:
            from retrieval.domain_expander import DomainExpander
            self._expander = DomainExpander()
        return self._expander

    def _match_seed_nodes(
        self,
        query: str,
        expansion_queries: Optional[List[str]] = None,
        filters: Optional[dict] = None,
    ) -> List[Tuple[str, float]]:
        """匹配查询中的图谱种子节点，返回 [(node_name, match_score), ...]"""
        if self.graph is None or self.graph.number_of_nodes() == 0:
            return []

        texts = [query]
        if expansion_queries:
            texts.extend(expansion_queries)

        expander = self._get_expander()
        # 把扩展器已知的口语/别名也映射成标准名参与检索
        expanded_extra = []
        for t in texts:
            for alias, std in expander._colloquial_reverse.items():
                if alias in t:
                    expanded_extra.append(std)
            for alias, std in expander._reverse.items():
                if alias in t:
                    expanded_extra.append(std)
        all_probe_texts = texts + expanded_extra

        scores: Dict[str, float] = {}
        for node, attrs in self.graph.nodes(data=True):
            label = attrs.get("label", "")
            if label == "Concept":
                continue
            aliases = [node]
            raw_alias = attrs.get("alias", "")
            if raw_alias:
                aliases.extend(a.strip() for a in raw_alias.split(",") if a.strip())

            hit_score = 0.0
            for idx, probe in enumerate(all_probe_texts):
                weight = 1.0 if idx == 0 else 0.85
                for a in aliases:
                    if len(a) >= 2 and a in probe:
                        hit_score = max(hit_score, weight * (1.0 + 0.05 * len(a)))
                # 症状描述片段弱匹配
                symptom = attrs.get("symptom", "")
                if symptom and idx == 0:
                    overlap_kws = [w for w in ("白毛", "黑斑", "凹陷", "酸臭", "流", "蛀", "臭", "卷叶", "毛毡", "煤灰", "裂果", "焦枯", "鱼骨") if w in probe and w in symptom]
                    if overlap_kws:
                        hit_score = max(hit_score, 0.75 + 0.08 * len(overlap_kws))
            if hit_score > 0:
                scores[node] = hit_score

        # 如果启用了物候期过滤且还没命中足够实体，把物候期节点作为弱种子补充
        if filters and filters.get("phenology_stage"):
            stage = filters["phenology_stage"]
            if stage in self.graph and stage not in scores:
                scores[stage] = 0.65

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:6]

    def _render_node_subgraph(self, node: str, base_score: float) -> Optional[dict]:
        """渲染 1-hop + 2-hop 子图为结构化农技知识条目"""
        g = self.graph
        if node not in g:
            return None

        attrs = dict(g.nodes[node])
        label = attrs.get("label", "Entity")
        lines = [f"【知识图谱：{node}（{label}）】"]

        for key, title in (
            ("description", "概述"),
            ("characteristic", "品种特性"),
            ("key_characteristics", "物候期要点"),
            ("month_range", "月份范围"),
            ("solar_term", "对应节气"),
            ("causes", "发生诱因"),
            ("symptom", "典型症状"),
            ("correction", "矫正措施"),
            ("life_cycle", "发生规律"),
            ("habit", "生活习性"),
            ("dosage", "推荐剂量"),
            ("phi_days", "安全间隔期(天)"),
            ("flower_safe", "花期安全性"),
            ("precautions", "用药注意"),
        ):
            if attrs.get(key):
                val = attrs[key]
                if key == "flower_safe":
                    val = "花期相对安全" if str(val).lower() == "true" else "花期慎用/禁用（防伤蜂或药害）"
                lines.append(f"- {title}：{val}")

        # 1-hop 出边与入边
        out_grouped: Dict[str, List[str]] = {}
        for _, tgt, edata in g.out_edges(node, data=True):
            rtype = edata.get("rel_type", "RELATED_TO")
            out_grouped.setdefault(rtype, []).append(tgt)

        in_grouped: Dict[str, List[str]] = {}
        for src, _, edata in g.in_edges(node, data=True):
            rtype = edata.get("rel_type", "RELATED_TO")
            in_grouped.setdefault(rtype, []).append(src)

        chem_notes = []
        for rtype, targets in out_grouped.items():
            zh_rel = REL_ZH_MAP.get(rtype, rtype)
            lines.append(f"- {zh_rel}：{'、'.join(targets)}")
            # 2-hop 扩展：如果是推荐药剂，附带药剂的剂量、安全间隔期和花期限制
            if rtype == "USE_CHEMICAL":
                for chem in targets[:4]:
                    if chem in g:
                        cattrs = g.nodes[chem]
                        c_parts = []
                        if cattrs.get("dosage"):
                            c_parts.append(f"剂量 {cattrs['dosage']}")
                        if cattrs.get("phi_days"):
                            c_parts.append(f"安全间隔期 {cattrs['phi_days']}天")
                        if cattrs.get("flower_safe") == "False" or str(cattrs.get("flower_safe", "")).lower() == "false":
                            c_parts.append("花期禁用/慎用")
                        if cattrs.get("precautions"):
                            c_parts.append(cattrs["precautions"])
                        if c_parts:
                            chem_notes.append(f"  * {chem}：{'；'.join(c_parts)}")

        if chem_notes:
            lines.append("- 药剂安全参数（2-hop）：")
            lines.extend(chem_notes)

        for rtype, sources in in_grouped.items():
            if rtype in ("SUSCEPTIBLE_PERIOD", "ACTIVE_IN"):
                lines.append(f"- 该阶段高发对象：{'、'.join(sources)}")
            elif rtype == "USE_CHEMICAL":
                lines.append(f"- 可防治对象：{'、'.join(sources)}")
            elif rtype == "PHYTOTOXIC_TO":
                lines.append(f"- 易产生药害药剂：{'、'.join(sources)}")
            elif rtype == "INCOMPATIBLE_WITH":
                lines.append(f"- 混用禁忌药剂：{'、'.join(sources)}")
            elif rtype == "ALTERNATIVE_TO":
                lines.append(f"- 替代禁用药剂：{'、'.join(sources)}")
            elif rtype == "CAUSED_BY":
                lines.append(f"- 可诱发病害：{'、'.join(sources)}")
            elif rtype == "AFFECT_VARIETY":
                lines.append(f"- 易感病虫害：{'、'.join(sources)}")

        text = "\n".join(lines)
        return {
            "id": f"kg::{node}",
            "text": text,
            "source": "lychee_kg.json",
            "page": 0,
            "score": round(base_score, 4),
            "metadata": {
                "chunk_id": f"kg::{node}",
                "source": "lychee_kg.json",
                "knowledge_type": "knowledge_graph",
                "entities": [node],
                "kg_label": label,
            },
        }

    def search(
        self,
        query: str,
        top_k: int = None,
        filters: Optional[dict] = None,
        expansion_queries: Optional[List[str]] = None,
    ) -> List[dict]:
        """执行 KG 子图检索，返回标准化 dict 结果列表"""
        k = top_k or self.top_k
        seeds = self._match_seed_nodes(query, expansion_queries=expansion_queries, filters=filters)
        if not seeds:
            return []

        results = []
        seen_nodes: Set[str] = set()
        for node, score in seeds:
            if node in seen_nodes:
                continue
            seen_nodes.add(node)
            item = self._render_node_subgraph(node, score)
            if item:
                results.append(item)

        # 2-hop 补充关联节点（例如 病害 -> 易感品种 / 诱因害虫）
        if len(results) < k and seeds:
            top_seed = seeds[0][0]
            for _, nbr, edata in self.graph.out_edges(top_seed, data=True):
                if len(results) >= k:
                    break
                if nbr in seen_nodes or self.graph.nodes[nbr].get("label") == "Concept":
                    continue
                if edata.get("rel_type") in ("CAUSED_BY", "AFFECT_VARIETY", "ALTERNATIVE_TO"):
                    seen_nodes.add(nbr)
                    item = self._render_node_subgraph(nbr, seeds[0][1] * 0.7)
                    if item:
                        results.append(item)

        return results[:k]

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
        filters: Optional[dict] = None,
        expansion_queries: Optional[List[str]] = None,
    ) -> List[LCDocument]:
        items = self.search(
            query=query,
            top_k=self.top_k,
            filters=filters,
            expansion_queries=expansion_queries,
        )
        docs = []
        for r in items:
            meta = dict(r.get("metadata", {}))
            meta.update({
                "source": r["source"],
                "page": r["page"],
                "score": r["score"],
                "chunk_id": r["id"],
                "retrieval_paths": ["kg"],
            })
            docs.append(LCDocument(page_content=r["text"], metadata=meta))
        return docs
