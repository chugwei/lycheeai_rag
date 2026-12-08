"""
构建荔枝知识图谱索引 (lychee_kg.json -> indexes/lychee_kg.graphml)
"""
import json
import sys
from pathlib import Path

import networkx as nx
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Config, get_config


def build_kg_graph(kg_json_path: Path = None, graphml_out: Path = None) -> nx.DiGraph:
    """从 lychee_kg.json 构建 NetworkX 有向知识图谱并写出 GraphML"""
    kg_path = Path(kg_json_path or get_config("paths.kg_data_path", PROJECT_ROOT / "data/kg_data/lychee_kg.json"))
    out_path = Path(graphml_out or get_config("knowledge_graph.graphml_path", PROJECT_ROOT / "indexes/lychee_kg.graphml"))

    data = json.loads(kg_path.read_text(encoding="utf-8"))
    g = nx.DiGraph()

    def _add_node(name: str, label: str, attrs: dict):
        clean_attrs = {"label": label}
        for k, v in attrs.items():
            if k == "name" or v is None:
                continue
            if isinstance(v, (list, dict)):
                clean_attrs[k] = json.dumps(v, ensure_ascii=False)
            else:
                clean_attrs[k] = str(v)
        g.add_node(name, **clean_attrs)

    for item in data.get("diseases", []):
        _add_node(item["name"], "Disease", item)
    for item in data.get("pests", []):
        _add_node(item["name"], "Pest", item)
    for item in data.get("phenologies", []):
        _add_node(item["name"], "Phenology", item)
    for item in data.get("deficiencies", []):
        _add_node(item["name"], "Deficiency", item)
    for item in data.get("chemicals", []):
        _add_node(item["name"], "Chemical", item)
    for item in data.get("varieties", []):
        _add_node(item["name"], "Variety", item)
    for item in data.get("controls", []):
        _add_node(item["name"], "Control", item)

    for rel in data.get("relationships", []):
        src = rel.get("source")
        tgt = rel.get("target")
        rtype = rel.get("type", "RELATED_TO")
        if not src or not tgt:
            continue
        if src not in g:
            g.add_node(src, label="Concept")
        if tgt not in g:
            g.add_node(tgt, label="Concept")
        g.add_edge(src, tgt, rel_type=rtype)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".graphml.tmp")
    nx.write_graphml(g, str(tmp))
    tmp.replace(out_path)

    logger.info(f"知识图谱构建完成: {g.number_of_nodes()} 节点, {g.number_of_edges()} 边 -> {out_path}")
    return g


if __name__ == "__main__":
    Config.load()
    graph = build_kg_graph()
    print(json.dumps({
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
    }, ensure_ascii=False))
