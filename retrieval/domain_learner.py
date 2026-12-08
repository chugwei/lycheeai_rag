"""
词典自动沉淀引擎（修复版：兼容 LangChain ChatOpenAI + 候选池审核闭环）

两阶段机制：
- 阶段1 粗筛：从用户 query 中提取未被词典覆盖的候选口语描述，
  并从【检索命中的文档实体 + 生成回答中的标准病虫害】提取候选标准术语
  （修复旧版只看原 query 实体导致纯口语查询永远无法触发学习的 bug）。
- 阶段2 确认与暂存：调用 LLM（兼容 .invoke() / .generate()）或启发式确认，
  先写入候选暂存队列 data/learned_candidates.json；
  仅当置信度 >= 0.85 且命中次数 >= 2（或人工批准）才自动晋升写入 domain_dict.json["learned"]。
"""
import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import jieba
from loguru import logger

from config.settings import get_config


class DomainLearner:
    """词典自动沉淀引擎"""

    PEST_DISEASE_LABELS = {"Disease", "Pest", "Deficiency"}

    KNOWN_TARGET_TERMS = [
        "霜疫霉病", "炭疽病", "酸腐病", "溃疡病", "煤烟病", "灰霉病", "叶斑病", "鬼扫病",
        "蒂蛀虫", "荔枝蝽", "卷叶蛾", "蓟马", "红蜘蛛", "瘿螨", "介壳虫", "天牛", "白蚁",
        "缺氮", "缺磷", "缺钾", "缺钙", "缺镁", "缺铁", "缺硼", "缺锌",
    ]

    QUERY_STOPWORDS = {
        "怎么", "什么", "如何", "为什么", "请问", "可以", "应该", "需要",
        "怎么办", "怎么治", "怎么防", "怎么处理", "打什么药", "用什么药",
        "荔枝", "果树", "果园", "最近", "现在", "这个时候", "今天", "有点",
        "出现", "严重", "发生", "防治", "治疗", "预防", "原因", "问题",
        "一下", "一直", "还是", "或者", "已经", "有没有", "哪里", "多少",
        "预警", "预测", "预报", "风险", "方案", "措施", "方法", "药剂",
        "农药", "管理", "推荐", "效果", "情况", "趋势", "价格", "能否",
        "是否", "能不能", "可不可以", "还有", "处于", "同时", "怀疑", "危害",
    }

    def __init__(self, domain_expander, llm_client=None, staging_path: str = None):
        self.expander = domain_expander
        self.llm = llm_client
        default_staging = get_config(
            "domain_learner.staging_path",
            str(Path(__file__).parent.parent / "data" / "learned_candidates.json"),
        )
        self.staging_path = Path(staging_path or default_staging)
        self.auto_promote_confidence = float(
            get_config("domain_learner.auto_promote_confidence", 0.85)
        )
        self.auto_promote_min_hits = int(
            get_config("domain_learner.auto_promote_min_hits", 2)
        )
        self._lock = threading.Lock()

    def _call_llm(self, prompt: str) -> str:
        """统一兼容 LangChain ChatOpenAI (.invoke) 与自定义 .generate() 接口"""
        if self.llm is None:
            return ""
        if hasattr(self.llm, "invoke"):
            resp = self.llm.invoke([{"role": "user", "content": prompt}])
            return getattr(resp, "content", str(resp)) or ""
        if hasattr(self.llm, "generate"):
            return self.llm.generate(prompt, temperature=0.1, max_tokens=120) or ""
        return ""

    def maybe_learn(
        self,
        query: str,
        entities: List[dict],
        answer: str = "",
        retrieved_docs: Optional[List[dict]] = None,
    ):
        """查询后触发学习（线程安全，异常不影响主流程）"""
        try:
            return self._do_learn(query, entities, answer, retrieved_docs or [])
        except Exception as e:
            logger.debug(f"词典沉淀失败（不影响主流程）: {e}")
            return []

    def _collect_candidate_targets(
        self,
        entities: List[dict],
        answer: str,
        retrieved_docs: List[dict],
    ) -> List[str]:
        """从 query 实体、检索命中的文档实体、以及回答文本中收集标准病虫害目标词"""
        candidates: List[str] = []
        seen = set()

        def _add(term: str):
            t = self.expander.get_standard_term(term.strip())
            if t and t not in seen and t in self.KNOWN_TARGET_TERMS:
                seen.add(t)
                candidates.append(t)

        for e in entities or []:
            if e.get("label") in self.PEST_DISEASE_LABELS and e.get("name"):
                _add(e["name"])

        for doc in retrieved_docs or []:
            meta = doc.get("metadata", {}) or {}
            doc_ents = meta.get("entities", [])
            if isinstance(doc_ents, str):
                doc_ents = [x.strip() for x in doc_ents.split(",") if x.strip()]
            for ent in doc_ents:
                _add(ent)
            doc_text = doc.get("text", "")
            for known in self.KNOWN_TARGET_TERMS:
                if known in doc_text:
                    _add(known)

        if answer:
            for known in self.KNOWN_TARGET_TERMS:
                if known in answer:
                    _add(known)

        return candidates

    def _do_learn(
        self,
        query: str,
        entities: List[dict],
        answer: str,
        retrieved_docs: List[dict],
    ) -> List[dict]:
        query_terms = self._extract_terms(query)
        if not query_terms:
            return []

        unknown_terms = [
            t for t in query_terms
            if not self.expander.has_domain_terms(t)
            and t not in self.QUERY_STOPWORDS
            and len(t) >= 2
        ]
        if not unknown_terms:
            return []

        hit_targets = self._collect_candidate_targets(entities, answer, retrieved_docs)
        if not hit_targets:
            return []

        recorded = []
        for term in unknown_terms[:3]:
            res = self._confirm_and_stage(query, term, hit_targets[:5], answer)
            if res:
                recorded.append(res)
        return recorded

    def _confirm_and_stage(
        self,
        query: str,
        term: str,
        candidates: List[str],
        answer: str,
    ) -> Optional[dict]:
        """确认候选映射并写入暂存池，达标后自动晋升到 domain_dict.json['learned']"""
        standard = None
        confidence = 0.0

        if self.llm is not None:
            prompt = (
                "你是一个荔枝种植领域专家。请判断以下用户口语/症状描述是否指代某个已知的荔枝病虫害或营养缺素。\n\n"
                f"用户原始问题：\"{query}\"\n"
                f"候选口语表达：\"{term}\"\n"
                f"可能对应的标准术语：{', '.join(candidates)}\n\n"
                "请严格按以下 JSON 格式之一回答，不要输出其他内容：\n"
                "{\"match\": true, \"standard\": \"标准术语名\", \"confidence\": 0.9}\n"
                "或 {\"match\": false}"
            )
            try:
                response = self._call_llm(prompt)
                json_match = re.search(r'\{.*?\}', response, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group())
                    if result.get("match") and result.get("standard") in candidates:
                        standard = result["standard"]
                        confidence = min(float(result.get("confidence", 0.8)), 0.95)
            except Exception as e:
                logger.debug(f"LLM 确认失败，尝试启发式回退: {e}")

        if standard is None and self._heuristic_confirm(query, term, candidates):
            standard = candidates[0]
            confidence = 0.65

        if standard is None:
            return None

        return self._record_staging(query, term, standard, confidence)

    def _record_staging(
        self,
        source_query: str,
        term: str,
        standard_term: str,
        confidence: float,
    ) -> dict:
        """写入暂存候选队列，达到晋升阈值时自动写入 domain_dict.json"""
        with self._lock:
            staging = self._load_staging()
            key = f"{term}->{standard_term}"
            now = datetime.now().isoformat()
            entry = staging.get(key, {
                "term": term,
                "standard": standard_term,
                "hit_count": 0,
                "confidence": confidence,
                "source_queries": [],
                "status": "staging",
                "first_seen": now,
                "last_seen": now,
            })
            entry["hit_count"] = int(entry.get("hit_count", 0)) + 1
            entry["confidence"] = max(float(entry.get("confidence", 0.0)), float(confidence))
            entry["last_seen"] = now
            queries = entry.get("source_queries", [])
            if source_query not in queries:
                queries.append(source_query)
            entry["source_queries"] = queries[-5:]

            should_promote = (
                entry["confidence"] >= self.auto_promote_confidence
                and entry["hit_count"] >= self.auto_promote_min_hits
            )
            if should_promote:
                entry["status"] = "promoted"

            staging[key] = entry
            self._save_staging(staging)

        if should_promote:
            self.expander.learn_term(source_query, term, standard_term, entry["confidence"])

        return entry

    def promote_candidate(self, term: str, standard_term: str) -> bool:
        """人工或测试显式批准将暂存词条晋升入正式词典"""
        key = f"{term}->{standard_term}"
        with self._lock:
            staging = self._load_staging()
            if key not in staging:
                return False
            entry = staging[key]
            entry["status"] = "promoted"
            self._save_staging(staging)
            source_q = (entry.get("source_queries") or [""])[0]
            conf = float(entry.get("confidence", 0.9))
        self.expander.learn_term(source_q, term, standard_term, conf)
        return True

    def _load_staging(self) -> Dict[str, dict]:
        if not self.staging_path.exists():
            return {}
        try:
            return json.loads(self.staging_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_staging(self, staging: Dict[str, dict]):
        self.staging_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.staging_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(staging, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.staging_path)

    def _heuristic_confirm(self, query: str, term: str, candidates: List[str]) -> bool:
        """启发式确认（无 LLM 或调用失败时的降级方案）"""
        context_keywords = [
            "怎么治", "怎么防", "什么病", "什么虫", "得了", "感染",
            "症状", "用药", "打药", "喷药", "治", "防", "烂", "发白",
            "发黑", "长毛", "长斑", "流", "蛀", "咬", "黄", "卷",
            "how to treat", "disease", "pest",
        ]
        has_context = any(kw in query.lower() for kw in context_keywords)
        has_content = bool(re.search(r'[\u4e00-\u9fff]{2,}', term))
        return has_context and has_content and len(candidates) > 0

    @classmethod
    def _extract_terms(cls, text: str) -> List[str]:
        """提取候选中文口语短语：优先整段描述短语与 jieba 分词片段"""
        terms: List[str] = []
        seen = set()
        # 1. 按常见疑问后缀切出主诉短语（如 "果子冒水长白毛"）
        clean = re.sub(r'[？?！!。，,\s]+', ' ', text).strip()
        for clause in clean.split():
            stripped = re.sub(r'(怎么治|怎么防|是什么病|啥病|怎么办|用什么药|打什么药)$', '', clause)
            if 3 <= len(stripped) <= 8 and re.fullmatch(r'[\u4e00-\u9fff]+', stripped):
                if stripped not in cls.QUERY_STOPWORDS and stripped not in seen:
                    seen.add(stripped)
                    terms.append(stripped)

        # 2. jieba 切词补充 2-6 字短语
        for w in jieba.lcut(text):
            w = w.strip()
            if 2 <= len(w) <= 6 and re.fullmatch(r'[\u4e00-\u9fff]+', w):
                if w not in cls.QUERY_STOPWORDS and w not in seen:
                    seen.add(w)
                    terms.append(w)

        return terms
