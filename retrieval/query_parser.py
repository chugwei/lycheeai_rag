"""
查询理解与解析（支持中英文）

功能：
1. 意图分类（基于规则的关键词匹配，中英文双语）
2. 实体抽取（基于词典，中英文双语）
3. 物候期匹配（日期→阶段）
4. 查询改写（LLM扩展变体，可选）
5. 语言检测（自动识别查询语言）
"""
import re
from datetime import datetime, date
from typing import List, Optional, Dict
from loguru import logger

from config.settings import get_config


class QueryParser:
    """查询理解与解析（支持中英文）"""

    # 中文意图关键词模式
    INTENT_PATTERNS = {
        "pest_diagnosis": [
            "诊断", "什么病", "什么虫", "得了", "感染", "症状",
            "怎么治", "怎么防治", "叶子", "果实", "图片"
        ],
        "agronomy_advice": [
            "怎么种", "怎么管理", "施肥", "修剪", "灌溉", "什么时候",
            "怎么操作", "农事", "管理", "种植"
        ],
        "relation_reasoning": [
            "为什么", "原因", "导致", "关系", "影响", "因为",
            "关联", "因果", "之间"
        ],
    }

    # 英文意图关键词模式（荔枝领域）
    EN_INTENT_PATTERNS = {
        "pest_diagnosis": [
            "diagnos", "disease", "pest", "infection", "symptom",
            "what disease", "what pest", "how to treat", "leaf", "fruit"
        ],
        "agronomy_advice": [
            "how to plant", "how to grow", "management", "fertiliz",
            "prun", "irrigat", "cultivat", "when to"
        ],
        "relation_reasoning": [
            "why", "cause", "lead to", "result in", "relationship",
            "effect", "impact", "because", "correlation"
        ],
    }

    def __init__(self):
        self.phenology_mapping = get_config("phenology.stage_month_mapping", {})
        self._bilingual_enabled = get_config("bilingual.enabled", True)

    def _detect_query_language(self, query: str) -> str:
        """检测查询语言"""
        if not self._bilingual_enabled:
            return "zh"
        from utils.lang_detector import detect_language
        return detect_language(query, method="precise")

    def parse(self, query: str, has_image: bool = False,
              phenology_date: str = None) -> dict:
        """查询解析主入口"""
        query_lang = self._detect_query_language(query)
        intent = self.classify_intent(query, has_image, language=query_lang)
        entities = self.extract_entities(query, language=query_lang)
        days_to_harvest = self.extract_days_to_harvest(query)
        phenology = self.match_phenology(
            phenology_date=phenology_date,
            query=query,
            days_to_harvest=days_to_harvest,
        )

        result = {
            "query": query,
            "intent": intent,
            "entities": entities,
            "phenology": phenology,
            "days_to_harvest": days_to_harvest,
            "has_image": has_image,
            "language": query_lang,
        }

        logger.debug(f"查询解析: [{query_lang}] {result}")
        return result

    @staticmethod
    def extract_days_to_harvest(query: str) -> Optional[int]:
        """从查询中提取距离采收/采摘的天数提示（如“还有3天采摘”“采前5天”）"""
        if not query:
            return None
        patterns = [
            r'(?:还有|再过|距[离]?采[摘收]还有?|离采[摘收]还有?)\s*(\d{1,2})\s*天',
            r'采[摘收]?前\s*(\d{1,2})\s*天',
            r'(\d{1,2})\s*天[后内]?(?:就|准备|要|可以)?采[摘收]',
        ]
        for pat in patterns:
            m = re.search(pat, query)
            if m:
                try:
                    days = int(m.group(1))
                    if 0 <= days <= 60:
                        return days
                except ValueError:
                    pass
        if any(kw in query for kw in ("马上采摘", "快采摘了", "快要摘了", "明天采摘", "即将采收")):
            return 2
        return None

    def classify_intent(self, query: str, has_image: bool = False,
                        language: str = "zh") -> str:
        """意图分类（支持中英文）"""
        # 有图片默认为诊断意图
        if has_image:
            return "pest_diagnosis"

        # 根据语言选择意图词典
        if language == "en":
            patterns = self.EN_INTENT_PATTERNS
            query_lower = query.lower()
            scores = {}
            for intent, keywords in patterns.items():
                score = sum(1 for kw in keywords if kw in query_lower)
                if score > 0:
                    scores[intent] = score
        else:
            patterns = self.INTENT_PATTERNS
            scores = {}
            for intent, keywords in patterns.items():
                score = sum(1 for kw in keywords if kw in query)
                if score > 0:
                    scores[intent] = score

        if scores:
            return max(scores, key=scores.get)
        return "knowledge_qa"

    def extract_entities(self, query: str, language: str = "zh") -> List[dict]:
        """基于词典的实体识别（支持中英文）"""
        entity_patterns = {
            "Disease": ["霜疫霉病", "炭疽病", "酸腐病", "溃疡病",
                        "叶斑病", "煤烟病", "灰霉病", "鬼扫病", "毛毡病"],
            "Pest": ["蒂蛀虫", "蝽象", "荔枝蝽", "椿象", "蓟马", "卷叶蛾", "天牛",
                     "金龟子", "红蜘蛛", "尺蠖", "瘿螨", "介壳虫", "蚧壳虫", "蚜虫", "白蚁"],
            "Phenology": ["秋梢萌动", "秋梢老熟", "花芽分化", "花穗生长期",
                          "花穗期", "开花期", "幼果期", "果实膨大期",
                          "成熟期", "休眠期"],
            "Chemical": ["波尔多液", "石硫合剂", "多菌灵", "甲基托布津", "代森锰锌",
                         "甲霜灵·锰锌", "精甲霜灵·锰锌", "烯酰吗啉", "咪鲜胺",
                         "苯醚甲环唑", "吡唑醚菌酯", "嘧菌酯", "百菌清",
                         "氯虫苯甲酰胺", "高效氯氟氰菊酯", "氯氰菊酯", "溴氰菊酯",
                         "敌百虫", "吡虫啉", "阿维菌素", "乙基多杀菌素", "噻嗪酮",
                         "毒死蜱", "甲胺磷", "氧乐果", "克百威", "三唑磷"],
            "Variety": ["桂味", "糯米糍", "妃子笑", "白糖罂", "黑叶",
                        "白蜡", "槐枝", "怀枝", "仙进奉", "增城挂绿"],
            "Deficiency": ["缺氮", "缺磷", "缺钾", "缺钙", "缺镁", "缺铁", "缺硼", "缺锌"],
        }

        # 英文实体词典
        en_entity_patterns = {
            "Disease": ["downy blight", "anthracnose", "sour rot",
                        "canker", "witch's broom", "leaf spot", "sooty mold"],
            "Pest": ["litchi stink bug", "fruit borer", "leaf roller",
                     "longhorn beetle", "spider mite", "thrips"],
            "Phenology": ["shoot emergence", "flower bud differentiation",
                          "flowering", "fruit set", "fruit expansion",
                          "maturity", "dormancy", "harvest"],
            "Chemical": ["bordeaux mixture", "carbendazim",
                         "mancozeb", "cypermethrin", "imidacloprid", "abamectin"],
            "Variety": ["feizixiao", "guiwei", "nuomici", "heiye",
                        "baila", "huaizhi", "lychee"],
        }

        entities = []
        seen = set()

        if language == "en":
            patterns = en_entity_patterns
            query_lower = query.lower()
            for label, keywords in patterns.items():
                for keyword in keywords:
                    if keyword in query_lower and f"{label}:{keyword}" not in seen:
                        entities.append({"label": label, "name": keyword})
                        seen.add(f"{label}:{keyword}")
        else:
            patterns = entity_patterns
            for label, keywords in patterns.items():
                for keyword in keywords:
                    if keyword in query and f"{label}:{keyword}" not in seen:
                        entities.append({"label": label, "name": keyword})
                        seen.add(f"{label}:{keyword}")

        return entities

    def _extract_explicit_phenology(self, query: str) -> Optional[str]:
        """从查询文本中提取显式提及的物候期（优先于系统日期推断）"""
        if not query:
            return None
        stage_aliases = {
            "开花期": ["开花期", "盛花期", "初花期", "末花期", "花期"],
            "花穗生长期": ["花穗生长期", "花穗期", "抽穗期", "花穗发育期", "现蕾期", "抽花穗"],
            "幼果期": ["幼果期", "坐果期", "小果期", "生理落果期"],
            "果实膨大期": ["果实膨大期", "膨果期", "果实生长期", "果实发育期", "挂果期", "转色期"],
            "成熟期": ["成熟期", "采收期", "采摘期", "采果期", "快采摘", "采前"],
            "秋梢萌动": ["秋梢萌动", "秋梢期", "放秋梢", "秋梢抽发期", "秋梢"],
            "秋梢老熟": ["秋梢老熟", "末次秋梢"],
            "花芽分化": ["花芽分化", "花芽期", "成花期"],
            "休眠期": ["休眠期", "冬季休眠", "越冬期", "冬季清园"],
        }
        # 先按词长降序匹配，避免“花穗生长期”被“花期”等短词截胡
        candidates = []
        for stage, aliases in stage_aliases.items():
            for alias in aliases:
                candidates.append((len(alias), alias, stage))
        candidates.sort(reverse=True)
        for _, alias, stage in candidates:
            if alias in query:
                return stage
        return None

    def match_phenology(
        self,
        phenology_date: str = None,
        query: str = None,
        days_to_harvest: Optional[int] = None,
    ) -> Optional[dict]:
        """物候期匹配 - 查询显式物候期优先，否则按日期推断"""
        if phenology_date:
            try:
                d = datetime.strptime(phenology_date, "%Y-%m-%d").date()
            except ValueError:
                logger.warning(f"日期格式错误: {phenology_date}，使用今天")
                d = date.today()
        else:
            d = date.today()

        month = d.month

        # 按月匹配候选阶段
        matched_stages = []
        for stage, months in self.phenology_mapping.items():
            if month in months:
                matched_stages.append(stage)

        explicit_stage = self._extract_explicit_phenology(query or "")
        if explicit_stage:
            return {
                "name": explicit_stage,
                "date": d.isoformat(),
                "month": month,
                "solar_term": self._get_solar_term(d),
                "all_candidates": [explicit_stage] + [s for s in matched_stages if s != explicit_stage],
                "source": "query",
                "days_to_harvest": days_to_harvest,
            }

        if days_to_harvest is not None and days_to_harvest <= 21:
            return {
                "name": "成熟期",
                "date": d.isoformat(),
                "month": month,
                "solar_term": self._get_solar_term(d),
                "all_candidates": ["成熟期"] + [s for s in matched_stages if s != "成熟期"],
                "source": "query_harvest_hint",
                "days_to_harvest": days_to_harvest,
            }

        if not matched_stages:
            return None

        stage = matched_stages[0]
        return {
            "name": stage,
            "date": d.isoformat(),
            "month": month,
            "solar_term": self._get_solar_term(d),
            "all_candidates": matched_stages,
            "source": "date",
            "days_to_harvest": days_to_harvest,
        }

    def _get_solar_term(self, d: date) -> str:
        """根据日期近似推断节气（简化版）"""
        # 24节气近似日期（基于公历）
        solar_terms = [
            (1, 6, "小寒"), (1, 20, "大寒"),
            (2, 4, "立春"), (2, 19, "雨水"),
            (3, 6, "惊蛰"), (3, 21, "春分"),
            (4, 5, "清明"), (4, 20, "谷雨"),
            (5, 6, "立夏"), (5, 21, "小满"),
            (6, 6, "芒种"), (6, 21, "夏至"),
            (7, 7, "小暑"), (7, 23, "大暑"),
            (8, 8, "立秋"), (8, 23, "处暑"),
            (9, 8, "白露"), (9, 23, "秋分"),
            (10, 8, "寒露"), (10, 24, "霜降"),
            (11, 7, "立冬"), (11, 22, "小雪"),
            (12, 7, "大雪"), (12, 22, "冬至"),
        ]

        for m, day, name in solar_terms:
            if m == d.month and day <= d.day:
                return name
            if m == d.month and day > d.day:
                # 找上一个节气
                idx = solar_terms.index((m, day, name))
                if idx > 0:
                    return solar_terms[idx - 1][2]
                return "冬至"
        return ""
