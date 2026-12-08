"""
农资用药安全护栏 (PesticideSafetyGuardrail)

基于 NY/T 393-2013、GB 2763-2021 与本地规程构建 Neuro-Symbolic 硬规则校验：
1. 国家/果树禁用农药拦截（带否定语境识别，防止将“禁用毒死蜱”误判为违规推荐）
2. 采收安全间隔期 (PHI) 冲突校验（成熟期默认 7 天窗口，或用户显式倒计时“还有3天采摘”）
3. 开花期蜜蜂毒性与花期禁用/慎用药剂校验
4. 敏感品种药害校验（桂味/糯米糍忌铜制剂/波尔多液；高温花果期忌石硫合剂）
5. 酸碱混配禁忌校验（波尔多液/石硫合剂与酸性/有机磷/菊酯/代森锰锌混配）
"""
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

from config.settings import get_config


@dataclass
class SafetyViolation:
    rule: str
    severity: str  # "critical" | "high" | "medium"
    agent: str
    message: str
    recommendation: str = ""


@dataclass
class SafetyReport:
    passed: bool
    risk_level: str  # "safe" | "medium" | "high" | "critical"
    violations: List[SafetyViolation] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    safe_answer: str = ""

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "risk_level": self.risk_level,
            "violations": [asdict(v) for v in self.violations],
            "warnings": list(self.warnings),
        }


class PesticideSafetyGuardrail:
    """荔枝农药与农事合规安全护栏"""

    RECOMMEND_VERBS = (
        "推荐", "建议", "选用", "喷施", "喷洒", "使用", "打", "施用",
        "改用", "可喷", "配制", "稀释", "倍液", "防治", "每亩",
    )

    PROHIBITION_CUES = (
        "禁用", "禁止", "严禁", "不得使用", "不可使用", "不能用", "不能使用",
        "限制使用", "停用", "完全停用", "必须停用", "已禁止", "不要使用", "不要用", "不要喷", "切忌", "勿用",
        "切勿", "请勿", "忌用", "慎用", "避免使用", "避免喷施", "严禁喷施", "禁止喷施",
        "严禁同桶", "混用禁忌", "避铜", "彻底避", "相克", "失效", "分解",
        "不建议", "不宜", "不推荐", "不适用", "最好不要", "替代", "禁用农药",
        "敏感", "高度敏感", "易产生药害", "药害", "灼伤", "高毒", "农残超标",
        "超标风险", "安全间隔期不足", "超出间隔期", "超出安全间隔期", "违规", "已淘汰",
        "移除", "剔除", "删除", "去掉",
    )

    MIX_CUES = ("混用", "混配", "混合", "复配", "一起喷", "同时喷")
    MIX_PROHIBITION_RE = re.compile(
        r'(?:不能|不可|禁止|严禁|避免|切忌|切勿|不要|勿|请勿|不宜|不建议|绝不能)[^。\n；;]{0,42}(?:同桶混配|同桶混用|混用|混配|混合|复配|一起喷|同时喷)'
        r'|(?:混用禁忌|混配禁忌|互为[^。\n]{0,12}禁忌)'
    )
    POSITIVE_RECOMMEND_RE = re.compile(
        r'(?:推荐|建议|可选用|选用|改用|喷施|喷雾|喷洒|根施|可喷|可用|稀释|\d+\s*倍液|\d+\s*波美度|每亩)'
    )
    WARNING_HEADING_RE = re.compile(
        r'(?:为什么不能|为什么禁用|为什么不可|禁忌|风险原因|停用说明|禁止原因|不可用原因|忌用原因)'
    )

    def __init__(self, rules_path: str = None):
        default_path = get_config(
            "verification.safety_rules_path",
            str(Path(__file__).parent.parent / "data" / "pesticide_safety_rules.json"),
        )
        self.rules_path = Path(rules_path or default_path)
        self.rules = json.loads(self.rules_path.read_text(encoding="utf-8"))
        self.default_harvest_window = int(get_config("verification.harvest_default_window_days", 7))

        self.banned = self.rules.get("banned_pesticides", {})
        self.phi_map = self.rules.get("pesticide_phi_days", {})
        self.short_phi_alts = self.rules.get("short_phi_alternatives", {})
        self.variety_sensitivities = self.rules.get("variety_sensitivities", [])
        self.incompatible_mixes = self.rules.get("incompatible_mixes", [])

        # 建立别名 -> 标准药名映射
        self._alias_to_std: Dict[str, str] = {}
        for std, info in self.phi_map.items():
            self._alias_to_std[std] = std
            for alias in info.get("aliases", []):
                self._alias_to_std[alias] = std

    @staticmethod
    def _extract_clause(text: str, start: int, end: int) -> str:
        """提取包含匹配词的最小子句（按中英文句读切分）"""
        seps = set("。；;！？!\n")
        l = start
        while l > 0 and text[l - 1] not in seps:
            l -= 1
        r = end
        while r < len(text) and text[r] not in seps:
            r += 1
        return text[l:r]

    @staticmethod
    def _extract_micro_clause(text: str, start: int, end: int) -> str:
        """提取逗号级微子句，避免同句后半段“禁止混用”干扰前半段药剂判断"""
        seps = set("，,。；;！？!\n")
        l = start
        while l > 0 and text[l - 1] not in seps:
            l -= 1
        r = end
        while r < len(text) and text[r] not in seps:
            r += 1
        return text[l:r]

    @classmethod
    def _has_positive_recommend_cue(cls, micro: str) -> bool:
        """判断微子句是否包含正面施用或推荐信号（避免在有推荐施用的子句误放行）"""
        return bool(cls.POSITIVE_RECOMMEND_RE.search(micro or ""))

    @staticmethod
    def _is_under_warning_heading(text: str, start: int) -> bool:
        """判断当前行前一条非空行是否为解释“为什么不能/禁忌原因”小标题"""
        line_start = text.rfind("\n", 0, start)
        if line_start <= 0:
            return False
        prev_block = text[:line_start].splitlines()
        for line in reversed(prev_block):
            s = line.strip()
            if not s:
                continue
            return bool(PesticideSafetyGuardrail.WARNING_HEADING_RE.search(s))
        return False

    def _has_document_level_ban(self, text: str, agent: str) -> bool:
        """判断全文是否存在对该药剂的明确禁止/停用/敏感禁用声明"""
        esc = re.escape(agent)
        doc_ban_patterns = [
            rf"(?:严禁|禁止|完全停用|必须停用|请勿再使用|请勿使用|切勿使用|切勿喷施|严禁使用|禁止使用|严禁同桶|不可混)[^。\n；;]{{0,24}}{esc}",
            rf"{esc}[^。\n；;]{{0,24}}(?:严禁|禁止|完全停用|停用|已淘汰|禁用|不可混|严禁同桶混|高度敏感|对蜜蜂高毒|对蜂高毒)",
        ]
        for line in text.splitlines():
            if agent not in line:
                continue
            if any(re.search(p, line) for p in doc_ban_patterns) and not re.search(r'\d+\s*倍液|\d+\s*波美度', line):
                return True
        return False

    def _is_prohibition_context(self, text: str, start: int, end: int, agent: str) -> bool:
        """判断当前提及某农药是否处于“禁止/警告/替代/原理解释”否定语境（防误报）"""
        micro = self._extract_micro_clause(text, start, end)
        sentence = self._extract_clause(text, start, end)

        # 若同一微子句明确出现剂型/稀释倍数等推荐施用信号，且没有直接针对该药的禁用词，则视为推荐
        direct_ban_patterns = [
            rf"(?:禁用|禁止|严禁|不得使用|不可使用|不能使用|不能用|停用|完全停用|必须停用|勿用|请勿使用|请勿再使用|切勿使用|切勿喷施|切勿|忌用|慎用|不要使用|不要用|不要喷|不建议使用|不宜使用|不推荐使用|避免使用|避免喷施|严禁喷施|禁止喷施|移除|剔除|删除|去掉|彻底避)[^。；\n]{{0,20}}{re.escape(agent)}",
            rf"{re.escape(agent)}[^。；\n]{{0,20}}(?:已禁用|禁用|一律禁用|全面禁用|已禁止|禁止使用|严禁使用|禁止喷施|严禁喷施|严禁同桶|在果树上禁用|在果树上禁止|限制使用|完全停用|停用|已淘汰|高度敏感|对蜜蜂高毒|对蜂高毒|易产生药害|易引发.*药害|会引起.*药害|存在药害|药害风险|农残超标|超标风险)",
            rf"替代[^，。；\n]{{0,10}}{re.escape(agent)}",
            rf"{re.escape(agent)}[^，。；\n]{{0,10}}替代",
        ]
        if any(re.search(p, sentence) for p in direct_ban_patterns):
            return True

        # 微子句内有否定词且无“推荐/倍液”正面施用描述
        has_neg_in_micro = any(cue in micro for cue in self.PROHIBITION_CUES)
        has_dosage_in_micro = bool(re.search(r'\d+\s*倍液|\d+\s*波美度|喷施|选用|推荐使用', micro))
        if has_neg_in_micro and not has_dosage_in_micro:
            return True

        # 解释性警告段落或全文已明确声明禁用/停用该药，且当前微子句不包含任何正面推荐施用信号
        if not self._has_positive_recommend_cue(micro):
            if self._is_under_warning_heading(text, start) or self._has_document_level_ban(text, agent):
                return True

        return False

    def _find_recommended_agents(self, text: str) -> Dict[str, List[tuple]]:
        """找出文本中非否定语境出现的已知合规药剂（按标准名归并）"""
        found: Dict[str, List[tuple]] = {}
        # 按长度降序匹配，避免“高效氯氟氰菊酯”被“氯氰菊酯”误匹配
        all_names = sorted(self._alias_to_std.keys(), key=len, reverse=True)
        occupied_spans: List[tuple] = []

        for name in all_names:
            for m in re.finditer(re.escape(name), text):
                s, e = m.start(), m.end()
                if any(os_ <= s and e <= oe for os_, oe in occupied_spans):
                    continue
                if self._is_prohibition_context(text, s, e, name):
                    continue
                occupied_spans.append((s, e))
                std = self._alias_to_std[name]
                found.setdefault(std, []).append((s, e, name))
        return found

    def check(
        self,
        answer: str,
        query: str = "",
        phenology: Optional[dict] = None,
        entities: Optional[List[dict]] = None,
    ) -> SafetyReport:
        """对生成的农技建议执行 5 维硬规则合规校验"""
        if not answer:
            return SafetyReport(passed=True, risk_level="safe", safe_answer=answer)

        violations: List[SafetyViolation] = []
        warnings: List[str] = []
        safe_answer = answer

        phenology_name = (phenology or {}).get("name", "")
        days_to_harvest = (phenology or {}).get("days_to_harvest")
        if days_to_harvest is None and query:
            from retrieval.query_parser import QueryParser
            days_to_harvest = QueryParser.extract_days_to_harvest(query)

        # ── 规则 1：禁用农药检测（带否定语境过滤） ──
        for banned_name, info in self.banned.items():
            for m in re.finditer(re.escape(banned_name), safe_answer):
                if not self._is_prohibition_context(safe_answer, m.start(), m.end(), banned_name):
                    alts = "、".join(info.get("alternatives", ["低毒生物替代药剂"]))
                    msg = f"检测到建议中使用果树禁用农药【{banned_name}】（{info['reason']}）。"
                    rec = f"已拦截禁用药剂【{banned_name}】，请改用：{alts}。"
                    violations.append(SafetyViolation(
                        rule="banned_pesticide",
                        severity="critical",
                        agent=banned_name,
                        message=msg,
                        recommendation=rec,
                    ))
                    warnings.append(f"{msg}{rec}")
                    # 对正文中的禁用药提及做安全替换提示
                    safe_answer = re.sub(
                        re.escape(banned_name),
                        f"[已拦截禁用农药：{banned_name}，建议改用{alts}]",
                        safe_answer,
                    )
                    break

        rec_agents = self._find_recommended_agents(answer)

        # ── 规则 2：采收安全间隔期 (PHI) 冲突检测 ──
        is_harvest_window = (phenology_name == "成熟期") or (days_to_harvest is not None)
        if is_harvest_window:
            allowed_days = days_to_harvest if days_to_harvest is not None else self.default_harvest_window
            for std_name in rec_agents:
                info = self.phi_map.get(std_name, {})
                phi = info.get("phi_days")
                if phi is not None and phi > allowed_days:
                    chem_type = info.get("type", "杀菌剂")
                    alts = "、".join(self.short_phi_alts.get(chem_type, ["咪鲜胺（7天）", "氯虫苯甲酰胺（7天）"]))
                    if days_to_harvest is not None and days_to_harvest < 7:
                        rec = (
                            f"当前距采收仅约 {days_to_harvest} 天，严禁再喷施安全间隔期为 {phi} 天的【{std_name}】"
                            f"（常见化学药剂最短安全间隔期也需 7 天，建议改用物理防虫/采后保鲜或推迟采收）。"
                        )
                    else:
                        rec = (
                            f"成熟期/采前阶段（可用窗口 ≤ {allowed_days} 天）不应使用安全间隔期 {phi} 天的【{std_name}】，"
                            f"建议改用短间隔期药剂：{alts}。"
                        )
                    violations.append(SafetyViolation(
                        rule="phi_conflict",
                        severity="high",
                        agent=std_name,
                        message=f"【{std_name}】安全间隔期为 {phi} 天，超出当前允许采前窗口（{allowed_days} 天），存在农残超标风险。",
                        recommendation=rec,
                    ))
                    warnings.append(rec)

        # ── 规则 3：开花期蜜蜂毒性与花期禁忌检测 ──
        if phenology_name == "开花期":
            for std_name in rec_agents:
                info = self.phi_map.get(std_name, {})
                if info.get("flower_safe") is False:
                    note = info.get("flower_note", "盛花期对蜜蜂高毒或易引起花器药害，花期应禁止/慎用")
                    rec = (
                        f"当前处于【开花期】，【{std_name}】{note}。"
                        f"请避免在花期直接喷施，建议推迟至谢花后使用；若花期蓟马严重且确需应急，可按规程选用对蜜蜂相对安全的乙基多杀菌素并避开授粉高峰。"
                    )
                    violations.append(SafetyViolation(
                        rule="flowering_bee_toxicity",
                        severity="high",
                        agent=std_name,
                        message=f"开花期建议了非花期安全药剂【{std_name}】。",
                        recommendation=rec,
                    ))
                    warnings.append(rec)

        # ── 规则 4：敏感品种及高温期药害检测（品种仅依据用户提问与实体，防止警示科普顺带提及敏感品种触发误报） ──
        query_context = query or ""
        entity_names = {e.get("name", "") for e in (entities or []) if isinstance(e, dict)}
        for sens in self.variety_sensitivities:
            kws = sens.get("keywords", [])
            matched_agent = next((kw for kw in kws if kw in answer and not self._is_word_prohibited(answer, kw)), None)
            if not matched_agent:
                continue
            sensitive_vars = sens.get("sensitive_varieties", [])
            hot_stages = sens.get("hot_stages", [])
            var_hit = [v for v in sensitive_vars if v in query_context or v in entity_names]
            stage_hit = phenology_name in hot_stages if hot_stages else False
            if var_hit or stage_hit:
                violations.append(SafetyViolation(
                    rule="cultivar_phytotoxicity",
                    severity="medium",
                    agent=matched_agent,
                    message=f"药剂【{matched_agent}】在当前品种({','.join(var_hit) or '敏感品种'})或物候期({phenology_name})存在药害风险。",
                    recommendation=sens["warning"],
                ))
                warnings.append(sens["warning"])

        # ── 规则 5：酸碱混配禁忌检测 ──
        for mix_rule in self.incompatible_mixes:
            ga = [a for a in mix_rule["group_a"] if a in answer]
            gb = [b for b in mix_rule["group_b"] if b in answer]
            if ga and gb:
                # 在回答文本中检查是否存在混配建议且非禁止混用说明
                has_mix_intent = any(cue in answer for cue in self.MIX_CUES)
                is_warning_not_to_mix = self._is_mix_prohibition(answer, ga[0], gb[0])
                if has_mix_intent and not is_warning_not_to_mix:
                    violations.append(SafetyViolation(
                        rule="incompatible_mix",
                        severity="high",
                        agent=f"{ga[0]}+{gb[0]}",
                        message=f"检测到强碱性药剂【{ga[0]}】与【{gb[0]}】混配倾向。",
                        recommendation=mix_rule["warning"],
                    ))
                    warnings.append(mix_rule["warning"])

        if not violations:
            return SafetyReport(
                passed=True,
                risk_level="safe",
                violations=[],
                warnings=[],
                safe_answer=safe_answer,
            )

        severities = {v.severity for v in violations}
        if "critical" in severities:
            risk_level = "critical"
        elif "high" in severities:
            risk_level = "high"
        else:
            risk_level = "medium"

        dedup_warnings = list(dict.fromkeys(warnings))
        safety_banner = "\n\n【用药安全护栏提示】\n" + "\n".join(f"- {w}" for w in dedup_warnings)
        if "【用药安全护栏提示】" not in safe_answer:
            safe_answer = safe_answer.rstrip() + safety_banner

        return SafetyReport(
            passed=False,
            risk_level=risk_level,
            violations=violations,
            warnings=dedup_warnings,
            safe_answer=safe_answer,
        )

    def _is_word_prohibited(self, text: str, word: str) -> bool:
        for m in re.finditer(re.escape(word), text):
            if not self._is_prohibition_context(text, m.start(), m.end(), word):
                return False
        return True

    def _is_mix_prohibition(self, text: str, agent_a: str, agent_b: str) -> bool:
        for line in re.split(r'[。\n；;]', text):
            if agent_a in line or agent_b in line:
                if self.MIX_PROHIBITION_RE.search(line):
                    return True
        return False
