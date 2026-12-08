"""
多轮对话指代消解与检索改写器 (QueryRewriter)

解决问题：
用户在第 1 轮问“荔枝霜疫霉病怎么防治？”后，第 2 轮追问“那开花期能打吗？”或
“它可以用波尔多液混用吗？”，若直接拿第 2 轮原句检索会丢失核心主语导致召回崩溃。

策略：
1. 规则确定性指代检测与主语补全（零延迟、100% 离线可靠）：
   从 history / last_entities 提取最近一次显著领域实体（病害/虫害/药剂/品种/缺素），
   识别代词或省略主语的追问并补全检索 Query。
2. 可选 LLM 改写（当显式开启且 LLM 可用时），失败时自动回退规则结果。
"""
import re
from typing import List, Optional, Tuple


class QueryRewriter:
    """多轮指代消解与查询改写器"""

    ANAPHORIC_CUES = (
        "它", "这个", "这种", "那个", "那种", "这病", "这虫", "这药",
        "该病", "该虫", "该药", "此病", "此药", "那它", "上述",
    )

    FOLLOWUP_STARTERS = (
        "那", "还有", "如果", "要是", "可以", "能", "能不能", "多久",
        "用什么", "打什么", "怎么", "注意什么", "有危害吗", "安全吗",
    )

    SALIENT_LABELS = {"Disease", "Pest", "Chemical", "Deficiency", "Variety"}

    def __init__(self, parser=None, llm_client=None):
        self.parser = parser
        self.llm = llm_client

    def _extract_history_entities(
        self,
        history: List[dict],
        last_entities: Optional[List[dict]] = None,
    ) -> List[str]:
        """按最近优先顺序提取历史对话中的领域实体名称"""
        found: List[str] = []
        seen = set()

        for ent in reversed(last_entities or []):
            if isinstance(ent, dict):
                label = ent.get("label", "")
                name = ent.get("name", "")
            else:
                label, name = "", str(ent)
            if name and (not label or label in self.SALIENT_LABELS) and name not in seen:
                seen.add(name)
                found.append(name)

        if self.parser is not None and history:
            for turn in reversed(history[-3:]):
                text = f"{turn.get('user', '')} {turn.get('assistant', '')[:300]}"
                ents = self.parser.extract_entities(text)
                for e in ents:
                    if e.get("label") in self.SALIENT_LABELS:
                        name = e["name"]
                        if name not in seen:
                            seen.add(name)
                            found.append(name)
        return found

    def needs_rewrite(
        self,
        query: str,
        current_entities: List[dict],
        history: List[dict],
        last_entities: Optional[List[dict]] = None,
    ) -> bool:
        """判断当前查询是否属于省略主语/包含指代词的多轮追问"""
        if not history and not last_entities:
            return False

        has_salient_subject = any(
            e.get("label") in {"Disease", "Pest", "Deficiency", "Variety"}
            for e in (current_entities or [])
        )
        has_anaphora = any(cue in query for cue in self.ANAPHORIC_CUES)
        if has_anaphora:
            return True

        if not has_salient_subject:
            stripped = query.strip()
            if len(stripped) <= 18 or any(stripped.startswith(s) for s in self.FOLLOWUP_STARTERS):
                return True
        return False

    def rewrite(
        self,
        query: str,
        history: Optional[List[dict]] = None,
        last_entities: Optional[List[dict]] = None,
        current_entities: Optional[List[dict]] = None,
        use_llm: bool = False,
    ) -> Tuple[str, bool]:
        """
        执行查询改写。

        Returns:
            (rewritten_query, was_rewritten)
        """
        history = history or []
        if current_entities is None and self.parser is not None:
            current_entities = self.parser.extract_entities(query)

        if not self.needs_rewrite(query, current_entities or [], history, last_entities):
            return query, False

        history_subjects = self._extract_history_entities(history, last_entities)
        if not history_subjects:
            return query, False

        primary = history_subjects[0]
        # 避免重复拼接已存在的实体
        cur_names = {e.get("name", "") for e in (current_entities or [])}
        missing_subjects = [s for s in history_subjects[:2] if s not in query and s not in cur_names]
        if not missing_subjects:
            return query, False

        # 规则替换显式指代词或前置上下文实体
        rewritten = query
        replaced = False
        for cue in ("这种病", "该病", "此病", "这病", "这种虫", "该虫", "这虫", "这种药", "该药", "此药", "这药", "它"):
            if cue in rewritten:
                rewritten = rewritten.replace(cue, missing_subjects[0], 1)
                replaced = True
                break

        if not replaced:
            prefix = " ".join(missing_subjects)
            clean_q = re.sub(r'^(那|那么|还有|另外)[，,\s]*', '', rewritten.strip())
            rewritten = f"{prefix} {clean_q}"

        if use_llm and self.llm is not None:
            try:
                last_turn = history[-1] if history else {}
                prompt = (
                    "将下面的多轮追问改写为一句独立完整、保留全部农技约束的检索问题，只输出改写后的一句话：\n"
                    f"上一轮问题：{last_turn.get('user', '')}\n"
                    f"当前追问：{query}\n"
                    f"已知主语：{', '.join(missing_subjects)}\n"
                )
                if hasattr(self.llm, "invoke"):
                    resp = self.llm.invoke([{"role": "user", "content": prompt}])
                    cand = (getattr(resp, "content", "") or "").strip()
                    if 4 <= len(cand) <= 80:
                        rewritten = cand
            except Exception:
                pass

        return rewritten.strip(), (rewritten.strip() != query.strip())
