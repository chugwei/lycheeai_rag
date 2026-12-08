"""
多模态农情工具路由与闭环检索反馈器 (AgriToolRouter)

盘活 13 个外部视觉识别与病虫害/产量预测 API：
1. 图像自动路由（image_api_type == "auto" 时，结合查询文本 + 物候期自动选择最匹配视觉模型）
2. 文本触发预测路由（霜疫霉病风险、椿象预警、炭疽病预警、产量预测，支持城市名->编码自动映射）
3. 并行调度 + 快速超时保护（router_timeout=5s），外部隧道不可达时优雅降级
4. 闭环检索反馈：将监测数值/风险等级转化为反馈检索词与物候修正信号，驱动知识库二次精准检索
"""
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from loguru import logger

from config.settings import get_config


CITY_CODE_MAP = {
    "从化": "440117",
    "增城": "440118",
    "广州": "440100",
    "茂名": "440900",
    "高州": "440981",
    "电白": "440904",
    "湛江": "440800",
    "廉江": "440881",
    "惠州": "441300",
    "东莞": "441900",
    "阳江": "441700",
    "灵山": "450721",
    "钦州": "450700",
    "海口": "460100",
    "漳州": "350600",
}


@dataclass
class ToolPlan:
    vision_tool: Optional[str] = None
    prediction_tools: List[str] = field(default_factory=list)
    city_code: str = "441284"
    city_name: Optional[str] = None
    routing_reason: str = ""


@dataclass
class ToolExecutionResult:
    plan: ToolPlan
    image_analysis: Optional[dict] = None
    prediction_results: Dict[str, dict] = field(default_factory=dict)
    tool_calls: List[dict] = field(default_factory=list)
    feedback_queries: List[str] = field(default_factory=list)
    phenology_override: Optional[str] = None
    context_summary: str = ""


class AgriToolRouter:
    """13 路视觉与农情预警 API 自主路由及检索反馈闭环器"""

    VISION_RULES = {
        "guoshi": {
            "keywords": ("成熟", "成熟度", "熟没熟", "熟了", "采摘", "采收", "绿果", "青果", "转色", "红果", "可以摘", "甜度"),
            "phenology_bonus": {"成熟期": 2.0, "果实膨大期": 1.2},
        },
        "baidian": {
            "keywords": ("白点", "白毛", "白霜", "霉层", "病斑", "霜疫霉", "炭疽病", "发病", "烂果", "黑斑", "什么病"),
            "phenology_bonus": {"果实膨大期": 0.6, "幼果期": 0.6},
        },
        "dizhuchong": {
            "keywords": ("蒂蛀虫", "蛀虫", "化蛹", "虫孔", "虫粪", "虫害", "落果", "虫茧", "什么虫"),
            "phenology_bonus": {"果实膨大期": 0.5, "成熟期": 0.5},
        },
        "cixionghua": {
            "keywords": ("雌雄", "雌花", "雄花", "雌花比例", "授粉比例", "公花", "母花"),
            "phenology_bonus": {"开花期": 1.5},
        },
        "huasui": {
            "keywords": ("花穗", "抽穗", "花序", "成花", "花量"),
            "phenology_bonus": {"花穗生长期": 1.8},
        },
        "kaihualv": {
            "keywords": ("开花率", "开花比例", "盛花", "开了多少"),
            "phenology_bonus": {"开花期": 1.8},
        },
        "zuoguolv": {
            "keywords": ("坐果率", "坐果", "幼果个数", "挂果率", "留果", "保果"),
            "phenology_bonus": {"幼果期": 2.0},
        },
        "shao": {
            "keywords": ("新梢长度", "粗度", "梢长", "新梢生长", "秋梢长度"),
            "phenology_bonus": {"秋梢萌动": 1.5, "秋梢老熟": 1.2},
        },
        "shaoliang": {
            "keywords": ("梢量", "抽梢", "叶梢比例", "控梢", "树冠梢"),
            "phenology_bonus": {"秋梢萌动": 1.2},
        },
    }

    def __init__(self, api_client=None, timeout: float = None):
        self._api_client = api_client
        self.timeout = float(timeout or get_config("external_api.router_timeout", 5.0))

    @property
    def api_client(self):
        if self._api_client is None:
            from external_apis.api_client import LycheeAPIClient
            self._api_client = LycheeAPIClient()
        return self._api_client

    @staticmethod
    def _extract_city(query: str, default_code: str = "441284"):
        for city, code in CITY_CODE_MAP.items():
            if city in query:
                return code, city
        return default_code, None

    def route_vision_tool(
        self,
        query: str,
        explicit_type: Optional[str] = None,
        phenology: Optional[dict] = None,
    ) -> tuple[str, str]:
        """自动选择最匹配的视觉 API（若用户显式指定且非 auto，则尊重指定值）"""
        if explicit_type and explicit_type != "auto" and explicit_type in self.VISION_RULES:
            return explicit_type, f"显式指定视觉模型 {explicit_type}"

        stage = (phenology or {}).get("name", "")
        best_tool = "baidian"  # 无明显倾向时的病害诊断默认入口
        best_score = -1.0

        for tool, cfg in self.VISION_RULES.items():
            score = 0.0
            for kw in cfg["keywords"]:
                if kw in query:
                    # 避免“霜疫霉病风险高不高”等预测询问把视觉工具抢走
                    if tool == "baidian" and kw in ("霜疫霉", "炭疽病") and any(
                        rk in query for rk in ("风险", "预警", "预测", "高不高")
                    ):
                        continue
                    score += 2.0 + 0.1 * len(kw)
            score += cfg.get("phenology_bonus", {}).get(stage, 0.0)
            if score > best_score:
                best_score = score
                best_tool = tool

        if best_score <= 0.1:
            best_tool = "guoshi" if stage in ("成熟期", "果实膨大期") else "baidian"
        return best_tool, f"自动路由至 {best_tool} (score={best_score:.2f}, stage={stage or 'none'})"

    def route_prediction_tools(self, query: str) -> List[str]:
        """根据文本中的预警/气象/产量信号自动挑选预测 API"""
        tools: List[str] = []
        risk_signal = any(k in query for k in ("风险", "预警", "预测", "预报", "监测", "高不高", "严不严重", "会发吗", "情况怎么样"))
        weather_signal = any(k in query for k in ("连续阴雨", "下雨", "高湿", "阴雨", "梅雨", "最近天气"))

        if ("霜疫" in query and (risk_signal or weather_signal)) or (weather_signal and ("病" in query or "风险" in query)):
            tools.append("predict_shuangyimeibing")
        if any(k in query for k in ("椿象", "蝽象", "荔枝蝽", "臭屁虫")) and risk_signal:
            tools.append("predict_chunxiang")
        if "炭疽" in query and risk_signal:
            tools.append("predict_tanjubing")
        if any(k in query for k in ("产量预测", "产量预估", "今年产量", "收成预测", "预计产量")):
            tools.append("get_yield_prediction")

        return tools

    def plan(
        self,
        query: str,
        has_image: bool = False,
        image_api_type: Optional[str] = "auto",
        phenology: Optional[dict] = None,
    ) -> ToolPlan:
        default_city = get_config("external_api.default_city_code", "441284")
        city_code, city_name = self._extract_city(query, default_city)

        vision_tool = None
        reasons = []
        if has_image:
            vision_tool, v_reason = self.route_vision_tool(query, explicit_type=image_api_type, phenology=phenology)
            reasons.append(v_reason)

        pred_tools = self.route_prediction_tools(query)
        if pred_tools:
            reasons.append(f"文本触发预测工具: {pred_tools} (city={city_name or city_code})")

        return ToolPlan(
            vision_tool=vision_tool,
            prediction_tools=pred_tools,
            city_code=city_code,
            city_name=city_name,
            routing_reason="; ".join(reasons) or "纯文本知识检索，无需调用外部模型",
        )

    def _invoke_vision(self, tool_name: str, image_bytes: bytes, plan: ToolPlan) -> dict:
        c = self.api_client
        dispatch = {
            "cixionghua": lambda: c.detect_cixionghua(image_bytes),
            "huasui": lambda: c.detect_huasui(image_bytes),
            "shaoliang": lambda: c.detect_shaoliang(image_bytes),
            "kaihualv": lambda: c.detect_kaihualv(image_bytes),
            "zuoguolv": lambda: c.detect_zuoguolv(image_bytes),
            "baidian": lambda: c.detect_baidian(image_bytes),
            "guoshi": lambda: c.detect_guoshi(image_bytes),
            "shao": lambda: c.detect_shao(image_bytes),
            "dizhuchong": lambda: c.detect_dizhuchong(
                image_bytes, city_code=plan.city_code, city_name=plan.city_name
            ),
        }
        if tool_name not in dispatch:
            return {"error": f"未知视觉接口: {tool_name}", "status": "failed"}
        return dispatch[tool_name]()

    def _invoke_prediction(self, tool_name: str, plan: ToolPlan) -> dict:
        c = self.api_client
        if tool_name == "predict_shuangyimeibing":
            return c.predict_shuangyimeibing(city_code=plan.city_code)
        if tool_name == "predict_chunxiang":
            return c.predict_chunxiang(city=plan.city_code)
        if tool_name == "predict_tanjubing":
            return c.predict_tanjubing()
        if tool_name == "get_yield_prediction":
            return c.get_yield_prediction()
        return {"error": f"未知预测接口: {tool_name}", "status": "failed"}

    @staticmethod
    def build_retrieval_feedback(
        vision_tool: Optional[str],
        image_analysis: Optional[dict],
        prediction_results: Dict[str, dict],
    ) -> tuple[List[str], Optional[str], str]:
        """
        将外部检测与风险预警输出转化为闭环检索词与物候期修正信号。

        Returns:
            (feedback_queries, phenology_override, context_summary)
        """
        feedback_queries: List[str] = []
        phenology_override: Optional[str] = None
        summary_lines: List[str] = []

        if image_analysis and not image_analysis.get("error"):
            data = image_analysis.get("detection_results") or image_analysis.get("results") or image_analysis
            if vision_tool == "guoshi" or "counts" in data:
                counts = data.get("counts", {}) if isinstance(data, dict) else {}
                green = counts.get("green", 0) or 0
                semi = counts.get("semi_ripe", 0) or 0
                ripe = counts.get("ripe", 0) or 0
                total = green + semi + ripe
                if total > 0 and (ripe + semi) / total >= 0.45:
                    phenology_override = "成熟期"
                    feedback_queries.append("荔枝成熟期 采收管理 安全间隔期")
                    summary_lines.append(f"果实成熟度检测：熟果{ripe}/半熟{semi}/青果{green}，进入成熟采收窗口")
                elif total > 0:
                    phenology_override = "果实膨大期"
                    feedback_queries.append("荔枝果实膨大期 壮果防裂 病虫害防治")
            elif vision_tool == "dizhuchong" or "pupation_rate" in data:
                rate = float(data.get("pupation_rate", 0) or 0)
                risk = data.get("risk_level", "未知")
                feedback_queries.append("荔枝蒂蛀虫 化蛹率 防治阈值 推荐药剂 安全间隔期")
                summary_lines.append(f"蒂蛀虫检测：化蛹率 {rate}%，风险等级 {risk}")
            elif vision_tool == "baidian" or "white_spots_count" in data:
                cnt = int(data.get("white_spots_count", 0) or 0)
                if cnt > 0:
                    feedback_queries.append("荔枝霜疫霉病 白色霉层 症状鉴别 防治药剂")
                summary_lines.append(f"白点检测：检出白点 {cnt} 处")
            elif vision_tool == "kaihualv" or "flower_rate" in data:
                phenology_override = "开花期"
                feedback_queries.append("荔枝开花期 保花授粉 花期禁药 保护蜜蜂")
                summary_lines.append(f"开花率检测：{data.get('flower_rate', 0)}%")
            elif vision_tool == "huasui":
                phenology_override = "花穗生长期"
                feedback_queries.append("荔枝花穗生长期 壮花穗 蓟马 霜疫霉病预防")
            elif vision_tool == "zuoguolv" or "fruit_count" in data:
                phenology_override = "幼果期"
                feedback_queries.append("荔枝幼果期 保果 防生理落果 蒂蛀虫")
            elif vision_tool == "cixionghua" or "female_ratio" in data:
                phenology_override = "开花期"
                feedback_queries.append("荔枝雌雄花比例 辅助授粉 放蜂管理")

        for pred_name, res in (prediction_results or {}).items():
            if not isinstance(res, dict) or res.get("error"):
                continue
            if pred_name == "predict_shuangyimeibing":
                risk = res.get("orchard_risk_level") or res.get("risk_level") or "未知"
                prob = res.get("orchard_survival_prob", "")
                feedback_queries.append("荔枝霜疫霉病 高湿阴雨 应急防治 覆地膜 药剂")
                summary_lines.append(f"霜疫霉病预警：果园风险 {risk} (概率 {prob})")
            elif pred_name == "predict_chunxiang":
                risk = res.get("risk_level", "未知")
                nums = res.get("nums", "")
                feedback_queries.append("荔枝蝽象 危害 防治药剂 平腹小蜂")
                summary_lines.append(f"椿象预警：预测数量 {nums}，风险 {risk}")
            elif pred_name == "predict_tanjubing":
                feedback_queries.append("荔枝炭疽病 症状 用药方案")
                summary_lines.append(f"炭疽病预警：{res.get('message') or res.get('status', '已触发')}")
            elif pred_name == "get_yield_prediction":
                y = res.get("predicted_yield_kTons", "")
                feedback_queries.append("荔枝产量管理 丰产栽培 肥水调控")
                if y != "":
                    summary_lines.append(f"产量预测：{y} 万吨")

        return feedback_queries, phenology_override, "；".join(summary_lines)

    def plan_and_execute(
        self,
        query: str,
        image_bytes: Optional[bytes] = None,
        image_api_type: Optional[str] = "auto",
        phenology: Optional[dict] = None,
    ) -> ToolExecutionResult:
        """规划并并行执行所需视觉/预测工具，超时或外部接口不可达时优雅降级"""
        plan = self.plan(
            query=query,
            has_image=(image_bytes is not None),
            image_api_type=image_api_type,
            phenology=phenology,
        )

        image_analysis: Optional[dict] = None
        prediction_results: Dict[str, dict] = {}
        tool_calls: List[dict] = []

        tasks = []
        if image_bytes is not None and plan.vision_tool:
            tasks.append(("vision", plan.vision_tool))
        for p_tool in plan.prediction_tools:
            tasks.append(("prediction", p_tool))

        if tasks:
            with ThreadPoolExecutor(max_workers=min(4, len(tasks))) as executor:
                future_map = {}
                for kind, name in tasks:
                    if kind == "vision":
                        fut = executor.submit(self._invoke_vision, name, image_bytes, plan)
                    else:
                        fut = executor.submit(self._invoke_prediction, name, plan)
                    future_map[fut] = (kind, name)

                for fut, (kind, name) in future_map.items():
                    try:
                        res = fut.result(timeout=self.timeout)
                        ok = isinstance(res, dict) and not res.get("error") and res.get("status") != "failed"
                        status = "ok" if ok else "unavailable"
                    except FuturesTimeoutError:
                        res = {"error": f"外部接口 {name} 超时 (>{self.timeout}s)", "status": "timeout"}
                        status = "timeout"
                    except Exception as exc:
                        res = {"error": str(exc), "status": "failed"}
                        status = "unavailable"

                    tool_calls.append({
                        "kind": kind,
                        "tool": name,
                        "status": status,
                        "city_code": plan.city_code,
                    })
                    if kind == "vision":
                        image_analysis = res
                    else:
                        prediction_results[name] = res

        feedback_queries, phenology_override, ctx_summary = self.build_retrieval_feedback(
            plan.vision_tool, image_analysis, prediction_results
        )

        return ToolExecutionResult(
            plan=plan,
            image_analysis=image_analysis,
            prediction_results=prediction_results,
            tool_calls=tool_calls,
            feedback_queries=feedback_queries,
            phenology_override=phenology_override,
            context_summary=ctx_summary,
        )

    def execute_single_vision(
        self,
        vision_tool: str,
        image_bytes: bytes,
        query: str = "",
        phenology: Optional[dict] = None,
    ) -> dict:
        """供 Agent Tool Calling 调用的单路视觉识别接口（带自动路由与超时降级）"""
        import time

        t0 = time.perf_counter()
        default_city = get_config("external_api.default_city_code", "441284")
        city_code, city_name = self._extract_city(query or "", default_city)

        chosen_tool = vision_tool or "auto"
        reason = f"显式指定视觉模型 {chosen_tool}"
        if chosen_tool == "auto" or chosen_tool not in self.VISION_RULES:
            chosen_tool, reason = self.route_vision_tool(
                query=query or "",
                explicit_type="auto",
                phenology=phenology,
            )

        plan = ToolPlan(
            vision_tool=chosen_tool,
            prediction_tools=[],
            city_code=city_code,
            city_name=city_name,
            routing_reason=reason,
        )

        with ThreadPoolExecutor(max_workers=1) as executor:
            fut = executor.submit(self._invoke_vision, chosen_tool, image_bytes, plan)
            try:
                res = fut.result(timeout=self.timeout)
                ok = isinstance(res, dict) and not res.get("error") and res.get("status") != "failed"
                status = "ok" if ok else "unavailable"
            except FuturesTimeoutError:
                res = {"error": f"外部视觉接口 {chosen_tool} 超时 (>{self.timeout}s)", "status": "timeout"}
                status = "timeout"
            except Exception as exc:
                res = {"error": str(exc), "status": "failed"}
                status = "unavailable"

        feedback_queries, phenology_override, ctx_summary = self.build_retrieval_feedback(
            chosen_tool, res, {}
        )
        return {
            "status": status,
            "vision_tool": chosen_tool,
            "routing_reason": reason,
            "result": res,
            "phenology_override": phenology_override,
            "feedback_queries": feedback_queries,
            "summary": ctx_summary,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def execute_single_forecast(self, forecast_type: str, city: str = "") -> dict:
        """供 Agent Tool Calling 调用的单路病虫害/产量预警接口（带城市编码映射与超时降级）"""
        import time

        t0 = time.perf_counter()
        alias_map = {
            "shuangyimeibing": "predict_shuangyimeibing",
            "predict_shuangyimeibing": "predict_shuangyimeibing",
            "chunxiang": "predict_chunxiang",
            "predict_chunxiang": "predict_chunxiang",
            "tanjubing": "predict_tanjubing",
            "predict_tanjubing": "predict_tanjubing",
            "yield": "get_yield_prediction",
            "get_yield_prediction": "get_yield_prediction",
        }
        internal_tool = alias_map.get((forecast_type or "").strip().lower(), "")
        default_city = get_config("external_api.default_city_code", "441284")
        city_code, city_name = self._extract_city(city or "", default_city)

        if not internal_tool:
            return {
                "status": "failed",
                "forecast_type": forecast_type,
                "city": city_name or city_code,
                "city_code": city_code,
                "result": {"error": f"未知预警类型: {forecast_type}"},
                "feedback_queries": [],
                "summary": "",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        plan = ToolPlan(
            vision_tool=None,
            prediction_tools=[internal_tool],
            city_code=city_code,
            city_name=city_name,
            routing_reason=f"Agent 调用预警工具 {internal_tool}",
        )

        with ThreadPoolExecutor(max_workers=1) as executor:
            fut = executor.submit(self._invoke_prediction, internal_tool, plan)
            try:
                res = fut.result(timeout=self.timeout)
                ok = isinstance(res, dict) and not res.get("error") and res.get("status") != "failed"
                status = "ok" if ok else "unavailable"
            except FuturesTimeoutError:
                res = {"error": f"外部预警接口 {internal_tool} 超时 (>{self.timeout}s)", "status": "timeout"}
                status = "timeout"
            except Exception as exc:
                res = {"error": str(exc), "status": "failed"}
                status = "unavailable"

        feedback_queries, _, ctx_summary = self.build_retrieval_feedback(
            None, None, {internal_tool: res}
        )
        return {
            "status": status,
            "forecast_type": forecast_type,
            "internal_tool": internal_tool,
            "city": city_name or city_code,
            "city_code": city_code,
            "result": res,
            "feedback_queries": feedback_queries,
            "summary": ctx_summary,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
