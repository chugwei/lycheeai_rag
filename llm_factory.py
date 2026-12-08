"""
LLM 工厂 - 创建 LangChain ChatOpenAI 与原生 OpenAI 客户端实例

默认使用阿里百炼 DashScope qwen3.8-flash（OpenAI 兼容 API），
支持多模型自由切换，extra_body 参数从配置读取，按模型灵活配置。
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_openai import ChatOpenAI
from config.settings import get_config


def get_llm_extra_body() -> dict:
    """
    从配置读取 llm.external.extra_body，解析为 dict

    支持格式：
    - YAML 中直接写行内 JSON：'{"enable_thinking": false}'
    - 空字符串或 null：返回 {}
    """
    raw = get_config("llm.external.extra_body", "")
    if not raw:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def _parse_extra_body():
    """向后兼容别名"""
    return get_llm_extra_body()


def create_llm(
    temperature: float = None,
    max_tokens: int = None,
    timeout: int = None,
) -> ChatOpenAI:
    """
    创建 LangChain ChatOpenAI 实例

    Args:
        temperature: 生成温度（默认从配置读取）
        max_tokens: 最大生成 token 数
        timeout: 请求超时（秒）

    Returns:
        ChatOpenAI 实例
    """
    model = get_config("llm.external.model", "qwen3.8-flash")
    raw_key = get_config("llm.external.api_key", "") or ""

    kwargs = dict(
        base_url=get_config("llm.external.base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        api_key=raw_key if raw_key else "sk-unconfigured-offline",
        model=model,
        temperature=temperature if temperature is not None else get_config("llm.temperature", 0.3),
        max_tokens=max_tokens if max_tokens is not None else get_config("llm.max_tokens", 512),
        timeout=timeout if timeout is not None else get_config("llm.request_timeout", 30),
        top_p=get_config("llm.top_p", 0.9),
    )

    extra_body = get_llm_extra_body()
    if extra_body:
        kwargs["extra_body"] = extra_body

    return ChatOpenAI(**kwargs)


def create_openai_client(timeout: int = None):
    """创建原生 OpenAI 客户端，供 Function-Calling Agent Loop 直接使用"""
    from openai import OpenAI

    raw_key = get_config("llm.external.api_key", "") or ""
    base_url = get_config("llm.external.base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    req_timeout = timeout if timeout is not None else int(get_config("agent.request_timeout", get_config("llm.request_timeout", 45)))
    return OpenAI(
        base_url=base_url,
        api_key=raw_key if raw_key else "sk-unconfigured-offline",
        timeout=req_timeout,
    )


def create_llm_for_analysis() -> ChatOpenAI:
    """创建用于图像分析的 LLM（低温度、高 token）"""
    return create_llm(temperature=0.1, max_tokens=1024)


def create_llm_for_expansion() -> ChatOpenAI:
    """创建用于查询扩展的 LLM（高温度、低 token）"""
    return create_llm(temperature=0.7, max_tokens=200)