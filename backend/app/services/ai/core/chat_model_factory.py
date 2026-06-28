"""ChatModel 工厂。

统一管理 LLM 配置读取与 LangChain ChatModel 构建，避免业务层重复拼装参数。
"""

from typing import Optional

from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_qwq import ChatQwen
from sqlmodel import Session

from app.db.models import LLMConfig
from app.services import llm_config_service


# 思考/推理等级枚举；与前端 LLMConfig 菜单保持一致
REASONING_EFFORT_VALUES = ("none", "low", "medium", "high")
# Anthropic thinking.budget_tokens 各级别对应的预算 token 数
_ANTHROPIC_THINKING_BUDGET = {
    "low": 1024,
    "medium": 4096,
    "high": 16384,
}
# Google Gemini thinking_budget 各级别对应的预算 token 数
_GOOGLE_THINKING_BUDGET = {
    "low": 1024,
    "medium": 4096,
    "high": 16384,
}


def normalize_reasoning_effort(value: Optional[str]) -> Optional[str]:
    """将任意输入归一化为合法枚举；空值/非法值统一回落为 None（按未设置处理）。"""
    if value is None:
        return None
    raw = str(value).strip().lower()
    if not raw or raw not in REASONING_EFFORT_VALUES:
        return None
    if raw == "none":
        return None
    return raw


def _sanitize_common_generation_kwargs(
    *,
    temperature: Optional[float],
    max_tokens: Optional[int],
    timeout: Optional[float],
) -> dict:
    normalized_max_tokens = None if max_tokens == -1 else max_tokens
    kwargs: dict = {}
    if temperature is not None:
        kwargs["temperature"] = float(temperature)
    if normalized_max_tokens is not None:
        kwargs["max_tokens"] = int(normalized_max_tokens)
    if timeout is not None:
        kwargs["timeout"] = float(timeout)
    return kwargs


def _build_openai_family_transport_kwargs(transport: dict) -> dict:
    kwargs: dict = {}
    if transport["request_base"]:
        # LangChain 这里统一接收 `base_url`。
        # 之前传成 `openai_api_base` 会导致 `ChatQwen` 忽略自定义网关，
        # 旧的 openai_compatible 配置就会错误落回默认供应商端点。
        kwargs["base_url"] = transport["request_base"]
    if transport["default_headers"]:
        kwargs["default_headers"] = transport["default_headers"]
    if transport["api_protocol"] != "auto":
        kwargs["use_responses_api"] = transport["api_protocol"] == "responses"
    elif transport["use_responses_api"]:
        kwargs["use_responses_api"] = True
    return kwargs


def build_chat_model_from_payload(
    *,
    provider: str,
    model_name: str,
    api_key: str,
    api_base: str | None = None,
    base_url: str | None = None,
    api_protocol: str | None = None,
    custom_request_path: str | None = None,
    user_agent: str | None = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    timeout: Optional[float] = None,
    thinking_enabled: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
):
    if not api_key:
        raise ValueError("未提供 API Key")

    transport = llm_config_service.resolve_transport_settings(
        provider=provider,
        api_base=api_base,
        base_url=base_url,
        api_protocol=api_protocol,
        custom_request_path=custom_request_path,
        user_agent=user_agent,
    )
    provider_name = transport["provider"]
    common_kwargs = _sanitize_common_generation_kwargs(
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )
    normalized_effort = normalize_reasoning_effort(reasoning_effort)

    if provider_name in {"openai_compatible", "openai"}:
        model_kwargs = {
            "model": model_name,
            "api_key": api_key,
            **_build_openai_family_transport_kwargs(transport),
            **common_kwargs,
        }

        # 兼容旧的 thinking_enabled 开关：当用户未显式指定 reasoning_effort 时，
        # 仍根据该布尔值生成 enable_thinking。
        extra_body: dict = {}
        if normalized_effort:
            extra_body["enable_thinking"] = True
            # 兼容 OpenAI 兼容网关（Qwen / DeepSeek 等）把 reasoning_effort 放在 body
            extra_body["reasoning_effort"] = normalized_effort
        elif thinking_enabled is True:
            extra_body["enable_thinking"] = True
        elif thinking_enabled is False:
            extra_body["enable_thinking"] = False

        if extra_body:
            model_kwargs["extra_body"] = extra_body

        # 原生 OpenAI 通道：reasoning_effort 是顶层 model 参数
        if provider_name == "openai" and normalized_effort:
            model_kwargs["reasoning_effort"] = normalized_effort

        # `responses` 模式下统一走 `ChatOpenAI`。
        # 原先 openai_compatible 仍走 `ChatQwen`，会在流式 continuation 时构造出
        # 不满足 openai-python Responses API 要求的 payload，触发
        # “Missing required arguments; Expected either ('messages' and 'model') ...”。
        if transport["use_responses_api"]:
            return ChatOpenAI(**model_kwargs)

        if provider_name == "openai_compatible":
            return ChatQwen(**model_kwargs)
        return ChatOpenAI(**model_kwargs)

    if provider_name == "anthropic":
        model_kwargs = {
            "model": model_name,
            "api_key": api_key,
            **common_kwargs,
        }
        if normalized_effort:
            budget = _ANTHROPIC_THINKING_BUDGET.get(normalized_effort, 2048)
            model_kwargs["thinking"] = {"type": "enabled", "budget_tokens": budget}
        elif thinking_enabled is True:
            model_kwargs["thinking"] = {"type": "enabled", "budget_tokens": 2048}
        return ChatAnthropic(**model_kwargs)

    if provider_name == "google":
        model_kwargs = {
            "model": model_name,
            "api_key": api_key,
        }
        # Gemini：reasoning_effort 对应 thinking_budget；仅启用时附带 include_thoughts
        if normalized_effort:
            budget = _GOOGLE_THINKING_BUDGET.get(normalized_effort, 4096)
            model_kwargs["thinking_budget"] = budget
            model_kwargs["include_thoughts"] = True
        elif thinking_enabled is not None:
            model_kwargs["include_thoughts"] = bool(thinking_enabled)
        if common_kwargs.get("max_tokens") is not None:
            model_kwargs["max_output_tokens"] = common_kwargs["max_tokens"]
        if common_kwargs.get("temperature") is not None:
            model_kwargs["temperature"] = common_kwargs["temperature"]
        if common_kwargs.get("timeout") is not None:
            model_kwargs["timeout"] = common_kwargs["timeout"]
        return ChatGoogleGenerativeAI(**model_kwargs)

    raise ValueError(f"不支持的 LLM 提供商: {provider}")


def _get_llm_config(session: Session, llm_config_id: int) -> LLMConfig:
    cfg = llm_config_service.get_llm_config(session, llm_config_id)
    if not cfg:
        raise ValueError(f"LLM 配置不存在，ID: {llm_config_id}")
    if not cfg.api_key:
        raise ValueError(f"未找到 LLM 配置 {cfg.display_name or cfg.model_name} 的 API 密钥")
    return cfg


def build_chat_model(
    session: Session,
    llm_config_id: int,
    *,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    timeout: Optional[float] = None,
    thinking_enabled: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
):
    cfg = _get_llm_config(session, llm_config_id)
    # 优先使用请求级覆盖；未传则回落到 LLM 配置里的 reasoning_effort
    effective_effort = reasoning_effort
    if effective_effort is None:
        effective_effort = normalize_reasoning_effort(getattr(cfg, "reasoning_effort", None))
    return build_chat_model_from_payload(
        provider=cfg.provider,
        model_name=cfg.model_name,
        api_key=cfg.api_key,
        api_base=cfg.api_base,
        base_url=cfg.base_url,
        api_protocol=getattr(cfg, "api_protocol", None),
        custom_request_path=getattr(cfg, "custom_request_path", None),
        user_agent=getattr(cfg, "user_agent", None),
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        thinking_enabled=thinking_enabled,
        reasoning_effort=effective_effort,
    )
