"""Provider-agnostic LLM client factory. Provider is chosen via LLM_PROVIDER (.env), so
switching from Gemini to OpenAI (or back) is a config change, not a code change.
"""
from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from src.utils.config import Config

# Groundedness > creativity: temperature=0.0 everywhere.
_TEMPERATURE = 0.0


def get_llm(config: Config) -> BaseChatModel:
    if config.llm_provider == "gemini":
        if not config.gemini_api_key:
            raise ValueError("LLM_PROVIDER=gemini but GEMINI_API_KEY is not set in .env")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=config.llm_model,
            google_api_key=config.gemini_api_key,
            transport="rest",  # gRPC does not pass through most HTTP proxies
            temperature=_TEMPERATURE,
            max_retries=1,  # invoke_with_retry handles retries; nested ones waste quota
        )

    if config.llm_provider == "openai":
        if not config.openai_api_key:
            raise ValueError("LLM_PROVIDER=openai but OPENAI_API_KEY is not set in .env")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=config.llm_model,
            api_key=config.openai_api_key,
            temperature=_TEMPERATURE,
            max_retries=1,  # invoke_with_retry handles retries; nested ones waste quota
        )

    raise ValueError(f"Unknown LLM_PROVIDER: {config.llm_provider!r} (expected 'gemini' or 'openai')")
