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

        # "gemini-flash-latest" (an alias, not a pinned version) is used deliberately: the
        # originally-planned "gemini-2.5-flash" returned a live 404 during this project
        # ("no longer available to new users") -- Google had moved on to the Gemini 3.x
        # family by the time this ran. An alias avoids hard-coding a specific version that
        # will itself be deprecated on a similar timeline.
        return ChatGoogleGenerativeAI(
            model="gemini-flash-latest",
            google_api_key=config.gemini_api_key,
            temperature=_TEMPERATURE,
        )

    if config.llm_provider == "openai":
        if not config.openai_api_key:
            raise ValueError("LLM_PROVIDER=openai but OPENAI_API_KEY is not set in .env")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model="gpt-4o-mini",
            api_key=config.openai_api_key,
            temperature=_TEMPERATURE,
        )

    raise ValueError(f"Unknown LLM_PROVIDER: {config.llm_provider!r} (expected 'gemini' or 'openai')")
