"""Select the configured LLM provider, plus any fallback services that are set up."""

from __future__ import annotations

import logging

from app.config.settings import LLMSettings
from app.llm.base import LLMProvider

log = logging.getLogger("jarvis.llm")


def create_single(settings: LLMSettings, name: str) -> LLMProvider:
    if name == "anthropic":
        from app.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(settings.anthropic)
    if name in ("groq", "gemini", "cerebras", "openrouter"):
        from app.llm.openai_compat_provider import OpenAICompatProvider

        return OpenAICompatProvider(name, getattr(settings, name))
    if name == "ollama":
        from app.llm.ollama_provider import OllamaProvider

        return OllamaProvider(settings.ollama)
    raise ValueError(f"unknown LLM provider: {name}")


def create_classifier(settings: LLMSettings) -> LLMProvider | None:
    """A cheap provider for tiny yes/no decisions (is overheard speech a request?). It uses the
    smaller model of the main service, which has its own per-minute allowance, so these checks
    never eat into the tokens that real requests need. None if the main service isn't one of the
    OpenAI-compatible ones or has no key."""
    name = settings.provider
    if name not in ("groq", "gemini", "cerebras"):
        return None
    main = getattr(settings, name)
    models = main.fallback_models or [main.model]
    from app.config.settings import OpenAICompatSettings
    from app.llm.openai_compat_provider import OpenAICompatProvider

    small = OpenAICompatSettings.model_validate({
        **main.model_dump(), "model": models[0], "fallback_models": [], "max_history_turns": 0,
        "timeout_s": 6, "max_tokens": 200})
    provider = OpenAICompatProvider(name, small)
    return provider if provider.available() else None


def create_provider(settings: LLMSettings) -> LLMProvider:
    """The main provider, chained with the fallback services that have credentials."""
    primary = create_single(settings, settings.provider)
    fallbacks = []
    for name in dict.fromkeys(settings.fallback_providers):
        if name == settings.provider:
            continue
        provider = create_single(settings, name)
        if provider.available():
            fallbacks.append(provider)
    if not fallbacks:
        return primary
    from app.llm.chain import ChainProvider

    log.info("Model fallback order: %s", " -> ".join(p.describe() for p in (primary, *fallbacks)))
    return ChainProvider([primary, *fallbacks])
