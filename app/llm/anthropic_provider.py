"""Claude (Anthropic API) provider.

Notes on how the request is built:
- Tools are sent with `strict: true` so arguments always match their schema (they are
  validated again locally anyway). Tool choice stays "auto"; the system prompt steers.
- Thinking is always on for Claude Opus 5.5; `output_config.effort` controls depth and
  therefore latency. Assistant turns, including thinking blocks, are replayed verbatim.
- `fallbacks: "default"` (beta) retries a request declined by a safety classifier on
  Anthropic's recommended fallback model instead of failing outright.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Sequence

from app.config.settings import AnthropicSettings
from app.llm.base import (
    AssistantMessage,
    LLMError,
    LLMProvider,
    LLMResponse,
    Message,
    StopReason,
    ToolCall,
    ToolResultsMessage,
    ToolSpec,
    UserMessage,
)

log = logging.getLogger("jarvis.llm.anthropic")

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _sdk() -> Any:
    """The SDK takes several seconds to import, so it is loaded on first use
    (main.py pre-loads it on a background thread at startup)."""
    import anthropic

    return anthropic

_STOP_REASONS = {
    "end_turn": StopReason.END_TURN,
    "tool_use": StopReason.TOOL_USE,
    "max_tokens": StopReason.MAX_TOKENS,
    "refusal": StopReason.REFUSAL,
}


def _block_type(block: Any) -> str | None:
    return block.get("type") if isinstance(block, dict) else getattr(block, "type", None)


def effective_blocks(content: Sequence[Any]) -> list[Any]:
    """Drop the `fallback` audit marker and any model-internal blocks produced before it
    (they belong to the declined attempt and must be neither executed nor replayed)."""
    boundary = max((i for i, b in enumerate(content) if _block_type(b) == "fallback"), default=-1)
    if boundary < 0:
        return list(content)
    kept = []
    for index, block in enumerate(content):
        kind = _block_type(block)
        if kind == "fallback":
            continue
        if index < boundary and kind not in ("text",):
            continue
        kept.append(block)
    return kept


def has_credentials() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    # `ant auth login` profiles, which the SDK also reads.
    return (Path.home() / ".config" / "anthropic").is_dir()


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, settings: AnthropicSettings, client: Any | None = None):
        self.settings = settings
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = _sdk().Anthropic(timeout=self.settings.timeout_s, max_retries=2)
        return self._client

    def describe(self) -> str:
        return f"anthropic:{self.settings.model} (effort {self.settings.effort})"

    def available(self) -> bool:
        return has_credentials()

    def check(self) -> tuple[bool, str]:
        if has_credentials():
            return True, "credentials found"
        return False, "no ANTHROPIC_API_KEY in the environment or .env (and no `ant auth login` profile)"

    # -- conversion ----------------------------------------------------------

    @staticmethod
    def tool_param(spec: ToolSpec) -> dict[str, Any]:
        return {"name": spec.name, "description": spec.description, "input_schema": spec.input_schema, "strict": True}

    def to_api_messages(self, messages: Sequence[Message]) -> list[dict[str, Any]]:
        api: list[dict[str, Any]] = []
        for message in messages:
            if isinstance(message, UserMessage):
                api.append({"role": "user", "content": message.text})
            elif isinstance(message, AssistantMessage):
                if message.provider == self.name and message.raw is not None:
                    api.append({"role": "assistant", "content": effective_blocks(message.raw)})
                else:
                    blocks: list[dict[str, Any]] = []
                    if message.text:
                        blocks.append({"type": "text", "text": message.text})
                    for call in message.tool_calls:
                        blocks.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments})
                    api.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(no reply)"}]})
            elif isinstance(message, ToolResultsMessage):
                api.append({
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": r.tool_call_id, "content": r.content, "is_error": r.is_error}
                        for r in message.results
                    ],
                })
        return api

    @staticmethod
    def parse_content(content: Sequence[Any]) -> tuple[str, list[ToolCall]]:
        texts: list[str] = []
        calls: list[ToolCall] = []
        for block in effective_blocks(content):
            kind = _block_type(block)
            if kind == "text":
                texts.append(block.text)
            elif kind == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input or {})))
        return "".join(texts).strip(), calls

    # -- request ---------------------------------------------------------------

    def generate(self, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMResponse:
        params: dict[str, Any] = {
            "model": self.settings.model,
            "max_tokens": self.settings.max_tokens,
            "system": system,
            "messages": self.to_api_messages(messages),
            "tools": [self.tool_param(t) for t in tools],
            "output_config": {"effort": self.settings.effort},
            "cache_control": {"type": "ephemeral"},
        }
        anthropic = _sdk()
        started = time.perf_counter()
        try:
            if self.settings.refusal_fallback:
                response = self.client.beta.messages.create(**params, betas=[FALLBACK_BETA], fallbacks="default")
            else:
                response = self.client.messages.create(**params)
        except anthropic.AuthenticationError as exc:
            raise LLMError(f"authentication failed: {exc.message}", "auth") from exc
        except anthropic.PermissionDeniedError as exc:
            raise LLMError(f"permission denied: {exc.message}", "auth") from exc
        except anthropic.NotFoundError as exc:
            raise LLMError(f"model or endpoint not found: {exc.message}", "bad_request") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError(f"rate limited: {exc.message}", "rate_limit", retryable=True) from exc
        except anthropic.BadRequestError as exc:
            # An account without credits is reported as a 400 invalid_request_error.
            kind = "billing" if "credit balance" in str(exc.message).lower() else "bad_request"
            raise LLMError(f"bad request: {exc.message}", kind) from exc
        except anthropic.APIStatusError as exc:
            kind = "server" if exc.status_code >= 500 else "bad_request"
            raise LLMError(f"API error {exc.status_code}: {exc.message}", kind, retryable=kind == "server") from exc
        except anthropic.APITimeoutError as exc:
            raise LLMError("request timed out", "timeout", retryable=True) from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"connection failed: {exc}", "network", retryable=True) from exc
        except TypeError as exc:
            # The SDK raises TypeError when no credentials can be resolved.
            if "authentication" in str(exc).lower() or "api_key" in str(exc).lower():
                raise LLMError("no Anthropic credentials configured", "auth") from exc
            raise

        latency_ms = int((time.perf_counter() - started) * 1000)
        text, calls = self.parse_content(response.content)
        stop = _STOP_REASONS.get(response.stop_reason or "", StopReason.OTHER)
        if stop is StopReason.REFUSAL:
            details = getattr(response, "stop_details", None)
            log.warning("Request refused (category=%s)", getattr(details, "category", None))
        usage = getattr(response, "usage", None)
        usage_dict = {
            key: getattr(usage, key) or 0
            for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
            if usage is not None and hasattr(usage, key)
        }
        log.debug("Claude %s: stop=%s usage=%s %d ms", response.model, response.stop_reason, usage_dict, latency_ms)
        return LLMResponse(
            text=text,
            tool_calls=calls,
            stop_reason=stop,
            provider=self.name,
            model=getattr(response, "model", self.settings.model),
            raw=list(response.content),
            usage=usage_dict,
            latency_ms=latency_ms,
        )
