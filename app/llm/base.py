"""Provider-neutral LLM interface (README §33).

The agent only ever talks to `LLMProvider`. Conversation history is stored in the
neutral message types below; each provider converts them to its own wire format.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Sequence, Union


@dataclass(frozen=True)
class ToolSpec:
    """What the model is told about a tool."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class UserMessage:
    text: str


@dataclass
class AssistantMessage:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    # The provider's own representation of this turn (e.g. Claude content blocks,
    # including thinking blocks). Replayed verbatim to the same provider so the
    # history stays byte-identical.
    provider: str | None = None
    raw: Any = None


@dataclass(frozen=True)
class ToolResultBlock:
    tool_call_id: str
    tool_name: str
    content: str
    is_error: bool = False


@dataclass
class ToolResultsMessage:
    results: list[ToolResultBlock]


Message = Union[UserMessage, AssistantMessage, ToolResultsMessage]


class StopReason(str, Enum):
    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"
    OTHER = "other"


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: StopReason
    provider: str
    model: str = ""
    raw: Any = None
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: int = 0

    def to_message(self) -> AssistantMessage:
        return AssistantMessage(text=self.text, tool_calls=list(self.tool_calls), provider=self.provider, raw=self.raw)


LLMErrorKind = Literal["auth", "billing", "network", "rate_limit", "timeout", "bad_request", "server", "unavailable"]


class LLMError(Exception):
    def __init__(self, message: str, kind: LLMErrorKind, retryable: bool = False,
                 retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        # Seconds until the service says it will accept the request again, when it said so
        # (a rate limit's Retry-After header or "try again in 3.4s"); None = no hint.
        self.retry_after = retry_after


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def generate(self, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMResponse:
        """Run one model turn. Raises LLMError on failure."""

    def describe(self) -> str:
        return self.name

    def check(self) -> tuple[bool, str]:
        """Cheap configuration check for diagnostics (should not spend tokens)."""
        return True, "ok"

    def available(self) -> bool:
        """Whether it is set up at all (e.g. has an API key), without a network call."""
        return True
