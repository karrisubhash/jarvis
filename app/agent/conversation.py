"""Short-term conversation memory (README §27-28).

The history is strictly append-only: earlier turns are never edited, trimmed or
re-ordered (that keeps the prompt cache warm and is required for replaying Claude's
thinking blocks). To bound context, the whole conversation is started fresh -
between requests only - once it grows too long or has been idle.
"""

from __future__ import annotations

import time

from app.llm.base import AssistantMessage, Message, ToolResultBlock, ToolResultsMessage, UserMessage


class Conversation:
    def __init__(self, max_messages: int = 40, idle_reset_s: float = 600):
        self.max_messages = max_messages
        self.idle_reset_s = idle_reset_s
        self._messages: list[Message] = []
        self._last_activity = time.monotonic()

    @property
    def messages(self) -> list[Message]:
        return list(self._messages)

    def __len__(self) -> int:
        return len(self._messages)

    def append(self, message: Message) -> None:
        self._messages.append(message)
        self._last_activity = time.monotonic()

    def should_reset(self) -> bool:
        if not self._messages:
            return False
        idle = time.monotonic() - self._last_activity
        return len(self._messages) >= self.max_messages or idle >= self.idle_reset_s

    def reset(self) -> None:
        self._messages.clear()

    def close_turn(self, note: str) -> None:
        """After an interrupted request, append whatever keeps the transcript well-formed:
        results for tool calls that never ran, then a short assistant note. Nothing
        earlier is modified."""
        last = self._messages[-1] if self._messages else None
        if isinstance(last, AssistantMessage) and last.tool_calls:
            self.append(ToolResultsMessage([
                ToolResultBlock(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    content=_NOT_RUN,
                    is_error=True,
                )
                for call in last.tool_calls
            ]))
            last = self._messages[-1]
        if isinstance(last, (UserMessage, ToolResultsMessage)):
            self.append(AssistantMessage(text=note))


_NOT_RUN = '{"ok": false, "message": "Not run: the request was interrupted.", "error_type": "cancelled"}'
