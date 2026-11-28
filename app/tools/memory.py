"""`memory`: remember facts about the user (name, home city, preferences) across sessions."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from app.errors import ErrorType
from app.memory import MemoryStore
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult


class MemoryArgs(ToolArgs):
    action: Literal["remember", "forget", "list"]
    fact: str | None = Field(None, max_length=120, description="The fact, or what to forget.")
    topic: Literal["name", "home_city", "note"] = "note"


class MemoryTool(Tool):
    name = "memory"
    description = "Remember or forget facts about the user across sessions (name, home city, preferences)."
    risk_level = RiskLevel.LOW  # writes one small local file
    Args = MemoryArgs

    def __init__(self, store: MemoryStore):
        self.store = store

    def describe(self, args: MemoryArgs) -> str:
        return {"remember": "remember a fact about you", "forget": "forget a fact about you"}.get(
            args.action, "list what I remember about you")

    def execute(self, args: MemoryArgs, ctx: ToolContext) -> ToolResult:
        fact = (args.fact or "").strip()
        if args.action == "list":
            return ToolResult.success(self.store.listing())
        if not fact:
            what = "remember" if args.action == "remember" else "forget"
            return ToolResult.failure(f"Tell me what to {what}.", ErrorType.INVALID_COMMAND)
        try:
            if args.action == "remember":
                return ToolResult.success(self.store.remember(fact, args.topic))
            removed = self.store.forget(fact)
        except ValueError as e:
            return ToolResult.failure(str(e), ErrorType.INVALID_COMMAND)
        except OSError:
            return ToolResult.failure("I couldn't save that to my memory file.", ErrorType.TOOL_FAILURE)
        if not removed:
            return ToolResult.failure("I didn't have anything about that.", ErrorType.NOT_FOUND)
        return ToolResult.success(f"Forgot {removed} thing{'s' if removed != 1 else ''}.")
