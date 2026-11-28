from __future__ import annotations

import itertools
import time
from typing import Any, Callable, Sequence

import pytest
from pydantic import Field

from app.agent.brain import Agent
from app.agent.cancellation import CancelToken
from app.agent.executor import ToolExecutor
from app.config.settings import AgentSettings, Settings
from app.errors import ErrorType, TaskCancelled, ToolError
from app.llm.base import LLMProvider, LLMResponse, Message, StopReason, ToolCall, ToolSpec
from app.observability.audit import AuditLog
from app.security.confirmation import ConfirmationRequest
from app.security.permissions import PermissionPolicy
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.registry import ToolRegistry

_ids = itertools.count(1)


def tool_call(name: str, **arguments: Any) -> LLMResponse:
    return LLMResponse(text="", tool_calls=[ToolCall(f"call_{next(_ids)}", name, arguments)],
                       stop_reason=StopReason.TOOL_USE, provider="fake")


def final(text: str) -> LLMResponse:
    return LLMResponse(text=text, tool_calls=[], stop_reason=StopReason.END_TURN, provider="fake")


class ScriptedLLM(LLMProvider):
    """Returns pre-programmed responses (or raises pre-programmed errors) in order."""

    name = "fake"

    def __init__(self, script: Sequence[LLMResponse | Exception | Callable[[list[Message]], LLMResponse]]):
        self.script = list(script)
        self.calls: list[tuple[str, list[Message], list[ToolSpec]]] = []

    def generate(self, system, messages, tools):
        self.calls.append((system, list(messages), list(tools)))
        if not self.script:
            raise AssertionError("ScriptedLLM ran out of responses")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(list(messages))
        return item


class RecordingConfirmer:
    def __init__(self, answer: bool):
        self.answer = answer
        self.requests: list[ConfirmationRequest] = []

    def confirm(self, request: ConfirmationRequest) -> bool:
        self.requests.append(request)
        return self.answer


class TextArgs(ToolArgs):
    text: str = Field(..., max_length=50, description="Some text.")


class EchoTool(Tool):
    name = "echo"
    description = "Echo text back."
    risk_level = RiskLevel.READ_ONLY
    Args = TextArgs

    def __init__(self):
        self.calls: list[str] = []

    def execute(self, args: TextArgs, ctx: ToolContext) -> ToolResult:
        self.calls.append(args.text)
        return ToolResult.success(f"echo: {args.text}")


class DeleteTool(EchoTool):
    name = "delete_things"
    description = "Destructive test tool."
    risk_level = RiskLevel.DESTRUCTIVE


class SecretsTool(EchoTool):
    name = "dump_secrets"
    description = "Restricted test tool."
    risk_level = RiskLevel.RESTRICTED


class SlowTool(EchoTool):
    name = "slow"
    description = "Sleeps until cancelled or for 5 seconds."
    risk_level = RiskLevel.READ_ONLY
    timeout_s = 0.5

    def execute(self, args: TextArgs, ctx: ToolContext) -> ToolResult:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if ctx.cancel.sleep(0.05):
                raise TaskCancelled(ctx.cancel.reason)
        return ToolResult.success("finished")


class BrokenTool(EchoTool):
    name = "broken"
    description = "Always fails."

    def execute(self, args: TextArgs, ctx: ToolContext) -> ToolResult:
        if args.text == "tool-error":
            raise ToolError("not found", ErrorType.NOT_FOUND)
        raise RuntimeError("boom")


@pytest.fixture
def cancel() -> CancelToken:
    return CancelToken()


@pytest.fixture
def registry() -> ToolRegistry:
    reg = ToolRegistry()
    for tool in (EchoTool(), DeleteTool(), SecretsTool(), SlowTool(), BrokenTool()):
        reg.register(tool)
    return reg


@pytest.fixture
def audit(tmp_path) -> AuditLog:
    return AuditLog(tmp_path / "audit.jsonl")


def make_executor(registry, cancel, audit=None, confirm=True, policy=None):
    confirmer = RecordingConfirmer(confirm)
    executor = ToolExecutor(registry, policy or PermissionPolicy(), confirmer, cancel, audit, default_timeout_s=2)
    return executor, confirmer


def make_agent(script, registry, cancel, audit=None, confirm=True, max_steps=4):
    executor, confirmer = make_executor(registry, cancel, audit, confirm)
    settings = Settings(agent=AgentSettings(max_steps=max_steps))
    llm = ScriptedLLM(script)
    agent = Agent(llm, registry, executor, settings, cancel, audit)
    return agent, llm, confirmer
