"""The same action asked for again while it is still running is refused, not queued behind it.
From real use, 2026-12-02: "Call Nogzai" then "Make a call to Nogzai quickly" ran two WhatsApp calls,
one waiting minutes behind the other."""

from __future__ import annotations

import threading

from pydantic import Field

from app.agent.cancellation import CancelToken
from app.agent.state import Task
from app.errors import ErrorType
from app.llm.base import ToolCall
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.registry import ToolRegistry
from tests.conftest import make_executor


class CallArgs(ToolArgs):
    to: str = Field(..., max_length=40)


class Gate:
    """Holds a tool call open until released, so another can arrive while it runs."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()


class CallTool(Tool):
    name = "call"
    description = "Fake call."
    risk_level = RiskLevel.LOW
    Args = CallArgs
    timeout_s = 5.0

    def __init__(self, gate: Gate):
        self.gate = gate
        self.calls: list[str] = []

    def describe(self, args: CallArgs) -> str:
        return f"call {args.to}"

    def execute(self, args: CallArgs, ctx: ToolContext) -> ToolResult:
        self.calls.append(args.to)
        self.gate.started.set()
        self.gate.release.wait(3)
        return ToolResult.success(f"Calling {args.to}.")


class LookupTool(CallTool):
    name = "lookup_fake"
    parallel_safe = True


def setup():
    gate = Gate()
    registry = ToolRegistry()
    caller, looker = CallTool(gate), LookupTool(gate)
    registry.register(caller)
    registry.register(looker)
    executor, _ = make_executor(registry, CancelToken())
    return executor, caller, looker, gate


def run_in_background(executor, call, task):
    out = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", executor.execute(call, task)))
    thread.start()
    return thread, out


def test_a_repeat_while_running_is_refused_without_running_it():
    executor, caller, _, gate = setup()
    first, out = run_in_background(executor, ToolCall("a", "call", {"to": "Nogzai"}), Task(goal="Call Nogzai"))
    assert gate.started.wait(2)
    again = executor.execute(ToolCall("b", "call", {"to": "nogzai"}), Task(goal="Make a call to Nogzai quickly"))
    assert not again.ok and again.error_type is ErrorType.INVALID_COMMAND and again.data["already_running"]
    assert again.message == "I'm already doing that (call nogzai); it's still in progress."
    gate.release.set()
    first.join(3)
    assert out["result"].ok and caller.calls == ["Nogzai"]


def test_a_different_action_still_runs():
    executor, caller, _, gate = setup()
    first, _ = run_in_background(executor, ToolCall("a", "call", {"to": "Nogzai"}), Task(goal="g1"))
    assert gate.started.wait(2)
    gate.release.set()
    other = executor.execute(ToolCall("b", "call", {"to": "Asha"}), Task(goal="g2"))
    first.join(3)
    assert other.ok and sorted(caller.calls) == ["Asha", "Nogzai"]


def test_once_finished_it_can_be_done_again():
    executor, caller, _, gate = setup()
    gate.release.set()
    assert executor.execute(ToolCall("a", "call", {"to": "Nogzai"}), Task(goal="g1")).ok
    assert executor.execute(ToolCall("b", "call", {"to": "Nogzai"}), Task(goal="g2")).ok
    assert caller.calls == ["Nogzai", "Nogzai"]


def test_lookups_may_repeat_at_the_same_time():
    executor, _, looker, gate = setup()
    first, out = run_in_background(executor, ToolCall("a", "lookup_fake", {"to": "x"}), Task(goal="g1"))
    assert gate.started.wait(2)
    second, out2 = run_in_background(executor, ToolCall("b", "lookup_fake", {"to": "x"}), Task(goal="g2"))
    gate.release.set()
    first.join(3)
    second.join(3)
    assert out["result"].ok and out2["result"].ok and looker.calls == ["x", "x"]


def test_a_failed_call_releases_it():
    executor, caller, _, gate = setup()
    gate.release.set()
    bad = executor.execute(ToolCall("a", "call", {"to": "x" * 60}), Task(goal="g1"))  # fails validation
    assert not bad.ok
    assert executor.execute(ToolCall("b", "call", {"to": "Asha"}), Task(goal="g2")).ok
