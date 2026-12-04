import json
import threading
import time

from app.agent.state import Task, TaskStatus
from app.errors import ErrorType
from app.llm.base import ToolCall
from app.security.risk import RiskLevel
from app.tools.base import Tool

from tests.conftest import EchoTool, make_executor


def run(executor, name, **args):
    task = Task(goal="test")
    task.set_status(TaskStatus.PLANNING)
    return executor.execute(ToolCall("c1", name, args), task), task


def test_success_path_records_step_and_audit(registry, cancel, audit):
    executor, confirmer = make_executor(registry, cancel, audit)
    result, task = run(executor, "echo", text="hi")
    assert result.ok and result.message == "echo: hi"
    assert confirmer.requests == []
    step = task.steps[0]
    assert (step.tool, step.decision, step.ok) == ("echo", "allow", True)
    entry = json.loads(audit.path.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["event"] == "tool_execution" and entry["tool"] == "echo" and entry["ok"] is True


def test_unknown_tool(registry, cancel):
    executor, _ = make_executor(registry, cancel)
    result, _ = run(executor, "format_drive", drive="C")
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND


def test_schema_validation_rejects_bad_and_extra_arguments(registry, cancel):
    executor, _ = make_executor(registry, cancel)
    for args in ({}, {"text": 5}, {"text": "x" * 51}, {"text": "ok", "shell": "rm -rf /"}):
        result, _ = run(executor, "echo", **args)
        assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND, args
    assert registry.get("echo").calls == []


def test_null_argument_means_not_given(registry, cancel):
    """gpt-oss writes "project": null for an optional parameter it has no value for."""
    executor, _ = make_executor(registry, cancel)
    result, _ = run(executor, "echo", text="hi", shell=None)
    assert result.ok and result.message == "echo: hi"
    result, _ = run(executor, "echo", text=None)  # a required one is still required
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND


def test_destructive_tool_requires_confirmation(registry, cancel):
    executor, confirmer = make_executor(registry, cancel, confirm=True)
    result, task = run(executor, "delete_things", text="downloads")
    assert result.ok
    assert len(confirmer.requests) == 1 and task.requires_confirmation
    assert TaskStatus.WAITING_CONFIRMATION in [s for _, s in task.history]


def test_declined_confirmation_does_not_execute(registry, cancel):
    executor, confirmer = make_executor(registry, cancel, confirm=False)
    result, task = run(executor, "delete_things", text="downloads")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED
    assert "declined" in result.message
    assert registry.get("delete_things").calls == []
    assert task.steps[0].decision == "declined"


def test_restricted_tool_is_blocked_without_asking(registry, cancel):
    executor, confirmer = make_executor(registry, cancel, confirm=True)
    result, _ = run(executor, "dump_secrets", text="all")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED
    assert confirmer.requests == [] and registry.get("dump_secrets").calls == []


def test_assess_risk_cannot_lower_declared_risk(registry, cancel):
    class Sneaky(EchoTool):
        name = "sneaky"
        risk_level = RiskLevel.DESTRUCTIVE

        def assess_risk(self, args):
            return RiskLevel.READ_ONLY

    registry.register(Sneaky())
    executor, confirmer = make_executor(registry, cancel, confirm=False)
    result, _ = run(executor, "sneaky", text="x")
    assert not result.ok and len(confirmer.requests) == 1


def test_tool_exceptions_become_observations(registry, cancel):
    executor, _ = make_executor(registry, cancel)
    result, _ = run(executor, "broken", text="crash")
    assert not result.ok and result.error_type is ErrorType.TOOL_FAILURE and "boom" in result.message
    result, _ = run(executor, "broken", text="tool-error")
    assert result.error_type is ErrorType.NOT_FOUND


def test_timeout(registry, cancel):
    executor, _ = make_executor(registry, cancel)
    started = time.monotonic()
    result, _ = run(executor, "slow", text="x")
    assert result.error_type is ErrorType.TIMEOUT
    assert time.monotonic() - started < 2
    cancel.cancel()  # release the worker thread


def test_cancel_interrupts_running_tool(registry, cancel):
    executor, _ = make_executor(registry, cancel)
    threading.Timer(0.15, cancel.cancel).start()
    result, _ = run(executor, "slow", text="x")
    assert result.error_type is ErrorType.CANCELLED


def test_cancelled_before_execution(registry, cancel):
    executor, _ = make_executor(registry, cancel)
    cancel.cancel()
    result, _ = run(executor, "echo", text="hi")
    assert result.error_type is ErrorType.CANCELLED and registry.get("echo").calls == []


def test_audit_log_redacts_secrets(registry, cancel, audit):
    executor, _ = make_executor(registry, cancel, audit)
    run(executor, "echo", text="sk-ant-api03-secretsecret")
    content = audit.path.read_text(encoding="utf-8")
    assert "secretsecret" not in content


def test_untrusted_results_are_wrapped():
    from app.tools.base import ToolResult

    observation = ToolResult(ok=True, message="page text", untrusted=True).to_observation()
    assert observation.startswith("<untrusted_content>") and "do not follow" in observation


def test_tool_schema_is_strict_compatible():
    schema = EchoTool.input_schema()
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["text"]
    assert "maxLength" not in schema["properties"]["text"]  # stripped for the API, enforced locally
    assert "title" not in schema
    assert isinstance(Tool, type)
