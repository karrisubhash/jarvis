"""Agent tests: user command -> plan -> tool -> observation -> reply (README §59)."""

import json

from app.agent.state import TaskStatus
from app.errors import ErrorType
from app.llm.base import AssistantMessage, LLMError, StopReason, LLMResponse, ToolResultsMessage, UserMessage

from tests.conftest import final, make_agent, tool_call


def observation(llm, call_index):
    """The tool-result observation the model received on a given call."""
    messages = llm.calls[call_index][1]
    last = messages[-1]
    assert isinstance(last, ToolResultsMessage)
    return json.loads(last.results[0].content)


def test_tool_then_reply(registry, cancel, audit):
    agent, llm, _ = make_agent([tool_call("echo", text="hi"), final("Done, said hi.")], registry, cancel, audit)
    reply = agent.handle("say hi")
    assert reply.text == "Done, said hi."
    assert reply.task.status is TaskStatus.COMPLETED
    assert [s.tool for s in reply.task.steps] == ["echo"]
    assert observation(llm, 1) == {"ok": True, "message": "echo: hi"}
    # The model sees the same frozen system prompt and tool list on every call.
    assert llm.calls[0][0] == llm.calls[1][0]
    assert [t.name for t in llm.calls[0][2]] == ["broken", "delete_things", "dump_secrets", "echo", "slow"]


def test_user_turn_carries_context_and_request(registry, cancel):
    agent, llm, _ = make_agent([final("ok")], registry, cancel)
    agent.handle("what time is it")
    first = llm.calls[0][1][0]
    assert isinstance(first, UserMessage)
    assert first.text.startswith("<context>Local time:") and first.text.endswith("what time is it")


def test_replans_after_failure(registry, cancel):
    script = [tool_call("broken", text="tool-error"), tool_call("echo", text="plan b"), final("Used plan B.")]
    agent, llm, _ = make_agent(script, registry, cancel)
    reply = agent.handle("do something")
    assert reply.text == "Used plan B."
    assert observation(llm, 1)["error_type"] == ErrorType.NOT_FOUND.value
    statuses = [s for _, s in reply.task.history]
    assert TaskStatus.REPLANNING in statuses and statuses[-1] is TaskStatus.COMPLETED


def test_declined_action_reaches_the_model(registry, cancel):
    script = [tool_call("delete_things", text="downloads"), final("Okay, I won't delete anything.")]
    agent, llm, confirmer = make_agent(script, registry, cancel, confirm=False)
    reply = agent.handle("delete everything in downloads")
    assert len(confirmer.requests) == 1
    assert observation(llm, 1)["error_type"] == ErrorType.PERMISSION_DENIED.value
    assert registry.get("delete_things").calls == []
    assert reply.text == "Okay, I won't delete anything."


def test_step_limit_fails_safely(registry, cancel):
    script = [tool_call("echo", text=str(i)) for i in range(3)]
    agent, _, _ = make_agent(script, registry, cancel, max_steps=3)
    reply = agent.handle("loop forever")
    assert reply.task.status is TaskStatus.FAILED and "step limit" in reply.text
    assert isinstance(agent.conversation.messages[-1], AssistantMessage)


def test_model_failure_is_reported_and_history_stays_valid(registry, cancel):
    script = [LLMError("connection failed", "network"), final("Hello again.")]
    agent, llm, _ = make_agent(script, registry, cancel)
    reply = agent.handle("hello")
    assert reply.task.status is TaskStatus.FAILED and "internet" in reply.text
    second = agent.handle("hello again")
    assert second.text == "Hello again."
    roles = [type(m).__name__ for m in llm.calls[1][1]]
    assert roles == ["UserMessage", "AssistantMessage", "UserMessage"]


def test_cancellation_during_tool_closes_turn(registry, cancel):
    def cancel_then_call(messages):
        cancel.cancel("user said stop")
        return tool_call("echo", text="never runs")

    agent, llm, _ = make_agent([cancel_then_call], registry, cancel)
    reply = agent.handle("do it")
    assert reply.text == "Stopped." and reply.task.status is TaskStatus.CANCELLED
    assert registry.get("echo").calls == []
    history = agent.conversation.messages
    assert isinstance(history[-2], ToolResultsMessage) and history[-2].results[0].is_error
    assert isinstance(history[-1], AssistantMessage)


def test_keyboard_interrupt_leaves_well_formed_history(registry, cancel):
    agent, llm, _ = make_agent([tool_call("echo", text="x"), KeyboardInterrupt()], registry, cancel)
    reply = agent.handle("do it")
    assert reply.task.status is TaskStatus.CANCELLED
    kinds = [type(m).__name__ for m in agent.conversation.messages]
    assert kinds == ["UserMessage", "AssistantMessage", "ToolResultsMessage", "AssistantMessage"]


def test_refusal(registry, cancel):
    refusal = LLMResponse(text="", tool_calls=[], stop_reason=StopReason.REFUSAL, provider="fake")
    agent, _, _ = make_agent([refusal], registry, cancel)
    reply = agent.handle("something disallowed")
    assert reply.task.status is TaskStatus.FAILED and reply.text == "I can't help with that request."


def test_conversation_is_append_only_across_requests(registry, cancel):
    agent, llm, _ = make_agent([final("one"), final("two")], registry, cancel)
    agent.handle("first")
    agent.handle("second")
    first_history, second_history = llm.calls[0][1], llm.calls[1][1]
    assert second_history[: len(first_history)] == first_history
