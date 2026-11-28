"""Regression tests for the agent-core audit fixes: confirmation timeouts, crashes inside a request,
Ollama connection errors and Gemini's retry hint."""

from __future__ import annotations

import builtins
import io
import threading
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from app import main
from app.agent import tasks
from app.agent.cancellation import CancelToken
from app.agent.state import TaskStatus
from app.agent.tasks import ConfirmationBroker, PendingConfirmation
from app.config.settings import GeminiSettings, OllamaSettings, Settings
from app.llm.base import AssistantMessage, LLMError, ToolResultsMessage, UserMessage
from app.llm.ollama_provider import OllamaProvider
from app.llm.openai_compat_provider import OpenAICompatProvider
from app.security.confirmation import ConfirmationRequest
from app.security.risk import RiskLevel
from tests.conftest import final, make_agent, tool_call
from tests.test_providers import ScriptedOpener, http_error

REQ = ConfirmationRequest(tool="close_application", summary="close Notepad", risk=RiskLevel.SENSITIVE, reason="")


# -- a confirmation that timed out -----------------------------------------------------------------------------

def test_a_question_nobody_answered_is_not_asked_later():
    broker = ConfirmationBroker(timeout_s=0.05)
    assert broker.confirm(REQ) is False
    assert not broker.waiting()
    assert broker.next() is None


def test_an_answer_after_the_timeout_changes_nothing():
    broker = ConfirmationBroker(timeout_s=0.05)
    handed_out = []
    worker = threading.Thread(target=lambda: handed_out.append(broker.confirm(REQ)))
    worker.start()
    pending = broker.next(timeout=1)
    worker.join(2)
    assert handed_out == [False] and pending is not None
    assert pending.resolve(True) is False and pending.answer is False


def test_the_first_answer_wins():
    pending = PendingConfirmation(REQ)
    assert pending.resolve(True) is True
    assert pending.resolve(False) is False
    assert pending.answer is True and pending.done.is_set()


def test_an_answer_that_arrives_as_the_timeout_fires_is_applied_once(monkeypatch):
    class AnswersWhileWaiting(threading.Event):
        owner: PendingConfirmation

        def wait(self, timeout=None):
            self.owner.resolve("yes")      # the voice loop answers at the very moment the wait runs out
            return False

    @dataclass
    class Racing(PendingConfirmation):
        def __post_init__(self):
            self.done = AnswersWhileWaiting()
            self.done.owner = self

    monkeypatch.setattr(tasks, "PendingConfirmation", Racing)
    assert ConfirmationBroker(timeout_s=1).confirm(REQ) == "yes"


# -- a request that crashes ------------------------------------------------------------------------------------

def _well_formed(messages):
    for index, message in enumerate(messages):
        if isinstance(message, AssistantMessage) and message.tool_calls:
            following = messages[index + 1] if index + 1 < len(messages) else None
            assert isinstance(following, ToolResultsMessage), "a tool call was left without its result"
            assert {r.tool_call_id for r in following.results} == {c.id for c in message.tool_calls}
    return final("Fine.")


def test_an_unexpected_error_fails_the_task_and_leaves_the_history_usable(registry, cancel, monkeypatch):
    agent, llm, _ = make_agent([tool_call("echo", text="hi"), _well_formed], registry, cancel)
    events = []
    agent.listener = lambda event, data: events.append(event)

    def boom(*args, **kwargs):
        raise OSError("the disk is full")

    monkeypatch.setattr(agent.executor, "execute_batch", boom)
    reply = agent.handle("say hi")
    assert reply.text == "Something went wrong with that."
    assert reply.task.status is TaskStatus.FAILED and "task_finished" in events
    assert isinstance(agent.conversation.messages[-1], AssistantMessage)

    monkeypatch.undo()
    assert agent.handle("and again").text == "Fine."       # the next request sends a well-formed history


def test_a_bad_model_reply_does_not_escape_the_agent(registry, cancel):
    agent, _, _ = make_agent([ValueError("not the shape I expected")], registry, cancel)
    reply = agent.handle("hello")
    assert reply.text == "Something went wrong with that." and reply.task.status is TaskStatus.FAILED
    assert isinstance(agent.conversation.messages[0], UserMessage)


def test_ctrl_c_is_not_swallowed(registry, cancel):
    agent, _, _ = make_agent([KeyboardInterrupt()], registry, cancel)
    assert agent.handle("hello").text == "Stopped."


def test_one_crashing_request_does_not_end_text_mode(monkeypatch, capsys):
    class FakeAgent:
        def __init__(self):
            self.heard = []
            self.llm = SimpleNamespace(describe=lambda: "fake")
            self.registry = SimpleNamespace(get=lambda name: None)

        def handle(self, text):
            self.heard.append(text)
            if text == "crash":
                raise RuntimeError("unexpected")
            return SimpleNamespace(text="Done.", task=SimpleNamespace(status=TaskStatus.COMPLETED))

    fake = FakeAgent()
    monkeypatch.setattr(main, "build_agent", lambda *args, **kwargs: fake)
    lines = iter(["crash", "open notepad", "exit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(lines))
    assert main.run_text(Settings(), CancelToken(), None) == 0
    out = capsys.readouterr().out
    assert fake.heard == ["crash", "open notepad"] and "Something went wrong" in out and "Done." in out


# -- Ollama ----------------------------------------------------------------------------------------------------

class _Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_ollama_dropping_the_connection_is_an_llm_error():
    def reset(request, timeout):
        raise ConnectionResetError("reset by peer")

    with pytest.raises(LLMError) as info:
        OllamaProvider(OllamaSettings(), opener=reset).generate("s", [UserMessage("x")], [])
    assert info.value.kind == "network" and info.value.retryable


def test_ollama_dropping_the_connection_mid_reply_is_an_llm_error():
    class Cut(_Reply):
        def read(self, *args):
            raise ConnectionResetError("reset by peer")

    with pytest.raises(LLMError) as info:
        OllamaProvider(OllamaSettings(), opener=lambda request, timeout: Cut()).generate("s", [UserMessage("x")], [])
    assert info.value.kind == "network"


def test_ollama_returning_garbage_is_an_llm_error():
    opener = lambda request, timeout: _Reply(b"<html>proxy error</html>")
    with pytest.raises(LLMError) as info:
        OllamaProvider(OllamaSettings(), opener=opener).generate("s", [UserMessage("x")], [])
    assert info.value.kind == "server" and info.value.retryable


# -- Gemini's retry hint ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("body, seconds", [
    ({"error": {"code": 429, "message": "You exceeded your current quota. Please retry in 8.5s."}}, 8.5),
    ([{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded.",
                 "details": [{"@type": "type.googleapis.com/google.rpc.Help"},
                             {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "12s"}]}}], 12.0),
])
def test_gemini_says_how_long_to_wait(monkeypatch, body, seconds):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza" + "k" * 35)
    provider = OpenAICompatProvider("gemini", GeminiSettings(), opener=ScriptedOpener())
    error, wait = provider._http_error(http_error(429, body), 1)
    assert error.kind == "rate_limit" and error.retry_after == seconds and wait == seconds
