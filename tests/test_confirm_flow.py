"""Confirmation answers from real use (2026-12-02): an unclear answer asks again, a correction on a quick
command goes to the model instead of ending the request."""

from __future__ import annotations

import pytest

from app.agent.brain import Agent
from app.agent.cancellation import CancelToken
from app.agent.quick import QuickCommands
from app.config.settings import AppEntry, Settings
from app.llm.base import ToolResultsMessage
from app.security.confirmation import Answer, ConfirmationRequest, interpret_answer
from app.security.risk import RiskLevel
from app.tools.applications import AppResolver
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.registry import ToolRegistry
from app.voice.assistant import VoiceConfirmer
from tests.conftest import ScriptedLLM, final, make_executor, tool_call


# --- reading the answer -------------------------------------------------------------------------

@pytest.mark.parametrize("heard", [
    "Hello? Ah, hello.",            # someone else on the line, heard while Jarvis asked
    "What?", "Sorry?", "Pardon?", "Huh?", "Hi.",
    "Sorry, say that again.", "Come again?", "What did you say?", "Can you repeat the question?",
    "I didn't catch that.",
])
def test_not_an_answer_is_unclear(heard):
    assert interpret_answer(heard).verdict == "unclear"


@pytest.mark.parametrize("heard, verdict, extra", [
    ("It's Nagesh.", "no", True),          # a correction of the name
    ("Sorry, it's Nagesh.", "no", True),
    ("What? No.", "no", False),
    ("Hello, yes.", "yes", False),
    ("Yes.", "yes", False),
    ("No, call Nagesh.", "no", True),
])
def test_real_answers_still_count(heard, verdict, extra):
    answer = interpret_answer(heard)
    assert answer.verdict == verdict and bool(answer.extra) is extra


@pytest.mark.parametrize("heard, verdict, extra", [
    # a yes and then words that want nothing else (2026-12-08: a misheard yes like this became a no)
    ("Yes, I was saying that.", "yes", False),
    ("Yeah, I already told you.", "yes", False),
    ("Yes. I am waiting for it.", "yes", False),
    # a yes and then something else to do, or a name: not an approval of what was asked
    ("Yes. Search for Nogzai.", "no", True),
    ("Yes, but message him instead.", "no", True),
    ("Yes, Nagesh Office.", "no", True),
    ("Yes, video call him.", "no", True),
])
def test_a_yes_with_more_words(heard, verdict, extra):
    answer = interpret_answer(heard)
    assert answer.verdict == verdict and bool(answer.extra) is extra


# --- asking again -----------------------------------------------------------------------------------

class FakeIO:
    def __init__(self, *heard):
        self.heard = list(heard)
        self.said: list[str] = []

    def say(self, text, **kwargs):
        self.said.append(text)

    def listen(self, **kwargs):
        return self.heard.pop(0) if self.heard else None


REQUEST = ConfirmationRequest(tool="whatsapp", summary="call Nogzai", risk=RiskLevel.SENSITIVE, reason="",
                              ask="Call Nogzai on WhatsApp?")


def test_an_unclear_answer_repeats_the_question():
    io = FakeIO("Hello? Ah, hello.", "Yes.")
    answer = VoiceConfirmer(io, echo=lambda *_: None).confirm(REQUEST)
    assert answer.verdict == "yes"
    assert io.said == ["Call Nogzai on WhatsApp?", "Sorry. Call Nogzai on WhatsApp? Please say yes or no."]


def test_two_unclear_answers_are_a_no():
    io = FakeIO("What?", "")
    answer = VoiceConfirmer(io, echo=lambda *_: None).confirm(REQUEST)
    assert answer.verdict == "no" and io.said[-1] == "I'll take that as a no."


# --- a correction on the quick path ---------------------------------------------------------------

class Call(Tool):
    name = "close_application"  # a quick command that asks first ("close notepad")
    description = "Fake."
    risk_level = RiskLevel.SENSITIVE

    class Args(ToolArgs):
        application: str

    def __init__(self):
        self.closed: list[str] = []

    def execute(self, args, ctx: ToolContext) -> ToolResult:
        self.closed.append(args.application)
        return ToolResult.success(f"Closed {args.application}.")


class Answers:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests: list[ConfirmationRequest] = []

    def confirm(self, request):
        self.requests.append(request)
        return self.answers.pop(0)


def quick_agent(script, *answers):
    registry = ToolRegistry()
    tool = Call()
    registry.register(tool)
    cancel = CancelToken()
    executor, _ = make_executor(registry, cancel)
    confirmer = Answers(*answers)
    executor.confirmer = confirmer
    resolver = AppResolver({"notepad": AppEntry(processes=["notepad.exe"]), "paint": AppEntry(processes=["mspaint.exe"]),
                            "calculator": AppEntry(processes=["CalculatorApp.exe"]),
                            "wordpad": AppEntry(processes=["wordpad.exe"])},
                           start_menu_dirs=[], use_system_lookup=False)
    llm = ScriptedLLM(script)
    agent = Agent(llm, registry, executor, Settings(), cancel, quick=QuickCommands(resolver, {"close_application"}))
    return agent, llm, tool, confirmer


def test_a_correction_goes_to_the_model_which_confirms_the_corrected_request():
    agent, llm, tool, confirmer = quick_agent(
        [tool_call("close_application", application="paint"), final("Closed Paint.")],
        Answer("no", extra="Not Notepad, Paint."), Answer("yes"))
    reply = agent.handle("close notepad")
    assert reply.text == "Closed Paint." and tool.closed == ["paint"]
    assert len(confirmer.requests) == 2  # the corrected action is confirmed again
    # The model saw the declined quick call and what the user said.
    seen = llm.calls[0][1]
    results = [m for m in seen if isinstance(m, ToolResultsMessage)]
    assert "Not Notepad, Paint." in results[-1].results[0].content


@pytest.mark.parametrize("answer", ["Close Paint.", "No, close Paint.", "No. Close paint please."])
def test_a_correction_that_is_a_command_runs_as_that_command(answer):
    """2026-12-08: "Call <misheard name> on WhatsApp?" - "Call <right name>." went to the model, which asked again
    and then called the misheard name. A whole command is now run as itself, with its own question."""
    agent, llm, tool, confirmer = quick_agent([], Answer("no", extra=answer), Answer("yes"))
    reply = agent.handle("close notepad")
    assert reply.text == "Closed paint." and tool.closed == ["paint"] and llm.calls == []
    assert len(confirmer.requests) == 2                                     # the new command is asked about too


def test_the_same_command_again_is_not_run_again_but_goes_to_the_model():
    agent, llm, tool, confirmer = quick_agent([final("Okay, I'll leave Notepad open.")],
                                              Answer("no", extra="Close Notepad."))
    reply = agent.handle("close notepad")
    assert reply.text == "Okay, I'll leave Notepad open." and tool.closed == [] and len(llm.calls) == 1


def test_a_correction_back_to_what_was_already_declined_goes_to_the_model():
    agent, llm, tool, confirmer = quick_agent(
        [final("Which one should I close?")], Answer("no", extra="Close Paint."), Answer("no", extra="Close Notepad."))
    reply = agent.handle("close notepad")
    assert tool.closed == [] and len(confirmer.requests) == 2 and reply.text == "Which one should I close?"


def test_corrections_that_are_commands_stop_after_two():
    agent, llm, tool, confirmer = quick_agent(
        [final("Which one should I close?")],
        Answer("no", extra="Close Paint."), Answer("no", extra="Close Calculator."), Answer("no", extra="Close WordPad."))
    reply = agent.handle("close notepad")
    assert tool.closed == [] and len(confirmer.requests) == 3 and reply.text == "Which one should I close?"


def test_a_plain_no_on_the_quick_path_still_needs_no_model():
    agent, llm, tool, _ = quick_agent([], Answer("no"))
    reply = agent.handle("close notepad")
    assert reply.text == "Okay, I won't." and llm.calls == [] and tool.closed == []
