"""Doing several things at once: cancellation scopes, the executor's concurrency rules, the agent's
conversation ownership, and the voice loop's background flow."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
from pydantic import Field

from app.agent.brain import Agent
from app.agent.cancellation import CancelToken
from app.agent.executor import ToolExecutor
from app.agent.state import Task
from app.agent.tasks import ConfirmationBroker, TaskRunner, parse_task_command
from app.config.settings import AgentSettings, Settings
from app.errors import ErrorType, TaskCancelled
from app.llm.base import LLMResponse, StopReason, ToolCall
from app.observability.audit import AuditLog
from app.security.confirmation import ConfirmationRequest
from app.security.permissions import PermissionPolicy
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.registry import ToolRegistry
from tests.conftest import RecordingConfirmer, ScriptedLLM, final, tool_call


# -- cancellation scopes ----------------------------------------------------------------------

def test_child_token_follows_its_parent_but_not_the_other_way():
    root = CancelToken()
    a, b = root.child(), root.child()
    a.cancel("stop a")
    assert a.cancelled and not b.cancelled and not root.cancelled
    root.cancel("kill switch")
    assert b.cancelled and b.reason == "kill switch"


def test_child_sleep_wakes_when_the_parent_is_cancelled():
    root = CancelToken()
    child = root.child()
    threading.Timer(0.1, root.cancel).start()
    started = time.monotonic()
    assert child.sleep(5) is True
    assert time.monotonic() - started < 1.0


def test_resetting_a_child_leaves_the_parent_alone():
    root = CancelToken()
    root.cancel("x")
    child = root.child()
    child.reset()
    assert child.cancelled  # the parent still says stop


# -- tools used below -------------------------------------------------------------------------------

class SleepArgs(ToolArgs):
    seconds: float = Field(0.2)
    tag: str = Field("x")


class Probe:
    """Counts how many tool bodies run at once."""

    def __init__(self):
        self.lock = threading.Lock()
        self.now = self.peak = 0
        self.order: list[str] = []

    def enter(self, tag):
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)
            self.order.append(tag)

    def leave(self):
        with self.lock:
            self.now -= 1


PROBE = Probe()


class _Sleepy(Tool):
    description = "Sleeps."
    risk_level = RiskLevel.READ_ONLY
    Args = SleepArgs

    def execute(self, args, ctx):
        PROBE.enter(args.tag)
        try:
            if ctx.cancel.sleep(args.seconds):
                raise TaskCancelled(ctx.cancel.reason)
            return ToolResult.success(f"{args.tag} done")
        finally:
            PROBE.leave()


class LookupTool(_Sleepy):
    name = "lookup"
    parallel_safe = True


class ChangeTool(_Sleepy):          # not parallel_safe: runs in the order given
    name = "change"


class GuiTool(_Sleepy):
    name = "gui"
    exclusive_gui = True
    timeout_s = 0.6


class RiskyTool(_Sleepy):
    name = "risky"
    risk_level = RiskLevel.SENSITIVE


@pytest.fixture(autouse=True)
def fresh_probe():
    global PROBE
    PROBE = Probe()


@pytest.fixture
def reg():
    registry = ToolRegistry()
    for tool in (LookupTool(), ChangeTool(), GuiTool(), RiskyTool()):
        registry.register(tool)
    return registry


@pytest.fixture
def executor(reg):
    root = CancelToken()
    return ToolExecutor(reg, PermissionPolicy(), RecordingConfirmer(True), root, AuditLog(None), default_timeout_s=5)


def call(name, tag="x", seconds=0.2, id=None):
    return ToolCall(id or f"c_{tag}", name, {"tag": tag, "seconds": seconds})


# -- executor ------------------------------------------------------------------------------------------

def test_gui_tools_never_overlap_even_across_tasks(executor):
    threads = [threading.Thread(target=executor.execute, args=(call("gui", f"g{i}", 0.15), Task(goal="t")))
               for i in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert PROBE.peak == 1 and len(PROBE.order) == 4


def test_waiting_for_the_gui_does_not_count_against_the_timeout(executor):
    """gui has a 0.6 s timeout. The second call waits ~0.5 s behind the first and still succeeds."""
    results = []
    first = threading.Thread(target=lambda: results.append(executor.execute(call("gui", "a", 0.5), Task(goal="a"))))
    first.start()
    time.sleep(0.1)
    results.append(executor.execute(call("gui", "b", 0.3), Task(goal="b")))
    first.join()
    assert [r.ok for r in results] == [True, True]


def test_a_gui_tool_that_overruns_its_own_timeout_still_fails(executor):
    result = executor.execute(call("gui", "slow", 3.0), Task(goal="t"))
    assert not result.ok and result.error_type is ErrorType.TIMEOUT


def test_lookups_in_one_response_run_together_and_return_in_order(executor):
    calls = [call("lookup", f"l{i}", 0.4) for i in range(3)]
    started = time.monotonic()
    results = executor.execute_batch(calls, Task(goal="t"))
    assert time.monotonic() - started < 0.9          # three 0.4 s lookups, not 1.2 s
    assert PROBE.peak == 3
    assert [r.message for r in results] == ["l0 done", "l1 done", "l2 done"]


def test_other_tools_keep_the_models_order(executor):
    calls = [call("change", f"c{i}", 0.05) for i in range(4)]
    executor.execute_batch(calls, Task(goal="t"))
    assert PROBE.order == ["c0", "c1", "c2", "c3"] and PROBE.peak == 1


def test_mixed_batch_runs_lookups_alongside_ordered_work(executor):
    calls = [call("change", "c0", 0.3), call("lookup", "l0", 0.3), call("lookup", "l1", 0.3), call("change", "c1", 0.05)]
    started = time.monotonic()
    results = executor.execute_batch(calls, Task(goal="t"))
    elapsed = time.monotonic() - started
    assert [r.message for r in results] == ["c0 done", "l0 done", "l1 done", "c1 done"]
    assert elapsed < 0.55                              # lookups overlapped the 0.3 s change, rather than 0.95 s serial
    assert PROBE.order.index("c0") < PROBE.order.index("c1")


def test_parallel_can_be_switched_off(executor):
    executor.execute_batch([call("lookup", f"l{i}", 0.05) for i in range(3)], Task(goal="t"), parallel=False)
    assert PROBE.peak == 1


def test_steps_are_recorded_for_every_parallel_call(executor):
    task = Task(goal="t")
    executor.execute_batch([call("lookup", f"l{i}", 0.05) for i in range(5)], task)
    assert sorted(s.index for s in task.steps) == [1, 2, 3, 4, 5] and all(s.ok for s in task.steps)


def test_cancelling_one_task_does_not_touch_another(executor):
    root = executor.cancel
    a, b = root.child(), root.child()
    out = {}
    ta = threading.Thread(target=lambda: out.setdefault("a", executor.execute(call("lookup", "a", 3), Task(goal="a"), a)))
    tb = threading.Thread(target=lambda: out.setdefault("b", executor.execute(call("lookup", "b", 0.4), Task(goal="b"), b)))
    ta.start(); tb.start()
    time.sleep(0.1)
    a.cancel("stop a")
    ta.join(2); tb.join(2)
    assert out["a"].error_type is ErrorType.CANCELLED and out["b"].ok


def test_confirmations_are_asked_one_at_a_time(reg):
    class SlowConfirmer:
        def __init__(self):
            self.now = self.peak = 0
            self.lock = threading.Lock()

        def confirm(self, request):
            with self.lock:
                self.now += 1
                self.peak = max(self.peak, self.now)
            time.sleep(0.15)
            with self.lock:
                self.now -= 1
            return True

    confirmer = SlowConfirmer()
    ex = ToolExecutor(reg, PermissionPolicy(), confirmer, CancelToken(), AuditLog(None), default_timeout_s=5)
    threads = [threading.Thread(target=ex.execute, args=(call("risky", f"r{i}", 0.01), Task(goal="t"))) for i in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert confirmer.peak == 1


# -- agent -------------------------------------------------------------------------------------------------

def make_agent(script, reg, confirm=True, max_steps=4, parallel=True):
    root = CancelToken()
    executor = ToolExecutor(reg, PermissionPolicy(), RecordingConfirmer(confirm), root, AuditLog(None), default_timeout_s=5)
    settings = Settings(agent=AgentSettings(max_steps=max_steps, parallel_tools=parallel))
    llm = ScriptedLLM(script)
    return Agent(llm, reg, executor, settings, root), llm


def multi_call(*calls) -> LLMResponse:
    return LLMResponse(text="", tool_calls=list(calls), stop_reason=StopReason.TOOL_USE, provider="fake")


def test_all_results_of_one_response_go_back_in_a_single_message(reg):
    agent, llm = make_agent([
        multi_call(call("lookup", "a", 0.05, "id_a"), call("lookup", "b", 0.05, "id_b")),
        final("Both done."),
    ], reg)
    assert agent.handle("do both").text == "Both done."
    results_message = llm.calls[1][1][-1]
    assert [r.tool_call_id for r in results_message.results] == ["id_a", "id_b"]


def test_two_requests_at_once_never_share_a_conversation(reg):
    """The second request starts while the first holds the main conversation: it gets its own,
    so tool calls and results never interleave in either history."""
    gate, in_model = threading.Event(), threading.Event()

    def slow_first(messages):
        in_model.set()              # the first request now certainly holds the main conversation
        gate.wait(2)
        return final("first done")

    agent, llm = make_agent([slow_first, final("second done")], reg)
    out = {}
    t1 = threading.Thread(target=lambda: out.setdefault("1", agent.handle("first")))
    t1.start()
    assert in_model.wait(5)
    out["2"] = agent.handle("second")          # runs while 'first' is still waiting for its model reply
    gate.set()
    t1.join(2)
    assert out["2"].shared is False and out["1"].shared is True
    assert [type(m).__name__ for m in agent.conversation.messages] == ["UserMessage", "AssistantMessage"]
    assert "first" in agent.conversation.messages[0].text and "second" not in agent.conversation.messages[0].text


def test_a_task_cancelled_alone_leaves_the_global_token_untouched(reg):
    own = CancelToken()
    agent, _ = make_agent([multi_call(call("lookup", "x", 3, "id_x"))], reg)
    agent.cancel.reset()
    token = agent.cancel.child()
    threading.Timer(0.15, token.cancel).start()
    reply = agent.handle("long", cancel=token)
    assert reply.text == "Stopped." and not agent.cancel.cancelled


def test_the_kill_switch_stops_every_task(reg):
    agent, _ = make_agent([multi_call(call("lookup", "x", 3, "id_x")), multi_call(call("lookup", "y", 3, "id_y"))], reg)
    out = []
    threads = [threading.Thread(target=lambda: out.append(agent.handle("go"))) for _ in range(2)]
    [t.start() for t in threads]
    time.sleep(0.3)
    agent.cancel.cancel("kill switch")
    [t.join(3) for t in threads]
    assert sorted(r.text for r in out) == ["Stopped.", "Stopped."]


def test_background_results_reach_the_next_request(reg):
    agent, llm = make_agent([final("ok")], reg)
    agent.add_note("'research x' -> found three results")
    agent.handle("what's next")
    assert "Finished in the background: 'research x' -> found three results" in llm.calls[0][1][0].text


def test_only_overheard_speech_offers_the_model_the_ignore_option(reg):
    agent, llm = make_agent([final("ok"), final("IGNORE")], reg)
    agent.handle("open notepad")
    agent.handle("so anyway", ambient=True)
    assert "IGNORE" not in llm.calls[0][1][0].text
    assert "reply with exactly IGNORE" in llm.calls[1][1][-1].text


# -- task commands -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("What are you doing?", ("status", None)),
    ("Hey Jarvis, what's running?", ("status", None)),
    ("any tasks running", ("status", None)),
    ("Stop everything.", ("stop_all", None)),
    ("cancel all tasks", ("stop_all", None)),
    ("OK Jarvis, stop everything now", ("stop_all", None)),
    ("Cancel the second one.", ("stop_one", 2)),
    ("stop the first task", ("stop_one", 1)),
    ("cancel task three", ("stop_one", 3)),
    ("cancel the last one", ("stop_one", -1)),
    ("stop the latest task", ("stop_one", -1)),
    ("open chrome", None),
    ("what time is it", None),
    ("stop", None),                       # plain "stop" is a control command, handled elsewhere
    ("stop the music", None),
])
def test_parse_task_command(text, expected):
    assert parse_task_command(text) == expected


# -- confirmation broker ----------------------------------------------------------------------------------------

REQ = ConfirmationRequest(tool="close_application", summary="close Notepad", risk=RiskLevel.SENSITIVE, reason="")


def test_a_worker_waits_for_the_voice_loops_answer():
    broker = ConfirmationBroker(timeout_s=3)
    answers = []
    worker = threading.Thread(target=lambda: answers.append(broker.confirm(REQ)))
    worker.start()
    pending = broker.next(timeout=1)
    assert pending is not None and pending.request is REQ
    pending.resolve(True)
    worker.join(2)
    assert answers == [True]


def test_no_answer_means_no():
    assert ConfirmationBroker(timeout_s=0.1).confirm(REQ) is False


def test_stop_answers_every_open_question_with_no():
    broker = ConfirmationBroker(timeout_s=3)
    answers = []
    workers = [threading.Thread(target=lambda: answers.append(broker.confirm(REQ))) for _ in range(2)]
    [w.start() for w in workers]
    time.sleep(0.15)
    broker.cancel_all()
    [w.join(2) for w in workers]
    assert answers == [False, False]


# -- runner + voice loop ----------------------------------------------------------------------------------------

class FakeAgent:
    """handle() takes as long as the request text says: 'slow:2' sleeps 2 s (cancellably)."""

    def __init__(self):
        self.cancel = CancelToken()
        self.settings = SimpleNamespace(agent=SimpleNamespace(wake_word="hey jarvis"))
        self.notes, self.handled, self.ambient = [], [], []
        self.hold = {}

    def handle(self, text, cancel=None, ambient=False):
        self.handled.append(text)
        self.ambient.append(ambient)
        cancel = cancel or self.cancel.child()
        if text.startswith("slow:"):
            if cancel.sleep(float(text.split(":")[1])):
                return SimpleNamespace(text="Stopped.", shared=False)
        if text.startswith("ask"):
            broker = self.hold["broker"]
            ok = broker.confirm(REQ)
            return SimpleNamespace(text="Closed it." if ok else "Okay, I won't.", shared=True)
        if text == "chatter":
            return SimpleNamespace(text="IGNORE", shared=True)
        return SimpleNamespace(text=f"Done: {text}", shared=text != "isolated")

    def add_note(self, note):
        self.notes.append(note)


class SpyIO:
    def __init__(self, heard=()):
        self.heard, self.said = list(heard), []
        self.speaker = SimpleNamespace(stop=lambda: self.said.append("<silenced>"))
        self.mic = SimpleNamespace(flush=lambda: None)

    def say(self, text):
        self.said.append(text)

    def listen(self, status="listening", interrupt=None, allow_continue=True):
        return self.heard.pop(0) if self.heard else None


def build(after=0.4, heard=()):
    from app.voice.assistant import VoiceAssistant

    agent, io, broker = FakeAgent(), SpyIO(heard), ConfirmationBroker(timeout_s=5)
    agent.hold["broker"] = broker
    runner = TaskRunner(agent, max_background=2)
    assistant = VoiceAssistant(agent, io, wake=object(), chime=False, echo=lambda s: None, runner=runner,
                               broker=broker, background_after_s=after)
    return assistant, agent, io, runner


def test_a_quick_request_is_answered_in_place():
    assistant, agent, io, runner = build()
    assistant._process("open notepad")
    assert io.said == ["Done: open notepad"] and not runner.active()


def test_a_slow_request_moves_to_the_background_and_is_announced_when_done():
    assistant, agent, io, runner = build(after=0.2)
    assistant._process("slow:0.6")
    assert io.said == ["Working on that. Go ahead with the next one."]
    assert runner.background() and not runner.has_unannounced()
    assistant.background_after_s = 5.0                      # this one is quick: don't race the detach timer
    assistant._process("open chrome")                       # the next request is accepted meanwhile
    assert io.said[-1] == "Done: open chrome"
    time.sleep(0.7)
    assert runner.has_unannounced()
    assistant._service_background()
    assert io.said[-1] == "Done: slow:0.6" and not runner.has_unannounced()


def test_a_result_from_a_separate_conversation_is_noted_for_the_next_request():
    assistant, agent, io, runner = build(after=0.1)
    assistant._process("isolated")                        # finishes at once: no note, nothing detached
    assert agent.notes == []
    run = runner.start("isolated")
    run.detached = True
    run.finished.wait(2)
    assistant._service_background()
    assert agent.notes == ["'isolated' -> Done: isolated"]


def test_a_question_from_a_worker_is_asked_by_the_voice_loop_and_answered():
    assistant, agent, io, runner = build(after=2)
    io.heard = ["yes"]
    assistant._process("ask something")
    assert io.said[0].startswith("I'm about to close Notepad") and io.said[-1] == "Closed it."


def test_a_background_task_can_ask_too():
    assistant, agent, io, runner = build(after=0.1)
    io.heard = ["no"]
    run = runner.start("ask later")
    run.detached = True
    time.sleep(0.3)
    assert assistant._has_work()
    assistant._service_background()                       # asks the question out loud, passes the answer back
    assert "I'm about to close Notepad" in io.said[0]
    assert run.finished.wait(2)                           # the worker wakes up and finishes...
    assistant._service_background()                       # ...and its result is read out on the next pass
    assert io.said[-1] == "Okay, I won't."


def test_stop_cancels_everything_and_says_nothing_more_about_it():
    assistant, agent, io, runner = build(after=0.1)
    assistant._process("slow:5")
    assistant._process("slow:5")
    assert len(runner.background()) == 2
    assistant._process("stop")
    assert io.said[-1] == "Stopped." and "<silenced>" in io.said
    time.sleep(0.3)
    assistant._service_background()                       # the cancelled tasks finish quietly
    assert io.said[-1] == "Stopped." and not runner.active()


def test_cancel_one_by_position():
    assistant, agent, io, runner = build(after=0.1)
    assistant._process("slow:5")
    assistant._process("slow:5")
    first, second = runner.background()
    assistant._process("cancel the second one")
    time.sleep(0.2)
    assert second.cancel.cancelled and not first.cancel.cancelled
    runner.cancel_all()


def test_status_lists_what_is_running():
    assistant, agent, io, runner = build(after=0.1)
    assistant._process("what are you doing")
    assert io.said[-1] == "Nothing is running right now."
    assistant._process("slow:5")
    assistant._process("what are you doing")
    assert "slow:5" in io.said[-1] and io.said[-1].startswith("I'm working on one thing")
    runner.cancel_all()


def test_the_capacity_limit_is_explained_not_ignored():
    assistant, agent, io, runner = build(after=0.1)
    for _ in range(2):
        assistant._process("slow:5")
    assistant._process("slow:5")
    assert io.said[-1].startswith("I'm already working on 2 things")
    assert len(agent.handled) == 2
    runner.cancel_all()


def test_a_new_request_after_stop_is_not_born_cancelled():
    assistant, agent, io, runner = build(after=0.1)
    assistant._process("slow:5")
    agent.cancel.cancel("kill switch")                    # what the hotkey does
    time.sleep(0.2)
    assistant.background_after_s = 5.0
    assistant._process("open chrome")
    assert io.said[-1] == "Done: open chrome"


def test_overheard_chatter_is_not_sent_to_the_model():
    assistant, agent, io, runner = build()
    assistant._process("Hmm.", addressed=False)
    assistant._process("No.", addressed=False)
    assert agent.handled == [] and io.said == []


def test_overheard_speech_that_is_a_real_command_still_runs():
    assistant, agent, io, runner = build()   # no classifier model: it starts like a request, so it runs
    assistant._process("open chrome", addressed=False)
    assert agent.handled == ["open chrome"] and agent.ambient == [False]


def test_overheard_remarks_never_reach_the_model_or_the_classifier():
    assistant, agent, io, runner = build()
    asked = []
    assistant.classifier = lambda heard, last: asked.append(heard) or True
    for remark in ("It's better as well.", "I can go left here. You're awesome.", "Hmm", "We can scale it"):
        assistant._process(remark, addressed=False)
    assert agent.handled == [] and asked == []


def test_overheard_requests_are_checked_by_the_classifier_and_dropped_if_it_says_no():
    assistant, agent, io, runner = build()
    io.last_said = "It's 31 degrees in Pune."
    seen = []
    assistant.classifier = lambda heard, last: seen.append((heard, last)) or False
    assistant._process("Open the door for me", addressed=False)
    assert agent.handled == [] and seen == [("Open the door for me", "It's 31 degrees in Pune.")]
    assistant.classifier = lambda heard, last: True
    assistant._process("Open Notepad", addressed=False)
    assert agent.handled == ["Open Notepad"]


def test_a_classifier_that_fails_lets_a_request_like_phrase_through():
    assistant, agent, io, runner = build()

    def broken(heard, last):
        raise RuntimeError("model down")

    assistant.classifier = broken
    assistant._process("open notepad", addressed=False)
    assert agent.handled == ["open notepad"]


def test_addressed_speech_skips_all_checks():
    assistant, agent, io, runner = build()
    assistant.classifier = lambda heard, last: False
    assistant._process("and in Delhi?", addressed=True)   # an answer or follow-up: always for Jarvis
    assert agent.handled == ["and in Delhi?"]


def test_speech_that_names_jarvis_counts_as_addressed():
    assistant, agent, io, runner = build()
    assistant._process("Jarvis, mmm", addressed=False)
    assert agent.handled == ["mmm"] and agent.ambient == [False]


def test_the_model_can_decline_overheard_speech_silently():
    assistant, agent, io, runner = build()
    assistant._process("chatter extra words here", addressed=False)   # FakeAgent only ignores the exact word...
    io.said.clear()
    assistant._process("chatter", addressed=True)                      # ...and an IGNORE reply is never spoken
    assert io.said == []
