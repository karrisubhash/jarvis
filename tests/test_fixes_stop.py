"""Audit fixes about stopping things: the kill switch must stay cancelled, must also cancel a scheduled
shutdown, a wallpaper path must never reach the network, and overheard speech must not quit Jarvis.
No model, no network, no audio, no real power or desktop calls."""

from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace

import pytest

from app.agent.brain import Agent
from app.agent.cancellation import CancelToken
from app.agent.state import TaskStatus
from app.agent.tasks import TaskRunner
from app.config.settings import AgentSettings, Settings
from app.errors import ErrorType
from app.llm.base import LLMProvider
from app.main import StopHooks, build_agent
from app.tools import pc
from app.tools.base import ToolContext
from app.tools.pc import PcArgs, PcBackend, PcTool
from app.tools.registry import ToolRegistry
from app.voice.assistant import VoiceAssistant
from tests.conftest import EchoTool, RecordingConfirmer, final, make_executor, tool_call
from tests.test_pc import FakeBackend, resolver


# -- 1. the kill switch is not undone by the next request ------------------------------------------------

class GateLLM(LLMProvider):
    """The first model call (run 1) waits at a gate, then asks for a tool; later calls just answer."""

    name = "fake"

    def __init__(self):
        self.gate, self.entered, self.calls = threading.Event(), threading.Event(), 0

    def generate(self, system, messages, tools):
        self.calls += 1
        if self.calls == 1:
            self.entered.set()
            self.gate.wait(20)
            return tool_call("echo", text="DANGEROUS")
        return final("ok")


def _runner():
    registry, echo, cancel = ToolRegistry(), EchoTool(), CancelToken()
    registry.register(echo)
    executor, _ = make_executor(registry, cancel)
    llm = GateLLM()
    agent = Agent(llm, registry, executor, Settings(agent=AgentSettings(max_steps=4)), cancel)
    return TaskRunner(agent, 3), agent, llm, echo


def test_a_task_stopped_by_the_kill_switch_stays_stopped_when_the_next_request_starts():
    runner, agent, llm, echo = _runner()
    run1 = runner.start("do the thing")
    assert llm.entered.wait(5)
    agent.cancel.cancel("kill switch")                 # what StopHooks does
    started = time.monotonic()
    run2 = runner.start("next request")                # the user speaks again while the model call is in flight
    assert time.monotonic() - started < 1.0            # it used to wait up to 3 s here
    assert not agent.cancel.cancelled                  # the new request isn't cancelled before it starts
    llm.gate.set()
    assert run1.finished.wait(10) and run2.finished.wait(10)
    assert echo.calls == []                            # the stopped task never ran its tool
    assert run1.reply.task.status is TaskStatus.CANCELLED
    assert run2.reply.task.status is TaskStatus.COMPLETED and run2.reply.text == "ok"


def test_clearing_a_stop_gives_each_running_task_its_own_cancellation():
    runner, agent, llm, _ = _runner()
    run1 = runner.start("one")
    assert llm.entered.wait(5)
    agent.cancel.cancel("kill switch")
    runner._clear_stop()
    assert run1.cancel.cancelled and run1.cancel.reason == "kill switch" and not agent.cancel.cancelled
    llm.gate.set()
    run1.finished.wait(10)


def test_nothing_is_cancelled_when_nothing_was_stopped():
    runner, agent, llm, _ = _runner()
    run1 = runner.start("one")
    assert llm.entered.wait(5)
    runner._clear_stop()
    assert not run1.cancel.cancelled
    llm.gate.set()
    run1.finished.wait(10)


# -- 2. the kill switch and 'stop everything' cancel a scheduled shutdown ----------------------------------

@pytest.fixture
def pc_tool(tmp_path):
    backend = FakeBackend(tmp_path)
    return PcTool(backend=backend, resolver=resolver()), backend


def _ctx():
    return ToolContext(CancelToken(), 30.0)


def test_cancel_pending_stops_a_scheduled_shutdown(pc_tool):
    tool, backend = pc_tool
    tool.execute(PcArgs(action="shutdown", delay_s=120), _ctx())
    _, action = backend.scheduled[0]
    assert tool.cancel_pending() == "shutdown"
    assert backend.scheduled == [] and backend.shutdown_calls == []   # no shutdown.exe call, not even /a
    action()                                                         # the timer fired just as it was cancelled
    assert backend.shutdown_calls == []


@pytest.mark.parametrize("action, kind", [("restart", "restart"), ("sleep", "sleep"), ("sign_out", "sign out")])
def test_cancel_pending_covers_restart_sleep_and_sign_out(pc_tool, action, kind):
    tool, backend = pc_tool
    tool.execute(PcArgs(action=action, delay_s=60), _ctx())
    assert tool.cancel_pending() == kind and backend.scheduled == []
    assert backend.suspended == 0 and backend.logged_off == 0


def test_cancel_pending_with_nothing_pending_is_quiet_and_repeatable(pc_tool):
    tool, backend = pc_tool
    assert tool.cancel_pending() is None
    tool.execute(PcArgs(action="shutdown", delay_s=60), _ctx())
    assert tool.cancel_pending() == "shutdown" and tool.cancel_pending() is None
    assert backend.shutdown_calls == []


def test_the_kill_switch_hook_cancels_a_scheduled_shutdown(tmp_path, monkeypatch):
    monkeypatch.setattr(Settings, "data_dir", property(lambda self: tmp_path / "data"))
    monkeypatch.setattr(Settings, "log_dir", property(lambda self: tmp_path / "logs"))
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "CEREBRAS_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    cancel = CancelToken()
    hooks = StopHooks(cancel)
    agent = build_agent(Settings(), RecordingConfirmer(True), cancel, stop_hooks=hooks)
    tool = agent.registry.get("pc")
    tool.backend = FakeBackend(tmp_path)
    tool.execute(PcArgs(action="shutdown", delay_s=300), _ctx())
    assert len(tool.backend.scheduled) == 1
    hooks()                                           # exactly what the kill switch hotkey calls
    assert cancel.cancelled and tool.backend.scheduled == [] and tool.backend.shutdown_calls == []


class _Speaker:
    def stop(self):
        pass


def _assistant(pending=None, runner=None):
    said, cancelled = [], []
    pc_tool = SimpleNamespace(cancel_pending=lambda: pending)
    registry = SimpleNamespace(get=lambda name: pc_tool if name == "pc" else None)
    agent = SimpleNamespace(registry=registry, settings=SimpleNamespace(agent=SimpleNamespace(wake_word="hey jarvis")),
                            handled=[], handle=lambda text, **kw: SimpleNamespace(text="ok"))
    io = SimpleNamespace(say=said.append, mic=None, status=lambda s: None, speaker=_Speaker(),
                         seconds_since_spoke=lambda: 1e9, last_said="", in_followup=lambda: False)
    runner = runner or SimpleNamespace(cancel_all=lambda reason: cancelled.append(reason) or 0, active=lambda: [],
                                       background=lambda: [])
    assistant = VoiceAssistant(agent, io, wake=object(), chime=False, echo=lambda s: None, runner=runner)
    return assistant, said, cancelled


def test_stop_everything_also_cancels_a_pending_shutdown():
    assistant, said, _ = _assistant(pending="shutdown")
    assistant._stop_everything()
    assert said == ["Stopped. The scheduled shutdown is cancelled."]


def test_stop_everything_without_a_pending_shutdown_sounds_as_before():
    assistant, said, _ = _assistant(pending=None)
    assistant._stop_everything()
    assert said == ["Okay."]


# -- 3. a wallpaper path never reaches the network ---------------------------------------------------------

@pytest.mark.parametrize("raw", [r"\\attacker\share\x.png", "//attacker/share/x.png", r"\\?\UNC\attacker\share\x.png",
                                 r'"\\attacker\share\x.png"', "%JARVIS_TEST_SHARE%\\x.png"])
def test_a_network_wallpaper_is_refused_before_the_path_is_touched(pc_tool, monkeypatch, raw):
    tool, backend = pc_tool
    monkeypatch.setenv("JARVIS_TEST_SHARE", r"\\attacker\share")

    def touched(*args, **kwargs):
        raise AssertionError("the path was resolved: that would contact the network host")

    monkeypatch.setattr(pc, "resolve_path", touched)
    result = tool.execute(PcArgs(action="wallpaper", path=raw), _ctx())
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED
    assert backend.wallpaper_path == r"C:\old.jpg"


def test_a_picture_on_a_network_or_removable_drive_is_refused(pc_tool, monkeypatch):
    tool, backend = pc_tool
    monkeypatch.setattr(pc, "resolve_path", lambda *a, **k: (_ for _ in ()).throw(AssertionError("touched")))
    for raw in (r"Z:\pics\x.png", "e:/usb/x.png"):
        result = tool.execute(PcArgs(action="wallpaper", path=raw), _ctx())
        assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED, raw


def test_a_picture_on_a_local_disk_still_works(pc_tool, tmp_path):
    tool, backend = pc_tool
    picture = tmp_path / "Pictures" / "beach.png"
    picture.parent.mkdir()
    picture.write_bytes(b"png")
    result = tool.execute(PcArgs(action="wallpaper", path=str(picture)), _ctx())
    assert result.ok and backend.wallpaper_path == str(picture.resolve())


def test_the_system_drive_counts_as_a_fixed_drive():
    assert PcBackend().is_fixed_drive(os.environ.get("SystemDrive", "C:")[0]) is True


# -- 4. overheard speech does not quit, sleep or stop Jarvis -------------------------------------------------

@pytest.mark.parametrize("text", ["Okay bye.", "Goodbye.", "Shut down.", "Good night.", "Go to sleep.", "Stop.",
                                  "Never mind."])
def test_overheard_exit_sleep_and_stop_phrases_are_ignored(text):
    assistant, said, cancelled = _assistant()
    assert assistant._process(text, addressed=False) is None
    assert said == [] and cancelled == []            # nothing spoken, nothing stopped, the session goes on
    assert [t for _, t in assistant._ignored] == [text]


@pytest.mark.parametrize("text, outcome", [("Goodbye.", "exit"), ("Okay bye.", "exit"), ("Shut down.", "exit"),
                                           ("Good night.", "sleep"), ("Go to sleep.", "sleep")])
def test_the_same_phrases_still_work_when_addressed_to_jarvis(text, outcome):
    assistant, said, _ = _assistant()
    assert assistant._process(text, addressed=True) == outcome


@pytest.mark.parametrize("text, outcome", [("OK Jarvis, go to sleep.", "sleep"), ("Jarvis, goodbye.", "exit"),
                                           ("Go to sleep now, Jarvis.", "sleep"), ("Hey Jarvis, goodbye", "exit")])
def test_naming_jarvis_is_enough_even_when_nobody_was_expected(text, outcome):
    assistant, _, _ = _assistant()
    assert assistant._process(text, addressed=False) == outcome


def test_an_overheard_stop_does_not_cancel_running_tasks():
    assistant, said, cancelled = _assistant()
    assistant._process("Stop.", addressed=False)
    assistant._process("Stop.", addressed=True)
    assert cancelled == ["stopped by the user"] and said == ["Okay."]   # only the addressed one acted


def test_an_overheard_stop_everything_task_command_is_ignored_but_status_is_not():
    assistant, said, cancelled = _assistant()
    assistant._process("cancel all tasks", addressed=False)
    assert cancelled == [] and said == []
    assistant._process("cancel all tasks", addressed=True)
    assert cancelled == ["stopped by the user"]
    spoken = []
    assistant.runner.status = lambda: "Nothing is running right now."
    assistant.io.say = spoken.append
    assistant._process("what are you doing", addressed=False)
    assert spoken == ["Nothing is running right now."]
