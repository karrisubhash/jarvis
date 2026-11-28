"""v0.6 wiring through the real agent: the registry offers the new tools, routines run step by step through
the quick path and the runner, and a failing step stops the run. Offline and side-effect free: every step
is a read-only quick command (time, coin, maths) and the data folder is a temporary one."""

from __future__ import annotations

from datetime import datetime

import pytest

from app.agent.cancellation import CancelToken
from app.agent.state import TaskStatus
from app.config.settings import Settings
from app.main import build_agent
from tests.conftest import RecordingConfirmer


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setattr(Settings, "data_dir", property(lambda self: tmp_path / "data"))
    monkeypatch.setattr(Settings, "log_dir", property(lambda self: tmp_path / "logs"))
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "CEREBRAS_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)  # no model: anything not handled locally fails at once
    settings = Settings()
    settings.voice.overheard_check = False
    return build_agent(settings, RecordingConfirmer(True), CancelToken())


def test_new_tools_are_registered(agent):
    names = {t.name for t in agent.registry}
    assert {"pc", "browser", "document", "routine", "chance", "screen", "clipboard", "calculate"} <= names
    assert agent.registry.get("routine").runner == agent.run_routine
    assert agent.registry.get("screen").vision is not None


def test_a_routine_runs_every_step_through_the_quick_path(agent):
    store = agent.registry.get("routine").store
    store.create("test drive", ["what time is it", "flip a coin", "what's 15% of 240"])
    reply = agent.handle("run test drive")
    assert reply.task.status is TaskStatus.COMPLETED, reply.text
    assert reply.text.startswith("Test drive done.")
    assert "36" in reply.text  # the last step's answer is said
    store.create("bad drive", ["flip a coin", "frobnicate the zorblax", "what time is it"])
    failed = agent.handle("bad drive")
    assert failed.task.status is TaskStatus.FAILED
    assert "stopped at step 2" in failed.text.lower(), failed.text


def test_a_scheduled_routine_is_due_once(agent):
    store = agent.registry.get("routine").store
    store.create("evening", ["what time is it"])
    store.set_schedule("evening", "11:59 pm", "daily")
    late = datetime.now().replace(hour=23, minute=59, second=30)
    assert [r.name for r in store.due(late)] == ["evening"]
    assert store.due(late) == []
