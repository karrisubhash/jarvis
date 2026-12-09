"""Wiring that no single module owns."""

from __future__ import annotations

from app.agent.cancellation import CancelToken
from app.tools.registry import ToolRegistry
from tests.conftest import final, make_agent


class _Quick:
    def __init__(self):
        self.seen: list[bool] = []

    def match(self, text, ambient=False, origin=""):
        self.seen.append(ambient)
        return None


def test_the_agent_tells_the_quick_matcher_when_speech_was_only_overheard():
    agent, _, _ = make_agent([final("Okay."), final("Okay.")], ToolRegistry(), CancelToken())
    agent.quick = _Quick()
    agent.handle("the second one")
    agent.handle("the second one", ambient=True)
    assert agent.quick.seen == [False, True]
