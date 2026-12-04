"""Tool routing: the model sees only the tools a request needs, and can ask for the rest."""

from __future__ import annotations

import json

import pytest

from app.agent.brain import Agent
from app.agent.cancellation import CancelToken
from app.agent.executor import ToolExecutor
from app.agent.routing import GROUPS, ToolRouter
from app.config.settings import AgentSettings, LLMSettings, Settings
from app.llm.base import AssistantMessage, ToolCall, UserMessage
from app.observability.audit import AuditLog
from app.security.permissions import PermissionPolicy
from app.security.risk import RiskLevel
from app.tools.more import MoreToolsTool
from app.tools.registry import ToolRegistry
from tests.conftest import EchoTool, RecordingConfirmer, ScriptedLLM, final, tool_call


def named(tool_name: str) -> EchoTool:
    class Fake(EchoTool):
        name = tool_name
        description = f"Fake {tool_name}."

    return Fake()


def registry(*names: str, more: bool = True) -> ToolRegistry:
    reg = ToolRegistry()
    for name in names:
        reg.register(named(name))
    if more:
        reg.register(MoreToolsTool())
    return reg


FULL = ("open_application", "type_text", "web", "play_media", "files", "run_command", "claude_code",
        "screen", "window", "clipboard")


def offered(router: ToolRouter, groups) -> set[str]:
    return {s.name for s in router.specs(groups)}


def test_a_plain_request_gets_only_the_core_tools():
    router = ToolRouter(registry(*FULL))
    assert offered(router, set()) == {"open_application", "type_text", "more_tools"}


def test_groups_add_their_tools():
    router = ToolRouter(registry(*FULL))
    assert offered(router, {"web"}) >= {"web", "play_media"}
    assert offered(router, {"terminal"}) >= {"run_command", "claude_code"}
    assert "files" not in offered(router, {"web"})


def test_a_tool_in_no_group_is_always_offered():
    """New tools must never be hidden by accident."""
    router = ToolRouter(registry("open_application", "calendar_tool"))
    assert "calendar_tool" in offered(router, set())


def test_groups_with_no_registered_tools_are_not_offered():
    router = ToolRouter(registry("open_application", "web"))
    assert set(router.groups) == {"web"}
    assert router.initial_groups("click the screen") == set()          # 'ui' has no tools here


@pytest.mark.parametrize("text, group", [
    ("what's the weather in Pune", "web"),
    ("Play lofi songs on YouTube", "web"),
    ("who is the prime minister of India", "web"),
    ("search for python tutorials", "web"),
    ("create a file called notes.txt on the desktop", "files"),
    ("delete the old report in downloads", "files"),
    ("run git status", "terminal"),
    ("install requests with pip", "terminal"),
    ("open Claude Code in the Jarvis folder", "terminal"),
    ("click the send button", "ui"),
    ("snap this window to the left", "ui"),
    ("what's on the screen", "ui"),
    ("paste what I copied", "ui"),
    ("open WhatsApp and send hi to Chandu", "ui"),
])
def test_keywords_load_the_matching_group(text, group):
    router = ToolRouter(registry(*FULL))
    assert group in router.initial_groups(text)


@pytest.mark.parametrize("text", ["open Chrome", "set the volume to 30", "mute", "close Notepad", "what time is it"])
def test_simple_commands_stay_core_only(text):
    assert ToolRouter(registry(*FULL)).initial_groups(text) == set()


def test_follow_ups_keep_the_tools_of_the_previous_step():
    router = ToolRouter(registry(*FULL))
    history = [UserMessage("what's the weather"), AssistantMessage("", [ToolCall("1", "web", {"action": "search"})])]
    assert "web" in router.initial_groups("and tomorrow?", history)
    assert "web" not in router.initial_groups("and tomorrow?", [])


def test_the_saving_is_real():
    from app.tools.registry import build_default_registry

    settings = Settings()
    router = ToolRouter(build_default_registry(settings))
    everything, core = router.tokens(router.groups), router.tokens(set())
    assert everything - core > 600          # the groups are a large share of the tool tokens
    # v0.6: more_tools names ten groups (was six, < 1100). v0.7: close_application's `window` (~30 tokens) closes one
    # window of several; without it "close the other VS Code window" closed them all (< 1150 before).
    assert core < 1180


def test_more_tools_is_small_and_validated():
    spec = MoreToolsTool.spec()
    assert len(spec.description) + len(json.dumps(spec.input_schema)) < 700  # twelve groups (was six, < 600)
    assert set(json.dumps(spec.input_schema)) and all(g in json.dumps(spec.input_schema) for g in GROUPS)
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        MoreToolsTool.Args(groups=[])
    with pytest.raises(ValidationError):
        MoreToolsTool.Args(groups=["everything"])


# -- in the agent loop ---------------------------------------------------------------------------------

def agent_with(script, reg, provider="groq", fallbacks=(), routing=True):
    root = CancelToken()
    executor = ToolExecutor(reg, PermissionPolicy(), RecordingConfirmer(True), root, AuditLog(None), default_timeout_s=5)
    settings = Settings(agent=AgentSettings(tool_routing=routing),
                        llm=LLMSettings(provider=provider, fallback_providers=list(fallbacks)))
    llm = ScriptedLLM(script)
    return Agent(llm, reg, executor, settings, root), llm


def tools_of(llm, call_index) -> set[str]:
    return {t.name for t in llm.calls[call_index][2]}


def test_the_model_is_offered_only_the_routed_tools():
    agent, llm = agent_with([final("ok")], registry(*FULL))
    agent.handle("open chrome")
    assert tools_of(llm, 0) == {"open_application", "type_text", "more_tools"}


def test_keywords_in_the_request_load_a_group_before_the_first_call():
    agent, llm = agent_with([final("ok")], registry(*FULL))
    agent.handle("what is the weather in Pune")
    assert {"web", "play_media"} <= tools_of(llm, 0)


def test_the_model_can_load_a_group_the_keywords_missed():
    """'Chandu's number' triggers no keyword; the model asks for the files tools and gets them
    from its next call, in the same request."""
    agent, llm = agent_with([
        tool_call("more_tools", groups=["files"]),
        tool_call("files", text="x"),
        final("Found it."),
    ], registry(*FULL))
    reply = agent.handle("look at chandu's number")
    assert reply.text == "Found it." and reply.task.steps[1].ok
    assert "files" not in tools_of(llm, 0)
    assert "files" in tools_of(llm, 1) and "files" in tools_of(llm, 2)


def test_loaded_groups_do_not_leak_into_the_next_request():
    agent, llm = agent_with([tool_call("more_tools", groups=["files"]), final("done"), final("ok")], registry(*FULL))
    agent.handle("look at chandu's number")
    agent.handle("mute")
    assert "files" not in tools_of(llm, 2)


def test_routing_is_off_for_claude_whose_tool_list_must_stay_fixed():
    for provider, fallbacks in (("anthropic", ()), ("groq", ("gemini", "anthropic"))):
        agent, llm = agent_with([final("ok")], registry(*FULL), provider=provider, fallbacks=fallbacks)
        assert agent.router is None
        agent.handle("open chrome")
        assert tools_of(llm, 0) == set(FULL) | {"more_tools"}


def test_routing_can_be_switched_off():
    agent, llm = agent_with([final("ok")], registry(*FULL), routing=False)
    agent.handle("open chrome")
    assert "web" in tools_of(llm, 0)


def test_without_more_tools_nothing_is_ever_hidden():
    agent, llm = agent_with([final("ok")], registry(*FULL, more=False))
    assert agent.router is None
    agent.handle("open chrome")
    assert "files" in tools_of(llm, 0)
