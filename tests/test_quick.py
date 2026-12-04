"""Quick commands (no language model) and the provider chain."""

import pytest

from app.agent.quick import QuickCommands, clean
from app.config.settings import AppEntry, LLMSettings
from app.errors import ErrorType
from app.llm.base import LLMError, LLMProvider, LLMResponse, StopReason, UserMessage
from app.llm.chain import ChainProvider
from app.llm.factory import create_provider
from app.security.risk import RiskLevel
from app.tools.applications import AppResolver
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.registry import ToolRegistry
from tests.conftest import ScriptedLLM, make_executor

ALL_TOOLS = {"open_application", "close_application", "is_application_running", "system_info", "system_control",
             "open_settings", "open_website", "type_text", "press_keys"}


@pytest.fixture(scope="module")
def quick():
    catalog = {
        "notepad": AppEntry(processes=["notepad.exe"]),
        "vscode": AppEntry(display_name="VS Code", aliases=["vs code", "visual studio code"], processes=["Code.exe"]),
        "chrome": AppEntry(aliases=["google chrome"], processes=["chrome.exe"]),
        "word": AppEntry(aliases=["microsoft word"], processes=["WINWORD.EXE"]),
        "settings": AppEntry(launch=["ms-settings:"]),
    }
    resolver = AppResolver(catalog, start_menu_dirs=[], use_system_lookup=False, installed_apps=lambda: [
        ("WhatsApp", "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"), ("Camera", "Microsoft.WindowsCamera!App"),
        ("Microsoft Store", "Microsoft.WindowsStore!App")])
    return QuickCommands(resolver, ALL_TOOLS)


def test_clean():
    assert clean("Hey Jarvis, could you open WhatsApp, please?") == "open whatsapp"
    assert clean("Open Word, Sir.") == "open word"
    assert clean("Set the volume to 30%.") == "set the volume to 30%"


@pytest.mark.parametrize("text, tool, arguments", [
    ("Open WhatsApp.", "open_application", {"application": "whatsapp"}),
    ("open whats app", "open_application", {"application": "whats app"}),
    ("Launch the camera", "open_application", {"application": "camera"}),
    ("Open Word, Sir.", "open_application", {"application": "word"}),
    ("open vs code", "open_application", {"application": "vs code"}),
    ("Open Chrome", "open_application", {"application": "chrome"}),
    ("open settings", "open_application", {"application": "settings"}),
    ("Close Notepad.", "close_application", {"application": "notepad"}),
    ("Is Chrome running?", "is_application_running", {"application": "chrome"}),
    ("What time is it?", "system_info", {"category": "time"}),
    ("What's the date today?", None, None),  # not a fixed phrase: the model can answer
    ("What's my battery level?", "system_info", {"category": "battery"}),
    ("Set the volume to 30%.", "system_control", {"action": "set_volume", "level": 30}),
    ("volume 45", "system_control", {"action": "set_volume", "level": 45}),
    ("Turn the volume up", "system_control", {"action": "volume_up"}),
    ("lower the volume", "system_control", {"action": "volume_down"}),
    ("Mute.", "system_control", {"action": "mute"}),
    ("unmute the sound", "system_control", {"action": "unmute"}),
    ("brightness 60", "system_control", {"action": "set_brightness", "level": 60}),
    ("make it brighter", "system_control", {"action": "brightness_up"}),
    ("dim the screen", "system_control", {"action": "brightness_down"}),
    ("Pause the music.", "system_control", {"action": "play_pause"}),
    ("Skip this song", "system_control", {"action": "next_track"}),
    ("previous track", "system_control", {"action": "previous_track"}),
    ("Lock the computer.", "system_control", {"action": "lock_screen"}),
    ("Open Bluetooth settings", "open_settings", {"page": "bluetooth"}),
    ("wi-fi settings", "open_settings", {"page": "wifi"}),
    ("open dark mode settings", "open_settings", {"page": "colors and dark mode"}),
    ("search the web for weather in Pune and Mumbai", "open_website", {"search": "weather in pune and mumbai"}),
    ("google python tutorials", "open_website", {"search": "python tutorials"}),
    ("Open youtube.com", "open_website", {"url": "youtube.com"}),
    ("go to chatgpt.com", "open_website", {"url": "chatgpt.com"}),
])
def test_matches(quick, text, tool, arguments):
    call = quick.match(text)
    if tool is None:
        assert call is None
    else:
        assert call is not None, f"{text!r} wasn't recognised"
        assert (call.name, call.arguments) == (tool, arguments)


@pytest.mark.parametrize("text", [
    "Open Notepad and write a poem",        # several steps
    "close it",                             # refers to earlier context
    "open that file",
    "open the report I was working on",     # not an app
    "open notpad",                          # only a spelling guess: let the model decide
    "Open File Explorer and search for PDFs",
    "search for PDFs",                      # files or web? ambiguous
    "stop the music",                       # the media key toggles: could start music instead
    "what is python",
    "open youtube",                         # a website without an address: the model picks
    "set the volume to 300",
    "",
])
def test_left_to_the_model(quick, text):
    assert quick.match(text) is None


def test_unavailable_tools_are_never_produced():
    quick = QuickCommands(AppResolver({}, start_menu_dirs=[], use_system_lookup=False), {"system_info"})
    assert quick.match("mute") is None and quick.match("what time is it").name == "system_info"


# -- the agent ---------------------------------------------------------------------------

class FakeControl(Tool):
    name = "system_control"
    description = "Fake."
    risk_level = RiskLevel.LOW

    class Args(ToolArgs):
        action: str
        level: int | None = None

    def __init__(self):
        self.calls = []

    def execute(self, args, ctx: ToolContext) -> ToolResult:
        self.calls.append(args.action)
        return ToolResult.success("Done. Volume is 30%.")


class FakeClose(Tool):
    name = "close_application"
    description = "Fake."
    risk_level = RiskLevel.SENSITIVE

    class Args(ToolArgs):
        application: str

    def execute(self, args, ctx: ToolContext) -> ToolResult:
        return ToolResult.success(f"Closed {args.application}.")


def make_quick_agent(script, confirm=True):
    from app.agent.brain import Agent
    from app.agent.cancellation import CancelToken
    from app.config.settings import Settings

    registry = ToolRegistry()
    control, close = FakeControl(), FakeClose()
    registry.register(control)
    registry.register(close)
    cancel = CancelToken()
    executor, confirmer = make_executor(registry, cancel, confirm=confirm)
    resolver = AppResolver({"notepad": AppEntry(processes=["notepad.exe"])}, start_menu_dirs=[],
                           use_system_lookup=False)
    llm = ScriptedLLM(script)
    agent = Agent(llm, registry, executor, Settings(), cancel, quick=QuickCommands(resolver, {t.name for t in registry}))
    return agent, llm, control, confirmer


def test_quick_command_skips_the_model():
    agent, llm, control, _ = make_quick_agent([])
    reply = agent.handle("Set the volume to 30")
    assert reply.text == "Done. Volume is 30%." and reply.task.status.value == "completed"
    assert llm.calls == [] and control.calls == ["set_volume"]
    # Recorded like a normal step, so the model sees it in later turns.
    roles = [type(m).__name__ for m in agent.conversation.messages]
    assert roles == ["UserMessage", "AssistantMessage", "ToolResultsMessage", "AssistantMessage"]


def test_quick_commands_still_need_confirmation():
    agent, llm, _, confirmer = make_quick_agent([], confirm=False)
    reply = agent.handle("close notepad")
    assert reply.text == "Okay, I won't." and len(confirmer.requests) == 1 and llm.calls == []


def test_other_requests_go_to_the_model():
    from tests.conftest import final

    agent, llm, control, _ = make_quick_agent([final("A poem.")])
    assert agent.handle("write me a poem").text == "A poem." and len(llm.calls) == 1 and control.calls == []


# -- provider chain ---------------------------------------------------------------------

class Service(LLMProvider):
    def __init__(self, name, errors=()):
        self.name, self.errors, self.calls = name, list(errors), 0

    def generate(self, system, messages, tools):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return LLMResponse(text=f"from {self.name}", tool_calls=[], stop_reason=StopReason.END_TURN, provider=self.name)


def test_chain_moves_on_and_cools_down_a_limited_service():
    clock = [0.0]
    groq, cerebras = Service("groq", [LLMError("limited", "rate_limit")]), Service("cerebras")
    chain = ChainProvider([groq, cerebras], clock=lambda: clock[0])
    assert chain.generate("s", [UserMessage("x")], []).text == "from cerebras"
    assert chain.generate("s", [UserMessage("x")], []).text == "from cerebras"
    assert groq.calls == 1  # skipped while cooling down
    clock[0] += 61
    assert chain.generate("s", [UserMessage("x")], []).text == "from groq"


def test_chain_cools_down_for_as_long_as_the_service_asked():
    clock = [0.0]
    groq, other = Service("groq", [LLMError("limited", "rate_limit", retry_after=5.0)]), Service("other")
    chain = ChainProvider([groq, other], clock=lambda: clock[0])
    chain.generate("s", [UserMessage("x")], [])
    clock[0] += 3
    assert chain.generate("s", [UserMessage("x")], []).text == "from other"   # still inside the 5 s it asked for
    clock[0] += 3
    assert chain.generate("s", [UserMessage("x")], []).text == "from groq"    # back after ~6 s, not 60


def test_chain_tries_cooling_services_rather_than_give_up_but_not_hopeless_ones():
    chain = ChainProvider([Service("a", [LLMError("bad key", "auth")]),
                           Service("b", [LLMError("limited", "rate_limit")]), Service("c")])
    assert chain.generate("s", [UserMessage("x")], []).text == "from c"
    # Next time only c is ready; if it fails, b (cooling, recoverable) is tried and a (bad key) never again.
    chain.providers[2].errors.append(LLMError("down", "network"))
    chain.providers[1].errors.clear()
    assert chain.generate("s", [UserMessage("x")], []).text == "from b"
    assert chain.providers[0].calls == 1


def test_chain_reports_rate_limit_when_everything_fails():
    chain = ChainProvider([Service("a", [LLMError("limited", "rate_limit")]),
                           Service("b", [LLMError("down", "network")])])
    with pytest.raises(LLMError) as info:
        chain.generate("s", [UserMessage("x")], [])
    assert info.value.kind == "rate_limit"


def test_factory_only_chains_services_with_keys(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_" + "a" * 30)
    monkeypatch.delenv("CEREBRAS_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = LLMSettings(provider="groq", fallback_providers=["cerebras", "gemini"])
    assert create_provider(settings).name == "groq"  # nothing else set up: no chain
    monkeypatch.setenv("GEMINI_API_KEY", "AIza" + "b" * 35)
    chain = create_provider(settings)
    assert isinstance(chain, ChainProvider) and [p.name for p in chain.providers] == ["groq", "gemini"]
    assert chain.providers[0].patient is False and chain.providers[1].patient is True


def test_optional_fields_are_portable():
    from app.llm.openai_compat_provider import portable_schema

    schema = {"type": "object", "additionalProperties": False, "properties": {
        "level": {"anyOf": [{"type": "integer"}, {"type": "null"}], "description": "Percent."}}}
    assert portable_schema(schema) == {"type": "object", "properties": {
        "level": {"type": "integer", "description": "Percent."}}}


def test_nullable_optionals_let_null_through_for_groq():
    """Groq fails the whole request when a tool call has "project": null and the schema says
    plain string (seen live). Optional properties accept null there; required ones don't."""
    from app.config.settings import GeminiSettings, GroqSettings
    from app.llm.base import ToolSpec
    from app.llm.openai_compat_provider import OpenAICompatProvider, portable_schema

    schema = {"type": "object", "required": ["action"], "properties": {
        "action": {"type": "string", "enum": ["read", "prompt"]},
        "project": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "mode": {"type": "string", "enum": ["a", "b"], "default": "a"},
        "wait_s": {"type": "integer", "default": 5},
        "nested": {"type": "object", "properties": {"x": {"type": "string"}}}}}
    out = portable_schema(schema, nullable=True)["properties"]
    assert out["action"] == {"type": "string", "enum": ["read", "prompt"]}
    assert out["project"]["type"] == ["string", "null"]
    assert out["mode"]["type"] == ["string", "null"] and out["mode"]["enum"] == ["a", "b", None]
    assert out["wait_s"]["type"] == ["integer", "null"]
    assert out["nested"]["properties"]["x"]["type"] == ["string", "null"]

    spec = ToolSpec("vscode", "VS Code.", schema)
    groq = OpenAICompatProvider("groq", GroqSettings()).tool_param(spec)["function"]["parameters"]
    gemini = OpenAICompatProvider("gemini", GeminiSettings()).tool_param(spec)["function"]["parameters"]
    assert groq["properties"]["project"]["type"] == ["string", "null"]
    assert gemini["properties"]["project"] == {"type": "string", "default": None}
