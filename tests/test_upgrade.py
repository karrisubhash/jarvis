"""The v0.3 accuracy upgrade: keep-alive connections, listening rules, confirmations, guards."""

from __future__ import annotations

import http.client
import io
import json
import socket
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

from app import net
from app.agent.brain import Agent
from app.agent.cancellation import CancelToken
from app.agent.state import Task
from app.config.settings import AgentSettings, Settings, VoiceSettings
from app.llm.base import LLMResponse, StopReason, ToolCall, UserMessage
from app.llm.openai_compat_provider import clean_text
from app.security.confirmation import Answer, ConfirmationRequest, interpret_answer
from app.security.risk import RiskLevel
from app.voice.assistant import (
    VoiceIO,
    control_command,
    ends_mid_sentence,
    overheard_local_verdict,
)
from app.voice.vad import EndpointConfig, Endpointer, EndpointState
from tests.conftest import EchoTool, ScriptedLLM, final, make_agent, make_executor, tool_call


# -- keep-alive opener -------------------------------------------------------------------------

class FakeConn:
    created: list["FakeConn"] = []

    def __init__(self, host, timeout=None):
        self.host, self.timeout, self.sock, self.closed, self.requests = host, timeout, None, False, []
        self.script: list = []
        FakeConn.created.append(self)

    def request(self, method, path, body=None, headers=None):
        self.requests.append((method, path, body, headers))
        if self.script and isinstance(self.script[0], BaseException):
            raise self.script.pop(0)

    def getresponse(self):
        return SimpleNamespace(status=200, reason="OK", msg={"x-test": "1"}, will_close=False,
                               read=lambda: b'{"ok": true}')

    def connect(self):
        self.sock = SimpleNamespace(settimeout=lambda t: None)

    def close(self):
        self.closed = True


@pytest.fixture
def fake_https(monkeypatch):
    FakeConn.created = []
    monkeypatch.setattr(http.client, "HTTPSConnection", FakeConn)
    return FakeConn


def _post(url="https://api.example.com/v1/x"):
    return urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"})


def test_one_connection_is_reused_for_the_same_host(fake_https):
    opener = net.KeepAliveOpener()
    for _ in range(3):
        with opener(_post(), timeout=5) as resp:
            assert resp.read() == b'{"ok": true}' and resp.status == 200
    assert len(fake_https.created) == 1 and len(fake_https.created[0].requests) == 3
    opener(_post("https://other.example.com/y"), timeout=5)
    assert len(fake_https.created) == 2


def test_a_connection_the_server_closed_is_replaced_once(fake_https):
    opener = net.KeepAliveOpener()
    opener(_post(), timeout=5)
    fake_https.created[0].script = [http.client.RemoteDisconnected("closed")]
    assert opener(_post(), timeout=5).read() == b'{"ok": true}'
    assert len(fake_https.created) == 2 and fake_https.created[0].closed


def test_http_errors_and_network_errors_look_like_urlopens(fake_https, monkeypatch):
    opener = net.KeepAliveOpener()
    conn_cls = fake_https

    def failing(self):
        return SimpleNamespace(status=429, reason="Too Many", msg={"retry-after": "3"}, will_close=False,
                               read=lambda: b'{"error": {"message": "slow"}}')

    monkeypatch.setattr(conn_cls, "getresponse", failing)
    with pytest.raises(urllib.error.HTTPError) as info:
        opener(_post(), timeout=5)
    assert info.value.code == 429 and info.value.headers["retry-after"] == "3" and b"slow" in info.value.read()

    monkeypatch.setattr(conn_cls, "getresponse", lambda self: (_ for _ in ()).throw(ConnectionRefusedError("no")))
    with pytest.raises(urllib.error.URLError):
        net.KeepAliveOpener()(_post(), timeout=5)
    monkeypatch.setattr(conn_cls, "getresponse", lambda self: (_ for _ in ()).throw(TimeoutError("slow")))
    with pytest.raises(TimeoutError):
        net.KeepAliveOpener()(_post(), timeout=5)


def test_warm_opens_the_connection_ahead_of_the_request(fake_https):
    opener = net.KeepAliveOpener()
    opener.warm("https://api.example.com/v1")
    assert len(fake_https.created) == 1 and fake_https.created[0].sock is not None
    opener(_post(), timeout=5)
    assert len(fake_https.created) == 1   # the warmed connection was used


# -- a network whose DNS can't find the host ---------------------------------------------------------

class DnsDownConn(FakeConn):
    def request(self, method, path, body=None, headers=None):
        raise socket.gaierror(11001, "getaddrinfo failed")


class FakePinned(FakeConn):
    def __init__(self, host, ip, timeout=None):
        super().__init__(host, timeout)
        self.ip = ip


def _doh_answer(*answers):
    return io.BytesIO(json.dumps({"Status": 0, "Answer": list(answers)}).encode())


def test_doh_lookup_takes_the_first_ipv4_answer(monkeypatch):
    seen = []

    def urlopen(request, timeout=None):
        seen.append(request)
        return _doh_answer({"type": 5, "data": "alias.example.com."}, {"type": 1, "data": "203.0.113.7"})

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert net.resolve_over_https("api.example.com") == "203.0.113.7"
    assert "name=api.example.com&type=A" in seen[0].full_url and seen[0].get_header("Accept") == "application/dns-json"


def test_doh_lookup_gives_up_on_errors_and_junk(monkeypatch):
    def offline(request, timeout=None):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    assert net.resolve_over_https("api.example.com") is None
    monkeypatch.setattr(urllib.request, "urlopen", lambda r, timeout=None: _doh_answer({"type": 1, "data": "not-an-ip"}))
    assert net.resolve_over_https("api.example.com") is None
    monkeypatch.setattr(urllib.request, "urlopen", lambda r, timeout=None: io.BytesIO(b"<html>portal</html>"))
    assert net.resolve_over_https("api.example.com") is None


def test_a_dns_failure_falls_back_to_the_address_found_over_https(monkeypatch):
    FakeConn.created = []
    monkeypatch.setattr(http.client, "HTTPSConnection", DnsDownConn)
    monkeypatch.setattr(net, "_PinnedConnection", FakePinned)
    lookups = []
    monkeypatch.setattr(net, "resolve_over_https", lambda host, timeout=5.0: lookups.append(host) or "203.0.113.7")
    opener = net.KeepAliveOpener()
    assert opener(_post(), timeout=5).read() == b'{"ok": true}'
    assert opener(_post(), timeout=5).read() == b'{"ok": true}'
    pinned = [c for c in FakeConn.created if isinstance(c, FakePinned)]
    assert len(pinned) == 1 and pinned[0].ip == "203.0.113.7" and pinned[0].host == "api.example.com"
    assert len(pinned[0].requests) == 2 and lookups == ["api.example.com"]   # reused, not looked up again


def test_a_pinned_address_expires(monkeypatch):
    FakeConn.created = []
    monkeypatch.setattr(http.client, "HTTPSConnection", FakeConn)
    monkeypatch.setattr(net, "_PinnedConnection", FakePinned)
    opener = net.KeepAliveOpener()
    opener._pinned["api.example.com"] = ("203.0.113.7", 0.0)    # long expired
    opener(_post(), timeout=5)
    assert not any(isinstance(c, FakePinned) for c in FakeConn.created) and not opener._pinned


def test_a_dns_failure_stays_an_error_when_public_dns_fails_too(monkeypatch):
    monkeypatch.setattr(http.client, "HTTPSConnection", DnsDownConn)
    monkeypatch.setattr(net, "resolve_over_https", lambda host, timeout=5.0: None)
    with pytest.raises(urllib.error.URLError) as info:
        net.KeepAliveOpener()(_post(), timeout=5)
    assert isinstance(info.value.reason, socket.gaierror)


def test_a_failed_public_dns_lookup_is_not_repeated_for_a_minute(monkeypatch):
    monkeypatch.setattr(http.client, "HTTPSConnection", DnsDownConn)
    lookups = []
    monkeypatch.setattr(net, "resolve_over_https", lambda host, timeout=5.0: lookups.append(host))
    opener = net.KeepAliveOpener()
    for _ in range(3):
        with pytest.raises(urllib.error.URLError):
            opener(_post(), timeout=5)
    assert lookups == ["api.example.com"]
    opener._doh_failed["api.example.com"] = 0.0      # a minute later
    with pytest.raises(urllib.error.URLError):
        opener(_post(), timeout=5)
    assert len(lookups) == 2


def test_the_doh_time_budget_is_shared_between_the_servers(monkeypatch):
    timeouts = []

    def offline(request, timeout=None):
        timeouts.append(timeout)
        raise urllib.error.URLError("blocked")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    assert net.resolve_over_https("api.example.com", 4.0) is None
    assert sum(timeouts) == 4.0 and len(timeouts) == len(net._DOH_ENDPOINTS)


def test_a_dead_pinned_address_is_forgotten(monkeypatch):
    class Dead(FakePinned):
        def request(self, method, path, body=None, headers=None):
            raise ConnectionRefusedError("nobody there")

    monkeypatch.setattr(net, "_PinnedConnection", Dead)
    opener = net.KeepAliveOpener()
    opener._pinned["api.example.com"] = ("203.0.113.7", 10 ** 9)
    with pytest.raises(urllib.error.URLError):
        opener(_post(), timeout=5)
    assert "api.example.com" not in opener._pinned


def test_an_ip_address_is_never_looked_up(monkeypatch):
    monkeypatch.setattr(http.client, "HTTPSConnection", DnsDownConn)
    monkeypatch.setattr(net, "resolve_over_https", lambda host, timeout=5.0: pytest.fail("looked up an address"))
    with pytest.raises(urllib.error.URLError):
        net.KeepAliveOpener()(_post("https://192.0.2.1/v1"), timeout=5)


def test_a_pinned_connection_dials_the_address_but_checks_the_host_name(monkeypatch):
    dialed, wrapped = [], []
    raw = SimpleNamespace(setsockopt=lambda *args: None)
    monkeypatch.setattr(socket, "create_connection", lambda addr, timeout=None: dialed.append((addr, timeout)) or raw)
    conn = net._PinnedConnection("api.example.com", "203.0.113.7", 5)
    conn._context = SimpleNamespace(
        wrap_socket=lambda sock, server_hostname: wrapped.append((sock, server_hostname)) or "tls")
    conn.connect()
    assert dialed == [(("203.0.113.7", 443), 5)] and wrapped == [(raw, "api.example.com")] and conn.sock == "tls"


# -- listening rules -----------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("send a message to", True), ("open chrome and", True), ("tell him that", True), ("send hi to Chandu", False),
    ("open chrome", False), ("to", False), ("Open the.", True),
])
def test_requests_that_stop_mid_sentence_are_detected(text, expected):
    assert ends_mid_sentence(text) is expected


@pytest.mark.parametrize("text, command", [
    ("Stop. You go to sleep.", "sleep"), ("Can you just go to sleep now", "sleep"), ("Stop.", "stop"),
    ("Please stop listening", "sleep"), ("Go to sleep mode settings", None), ("stop the music", None),
])
def test_voice_commands_tolerate_filler_words(text, command):
    assert control_command(text) == command


@pytest.mark.parametrize("text, verdict", [
    ("Hm?", "ignore"), ("It's better as well.", "ignore"), ("pause", "pass"), ("Open Chrome", "ask"),
    ("Okay now play something", "ask"), ("what's the weather", "ask"), ("", "ignore"),
])
def test_overheard_speech_is_filtered_before_any_model(text, verdict):
    assert overheard_local_verdict(text) == verdict


def test_the_followup_window_is_longer_after_a_question():
    clock = [100.0]
    io_ = VoiceIO.__new__(VoiceIO)
    io_.settings = VoiceSettings(followup_window_s=10, followup_question_window_s=25)
    io_.last_said, io_.last_said_end = "", 0.0
    import app.voice.assistant as module

    module.time = SimpleNamespace(monotonic=lambda: clock[0], perf_counter=module.time.perf_counter)
    try:
        assert io_.in_followup() is False                       # Jarvis hasn't spoken yet
        io_.last_said, io_.last_said_end = "Pune is 31 degrees.", 95.0
        assert io_.in_followup() is True
        clock[0] = 108.0
        assert io_.in_followup() is False                       # 13 s later: just overheard speech
        io_.last_said = "Which Rahul, Rahul Sharma or Rahul Rao?"
        assert io_.in_followup() is True                        # a question gets a longer window
    finally:
        import time as real_time

        module.time = real_time


def test_a_word_that_has_just_begun_is_not_cut_off_by_the_listen_timeout():
    cfg = EndpointConfig(frame_ms=80, listen_timeout_s=0.4, silence_ms=240, min_speech_ms=160)

    class Detector:
        def __init__(self, probabilities):
            self.p = list(probabilities)

        def probability(self, frame):
            return self.p.pop(0) if self.p else 0.0

        def reset(self):
            pass

    frame = np.zeros(1280, dtype=np.int16)
    # silence, silence, silence, silence, then speech starting exactly as the 0.4 s timeout hits
    endpointer = Endpointer(cfg, vad=Detector([0, 0, 0, 0.9, 0.9, 0.9, 0.9, 0, 0, 0, 0]))
    states = [endpointer.push(frame) for _ in range(11)]
    assert EndpointState.TIMEOUT not in states and states[-1] is EndpointState.DONE


# -- confirmations -------------------------------------------------------------------------------

def test_an_answer_is_truthy_only_for_yes():
    assert Answer("yes") and not Answer("no") and not Answer("unclear")


def test_remember_is_read_from_the_answer():
    answer = interpret_answer("Go ahead and don't ask me again")
    assert answer.verdict == "yes" and answer.remember
    assert not interpret_answer("yes").remember


class SensitiveTool(EchoTool):
    name = "sensitive"
    description = "Asks first."
    risk_level = RiskLevel.SENSITIVE


class ScriptedConfirmer:
    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []

    def confirm(self, request: ConfirmationRequest):
        self.requests.append(request)
        return self.answers.pop(0)


def _executor(registry, confirmer):
    from app.agent.executor import ToolExecutor
    from app.security.permissions import PermissionPolicy

    return ToolExecutor(registry, PermissionPolicy(), confirmer, CancelToken(), None, default_timeout_s=2)


def _registry():
    from app.tools.registry import ToolRegistry

    registry = ToolRegistry()
    registry.register(SensitiveTool())
    registry.register(EchoTool())
    return registry


def test_a_correction_in_the_answer_reaches_the_model():
    confirmer = ScriptedConfirmer(Answer("no", extra="Not Honey. Search for PDF."))
    executor = _executor(_registry(), confirmer)
    result = executor.execute(ToolCall("c1", "sensitive", {"text": "x"}), Task(goal="g"))
    assert not result.ok and "Not Honey. Search for PDF." in result.message and "Do not retry" in result.message


def test_dont_ask_me_again_is_honoured_for_the_session_only_for_that_tool():
    confirmer = ScriptedConfirmer(Answer("yes", remember=True))
    executor = _executor(_registry(), confirmer)
    task = Task(goal="g")
    assert executor.execute(ToolCall("c1", "sensitive", {"text": "a"}), task).ok
    assert executor.execute(ToolCall("c2", "sensitive", {"text": "b"}), task).ok   # not asked again
    assert len(confirmer.requests) == 1


def test_dont_ask_me_again_never_covers_always_confirm_tools():
    class Sends(SensitiveTool):
        name = "sends"

        def always_confirm(self, args):
            return True

    from app.tools.registry import ToolRegistry

    registry = ToolRegistry()
    registry.register(Sends())
    confirmer = ScriptedConfirmer(Answer("yes", remember=True), Answer("yes"))
    executor = _executor(registry, confirmer)
    task = Task(goal="g")
    executor.execute(ToolCall("c1", "sends", {"text": "a"}), task)
    executor.execute(ToolCall("c2", "sends", {"text": "b"}), task)
    assert len(confirmer.requests) == 2   # sending to people is asked every single time


def test_plain_boolean_confirmers_still_work():
    executor = _executor(_registry(), ScriptedConfirmer(True, False))
    task = Task(goal="g")
    assert executor.execute(ToolCall("c1", "sensitive", {"text": "a"}), task).ok
    assert not executor.execute(ToolCall("c2", "sensitive", {"text": "b"}), task).ok


# -- guards in the agent loop -----------------------------------------------------------------------

def test_an_identical_failing_call_is_refused_not_run_again():
    from tests.conftest import BrokenTool
    from app.tools.registry import ToolRegistry

    registry = ToolRegistry()
    tool = BrokenTool()
    registry.register(tool)
    calls = {"n": 0}
    original = tool.execute

    def counting(args, ctx):
        calls["n"] += 1
        return original(args, ctx)

    tool.execute = counting
    executor, _ = make_executor(registry, CancelToken())
    task = Task(goal="g")
    first = executor.execute(ToolCall("c1", "broken", {"text": "tool-error"}), task)
    second = executor.execute(ToolCall("c2", "broken", {"text": "tool-error"}), task)
    different = executor.execute(ToolCall("c3", "broken", {"text": "other"}), task)
    assert not first.ok and not second.ok and "already failed" in second.message
    assert calls["n"] == 2 and not different.ok   # the identical retry never reached the tool


def test_an_empty_model_reply_is_not_reported_as_done(registry):
    agent, llm, _ = make_agent([final("")], registry, CancelToken())
    reply = agent.handle("what is the answer")
    assert "Done" not in reply.text and "couldn't" in reply.text


def test_an_empty_reply_after_successful_tools_is_done(registry):
    agent, llm, _ = make_agent([tool_call("echo", text="hi"), final("")], registry, CancelToken())
    assert agent.handle("say hi").text == "Done."


def test_memory_reaches_the_model_in_the_request_context(registry, tmp_path):
    from app.memory import MemoryStore
    from app.tools.memory import MemoryTool

    store = MemoryStore(tmp_path / "memory.json")
    store.remember("Subash", "name")
    registry.register(MemoryTool(store))
    agent, llm, _ = make_agent([final("Hello Subash.")], registry, CancelToken())
    agent.handle("hello")
    first_user = llm.calls[0][1][0].text
    assert "What you know about the user: name Subash" in first_user


def test_overheard_check_reads_the_classifiers_one_word_answer(registry):
    agent, llm, _ = make_agent([], registry, CancelToken())
    agent.classifier = ScriptedLLM([final("REQUEST"), final("IGNORE"), final("hmm maybe"),
                                    LLMResponse("", [], StopReason.END_TURN, "fake")])
    assert agent.classify_overheard("open chrome", "Done.") is True
    assert agent.classify_overheard("we should go", "") is False
    assert agent.classify_overheard("what", "") is None
    assert agent.classify_overheard("x", "") is None
    agent.classifier = None
    assert agent.classify_overheard("open chrome") is None


# -- app control ---------------------------------------------------------------------------------------

def test_store_apps_are_found_by_their_app_id_not_their_process_name(monkeypatch):
    from app.tools import applications as apps
    from app.tools import windows as win

    target = apps.AppTarget("WhatsApp", r"shell:AppsFolder\5319275A.WhatsAppDesktop_x!App", "uri", (), "installed_apps")
    monkeypatch.setattr(win, "running_processes", lambda: {42: "WhatsApp.Root.exe", 7: "chrome.exe"})
    monkeypatch.setattr(win, "pids_by_aumid",
                        lambda aumid, processes=None: {42} if aumid == "5319275A.WhatsAppDesktop_x!App" else set())
    # strict matching (used when closing) can't match "WhatsApp.Root.exe" by name, but the app id does
    assert apps.app_pids(target, "whatsapp", strict=True) == {42}


def test_close_never_claims_an_app_isnt_running_while_a_window_with_its_name_is_open(monkeypatch):
    from app.tools import applications as apps
    from app.tools import windows as win

    window = win.WindowInfo(1, 9, "WhatsApp - Chandu", "WinUIDesktopWin32WindowClass", "WhatsApp.Root.exe")
    monkeypatch.setattr(win, "app_windows", lambda: [window])
    assert apps._window_titled("WhatsApp") is window
    assert apps._window_titled("Notepad") is None
    assert apps._window_titled("tx") is None          # too short to be a safe match


def test_focus_returns_at_once_when_the_window_is_already_in_front(monkeypatch):
    from app.tools import windows as win

    if not win.HAVE_WIN32:
        pytest.skip("Windows only")
    sent = []
    monkeypatch.setattr(win.win32gui, "GetForegroundWindow", lambda: 123)
    monkeypatch.setattr(win.win32api, "keybd_event", lambda *a: sent.append(a))
    assert win.focus_window(123) is True
    assert sent == []   # no key presses at all, so an Alt tap can never put the app into menu mode


# -- text clean-up ---------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("Pune is currently 31 degrees and sunny with high humidity. Pune is 31 degrees, sunny, with high humidity.",
     "Pune is currently 31 degrees and sunny with high humidity."),
    ("Chrome is open. VS Code is open.", "Chrome is open. VS Code is open."),
    ("Volume is 30 percent. Brightness is 30 percent.", "Volume is 30 percent. Brightness is 30 percent."),
    ("Your battery is at 80 percent and charging. It will be full soon.",
     "Your battery is at 80 percent and charging. It will be full soon."),
])
def test_reworded_duplicate_sentences_are_dropped_but_different_ones_stay(raw, expected):
    assert clean_text(raw) == expected


# -- routing history window ---------------------------------------------------------------------------

def test_groups_stay_on_for_exactly_the_requests_the_model_can_see():
    from app.agent.routing import ToolRouter
    from app.llm.base import AssistantMessage
    from tests.test_routing import FULL, registry as routing_registry

    router = ToolRouter(routing_registry(*FULL))
    history = [UserMessage("search for x"), AssistantMessage("", [ToolCall("a", "web", {})]), AssistantMessage("ok")]
    for n in range(3):
        history += [UserMessage(f"request {n}"), AssistantMessage("fine")]
    assert "web" in router.initial_groups("and now?", history)        # 4 requests back: still visible
    history += [UserMessage("another"), AssistantMessage("fine")]
    assert "web" not in router.initial_groups("and now?", history)    # now out of the model's window
