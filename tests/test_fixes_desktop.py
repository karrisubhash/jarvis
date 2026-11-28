"""Regression tests for the desktop-automation audit: app launching, click targets, form fields, the vision
look and long typing. All with fakes; nothing here touches the real desktop, keyboard, screen or network."""

from __future__ import annotations

import shutil
import winreg

import pytest

from app.agent.cancellation import CancelToken
from app.config.settings import ApplicationToolSettings
from app.errors import ErrorType, TaskCancelled
from app.security.risk import RiskLevel
from app.tools import applications
from app.tools import desktop as dt
from app.tools.applications import AppResolver, OpenAppArgs, OpenApplicationTool
from app.tools.base import ToolContext
from app.tools.desktop import KeyTyper, ScreenArgs, choose, find_field
from app.vision import Vision, VisionError, VisionService
from tests.test_desktop_tools import BUTTON, CHECKBOX, EDIT, LIST_ITEM, ROOT, TEXT, W, node
from tests.test_screen_actions import APP, COMBO, MENU_ITEM, FakeVision, PictureClipboard, make, run


def ctx() -> ToolContext:
    return ToolContext(cancel=CancelToken(), timeout_s=30)


# -- 1. Windows' own command-line tools are not apps ------------------------------------------------------

def _path_resolver(monkeypatch, found: dict[str, str]) -> AppResolver:
    monkeypatch.setenv("SystemRoot", r"C:\WINDOWS")
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: found.get(name))
    monkeypatch.setattr(winreg, "OpenKey", lambda *a, **k: (_ for _ in ()).throw(OSError("no such key")))
    return AppResolver({}, start_menu_dirs=[], installed_apps=lambda: [])


@pytest.mark.parametrize("name", ["logoff", "tsdiscon", "shutdown", "taskkill", "cmd"])
def test_open_application_never_launches_windows_command_line_tools(monkeypatch, name):
    resolver = _path_resolver(monkeypatch, {f"{name}.exe": rf"C:\WINDOWS\system32\{name}.exe"})
    assert resolver.resolve(name) is None


def test_ordinary_windows_gui_programs_still_open_without_a_prompt(monkeypatch):
    resolver = _path_resolver(monkeypatch, {"mspaint.exe": r"C:\WINDOWS\system32\mspaint.exe"})
    target = resolver.resolve("mspaint")
    assert target is not None and target.source == "path" and target.risk is RiskLevel.LOW


def test_a_program_found_on_path_outside_windows_needs_a_yes(monkeypatch):
    resolver = _path_resolver(monkeypatch, {"mytool.exe": r"C:\Tools\mytool.exe"})
    assert resolver.resolve("mytool").risk is RiskLevel.SENSITIVE
    tool = OpenApplicationTool(resolver, ApplicationToolSettings())
    assert tool.assess_risk(OpenAppArgs(application="mytool")) is RiskLevel.SENSITIVE


def test_app_paths_entries_follow_the_same_rule(monkeypatch):
    monkeypatch.setenv("SystemRoot", r"C:\WINDOWS")
    assert applications._path_target("logoff", r"C:\Windows\System32\logoff.exe", "app_paths") is None
    other = applications._path_target("thing", r"C:\Program Files\Thing\thing.exe", "app_paths")
    assert other.risk is RiskLevel.SENSITIVE


# -- 2. A close spelling is a suggestion, not a launch ---------------------------------------------------------

@pytest.fixture
def start_menu(tmp_path):
    for name in ("Steam", "Motion", "Spotify", "Slack", "Stack"):
        (tmp_path / f"{name}.lnk").write_bytes(b"")
    return tmp_path


def _menu_resolver(start_menu) -> AppResolver:
    return AppResolver({}, start_menu_dirs=[start_menu], use_system_lookup=False, installed_apps=lambda: [])


def test_a_similar_looking_name_does_not_open_a_different_app(start_menu):
    resolver = _menu_resolver(start_menu)
    assert resolver.resolve("teams") is None        # not Steam
    assert resolver.resolve("notion") is None       # not Motion
    assert resolver.resolve("spotfy").name == "Spotify"   # a one-letter slip of a longer name still works
    assert resolver.resolve("sjack") is None        # one letter from both Slack and Stack: ambiguous


def test_not_found_names_the_closest_app_and_says_to_ask(start_menu):
    tool = OpenApplicationTool(_menu_resolver(start_menu), ApplicationToolSettings())
    result = tool.execute(OpenAppArgs(application="teams"), ctx())
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND
    assert "Did you mean Steam?" in result.message and "Ask the user" in result.message


# -- 3. Click targets: whole words, and no riskier element than the one asked for -----------------------------

def test_choose_matches_whole_words_only():
    assert choose("back", [ROOT, node("Feedback")]) is None
    assert choose("order", [ROOT, node("Reorder items")]) is None
    assert choose("next", [ROOT, node("Next: Place order")]).node.name == "Next: Place order"


@pytest.mark.parametrize("target, element", [("Next", "Next: Place order"), ("Review", "Review and pay"),
                                             ("Back", "Feedback"), ("Cancel", "Cancel and delete account")])
def test_a_click_never_lands_on_something_riskier_than_asked(target, element):
    tool, _, backend, mouse = make([node(element)])
    result = run(tool, action="click", target=target)
    assert not result.ok and backend.activated == [] and mouse.clicks == []


def test_the_full_name_is_confirmed_then_clicked():
    tool, _, backend, _ = make([node("Next: Place order")])
    args = ScreenArgs(action="click", target="Next: Place order")
    assert tool.assess_risk(args) is RiskLevel.SENSITIVE       # the user is asked first
    assert run(tool, action="click", target="Next: Place order").ok and len(backend.activated) == 1


def test_a_harmless_loose_match_still_clicks():
    tool, _, backend, _ = make([node("Reply all")])
    result = run(tool, action="click", target="reply")
    assert result.ok and not result.data["matches"] == 0 and len(backend.activated) == 1


def test_toggle_select_and_menu_share_the_guard():
    tool, _, backend, _ = make([node("Accept terms and install", CHECKBOX)])
    backend.states["Accept terms and install"] = "off"
    result = run(tool, action="toggle", target="terms", text="on")
    assert not result.ok and ("toggle", "Accept terms and install") not in backend.log

    tool, _, backend, _ = make([node("Country", COMBO)])
    backend.expandable.add("Country")
    backend.after_expand = [node("Delete account", LIST_ITEM, depth=2)]
    backend.selectable.add("Delete account")
    result = run(tool, action="select", target="Country", text="account")
    assert not result.ok and ("select", "Delete account") not in backend.log
    assert backend.log[-1] == ("collapse", "Country")

    tool, _, backend, _ = make([node("File", MENU_ITEM)])
    backend.expandable.add("File")
    backend.after_expand = [node("Save and send", MENU_ITEM, depth=2)]
    result = run(tool, action="menu", target="File > Save")
    assert not result.ok and backend.activated == []


# -- 4. A label's field is the one that belongs to it -----------------------------------------------------------

def test_find_field_does_not_type_into_another_labels_box():
    label = node("Email", TEXT)
    subject = node("Subject", EDIT, rect=(100, 200, 400, 230))
    assert find_field("email", [ROOT, label, subject]) == (None, 0)
    phone, box = node("Phone", TEXT, rect=(100, 250, 200, 270)), node("", EDIT, rect=(100, 300, 400, 330))
    assert find_field("email", [ROOT, label, phone, box]) == (None, 0)       # that box is Phone's
    mine = node("", EDIT, rect=(100, 200, 400, 230))
    assert find_field("email", [ROOT, label, mine])[0] is mine


# -- 5. The vision look ----------------------------------------------------------------------------------------

def _look(windows, foreground, frames=None, states=None, protected=()):
    shots = []
    tool, desktop, *_ = make([], windows=windows, foreground=foreground, vision=FakeVision(),
                             capture=lambda w: shots.append(w) or b"png")
    desktop.protected = set(protected)
    desktop.frames.update(frames or {})
    desktop.states.update(states or {})
    return tool, shots


VAULT = W(13, "Bitwarden", "Bitwarden.exe")


def test_look_refuses_when_a_password_manager_is_in_front_of_the_window():
    tool, shots = _look([VAULT, APP], foreground=APP.hwnd)      # front-most first: the vault covers the app
    result = run(tool, action="look", text="what is this?")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED and shots == []


def test_look_is_fine_when_the_password_manager_is_behind_or_elsewhere():
    tool, shots = _look([APP, VAULT], foreground=APP.hwnd)       # behind: not in the picture
    assert run(tool, action="look").ok and shots == [APP]
    tool, shots = _look([VAULT, APP], foreground=APP.hwnd, frames={13: (1000, 0, 1900, 700)})
    assert run(tool, action="look").ok and shots == [APP]        # in front but off to the side


def test_a_whole_screen_look_refuses_while_a_password_manager_is_visible():
    console = W(12, "Jarvis", "Jarvis.exe", pid=555)
    tool, shots = _look([console, VAULT], foreground=12, protected={555})
    result = run(tool, action="look")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED and shots == []
    tool, shots = _look([console, VAULT], foreground=12, protected={555}, states={13: "minimized"})
    assert run(tool, action="look").ok and shots == [None]


def test_a_whole_screen_look_asks_first_but_a_window_look_does_not():
    console = W(12, "Jarvis", "Jarvis.exe", pid=555)
    tool, _ = _look([console], foreground=12, protected={555})
    assert tool.assess_risk(ScreenArgs(action="look")) is RiskLevel.SENSITIVE
    assert "whole screen" in tool.describe(ScreenArgs(action="look"))
    tool, _ = _look([APP], foreground=0)                          # nothing in front: the desktop
    assert tool.assess_risk(ScreenArgs(action="look")) is RiskLevel.SENSITIVE
    tool, _ = _look([APP], foreground=APP.hwnd)
    assert tool.assess_risk(ScreenArgs(action="look")) is RiskLevel.READ_ONLY
    assert tool.assess_risk(ScreenArgs(action="look", application="App")) is RiskLevel.READ_ONLY


# -- 6. Long typing and the vision deadline -------------------------------------------------------------------

def test_text_too_long_to_type_is_refused_before_a_key_is_sent(monkeypatch):
    sent, call = [], ctx()
    monkeypatch.setattr(dt.win, "send_input", lambda ev: sent.append(1) or True)
    monkeypatch.setattr(dt.win, "modifiers_down", lambda: False)
    monkeypatch.setattr(call.cancel, "sleep", lambda s: False)
    typer = KeyTyper(PictureClipboard(None))                      # a copied picture rules out pasting
    problem = typer.type("x" * (KeyTyper.MAX_TYPED + 1), lambda: True, call)
    assert problem and "too long" in problem and sent == []
    assert typer.type("x" * KeyTyper.MAX_TYPED, lambda: True, call) is None and len(sent) == KeyTyper.MAX_TYPED


def test_the_screen_tool_reports_text_that_is_too_long_to_type():
    keys = KeyTyper(PictureClipboard(None))
    tool, *_ = make([node("Message", EDIT)], keys=keys)
    result = run(tool, action="type", target="message", text="y" * 1300)
    assert not result.ok and "too long" in result.message


def test_typing_stops_as_soon_as_the_call_is_cancelled(monkeypatch):
    call, sent = ctx(), []

    def send(events):
        sent.append(1)
        if len(sent) == 3:
            call.cancel.cancel("timed out")
        return True

    monkeypatch.setattr(dt.win, "send_input", send)
    monkeypatch.setattr(dt.win, "modifiers_down", lambda: False)
    with pytest.raises(TaskCancelled):
        KeyTyper(PictureClipboard(None)).type("abcdefghij", lambda: True, call)
    assert len(sent) == 3


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def test_vision_gives_up_at_one_overall_deadline_not_per_service():
    clock, timeouts = Clock(), []
    services = [VisionService("gemini", f"m{i}", "https://g.example/v1", "GEMINI_API_KEY") for i in range(4)]

    def post(url, headers, body, timeout):
        timeouts.append(timeout)
        clock.now += timeout                                      # the service uses its whole time, then fails
        raise OSError("timed out")

    vision = Vision(services, post=post, env=lambda name: "g", deadline_s=45.0, clock=clock)
    with pytest.raises(VisionError) as err:
        vision.ask(b"png", "?")
    assert timeouts == [30.0, 15.0] and err.value.kind == "network"
