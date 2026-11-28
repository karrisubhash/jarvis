"""Tests for the desktop-control tools: screen, window and clipboard (app/tools/desktop.py).

Unit tests use fakes for UI Automation, the mouse, the window manager and the clipboard, so
they never touch the real desktop. The live tests at the bottom are opt-in (pytest -m desktop)
and follow the desktop-safety rule: they act only on a window the test itself created
(Calculator, or a new Chrome window with a page the test wrote), identified by its handle,
and check that window's identity right before every action.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import pytest

from app.agent.cancellation import CancelToken
from app.errors import ErrorType, ToolError
from app.security.risk import RiskLevel
from app.tools import desktop as dt
from app.tools import windows as win
from app.tools.base import ToolContext
from app.tools.desktop import (
    ClipboardArgs, ClipboardTool, DesktopOps, ScreenArgs, ScreenTool, UiNode, Walk, Win32Clipboard,
    WindowArgs, WindowFinder, WindowTool, choose, closest_names, format_screen,
)
from app.tools.registry import ToolRegistry

CTX = ToolContext(cancel=CancelToken(), timeout_s=30)

BUTTON, CHECKBOX, EDIT, LINK, LIST_ITEM, TEXT, LIST, GROUP, PANE, WINDOW = (
    50000, 50002, 50004, 50005, 50007, 50020, 50008, 50026, 50033, 50032)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


def W(hwnd: int, title: str, process: str = "app.exe", pid: int | None = None, cls: str = "Cls") -> win.WindowInfo:
    return win.WindowInfo(hwnd, pid if pid is not None else hwnd * 10, title, cls, process)


def node(name: str, ct: int = BUTTON, depth: int = 1, rect=(100, 100, 200, 140), **kw) -> UiNode:
    return UiNode(control_type=ct, name=name, depth=depth, rect=rect, **kw)


ROOT = UiNode(control_type=WINDOW, name="Root", depth=0, rect=(0, 0, 1000, 800))


class FakeDesktop(DesktopOps):
    def __init__(self, windows, foreground: int | None = None, protected=()):
        self._windows = list(windows)
        self.fg = windows[0].hwnd if foreground is None and windows else (foreground or 0)
        self.protected = set(protected)
        self.states = {w.hwnd: "normal" for w in windows}
        self.frames = {w.hwnd: (100, 100, 900, 700) for w in windows}
        self.focus_works = True
        self.responsive_ok = True
        self.root = None            # (hwnd, pid) override for root_at
        self.close_removes = True
        self.min_width = 0          # windows refuse to be narrower than this
        self.work = (0, 0, 1920, 1040)
        self.closed: list[int] = []
        self.placed: list[tuple] = []
        self.focused: list[int] = []
        self.shown_desktop = False

    def windows(self):
        return list(self._windows)

    def foreground(self):
        return next((w for w in self._windows if w.hwnd == self.fg), None)

    def focus(self, hwnd):
        self.focused.append(hwnd)
        if self.focus_works:
            self.fg = hwnd
            self.states[hwnd] = "normal" if self.states[hwnd] == "minimized" else self.states[hwnd]
        return self.fg == hwnd

    def responsive(self, hwnd, timeout_ms=2000):
        return self.responsive_ok

    def protected_pids(self):
        return self.protected

    def exists(self, hwnd):
        return any(w.hwnd == hwnd for w in self._windows)

    def rect(self, hwnd):
        return self.frames[hwnd]

    def root_at(self, x, y):
        if self.root is not None:
            return self.root
        w = self.foreground()
        return (w.hwnd, w.pid) if w else (0, 0)

    def state(self, hwnd):
        return self.states[hwnd]

    def show(self, hwnd, how):
        self.states[hwnd] = {"minimize": "minimized", "maximize": "maximized", "restore": "normal"}[how]

    def frame(self, hwnd):
        return self.frames[hwnd]

    def place(self, hwnd, left, top, right, bottom):
        right = max(right, left + self.min_width)
        self.placed.append((hwnd, left, top, right, bottom))
        self.frames[hwnd] = (left, top, right, bottom)

    def work_area(self, hwnd):
        return self.work

    def close(self, hwnd):
        self.closed.append(hwnd)
        if self.close_removes:
            self._windows = [w for w in self._windows if w.hwnd != hwnd]

    def show_desktop(self):
        self.shown_desktop = True
        for hwnd in self.states:
            self.states[hwnd] = "minimized"


class StubFinder(WindowFinder):
    """Matches by title or process name only, with no app resolver."""

    def find(self, name):
        key = name.lower()
        return [w for w in self.desktop.windows() if key in w.title.lower() or key in w.process_name.lower()]


class FakeBackend:
    def __init__(self, nodes, activation: str | None = "invoked"):
        self.nodes = nodes
        self.activation = activation
        self.activated: list[UiNode] = []
        self.walks: list[dict] = []
        self.on_walk = None
        self.hit = True  # whether the element is really under the point where its rectangle says
        self.hit_checks: list[tuple[str, int, int]] = []

    def walk(self, hwnd, **kwargs):
        self.walks.append({"hwnd": hwnd, **kwargs})
        if self.on_walk:
            self.on_walk()
        return Walk(list(self.nodes))

    def activate(self, element):
        self.activated.append(element)
        return self.activation

    def hits(self, node, x, y):
        self.hit_checks.append((node.name, x, y))
        return self.hit


class FakeMouse:
    def __init__(self, ok: bool = True):
        self.ok = ok
        self.clicks: list[tuple[int, int]] = []
        self.scrolls: list[tuple[int, int, int]] = []

    def click(self, x, y):
        self.clicks.append((x, y))
        return self.ok

    def scroll(self, x, y, notches):
        self.scrolls.append((x, y, notches))
        return self.ok


CALC = W(10, "Calculator", "CalculatorApp.exe")
CHROME = W(20, "Inbox - Google Chrome", "chrome.exe")
CHROME2 = W(21, "Docs - Google Chrome", "chrome.exe")
NOTEPAD = W(30, "notes.txt - Notepad", "notepad.exe")


def make_screen(nodes, windows=None, foreground=None, activation="invoked", **kwargs):
    desktop = FakeDesktop(windows or [CALC], foreground)
    backend = FakeBackend([ROOT, *nodes], activation)
    mouse = FakeMouse()
    tool = ScreenTool(backend=backend, mouse=mouse, finder=StubFinder(desktop=desktop), **kwargs)
    return tool, desktop, backend, mouse


def run(tool, **args):
    return tool.execute(tool.Args(**args), CTX)


def no_retry_invitation(message: str) -> bool:
    lowered = message.lower()
    return not any(phrase in lowered for phrase in ("try again", "retry", "please try", "try "))


# ---------------------------------------------------------------------------
# Prompt budget, schemas, registration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tool_cls,desc_limit,total_limit", [
    (ScreenTool, 300, 1000),   # the general "use any app" tool: nine actions
    (WindowTool, 200, 800),
    (ClipboardTool, 200, 800),
])
def test_prompt_budget(tool_cls, desc_limit, total_limit):
    spec = tool_cls.spec()
    assert len(spec.description) < desc_limit
    assert len(json.dumps(spec.input_schema)) + len(spec.description) < total_limit
    for prop in spec.input_schema["properties"].values():
        assert len(prop.get("description", "")) < 80


def test_actions_are_enums():
    props = ScreenTool.spec().input_schema["properties"]
    assert props["action"]["enum"] == ["read", "click", "type", "select", "toggle", "menu", "wait", "look", "scroll"]
    assert props["direction"]["enum"] == ["up", "down"]
    assert set(WindowTool.spec().input_schema["properties"]["action"]["enum"]) == {
        "list", "focus", "minimize", "maximize", "restore", "close", "snap_left", "snap_right", "show_desktop"}
    assert ClipboardTool.spec().input_schema["properties"]["action"]["enum"] == ["get", "set", "selection", "paste"]


def test_unknown_action_and_extra_fields_are_rejected():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ScreenArgs(action="drag")
    with pytest.raises(ValidationError):
        ScreenArgs(action="read", colour="red")
    with pytest.raises(ValidationError):
        ClipboardArgs(action="set", text="x" * 20001)
    ClipboardArgs(action="set", text="x" * 20000)


def test_tools_register_with_default_constructors():
    registry = ToolRegistry()
    for tool in (ScreenTool(), WindowTool(), ClipboardTool()):
        registry.register(tool)
    assert [s.name for s in registry.specs()] == ["clipboard", "screen", "window"]
    # The clipboard tool sends Ctrl+C / Ctrl+V for selection and paste, so it takes the GUI turn too.
    assert ScreenTool.exclusive_gui and WindowTool.exclusive_gui and ClipboardTool.exclusive_gui


# ---------------------------------------------------------------------------
# Risk rules
# ---------------------------------------------------------------------------

CONSEQUENTIAL = ["Send", "send message", "SUBMIT", "Delete all", "Remove", "Pay now", "Buy", "Purchase", "Place order",
                 "Checkout", "Check out", "Confirm", "Install", "Uninstall", "Post", "Publish", "Sign in", "Sign out",
                 "sign-in", "Transfer", "Format disk", "Erase", "Accept", "Allow", "Yes", "OK", "ok", "Click OK."]
HARMLESS = ["Seven", "Search", "Mom", "Okay", "Poster", "Sender", "Books", "Cancel", "Next", "Back", "Equals", "Ordinary"]


@pytest.mark.parametrize("target", CONSEQUENTIAL)
def test_consequential_clicks_are_sensitive(target):
    assert ScreenTool().assess_risk(ScreenArgs(action="click", target=target)) == RiskLevel.SENSITIVE


@pytest.mark.parametrize("target", HARMLESS)
def test_ordinary_clicks_are_low(target):
    assert ScreenTool().assess_risk(ScreenArgs(action="click", target=target)) == RiskLevel.LOW


def test_screen_risk_levels():
    tool = ScreenTool()
    assert tool.risk_level == RiskLevel.READ_ONLY
    assert tool.assess_risk(ScreenArgs(action="read")) == RiskLevel.READ_ONLY
    assert tool.assess_risk(ScreenArgs(action="read", target="Send")) == RiskLevel.READ_ONLY
    assert tool.assess_risk(ScreenArgs(action="scroll")) == RiskLevel.LOW
    assert tool.assess_risk(ScreenArgs(action="scroll", target="Delete")) == RiskLevel.LOW
    assert tool.assess_risk(ScreenArgs(action="click")) == RiskLevel.LOW


def test_screen_describe_reads_naturally():
    tool = ScreenTool()
    assert tool.describe(ScreenArgs(action="click", target="Send", application="WhatsApp")) == 'click "Send" in WhatsApp'
    assert tool.describe(ScreenArgs(action="scroll", direction="up")) == "scroll up in the front window"


def test_window_risk_levels():
    tool = WindowTool()
    assert tool.assess_risk(WindowArgs(action="list")) == RiskLevel.READ_ONLY
    assert tool.assess_risk(WindowArgs(action="close", target="x")) == RiskLevel.SENSITIVE
    for action in ("focus", "minimize", "maximize", "restore", "snap_left", "snap_right", "show_desktop"):
        assert tool.assess_risk(WindowArgs(action=action)) == RiskLevel.LOW


def test_clipboard_risk_levels():
    tool = ClipboardTool(backend=FakeClipboard())
    assert tool.assess_risk(ClipboardArgs(action="get")) == RiskLevel.READ_ONLY
    assert tool.assess_risk(ClipboardArgs(action="set", text="hi")) == RiskLevel.LOW


# ---------------------------------------------------------------------------
# Listing format
# ---------------------------------------------------------------------------


def test_format_skips_noise_and_marks_state():
    nodes = [
        ROOT,
        node("Send", BUTTON),
        node("Search", EDIT, focused=True),
        node("Mom", LIST_ITEM),
        node("a very long message " * 20, TEXT),
        node("", BUTTON),                                  # unnamed
        node("   ", TEXT),                                 # blank
        node("Hidden", BUTTON, offscreen=True),            # offscreen
        node("Send", BUTTON),                              # duplicate
        node("Panel", PANE),                               # not a listed role
        node("Zero size", BUTTON, rect=(0, 0, 0, 0)),
        node("Greyed", BUTTON, enabled=False),
        node("Docs", LINK),
    ]
    text, shown, omitted = format_screen("Chat", nodes)
    lines = text.split("\n")
    assert lines[0] == "Window: Chat"
    assert "[button] Send" in lines
    assert "[edit] Search (focused)" in lines
    assert "[list item] Mom" in lines
    assert "[button] Greyed (disabled)" in lines
    assert "[link] Docs" in lines
    assert lines.count("[button] Send") == 1
    long_line = next(line for line in lines if line.startswith("[text]"))
    assert long_line.endswith("…") and len(long_line) <= len("[text] ") + dt._MAX_LINE_CHARS
    assert not any("Hidden" in line or "Panel" in line or "Zero" in line for line in lines)
    assert shown == len(lines) - 1 and not omitted


def test_format_prefers_the_focused_duplicate():
    text, _, _ = format_screen("T", [ROOT, node("Search", EDIT), node("Search", EDIT, focused=True)])
    assert text.split("\n")[1:] == ["[edit] Search (focused)"]


def test_format_caps_lines_and_drops_headings_first():
    leaves = [node(f"item {i}", LIST_ITEM) for i in range(75)]
    headings = [node(f"section {i}", GROUP) for i in range(10)]
    text, shown, omitted = format_screen("T", [ROOT, *headings, *leaves])
    lines = text.split("\n")
    assert len(lines) <= dt._MAX_LINES and omitted
    assert lines[-1] == "... more not shown"
    assert all(f"[list item] item {i}" in lines for i in range(75))  # every leaf kept
    assert shown == len(lines) - 2

    many = [node(f"item {i}", LIST_ITEM) for i in range(200)]
    text, _, omitted = format_screen("T", [ROOT, *headings, *many])
    lines = text.split("\n")
    assert len(lines) <= dt._MAX_LINES and omitted
    assert not any(line.startswith("[group]") for line in lines)


# ---------------------------------------------------------------------------
# Choosing the click target
# ---------------------------------------------------------------------------


def test_exact_match_beats_substring_and_ignores_case():
    nodes = [ROOT, node("Send message", BUTTON), node("SEND", BUTTON, rect=(300, 100, 400, 140))]
    choice = choose("send", nodes)
    assert choice.exact and choice.node.name == "SEND" and choice.matches == 1


def test_substring_match_when_nothing_is_exact():
    choice = choose("message", [ROOT, node("Send message", BUTTON), node("Other", BUTTON)])
    assert choice and not choice.exact and choice.node.name == "Send message"


def test_interactive_enabled_and_onscreen_are_preferred():
    text, item = node("Mom", TEXT), node("Mom", LIST_ITEM)
    assert choose("mom", [ROOT, text, item]).node is item
    off, on = node("Go", BUTTON, offscreen=True), node("Go", BUTTON)
    assert choose("go", [ROOT, off, on]).node is on
    grey, ok = node("Go", BUTTON, enabled=False), node("Go", BUTTON)
    assert choose("go", [ROOT, grey, ok]).node is ok


def test_equal_matches_are_counted_and_the_first_is_picked():
    first, second = node("Mom", LIST_ITEM), node("Mom", LIST_ITEM, rect=(100, 300, 200, 340))
    choice = choose("Mom", [ROOT, first, second])
    assert choice.node is first and choice.matches == 2


def test_invisible_marks_and_spacing_are_ignored():
    assert choose("mom  smith", [ROOT, node("\u200eMom\u00a0Smith", LIST_ITEM)]).exact


def test_no_match_and_unnamed_and_root_are_skipped():
    assert choose("Nothing", [ROOT, node("Other")]) is None
    assert choose("Root", [ROOT]) is None
    assert choose("", [ROOT, node("x")]) is None
    assert choose("x", [ROOT, node("", BUTTON)]) is None


def test_closest_names():
    nodes = [ROOT, node("Send message"), node("Sent items", LIST_ITEM), node("Search", EDIT),
             node("Compose new message", BUTTON), node("Hidden send", BUTTON, offscreen=True)]
    assert "Send message" in closest_names("Send mesage", nodes)
    assert "Compose new message" in closest_names("message box", nodes)
    assert "Hidden send" not in closest_names("send", nodes)
    assert closest_names("zzzzqq", nodes) == []


# ---------------------------------------------------------------------------
# screen: read
# ---------------------------------------------------------------------------


def test_read_lists_the_window_and_marks_it_untrusted():
    tool, _, backend, _ = make_screen([node("Seven"), node("Display is 7", TEXT)])
    result = run(tool, action="read", application="Calculator")
    assert result.ok and result.untrusted
    assert result.data["screen"].split("\n")[:3] == ["Window: Calculator", "[button] Seven", "[text] Display is 7"]
    assert result.message == "Read 2 items from \"Calculator\"."
    assert "<untrusted_content>" in result.to_observation()
    assert backend.walks[0]["hwnd"] == CALC.hwnd and backend.walks[0]["budget_s"] == dt._READ_BUDGET_S


def test_read_without_application_uses_the_front_window():
    tool, _, backend, _ = make_screen([node("Seven")], windows=[CHROME, CALC], foreground=CALC.hwnd)
    result = run(tool, action="read")
    assert result.ok and backend.walks[0]["hwnd"] == CALC.hwnd


def test_read_with_nothing_in_front_fails():
    tool, desktop, _, _ = make_screen([node("x")])
    desktop.fg = 0
    result = run(tool, action="read")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND


def test_read_of_a_window_that_is_not_open():
    tool, _, backend, _ = make_screen([node("x")])
    result = run(tool, action="read", application="WhatsApp")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND and not backend.walks
    assert "WhatsApp isn't open" in result.message and no_retry_invitation(result.message)


def test_read_of_an_unresponsive_window():
    tool, desktop, backend, _ = make_screen([node("x")])
    desktop.responsive_ok = False
    result = run(tool, action="read", application="Calculator")
    assert not result.ok and "isn't responding" in result.message and not backend.walks


def test_read_with_nothing_visible_is_a_failure_that_does_not_invite_a_retry():
    tool, _, _, _ = make_screen([node("hidden", BUTTON, offscreen=True)])
    result = run(tool, action="read", application="Calculator")
    assert not result.ok and result.error_type is ErrorType.APPLICATION and no_retry_invitation(result.message)


def test_read_prefers_the_window_that_has_focus():
    tool, _, backend, _ = make_screen([node("x")], windows=[CHROME, CHROME2], foreground=CHROME2.hwnd)
    run(tool, action="read", application="chrome")
    assert backend.walks[0]["hwnd"] == CHROME2.hwnd


def test_cancelling_stops_the_tree_walk():
    from app.errors import TaskCancelled

    tool, _, backend, _ = make_screen([node("x")])
    ctx = ToolContext(cancel=CancelToken(), timeout_s=5)
    assert tool.execute(ScreenArgs(action="read", application="Calculator"), ctx).ok
    check = backend.walks[0]["check"]
    check()  # not cancelled: returns quietly
    ctx.cancel.cancel("stop")
    with pytest.raises(TaskCancelled):
        check()


def test_read_does_not_change_focus_or_move_the_mouse():
    tool, desktop, _, mouse = make_screen([node("x")], windows=[CHROME, CALC], foreground=CHROME.hwnd)
    run(tool, action="read", application="Calculator")
    assert desktop.focused == [] and mouse.clicks == [] and mouse.scrolls == []


# ---------------------------------------------------------------------------
# screen: click
# ---------------------------------------------------------------------------


def test_click_uses_a_ui_pattern_and_reports_what_it_clicked():
    seven = node("Seven")
    tool, _, backend, mouse = make_screen([seven, node("Eight")])
    result = run(tool, action="click", application="Calculator", target="seven")
    assert result.ok and backend.activated == [seven] and mouse.clicks == []
    assert result.message.startswith('Clicked "Seven" (button) in "Calculator".')
    assert result.data["method"] == "invoked" and result.data["matches"] == 1


def test_click_falls_back_to_a_physical_click_at_the_centre():
    tool, _, backend, mouse = make_screen([node("Seven", rect=(100, 200, 200, 300))], activation=None)
    result = run(tool, action="click", application="Calculator", target="Seven")
    assert result.ok and mouse.clicks == [(150, 250)] and result.data["method"] == "clicked"


def test_prefer_patterns_false_goes_straight_to_the_mouse():
    tool, _, backend, mouse = make_screen([node("Seven")], prefer_patterns=False)
    assert run(tool, action="click", application="Calculator", target="Seven").ok
    assert backend.activated == [] and len(mouse.clicks) == 1


def test_click_says_which_of_several_equal_matches_it_picked():
    tool, _, backend, _ = make_screen([node("Mom", LIST_ITEM), node("Mom", LIST_ITEM, rect=(100, 300, 200, 340))])
    result = run(tool, action="click", application="Calculator", target="Mom")
    assert result.ok and "2 elements matched equally; I picked the first." in result.message
    assert backend.activated[0].rect == (100, 100, 200, 140)


def test_click_on_a_partial_match_says_so():
    tool, _, _, _ = make_screen([node("Compose message")])   # not "Send message": that one is refused (test_fixes_desktop)
    result = run(tool, action="click", application="Calculator", target="message")
    assert result.ok and 'closest match for "message"' in result.message


def test_click_without_a_match_lists_the_closest_names():
    tool, _, backend, mouse = make_screen([node("Send message"), node("Search", EDIT)])
    result = run(tool, action="click", application="Calculator", target="Send mesage!")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND
    assert "Send message" in result.message and "Send message" in result.data["closest"]
    assert result.untrusted and no_retry_invitation(result.message)
    assert backend.activated == [] and mouse.clicks == []


def test_click_without_any_resemblance_lists_what_is_on_screen():
    tool, _, _, _ = make_screen([node("Send message"), node("Search", EDIT), node("Hidden", offscreen=True),
                                 node("Greyed", enabled=False), node("Notes", TEXT)])
    result = run(tool, action="click", application="Calculator", target="zzqq")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND
    assert "On screen I see: Send message, Search." in result.message
    assert result.data["closest"] == ["Send message", "Search"] and no_retry_invitation(result.message)


def test_click_without_a_target_is_rejected():
    tool, _, backend, _ = make_screen([node("x")])
    result = run(tool, action="click", application="Calculator")
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND and not backend.walks


def test_click_on_a_disabled_element_does_nothing():
    tool, _, backend, mouse = make_screen([node("Send", enabled=False)])
    result = run(tool, action="click", application="Calculator", target="Send")
    assert not result.ok and "greyed out" in result.message
    assert backend.activated == [] and mouse.clicks == []


def test_click_brings_the_window_forward_first():
    tool, desktop, backend, _ = make_screen([node("Go")], windows=[CHROME, CALC], foreground=CHROME.hwnd)
    result = run(tool, action="click", application="Calculator", target="Go")
    assert result.ok and desktop.focused == [CALC.hwnd] and desktop.fg == CALC.hwnd


def test_click_stops_when_windows_will_not_come_forward():
    tool, desktop, backend, mouse = make_screen([node("Go")], windows=[CHROME, CALC], foreground=CHROME.hwnd)
    desktop.focus_works = False
    result = run(tool, action="click", application="Calculator", target="Go")
    assert not result.ok and "didn't click anything" in result.message and no_retry_invitation(result.message)
    assert backend.activated == [] and mouse.clicks == [] and not backend.walks


def test_click_stops_if_another_window_takes_the_front_during_the_walk():
    tool, desktop, backend, mouse = make_screen([node("Go")], windows=[CHROME, CALC], foreground=CALC.hwnd)
    backend.on_walk = lambda: setattr(desktop, "fg", CHROME.hwnd)
    result = run(tool, action="click", application="Calculator", target="Go")
    assert not result.ok and "Another window took the front" in result.message
    assert backend.activated == [] and mouse.clicks == []


def test_physical_click_is_not_sent_when_something_covers_the_spot():
    tool, desktop, backend, mouse = make_screen([node("Go")], windows=[CALC, CHROME], activation=None)
    desktop.root = (CHROME.hwnd, CHROME.pid)
    result = run(tool, action="click", application="Calculator", target="Go")
    assert not result.ok and "Something else is covering that spot" in result.message and mouse.clicks == []


def test_physical_click_needs_the_element_to_be_under_the_point():
    tool, _, backend, mouse = make_screen([node("Go", rect=(100, 200, 200, 300))], activation=None)
    backend.hit = False  # the rectangle doesn't match the screen: a neighbour would be clicked
    result = run(tool, action="click", application="Calculator", target="Go")
    assert not result.ok and "couldn't confirm where" in result.message and no_retry_invitation(result.message)
    assert mouse.clicks == [] and backend.hit_checks == [("Go", 150, 250)]


def test_pattern_clicks_do_not_need_the_position_check():
    tool, _, backend, mouse = make_screen([node("Go")])
    backend.hit = False
    assert run(tool, action="click", application="Calculator", target="Go").ok and backend.hit_checks == []


def test_physical_click_accepts_a_popup_of_the_same_process():
    tool, desktop, _, mouse = make_screen([node("Go", pid=999)], activation=None)
    desktop.root = (777, 999)  # a menu window owned by the element's process
    assert run(tool, action="click", application="Calculator", target="Go").ok and len(mouse.clicks) == 1


def test_physical_click_outside_the_window_or_offscreen_is_refused():
    tool, _, _, mouse = make_screen([node("Far", rect=(5000, 5000, 5100, 5040))], activation=None)
    result = run(tool, action="click", application="Calculator", target="Far")
    assert not result.ok and "outside its window" in result.message and mouse.clicks == []
    tool, _, _, mouse = make_screen([node("Gone", offscreen=True)])
    result = run(tool, action="click", application="Calculator", target="Gone")
    assert not result.ok and "scrolled out of view" in result.message and mouse.clicks == []


def test_blocked_input_is_reported_without_inviting_a_retry():
    tool, _, _, mouse = make_screen([node("Go")], activation=None)
    mouse.ok = False
    result = run(tool, action="click", application="Calculator", target="Go")
    assert not result.ok and no_retry_invitation(result.message)


@pytest.mark.parametrize("window", [
    W(40, "Windows Terminal", "WindowsTerminal.exe", cls="CASCADIA_HOSTING_WINDOW_CLASS"),
    W(41, "KeePass", "KeePass.exe"),
    W(42, "User Account Control", "consent.exe"),
])
def test_clicks_are_refused_in_terminals_and_security_windows(window):
    tool, _, backend, mouse = make_screen([node("Go")], windows=[window])
    result = run(tool, action="click", application=window.title.split()[0])
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED
    result = run(tool, action="click", application=window.title.split()[0], target="Go")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED
    assert backend.activated == [] and mouse.clicks == [] and not backend.walks


def test_clicks_are_refused_in_the_window_jarvis_runs_in():
    host = W(50, "Visual Studio Code", "Code.exe", pid=4242)
    tool, desktop, backend, _ = make_screen([node("Go")], windows=[host])
    desktop.protected = {4242}
    result = run(tool, action="click", application="Code", target="Go")
    assert not result.ok and "running in" in result.message and backend.activated == []
    assert run(tool, action="read", application="Code").ok  # reading it is fine


# ---------------------------------------------------------------------------
# screen: scroll
# ---------------------------------------------------------------------------


def test_scroll_wheels_over_the_largest_scrollable_area():
    small = node("List", LIST, rect=(100, 100, 300, 300), scrollable=True)
    big = node("Page", 50030, rect=(200, 200, 800, 600), scrollable=True)
    tool, _, backend, mouse = make_screen([small, big, node("x", rect=(0, 0, 900, 700))])
    result = run(tool, action="scroll", application="Calculator", direction="down")
    assert result.ok and mouse.scrolls == [(500, 400, -5)]
    assert backend.walks[0]["scrollable"] is True
    run(tool, action="scroll", application="Calculator", direction="up")
    assert mouse.scrolls[-1][2] == 5


def test_scroll_falls_back_to_the_middle_of_the_window():
    tool, _, _, mouse = make_screen([node("x")])
    assert run(tool, action="scroll", application="Calculator").ok
    assert mouse.scrolls == [(500, 400, -5)]  # the fake window is (100,100)-(900,700)


def test_scroll_stops_if_the_window_is_not_in_front():
    tool, desktop, backend, mouse = make_screen([node("x")], windows=[CHROME, CALC], foreground=CALC.hwnd)
    backend.on_walk = lambda: setattr(desktop, "fg", CHROME.hwnd)
    result = run(tool, action="scroll", application="Calculator")
    assert not result.ok and mouse.scrolls == []


# ---------------------------------------------------------------------------
# Through the real executor: validation, permission and confirmation
# ---------------------------------------------------------------------------


def _through_executor(confirm: bool, **arguments):
    from app.agent.state import Task, TaskStatus
    from app.llm.base import ToolCall
    from tests.conftest import make_executor

    tool, _, backend, mouse = make_screen([node("Send"), node("Seven")])
    registry = ToolRegistry()
    registry.register(tool)
    executor, confirmer = make_executor(registry, CancelToken(), confirm=confirm)
    task = Task(goal="test")
    task.set_status(TaskStatus.PLANNING)
    result = executor.execute(ToolCall("c1", "screen", arguments), task)
    return result, confirmer, backend, task


def test_clicking_send_asks_first_and_does_nothing_when_declined():
    result, confirmer, backend, task = _through_executor(
        False, action="click", application="Calculator", target="Send")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED
    assert len(confirmer.requests) == 1 and confirmer.requests[0].summary == 'click "Send" in Calculator'
    assert confirmer.requests[0].risk == RiskLevel.SENSITIVE
    assert backend.activated == [] and not backend.walks


def test_clicking_send_runs_once_confirmed():
    result, confirmer, backend, _ = _through_executor(True, action="click", application="Calculator", target="Send")
    assert result.ok and len(confirmer.requests) == 1 and backend.activated[0].name == "Send"


def test_ordinary_clicks_and_reads_run_without_asking():
    for arguments in ({"action": "click", "application": "Calculator", "target": "Seven"},
                      {"action": "read", "application": "Calculator"},
                      {"action": "scroll", "application": "Calculator"}):
        result, confirmer, _, _ = _through_executor(False, **arguments)
        assert result.ok and confirmer.requests == [], arguments


def test_executor_rejects_bad_screen_arguments():
    result, confirmer, backend, _ = _through_executor(True, action="drag", application="Calculator")
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND and not backend.walks
    result, _, _, _ = _through_executor(True, action="click", target="Seven", force=True)
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND


# ---------------------------------------------------------------------------
# window
# ---------------------------------------------------------------------------


def make_window_tool(windows=None, **kwargs):
    desktop = FakeDesktop(windows or [CHROME, CHROME2, NOTEPAD, CALC], **kwargs)
    return WindowTool(finder=StubFinder(desktop=desktop)), desktop


def test_list_gives_titles_and_apps_and_marks_minimized():
    tool, desktop = make_window_tool()
    desktop.states[NOTEPAD.hwnd] = "minimized"
    result = run(tool, action="list")
    assert result.ok and result.untrusted
    assert "chrome: Inbox - Google Chrome" in result.data["windows"]
    assert "notepad: notes.txt - Notepad (minimized)" in result.data["windows"]
    assert result.message == "4 windows are open."


def test_focus_names_the_window_and_brings_it_forward():
    tool, desktop = make_window_tool()
    result = run(tool, action="focus", target="notepad")
    assert result.ok and desktop.fg == NOTEPAD.hwnd and '"notes.txt - Notepad"' in result.message


def test_focus_failure_does_not_invite_a_retry():
    tool, desktop = make_window_tool(foreground=CHROME.hwnd)
    desktop.focus_works = False
    result = run(tool, action="focus", target="notepad")
    assert not result.ok and no_retry_invitation(result.message)


def test_ambiguous_target_uses_the_front_most_match_and_says_so():
    tool, desktop = make_window_tool()
    result = run(tool, action="minimize", target="chrome")
    assert result.ok and desktop.states[CHROME.hwnd] == "minimized" and desktop.states[CHROME2.hwnd] == "normal"
    assert "2 windows matched; I used the most recent one." in result.message


def test_ambiguity_prefers_the_window_that_has_focus():
    tool, desktop = make_window_tool(foreground=CHROME2.hwnd)
    run(tool, action="maximize", target="chrome")
    assert desktop.states[CHROME2.hwnd] == "maximized" and desktop.states[CHROME.hwnd] == "normal"


def test_minimize_maximize_restore():
    tool, desktop = make_window_tool()
    assert run(tool, action="maximize", target="notepad").ok and desktop.states[NOTEPAD.hwnd] == "maximized"
    assert run(tool, action="restore", target="notepad").ok and desktop.states[NOTEPAD.hwnd] == "normal"
    again = run(tool, action="restore", target="notepad")
    assert again.ok and "already" in again.message
    assert run(tool, action="minimize", target="notepad").ok and desktop.states[NOTEPAD.hwnd] == "minimized"


def test_actions_without_a_target_use_the_front_window():
    tool, desktop = make_window_tool(foreground=NOTEPAD.hwnd)
    assert run(tool, action="minimize").ok and desktop.states[NOTEPAD.hwnd] == "minimized"


def test_unknown_target_is_reported_plainly():
    tool, desktop = make_window_tool()
    result = run(tool, action="minimize", target="photoshop")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND and no_retry_invitation(result.message)
    assert all(state == "normal" for state in desktop.states.values())


def test_close_posts_wm_close_and_waits_for_the_window_to_go():
    tool, desktop = make_window_tool()
    result = run(tool, action="close", target="notepad")
    assert result.ok and desktop.closed == [NOTEPAD.hwnd] and not desktop.exists(NOTEPAD.hwnd)
    assert result.message.startswith('Closed "notes.txt - Notepad".')


def test_close_reports_a_window_that_stays_open():
    tool, desktop = make_window_tool()
    tool.close_wait_s = 0.3
    desktop.close_removes = False
    result = run(tool, action="close", target="notepad")
    assert not result.ok and "may be asking to save changes" in result.message and no_retry_invitation(result.message)


def test_close_never_touches_the_window_jarvis_runs_in():
    host = W(60, "Visual Studio Code", "Code.exe", pid=4242)
    tool, desktop = make_window_tool([host, NOTEPAD])
    desktop.protected = {4242}
    result = run(tool, action="close", target="code")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED and desktop.closed == []


def test_close_skips_protected_matches_but_names_the_one_it_closed():
    host = W(60, "notes - Visual Studio Code", "Code.exe", pid=4242)
    tool, desktop = make_window_tool([host, NOTEPAD])
    desktop.protected = {4242}
    result = run(tool, action="close", target="notes")
    assert result.ok and desktop.closed == [NOTEPAD.hwnd]


def test_snap_left_and_right_use_half_of_the_monitor_work_area():
    tool, desktop = make_window_tool()
    assert run(tool, action="snap_left", target="notepad").message.startswith('Snapped "notes.txt - Notepad" to the left half')
    assert desktop.placed[-1] == (NOTEPAD.hwnd, 0, 0, 960, 1040)
    assert run(tool, action="snap_right", target="notepad").ok
    assert desktop.placed[-1] == (NOTEPAD.hwnd, 960, 0, 1920, 1040)


def test_snap_restores_a_maximized_window_first():
    tool, desktop = make_window_tool()
    desktop.states[NOTEPAD.hwnd] = "maximized"
    assert run(tool, action="snap_left", target="notepad").ok
    assert desktop.states[NOTEPAD.hwnd] == "normal"


def test_snap_on_a_second_monitor_uses_that_monitors_area():
    tool, desktop = make_window_tool()
    desktop.work = (1920, 0, 3840, 1040)
    run(tool, action="snap_right", target="notepad")
    assert desktop.placed[-1] == (NOTEPAD.hwnd, 2880, 0, 3840, 1040)


def test_snap_admits_when_the_window_will_not_shrink_that_far():
    tool, desktop = make_window_tool()
    desktop.min_width = 1200
    result = run(tool, action="snap_left", target="notepad")
    assert result.ok and result.data["exact"] is False and "wouldn't resize" in result.message


def test_show_desktop_minimizes_everything():
    tool, desktop = make_window_tool()
    result = run(tool, action="show_desktop")
    assert result.ok and desktop.shown_desktop and result.message == "Minimized all windows."
    assert all(state == "minimized" for state in desktop.states.values())


def test_show_desktop_reports_windows_that_stayed_up():
    tool, desktop = make_window_tool()
    tool.show_wait_s = 0.2
    desktop.show_desktop = lambda: desktop.states.update({CHROME.hwnd: "minimized"})
    result = run(tool, action="show_desktop")
    assert result.ok and result.data["still_showing"] == 3


def test_window_describe_names_the_window():
    tool, _ = make_window_tool()
    assert tool.describe(WindowArgs(action="close", target="notepad")) == 'close "notes.txt - Notepad"'
    assert tool.describe(WindowArgs(action="close", target="chrome")).endswith("(2 windows match)")
    assert tool.describe(WindowArgs(action="snap_left", target="notepad")).endswith("to the left half")
    assert tool.describe(WindowArgs(action="show_desktop")) == "minimize all windows"


# ---------------------------------------------------------------------------
# Finding windows (the real WindowFinder, with the process lookup faked)
# ---------------------------------------------------------------------------


class NoApps:
    def resolve(self, name):
        return None


@pytest.fixture
def pids(monkeypatch):
    table: dict[str, set[int]] = {}
    monkeypatch.setattr(dt, "app_pids", lambda target, name, strict: table.get(name.lower(), set()))
    return table


def test_finder_matches_an_app_by_process_front_most_first(pids):
    pids["chrome"] = {CHROME.pid, CHROME2.pid}
    finder = WindowFinder(NoApps(), FakeDesktop([CHROME2, NOTEPAD, CHROME]))
    assert [w.hwnd for w in finder.find("Chrome")] == [CHROME2.hwnd, CHROME.hwnd]


def test_finder_matches_a_store_app_frame_by_title(pids):
    frame = W(70, "WhatsApp", "ApplicationFrameHost.exe")
    finder = WindowFinder(NoApps(), FakeDesktop([NOTEPAD, frame]))
    assert [w.hwnd for w in finder.find("WhatsApp")] == [frame.hwnd]


def test_finder_falls_back_to_a_title_fragment(pids):
    finder = WindowFinder(NoApps(), FakeDesktop([CHROME, NOTEPAD]))
    assert [w.hwnd for w in finder.find("notes.txt")] == [NOTEPAD.hwnd]
    assert [w.hwnd for w in finder.find("INBOX")] == [CHROME.hwnd]


def test_finder_accepts_titles_that_are_not_valid_app_names(pids):
    mail = W(80, "Inbox: Mail (3)", "olk.exe")
    finder = WindowFinder(NoApps(), FakeDesktop([mail]))
    assert finder.find("Inbox: Mail") == [mail]
    assert finder.find("C:\\Windows") == []


def test_finder_returns_nothing_when_nothing_matches(pids):
    assert WindowFinder(NoApps(), FakeDesktop([CHROME])).find("spotify") == []
    assert WindowFinder(NoApps(), FakeDesktop([])).find("chrome") == []
    assert WindowFinder(NoApps(), FakeDesktop([CHROME])).find("  ") == []


# ---------------------------------------------------------------------------
# clipboard
# ---------------------------------------------------------------------------


class FakeClipboard:
    def __init__(self, text: str | None = None):
        self.text = text
        self.sets: list[str] = []
        self.drop_sets = False

    def get_text(self):
        return self.text

    def set_text(self, text):
        self.sets.append(text)
        if not self.drop_sets:
            self.text = text or None


def test_clipboard_get_returns_untrusted_text_with_unix_line_breaks():
    tool = ClipboardTool(backend=FakeClipboard("line one\r\nline two"))
    result = run(tool, action="get")
    assert result.ok and result.untrusted and result.data["text"] == "line one\nline two"
    assert result.message == "The clipboard holds 17 characters."


def test_clipboard_get_with_no_text():
    for contents in (None, ""):
        result = run(ClipboardTool(backend=FakeClipboard(contents)), action="get")
        assert result.ok and result.data["text"] == "" and result.message == "The clipboard has no text."


def test_clipboard_get_truncates_long_text():
    tool = ClipboardTool(backend=FakeClipboard("x" * 5000), max_read_chars=100)
    result = run(tool, action="get")
    assert len(result.data["text"]) == 100 and result.data["length"] == 5000 and result.data["truncated"]
    assert "Showing the first 100" in result.message


def test_clipboard_set_stores_windows_line_breaks_and_confirms():
    backend = FakeClipboard("old")
    result = run(ClipboardTool(backend=backend), action="set", text="a\nb")
    assert result.ok and backend.sets == ["a\r\nb"] and result.message == "Put 3 characters on the clipboard."


def test_clipboard_set_without_text_is_rejected():
    backend = FakeClipboard("keep me")
    result = run(ClipboardTool(backend=backend), action="set")
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND and backend.text == "keep me"


def test_clipboard_set_that_does_not_stick_is_reported():
    backend = FakeClipboard()
    backend.drop_sets = True
    result = run(ClipboardTool(backend=backend), action="set", text="hello")
    assert not result.ok and result.error_type is ErrorType.UNKNOWN_STATE and no_retry_invitation(result.message)


def test_clipboard_set_empty_text_clears_it():
    backend = FakeClipboard("something")
    result = run(ClipboardTool(backend=backend), action="set", text="")
    assert result.ok and result.message == "Cleared the clipboard." and backend.text is None


def test_clipboard_describe():
    tool = ClipboardTool(backend=FakeClipboard())
    assert tool.describe(ClipboardArgs(action="set", text="hello")) == "replace the clipboard with 5 characters of text"


def _stub_clipboard_module(monkeypatch, failures: int):
    """Make win32clipboard.OpenClipboard fail `failures` times, with nothing else touched."""
    import pywintypes
    import win32clipboard

    calls = {"open": 0, "closed": 0}

    def open_clipboard(*_):
        calls["open"] += 1
        if calls["open"] <= failures:
            raise pywintypes.error(5, "OpenClipboard", "Access is denied.")

    monkeypatch.setattr(win32clipboard, "OpenClipboard", open_clipboard)
    monkeypatch.setattr(win32clipboard, "CloseClipboard", lambda: calls.__setitem__("closed", calls["closed"] + 1))
    monkeypatch.setattr(win32clipboard, "IsClipboardFormatAvailable", lambda fmt: True)
    monkeypatch.setattr(win32clipboard, "GetClipboardData", lambda fmt: "locked then free")
    return calls


def test_clipboard_retries_while_another_app_holds_it(monkeypatch):
    calls = _stub_clipboard_module(monkeypatch, failures=3)
    assert Win32Clipboard(retries=6, delay_s=0.001).get_text() == "locked then free"
    assert calls == {"open": 4, "closed": 1}


def test_clipboard_gives_up_after_a_few_retries(monkeypatch):
    calls = _stub_clipboard_module(monkeypatch, failures=99)
    with pytest.raises(ToolError) as info:
        Win32Clipboard(retries=3, delay_s=0.001).get_text()
    assert calls["open"] == 3 and info.value.error_type is ErrorType.APPLICATION
    assert "try" not in str(info.value).lower()


# ---------------------------------------------------------------------------
# Live tests (opt-in: pytest -m desktop). Each acts only on a window this test created.
# ---------------------------------------------------------------------------


class OnlyWindow(DesktopOps):
    """The real desktop, but the tools can see only the one window the test created."""

    def __init__(self, hwnd: int):
        self.hwnd = hwnd

    def windows(self):
        return [w for w in super().windows() if w.hwnd == self.hwnd]


class _Probe:
    """Identity check for a window the test created, run before every action."""

    def __init__(self, hwnd: int, title_part: str, processes: set[str]):
        self.hwnd, self.title_part, self.processes = hwnd, title_part.lower(), {p.lower() for p in processes}

    def check(self) -> win.WindowInfo:
        window = next((w for w in win.app_windows() if w.hwnd == self.hwnd), None)
        assert window is not None, "the test's window has gone - stopping"
        assert self.title_part in window.title.lower(), f"window {self.hwnd} is no longer the test window - stopping"
        assert window.process_name.lower() in self.processes, "the test window belongs to another process - stopping"
        return window

    def close(self) -> None:
        """Close the test window, and only that window."""
        window = next((w for w in win.app_windows() if w.hwnd == self.hwnd), None)
        if window and self.title_part in window.title.lower() and window.process_name.lower() in self.processes:
            win.post_close(self.hwnd)


def _wait_for_new_window(before: set[int], wanted, timeout_s: float = 20.0) -> win.WindowInfo | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for window in win.app_windows():
            if window.hwnd not in before and wanted(window):
                return window
        time.sleep(0.3)
    return None


def _ctx(seconds: float = 40) -> ToolContext:
    return ToolContext(cancel=CancelToken(), timeout_s=seconds)


def _line_value(screen: str, prefix: str) -> str | None:
    return next((line for line in screen.split("\n") if line.startswith(prefix)), None)


@pytest.mark.desktop
def test_live_calculator_read_click_scroll_snap_and_close():
    """Opens its own Calculator window and drives it through all three screen actions and the
    window tool. Skips if Windows reuses an existing Calculator window instead of making one."""
    # calc.exe is only a stub: without the Store app it opens the Microsoft Store. Start the
    # real app by its app id, and only if it's installed.
    installed = [app_id for name, app_id in win.installed_apps() if name == "Calculator"]
    if not installed:
        pytest.skip("Calculator isn't installed (calc.exe would open the Microsoft Store instead)")
    before = {w.hwnd for w in win.app_windows()}
    os.startfile("shell:AppsFolder\\" + installed[0])
    created = _wait_for_new_window(before, lambda w: w.title == "Calculator")
    if created is None:
        pytest.skip("no new Calculator window appeared; not touching any existing one")
    probe = _Probe(created.hwnd, "calculator", {"ApplicationFrameHost.exe", "CalculatorApp.exe"})
    desktop = OnlyWindow(created.hwnd)
    from app.tools.applications import AppResolver

    resolver = AppResolver({}, start_menu_dirs=[], use_system_lookup=False, installed_apps=lambda: [])
    finder = WindowFinder(resolver, desktop)
    screen = ScreenTool(finder=finder)
    physical = ScreenTool(finder=finder, prefer_patterns=False)
    windows = WindowTool(finder=finder)
    ctx = _ctx()
    try:
        time.sleep(1.5)  # let the app finish drawing

        probe.check()
        with ThreadPoolExecutor(max_workers=1) as pool:  # tools run on a worker thread: COM must work there
            read = pool.submit(screen.execute, ScreenArgs(action="read", application="Calculator"), ctx).result()
        print(read.message)
        print(read.data.get("screen"))
        assert read.ok and read.untrusted, read.message
        listing = read.data["screen"]
        assert listing.startswith("Window: Calculator")
        assert "[button] Seven" in listing and "[button] Plus" in listing and "[button] Equals" in listing
        assert _line_value(listing, "[text] Display is") is not None

        def click(tool, name):
            probe.check()
            result = tool.execute(ScreenArgs(action="click", application="Calculator", target=name), ctx)
            print(result.message)
            assert result.ok, result.message
            return result

        def display() -> str:
            probe.check()
            result = screen.execute(ScreenArgs(action="read", application="Calculator"), ctx)
            return _line_value(result.data["screen"], "[text] Display is") or ""

        click(screen, "Clear")
        for name in ("Seven", "Plus", "Eight", "Equals"):
            click(screen, name)
        time.sleep(0.4)
        assert display() == "[text] Display is 15", display()

        # The physical-click path, on the same window.
        click(physical, "Clear")
        result = click(physical, "Nine")
        assert result.data["method"] == "clicked"
        time.sleep(0.4)
        assert display() == "[text] Display is 9", display()

        # A name that isn't there fails with names that are, and touches nothing.
        probe.check()
        missing = screen.execute(ScreenArgs(action="click", application="Calculator", target="Sevn"), ctx)
        print(missing.message)
        assert not missing.ok and missing.error_type is ErrorType.NOT_FOUND and "Seven" in missing.message
        assert display() == "[text] Display is 9"

        probe.check()
        scrolled = screen.execute(ScreenArgs(action="scroll", application="Calculator", direction="down"), ctx)
        assert scrolled.ok, scrolled.message

        # Window tool on the same window: snap, maximize, restore, minimize, focus.
        for action in ("snap_left", "snap_right"):
            probe.check()
            snapped = windows.execute(WindowArgs(action=action, target="Calculator"), ctx)
            print(snapped.message)
            assert snapped.ok, snapped.message
            time.sleep(0.4)
            with dt._dpi_aware():
                left, top, right, bottom = desktop.work_area(created.hwnd)
                frame = desktop.frame(created.hwnd)
            middle = (left + right) // 2
            if "wouldn't resize" not in snapped.message:
                assert abs(frame[0] - (left if action == "snap_left" else middle)) <= 8, frame
                assert abs(frame[2] - (middle if action == "snap_left" else right)) <= 8, frame
            else:  # Calculator has a minimum width; it must still sit on the requested side
                centre = (frame[0] + frame[2]) // 2
                assert (centre < middle) == (action == "snap_left"), frame

        for action, expected in (("maximize", "maximized"), ("restore", "normal"), ("minimize", "minimized")):
            probe.check()
            result = windows.execute(WindowArgs(action=action, target="Calculator"), ctx)
            assert result.ok, result.message
            assert desktop.state(created.hwnd) == expected
        probe.check()
        assert windows.execute(WindowArgs(action="focus", target="Calculator"), ctx).ok

        probe.check()
        listed = windows.execute(WindowArgs(action="list"), ctx)
        assert listed.ok and any(line.endswith("Calculator") or "Calculator" in line for line in listed.data["windows"])

        probe.check()
        closed = windows.execute(WindowArgs(action="close", target="Calculator"), ctx)
        print(closed.message)
        assert closed.ok, closed.message
    finally:
        probe.close()


_FORM_SCRIPT = r"""
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$global:n = 0
$f = New-Object System.Windows.Forms.Form
$f.Text = 'JarvisUiaTest TOKEN'
$f.Width = 560; $f.Height = 520; $f.StartPosition = 'Manual'; $f.Location = New-Object System.Drawing.Point(120, 80)
function Add-Label($text, $left, $top) {
    $l = New-Object System.Windows.Forms.Label
    $l.Text = $text; $l.Left = $left; $l.Top = $top; $l.Width = 220
    $f.Controls.Add($l); return $l
}
function Add-Button($text, $left, $top) {
    $b = New-Object System.Windows.Forms.Button
    $b.Text = $text; $b.Left = $left; $b.Top = $top; $b.Width = 120
    $f.Controls.Add($b); return $b
}
$count = Add-Label 'Count 0' 10 10
$add = Add-Button 'Add one' 10 40
$add.Add_Click({ $global:n++; $count.Text = "Count $global:n" })
$remember = New-Object System.Windows.Forms.CheckBox
$remember.Text = 'Remember me'; $remember.Left = 10; $remember.Top = 80; $remember.Width = 200
$f.Controls.Add($remember)
$state = Add-Label 'Remember off' 240 82
$remember.Add_CheckedChanged({ if ($remember.Checked) { $state.Text = 'Remember on' } else { $state.Text = 'Remember off' } })
$name = New-Object System.Windows.Forms.TextBox
$name.AccessibleName = 'Name box'; $name.Left = 10; $name.Top = 120; $name.Width = 200
$f.Controls.Add($name)
$list = New-Object System.Windows.Forms.ListBox
$list.AccessibleName = 'Rows'; $list.Left = 10; $list.Top = 160; $list.Width = 200; $list.Height = 150
1..100 | ForEach-Object { [void]$list.Items.Add("Row $_") }
$f.Controls.Add($list)
$top = Add-Label 'Top 0' 240 160
$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 150
$timer.Add_Tick({ $top.Text = "Top $($list.TopIndex)" })
$timer.Start()
$picked = Add-Label 'Picked none' 240 340
$twinA = Add-Button 'Twin' 10 330
$twinA.Add_Click({ $picked.Text = 'Picked A' })
$twinB = Add-Button 'Twin' 10 365
$twinB.Add_Click({ $picked.Text = 'Picked B' })
[void]$f.ShowDialog()
"""


@pytest.mark.desktop
def test_live_winforms_window_read_click_scroll_snap_and_close():
    """A Win32 (WinForms) window built by this test, with a unique title: every screen action
    and every window action is checked against what the window itself shows."""
    import base64

    token = uuid.uuid4().hex[:8]
    script = _FORM_SCRIPT.replace("TOKEN", token)
    before = {w.hwnd for w in win.app_windows()}
    process = subprocess.Popen(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand",
         base64.b64encode(script.encode("utf-16-le")).decode("ascii")],
        creationflags=0x08000000)  # CREATE_NO_WINDOW
    created = None
    try:
        created = _wait_for_new_window(before, lambda w: token in w.title)
        if created is None:
            pytest.skip("the test window didn't appear")
        probe = _Probe(created.hwnd, token, {"powershell.exe"})
        desktop = OnlyWindow(created.hwnd)
        from app.tools.applications import AppResolver

        finder = WindowFinder(AppResolver({}, start_menu_dirs=[], use_system_lookup=False, installed_apps=lambda: []),
                              desktop)
        screen = ScreenTool(finder=finder)
        physical = ScreenTool(finder=finder, prefer_patterns=False)
        windows = WindowTool(finder=finder)
        ctx = _ctx()
        app = token  # the window is found by its unique title text
        time.sleep(1.0)

        def read(tool=screen) -> str:
            probe.check()
            result = tool.execute(ScreenArgs(action="read", application=app), ctx)
            assert result.ok and result.untrusted, result.message
            return result.data["screen"]

        def click(name, tool=screen):
            probe.check()
            result = tool.execute(ScreenArgs(action="click", application=app, target=name), ctx)
            print(result.message)
            if not result.ok:
                front = win.foreground_window()
                print("in front now:", front and (front.process_name, front.class_name))
            assert result.ok, result.message
            time.sleep(0.4)
            return result

        # read, on a worker thread (tools run on one: COM must be initialised there)
        probe.check()
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(screen.execute, ScreenArgs(action="read", application=app), ctx).result()
        print(first.data.get("screen"))
        assert first.ok and first.untrusted, first.message
        listing = first.data["screen"]
        assert listing.startswith(f"Window: JarvisUiaTest {token}")
        for line in ("[button] Add one", "[checkbox] Remember me", "[edit] Name box", "[list item] Row 1",
                     "[text] Count 0", "[text] Top 0", "[button] Twin"):
            assert line in listing, f"{line!r} missing from:\n{listing}"
        assert listing.count("[button] Twin") == 1  # duplicates are listed once

        # click through a UI Automation pattern, then through a physical mouse click
        for _ in range(2):
            assert click("add one").data["method"] == "invoked"
        assert "[text] Count 2" in read()
        assert click("Add one", physical).data["method"] == "clicked"
        assert "[text] Count 3" in read()

        # a check box toggles, an edit takes focus (and is marked focused)
        assert click("Remember me").data["method"] in ("invoked", "toggled")  # the app decides which it offers
        assert "[text] Remember on" in read()
        click("Name box")
        assert "[edit] Name box (focused)" in read()

        # two equal matches: says so and picks the first
        twin = click("Twin")
        assert "2 elements matched equally; I picked the first." in twin.message
        assert "[text] Picked A" in read()

        # not found: names that are there, nothing clicked
        probe.check()
        missing = screen.execute(ScreenArgs(action="click", application=app, target="Ad onee"), ctx)
        print(missing.message)
        assert not missing.ok and "Add one" in missing.message
        assert "[text] Count 3" in read()

        # scrolling the list moves it (the window shows its own top row)
        probe.check()
        scrolled = screen.execute(ScreenArgs(action="scroll", application=app, direction="down"), ctx)
        print(scrolled.message, scrolled.data)
        assert scrolled.ok, scrolled.message
        time.sleep(0.5)
        top_line = _line_value(read(), "[text] Top ")
        assert top_line and top_line != "[text] Top 0", top_line

        # window tool
        for action in ("snap_left", "snap_right"):
            probe.check()
            snapped = windows.execute(WindowArgs(action=action, target=token), ctx)
            print(snapped.message)
            assert snapped.ok, snapped.message
            time.sleep(0.4)
            with dt._dpi_aware():  # measure in the same physical-pixel units the tool works in
                left, _, right, _ = desktop.work_area(created.hwnd)
                frame = desktop.frame(created.hwnd)
            middle = (left + right) // 2
            assert abs(frame[0] - (left if action == "snap_left" else middle)) <= 8, frame
            assert abs(frame[2] - (middle if action == "snap_left" else right)) <= 8, frame
        for action, expected in (("maximize", "maximized"), ("restore", "normal"), ("minimize", "minimized")):
            probe.check()
            assert windows.execute(WindowArgs(action=action, target=token), ctx).ok
            assert desktop.state(created.hwnd) == expected
        probe.check()
        assert windows.execute(WindowArgs(action="focus", target=token), ctx).ok
        assert desktop.foreground().hwnd == created.hwnd and desktop.state(created.hwnd) == "normal"

        probe.check()
        closed = windows.execute(WindowArgs(action="close", target=token), ctx)
        print(closed.message)
        if not closed.ok:
            print("diagnostics: exists", desktop.exists(created.hwnd), "state", desktop.state(created.hwnd),
                  "responsive", desktop.responsive(created.hwnd), "foreground is ours",
                  bool(desktop.foreground() and desktop.foreground().hwnd == created.hwnd))
        assert closed.ok, closed.message
        assert not any(w.hwnd == created.hwnd for w in win.app_windows())
    finally:
        if created is not None:
            _Probe(created.hwnd, token, {"powershell.exe"}).close()
        for _ in range(20):
            if process.poll() is not None:
                break
            time.sleep(0.25)
        if process.poll() is None:
            process.terminate()  # the helper process this test started


def _chrome_exe() -> str | None:
    import winreg

    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            with winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\chrome.exe") as key:
                path = winreg.QueryValueEx(key, "")[0]
                if os.path.isfile(path):
                    return path
        except OSError:
            continue
    return shutil.which("chrome")


@pytest.mark.desktop
def test_live_chrome_page_is_readable_and_clickable():
    """Chromium exposes its page through UI Automation. Opens a new Chrome window showing a page
    this test wrote (with a unique title), reads it, clicks its button, then closes that window.
    Skipped unless Chrome is already running, so no session restore can open the user's tabs."""
    exe = _chrome_exe()
    if not exe or not win.pids_by_name(["chrome.exe"]):
        pytest.skip("Chrome isn't installed or isn't running")
    token = uuid.uuid4().hex[:8]
    page = (f"<title>JarvisUiaTest {token}</title><h1>Counter page</h1>"
            "<button onclick=\"var c=document.getElementById('c');c.textContent='Count '+(1+parseInt(c.dataset.n));"
            "c.dataset.n=1+parseInt(c.dataset.n)\">Add one</button>"
            "<p id=c data-n=0>Count 0</p><a href='#x'>Plain link</a><input aria-label='Name box'>"
            "<div style='height:3000px'>tall</div><p>Bottom marker</p>")
    before = {w.hwnd for w in win.app_windows()}
    subprocess.Popen([exe, "--new-window", "data:text/html," + quote(page)])
    created = _wait_for_new_window(before, lambda w: token in w.title and w.process_name.lower() == "chrome.exe")
    if created is None:
        pytest.skip("Chrome didn't open the test page window")
    probe = _Probe(created.hwnd, token, {"chrome.exe"})
    from app.tools.applications import AppResolver

    finder = WindowFinder(AppResolver({}, start_menu_dirs=[], use_system_lookup=False, installed_apps=lambda: []),
                          OnlyWindow(created.hwnd))
    screen = ScreenTool(finder=finder)
    ctx = _ctx()
    try:
        time.sleep(2.0)
        probe.check()
        listing = ""
        for _ in range(5):  # Chromium builds its accessibility tree after the first UI Automation request
            read = screen.execute(ScreenArgs(action="read", application=token), ctx)
            listing = read.data.get("screen", "")
            if "Add one" in listing:
                break
            time.sleep(1.0)
            probe.check()
        print(listing)
        assert "[button] Add one" in listing and "[link] Plain link" in listing, listing
        assert "[text] Counter page" in listing or "Counter page" in listing, listing

        probe.check()
        result = screen.execute(ScreenArgs(action="click", application=token, target="Add one"), ctx)
        print(result.message)
        assert result.ok, result.message
        time.sleep(0.6)
        probe.check()
        after = screen.execute(ScreenArgs(action="read", application=token), ctx).data["screen"]
        assert "Count 1" in after, after

        probe.check()
        assert screen.execute(ScreenArgs(action="scroll", application=token, direction="down"), ctx).ok
    finally:
        probe.close()


@pytest.mark.desktop
def test_live_clipboard_round_trip_restores_what_was_there():
    import win32clipboard

    backend = Win32Clipboard()
    original = backend.get_text()
    if original is None:
        win32clipboard.OpenClipboard()
        try:
            has_other_content = win32clipboard.CountClipboardFormats() > 0
        finally:
            win32clipboard.CloseClipboard()
        if has_other_content:
            pytest.skip("the clipboard holds something other than text, which can't be restored")
    tool = ClipboardTool(backend=backend)
    ctx = _ctx()
    token = f"jarvis clipboard test {uuid.uuid4().hex}\nsecond line café ✓"
    try:
        assert tool.execute(ClipboardArgs(action="set", text=token), ctx).ok
        got = tool.execute(ClipboardArgs(action="get"), ctx)
        assert got.ok and got.untrusted and got.data["text"] == token
    finally:
        backend.set_text(original or "")
