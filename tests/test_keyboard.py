"""Keyboard tools on a simulated desktop: key parsing, risk levels, focus checks, typing."""

import pytest

from app.agent.cancellation import CancelToken
from app.config.settings import AppEntry, KeyboardToolSettings
from app.errors import ErrorType, ToolError
from app.security.risk import RiskLevel
from app.tools import keyboard
from app.tools import windows as win
from app.tools.applications import AppResolver
from app.tools.base import ToolContext
from app.tools.keyboard import (
    KeyCombo,
    PressKeysArgs,
    PressKeysTool,
    TypeTextArgs,
    TypeTextTool,
    clean_text,
    parse_keys,
)

VK_NAMES = {0x10: "SHIFT", 0x11: "CTRL", 0x12: "ALT", 0x0D: "ENTER", 0x28: "DOWN", 0x2E: "DELETE"}


def decode(events):
    """Key-down events as a readable string: 'Hi<SHIFT><ENTER>'."""
    out, pending_surrogate = [], None
    for event in events:
        if event.ki.dwFlags & 0x0002:  # key up
            continue
        if event.ki.dwFlags & 0x0004:  # unicode
            unit = event.ki.wScan
            if 0xD800 <= unit <= 0xDBFF:
                pending_surrogate = unit
                continue
            if pending_surrogate is not None:
                out.append(bytes([pending_surrogate & 0xFF, pending_surrogate >> 8, unit & 0xFF, unit >> 8])
                           .decode("utf-16-le"))
                pending_surrogate = None
            else:
                out.append(chr(unit))
        else:
            vk = event.ki.wVk
            out.append(f"<{VK_NAMES.get(vk, chr(vk) if 0x30 <= vk <= 0x5A else hex(vk))}>")
    return "".join(out)


# -- parsing ---------------------------------------------------------------------

@pytest.mark.parametrize("spec, expected", [
    ("ctrl+s", KeyCombo(("ctrl",), "s")),
    ("Ctrl + Shift + T", KeyCombo(("ctrl", "shift"), "t")),
    ("shift+ctrl+t", KeyCombo(("ctrl", "shift"), "t")),
    ("enter", KeyCombo((), "enter")),
    ("Return", KeyCombo((), "enter")),
    ("page down", KeyCombo((), "pagedown")),
    ("F5", KeyCombo((), "f5")),
    ("control+a", KeyCombo(("ctrl",), "a")),
])
def test_parse_keys(spec, expected):
    assert parse_keys(spec) == expected


@pytest.mark.parametrize("spec", ["win+r", "windows+d", "alt+f4", "alt+tab", "ctrl+alt+delete", "ctrl+shift+esc",
                                  "shift", "ctrl+", "hyper+x", "ctrl+enterr", ""])
def test_parse_keys_rejects(spec):
    with pytest.raises(ToolError):
        parse_keys(spec)


def test_combo_label_and_vks():
    combo = parse_keys("ctrl+shift+t")
    assert combo.label == "Ctrl+Shift+T" and combo.vks == [0x11, 0x10, ord("T")]
    assert decode(win.combo_events(combo.vks)) == "<CTRL><SHIFT><T>"


def test_text_events_unicode_newlines_and_emoji():
    assert decode(win.text_events("Hi\nyou 😀é")) == "Hi<SHIFT><ENTER>you 😀é"


def test_clean_text():
    assert clean_text("a\r\nb\rc\td\x08e\x1b") == "a\nb\nc    de"


# -- simulated desktop -------------------------------------------------------------

class FakeDesktop:
    def __init__(self, monkeypatch):
        self.processes = {1: "jarvis.exe"}
        self.windows: list[win.WindowInfo] = []
        self.foreground = win.WindowInfo(1, 1, "Jarvis", "ConsoleWindowClass", "jarvis.exe")
        self.allow_focus = True
        self.sent = []
        self.lose_focus_after = None  # number of send_input calls before focus moves away
        self.modifier_held = False
        self.responsive = True
        self.app_age_s = 100.0
        self.startup_waits = []
        monkeypatch.setattr(win, "running_processes", lambda: dict(self.processes))
        monkeypatch.setattr(win, "windows_for", self._windows_for)
        monkeypatch.setattr(win, "foreground_window", lambda: self.foreground)
        monkeypatch.setattr(win, "foreground_hwnd", lambda: self.foreground.hwnd)
        monkeypatch.setattr(win, "wait_until_responsive", lambda hwnd, timeout_ms=2000: self.responsive)
        monkeypatch.setattr(win, "process_age_s", lambda pid: self.app_age_s)
        monkeypatch.setattr(win, "wait_for_startup", lambda pid, timeout_ms=5000: self.startup_waits.append(pid))
        monkeypatch.setattr(win, "focus_window", self._focus)
        monkeypatch.setattr(win, "send_input", self._send)
        monkeypatch.setattr(win, "modifiers_down", lambda: self.modifier_held)
        monkeypatch.setattr(win, "protected_pids", lambda: {1})

    def add(self, pid, process, title, class_name="Notepad"):
        self.processes[pid] = process
        window = win.WindowInfo(pid * 10, pid, title, class_name, process)
        self.windows.append(window)
        return window

    def _windows_for(self, pids, frame_title=None):
        return [w for w in self.windows if w.pid in pids]

    def _focus(self, hwnd):
        if self.allow_focus:
            self.foreground = next(w for w in self.windows if w.hwnd == hwnd)
        return self.allow_focus

    def _send(self, events):
        assert self.foreground.hwnd != 999, "input sent to the wrong window"
        self.sent.append(list(events))
        if self.lose_focus_after is not None and len(self.sent) >= self.lose_focus_after:
            self.foreground = win.WindowInfo(999, 999, "Something else", "X", "other.exe")  # the user clicked away
        return True

    @property
    def typed(self):
        return decode([e for batch in self.sent for e in batch])


@pytest.fixture
def desktop(monkeypatch):
    for name in ("_FOCUS_SETTLE_S", "_CHAR_DELAY_S", "_STARTUP_SETTLE_S"):
        monkeypatch.setattr(keyboard, name, 0)
    return FakeDesktop(monkeypatch)


def make_resolver(with_explorer=True):
    catalog = {
        "notepad": AppEntry(processes=["notepad.exe"]),
        "vscode": AppEntry(display_name="VS Code", aliases=["vs code"], processes=["Code.exe"]),
        "windows terminal": AppEntry(processes=["WindowsTerminal.exe"]),
        "git shell": AppEntry(processes=["mintty.exe"]),
        "build tool": AppEntry(processes=["buildtool.exe"]),
    }
    if with_explorer:
        catalog["file explorer"] = AppEntry(aliases=["explorer"], processes=["explorer.exe"])
    return AppResolver(catalog, start_menu_dirs=[], use_system_lookup=False,
                       installed_apps=lambda: [("WhatsApp", "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App")])


@pytest.fixture
def tools():
    resolver, settings = make_resolver(), KeyboardToolSettings(max_text_length=100)
    return TypeTextTool(resolver, settings), PressKeysTool(resolver, settings)


@pytest.fixture
def ctx():
    return ToolContext(cancel=CancelToken(), timeout_s=10)


# -- risk ------------------------------------------------------------------------------

@pytest.mark.parametrize("app, press_enter, expected", [
    ("Notepad", False, RiskLevel.LOW),
    ("Notepad", True, RiskLevel.SENSITIVE),          # sends / submits
    ("WhatsApp", True, RiskLevel.SENSITIVE),
    ("VS Code", False, RiskLevel.SENSITIVE),         # has a built-in terminal
    ("Windows Terminal", False, RiskLevel.RESTRICTED),
    ("command prompt", False, RiskLevel.RESTRICTED),
    ("PowerShell", False, RiskLevel.RESTRICTED),
    ("git shell", False, RiskLevel.RESTRICTED),      # blocked by process name (mintty.exe)
    ("KeePass", False, RiskLevel.RESTRICTED),
])
def test_type_text_risk(tools, app, press_enter, expected):
    assert tools[0].assess_risk(TypeTextArgs(application=app, text="hi", press_enter=press_enter)) is expected


@pytest.mark.parametrize("app, keys, expected", [
    ("Notepad", "ctrl+s", RiskLevel.LOW),
    ("Notepad", "enter", RiskLevel.SENSITIVE),
    ("WhatsApp", "ctrl+enter", RiskLevel.SENSITIVE),
    ("Notepad", "delete", RiskLevel.LOW),            # deletes text, not files
    ("File Explorer", "delete", RiskLevel.DESTRUCTIVE),
    ("File Explorer", "shift+delete", RiskLevel.DESTRUCTIVE),
    ("File Explorer", "ctrl+d", RiskLevel.DESTRUCTIVE),
    ("Windows Terminal", "enter", RiskLevel.RESTRICTED),
])
def test_press_keys_risk(tools, app, keys, expected):
    assert tools[1].assess_risk(PressKeysArgs(application=app, keys=keys)) is expected


def test_confirmation_wording(tools):
    long = "I'm running about ten minutes late, sorry! Start without me and I'll catch up soon."
    assert tools[0].describe(TypeTextArgs(application="WhatsApp", text=long, press_enter=True)) == (
        'type "I\'m running about ten minutes late, sorry! Start without me…" into WhatsApp and press Enter to send it')
    assert tools[1].describe(PressKeysArgs(application="Notepad", keys="ctrl+s", times=2)) == "press Ctrl+S 2 times in Notepad"


# -- typing ----------------------------------------------------------------------------

def test_types_into_the_named_app_after_focusing_it(desktop, tools, ctx):
    notepad = desktop.add(5, "notepad.exe", "Untitled - Notepad")
    result = tools[0].execute(TypeTextArgs(application="notepad", text="Dear team,\nthe build is green."), ctx)
    # The window title is reported: it shows which document the text went into.
    assert result.ok and result.message == 'Typed 30 characters into Notepad (window "Untitled - Notepad").'
    assert desktop.foreground == notepad
    assert desktop.typed == "Dear team,<SHIFT><ENTER>the build is green."
    assert len(desktop.sent) == 30  # one character at a time, each after a responsiveness check


# -- the browser: whichever one is open, and only a page that has loaded ----------------------------------------
# In real use the model typed into application="Browser" ("isn't open"), into Chrome's "Privacy error" page, and into
# a tab that was still "Untitled", where the text was lost but "Typed 117 characters" was reported.

def chrome_window(desktop, monkeypatch, title, wait_s=2.0):
    monkeypatch.setattr(win, "app_windows", lambda: list(desktop.windows))
    monkeypatch.setattr(keyboard, "_PAGE_LOAD_WAIT_S", wait_s)
    return desktop.add(7, "chrome.exe", title, class_name="Chrome_WidgetWin_1")


def test_the_browser_means_whichever_browser_is_open(desktop, tools, ctx, monkeypatch):
    chrome = chrome_window(desktop, monkeypatch, "ChatGPT - Google Chrome")
    result = tools[0].execute(TypeTextArgs(application="the browser", text="hi"), ctx)
    assert result.ok and result.message == 'Typed 2 characters into Chrome (window "ChatGPT - Google Chrome").'
    assert desktop.foreground == chrome and desktop.typed == "hi"


def test_nothing_is_typed_into_a_browser_error_page(desktop, tools, ctx, monkeypatch):
    chrome_window(desktop, monkeypatch, "Privacy error - Google Chrome")
    result = tools[0].execute(TypeTextArgs(application="Chrome", text="tell me about myself"), ctx)
    assert not result.ok and "error page ('Privacy error')" in result.message and desktop.sent == []


def test_typing_waits_for_the_page_to_load(desktop, tools, ctx, monkeypatch):
    chrome = chrome_window(desktop, monkeypatch, "Untitled - Google Chrome")
    loaded = win.WindowInfo(chrome.hwnd, chrome.pid, "ChatGPT - Google Chrome", chrome.class_name, chrome.process_name)
    calls = []

    def foreground():
        calls.append(1)
        if len(calls) > 2 and desktop.foreground.hwnd == chrome.hwnd:
            desktop.foreground = loaded                     # the page's title arrives
        return desktop.foreground

    monkeypatch.setattr(win, "foreground_window", foreground)
    result = tools[0].execute(TypeTextArgs(application="Chrome", text="hi"), ctx)
    assert result.ok and result.message == 'Typed 2 characters into Chrome (window "ChatGPT - Google Chrome").'


def test_a_page_that_never_loads_gets_nothing(desktop, tools, ctx, monkeypatch):
    chrome_window(desktop, monkeypatch, "Untitled - Google Chrome", wait_s=0.3)
    result = tools[0].execute(TypeTextArgs(application="Chrome", text="hi"), ctx)
    assert not result.ok and "still hasn't loaded" in result.message and desktop.sent == []


def test_the_browser_tools_own_typing_skips_the_page_check(desktop, ctx, monkeypatch):
    """The browser tool types into its address bar, which is fine on an error page."""
    chrome_window(desktop, monkeypatch, "Privacy error - Google Chrome")
    typer = TypeTextTool(make_resolver(), KeyboardToolSettings(max_text_length=100), check_pages=False)
    assert typer.execute(TypeTextArgs(application="Chrome", text="example.com"), ctx).ok


def test_press_enter_sends_after_typing(desktop, tools, ctx):
    desktop.add(5, "notepad.exe", "Untitled - Notepad")
    result = tools[0].execute(TypeTextArgs(application="notepad", text="hello", press_enter=True), ctx)
    assert result.ok and result.data["pressed_enter"] and desktop.typed == "hello<ENTER>"


def test_nothing_typed_when_focus_is_refused(desktop, tools, ctx):
    desktop.add(5, "notepad.exe", "Untitled - Notepad")
    desktop.allow_focus = False
    result = tools[0].execute(TypeTextArgs(application="notepad", text="hello"), ctx)
    assert not result.ok and result.error_type is ErrorType.APPLICATION and desktop.sent == []


def test_typing_stops_when_focus_moves(desktop, tools, ctx):
    desktop.add(5, "notepad.exe", "Untitled - Notepad")
    desktop.lose_focus_after = 20  # the user clicks elsewhere after 20 characters
    text = "x" * 45
    result = tools[0].execute(TypeTextArgs(application="notepad", text=text, press_enter=True), ctx)
    assert not result.ok and "Stopped after typing 20 of 45 characters" in result.message
    assert desktop.typed == "x" * 20  # nothing went to the other window, and no Enter


def test_nothing_typed_into_an_unresponsive_app(desktop, tools, ctx):
    desktop.add(5, "notepad.exe", "Untitled - Notepad")
    desktop.responsive = False
    result = tools[0].execute(TypeTextArgs(application="notepad", text="hello"), ctx)
    assert not result.ok and "isn't responding" in result.message and desktop.sent == []


def test_waits_for_a_just_launched_app_to_finish_loading(desktop, tools, ctx):
    desktop.add(5, "notepad.exe", "Untitled - Notepad")
    desktop.app_age_s = 1.5
    assert tools[0].execute(TypeTextArgs(application="notepad", text="hi"), ctx).ok
    assert desktop.startup_waits == [5]


def test_app_must_be_open(desktop, tools, ctx):
    result = tools[0].execute(TypeTextArgs(application="notepad", text="hi"), ctx)
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND and "Open it first" in result.message


def test_console_window_is_refused_even_under_another_name(desktop, tools, ctx):
    desktop.add(6, "buildtool.exe", "Build Tool", class_name="ConsoleWindowClass")
    result = tools[0].execute(TypeTextArgs(application="build tool", text="rm -rf /"), ctx)
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED and desktop.sent == []


def test_blocked_app_is_refused_at_execution_too(desktop, tools, ctx):
    desktop.add(7, "WindowsTerminal.exe", "PowerShell", class_name="CASCADIA_HOSTING_WINDOW_CLASS")
    result = tools[0].execute(TypeTextArgs(application="windows terminal", text="dir"), ctx)
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED and desktop.sent == []


def test_never_types_into_its_own_window(desktop, tools, ctx):
    desktop.processes[1] = "notepad.exe"  # pretend Jarvis runs inside a Notepad process
    desktop.windows.append(win.WindowInfo(10, 1, "Untitled - Notepad", "Notepad", "notepad.exe"))
    result = tools[0].execute(TypeTextArgs(application="notepad", text="hi"), ctx)
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED


def test_waits_for_held_modifier_keys(desktop, tools, ctx):
    desktop.add(5, "notepad.exe", "Untitled - Notepad")
    desktop.modifier_held = True  # Ctrl held: "s" would become Ctrl+S
    result = tools[0].execute(TypeTextArgs(application="notepad", text="save"), ctx)
    assert not result.ok and "being held down" in result.message and desktop.sent == []


def test_text_length_limit(desktop, tools, ctx):
    desktop.add(5, "notepad.exe", "Untitled - Notepad")
    result = tools[0].execute(TypeTextArgs(application="notepad", text="x" * 101), ctx)
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND and desktop.sent == []


# -- keys ------------------------------------------------------------------------------

def test_press_keys_repeats(desktop, tools, ctx):
    desktop.add(5, "notepad.exe", "Untitled - Notepad")
    result = tools[1].execute(PressKeysArgs(application="notepad", keys="down", times=3), ctx)
    assert result.ok and result.message == "Pressed Down 3 times in Notepad." and desktop.typed == "<DOWN>" * 3


def test_delete_in_explorer_under_another_name_is_refused(desktop, ctx):
    tool = PressKeysTool(make_resolver(with_explorer=False), KeyboardToolSettings())
    desktop.add(8, "explorer.exe", "Downloads", class_name="CabinetWClass")
    args = PressKeysArgs(application="explorer", keys="delete")
    assert tool.assess_risk(args) is RiskLevel.LOW  # the name alone didn't reveal File Explorer...
    result = tool.execute(args, ctx)                 # ...so execution refuses instead
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED and desktop.sent == []
