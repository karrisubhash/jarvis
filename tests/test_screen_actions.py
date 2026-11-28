"""The screen tool's "use any app" actions (type, select, toggle, menu, wait, look), the clipboard's
selection and paste, and the keyboard typer they share. All with fakes: nothing here touches the real
desktop, keyboard, clipboard or network."""

from __future__ import annotations

import pytest

from app.agent.cancellation import CancelToken
from app.errors import ErrorType
from app.security.risk import RiskLevel
from app.tools import desktop as dt
from app.tools.base import ToolContext
from app.tools.desktop import (
    ClipboardTool, KeyTyper, ScreenArgs, ScreenTool, UiNode, Walk, find_field, split_menu_path, wanted_state,
)
from app.vision import VisionError
from tests.test_desktop_tools import (
    BUTTON, CHECKBOX, EDIT, LIST, LIST_ITEM, ROOT, TEXT, W, FakeBackend, FakeClipboard, FakeDesktop, FakeMouse,
    StubFinder, node,
)

CTX = ToolContext(cancel=CancelToken(), timeout_s=30)
COMBO, DOCUMENT, MENU_ITEM = 50003, 50030, 50011
APP = W(10, "Form - App", "app.exe")


class ElementBackend(FakeBackend):
    """FakeBackend plus the single-pattern operations, with per-element state."""

    def __init__(self, nodes, activation="invoked"):
        super().__init__(nodes, activation)
        self.values: dict[str, str] = {}
        self.settable: set[str] = set()     # element names whose Value pattern can be set
        self.landing = True                 # whether set/typed text shows up in the value
        self.states: dict[str, str] = {}
        self.expandable: set[str] = set()
        self.selectable: set[str] = set()
        self.log: list[tuple[str, str]] = []
        self.after_expand: list[UiNode] = []  # elements that appear once something is expanded
        self.later: list[list[UiNode]] = []   # successive walks (for wait)

    def walk(self, hwnd, **kwargs):
        self.walks.append({"hwnd": hwnd, **kwargs})
        if self.later:
            self.nodes = self.later.pop(0)
        return Walk(list(self.nodes))

    def value(self, n):
        return self.values.get(n.name)

    def set_value(self, n, text):
        self.log.append(("set", n.name))
        if n.name not in self.settable:
            return False
        if self.landing:
            self.values[n.name] = text
        return True

    def toggle_state(self, n):
        return self.states.get(n.name)

    def toggle(self, n):
        self.log.append(("toggle", n.name))
        if n.name not in self.states:
            return False
        self.states[n.name] = "off" if self.states[n.name] == "on" else "on"
        return True

    def expand(self, n, open_it=True):
        self.log.append(("expand" if open_it else "collapse", n.name))
        if n.name not in self.expandable:
            return False
        if open_it and self.after_expand:
            self.nodes = [*self.nodes, *self.after_expand]
        return True

    def select(self, n):
        self.log.append(("select", n.name))
        return n.name in self.selectable

    def focus(self, n):
        self.log.append(("focus", n.name))
        return True


class FakeKeys:
    PASTE_FROM = 150

    def __init__(self, backend: ElementBackend | None = None, field: str | None = None, problem: str | None = None):
        self.typed: list[str] = []
        self.backend, self.field, self.problem = backend, field, problem

    def type(self, text, still_ok, ctx):
        if not still_ok():
            return "another window took the front"
        if self.problem:
            return self.problem
        self.typed.append(text)
        if self.backend is not None and self.field is not None and self.backend.landing:
            self.backend.values[self.field] = self.backend.values.get(self.field, "") + text
        return None


class Desk(FakeDesktop):
    def __init__(self, windows, foreground=None, protected=(), popups=()):
        super().__init__(windows, foreground, protected)
        self._popups = list(popups)

    def popups(self, window, limit=4):
        return list(self._popups)


def make(nodes, windows=None, foreground=None, keys=None, vision=None, capture=None, popups=()):
    desktop = Desk(windows or [APP], foreground, popups=popups)
    backend = ElementBackend([ROOT, *nodes])
    mouse = FakeMouse()
    tool = ScreenTool(backend=backend, mouse=mouse, finder=StubFinder(desktop=desktop), keys=keys or FakeKeys(),
                      vision=vision, capture=capture)
    return tool, desktop, backend, mouse


def run(tool, **args):
    return tool.execute(ScreenArgs(**args), CTX)


# -- pure helpers -------------------------------------------------------------------------------------

def test_split_menu_path():
    assert split_menu_path("File > Save as") == ["File", "Save as"]
    assert split_menu_path("View, Zoom, Zoom in") == ["View", "Zoom", "Zoom in"]
    assert split_menu_path("Edit then Find") == ["Edit", "Find"]
    assert split_menu_path(" > ") == []


@pytest.mark.parametrize("text,state", [("on", "on"), ("Check", "on"), ("enable", "on"), ("off", "off"),
                                        ("untick", "off"), ("maybe", None), (None, None)])
def test_wanted_state(text, state):
    assert wanted_state(text) == state


def test_find_field_by_name_by_label_and_by_focus():
    search = node("Search", EDIT)
    label, email = node("Email address", TEXT), node("", EDIT, rect=(100, 200, 400, 230))
    other = node("", EDIT, rect=(100, 300, 400, 330))
    nodes = [ROOT, search, label, email, other]
    assert find_field("search", nodes)[0] is search
    assert find_field("email", nodes)[0] is email           # the unnamed box right after its label
    assert find_field(None, nodes) == (None, 3)              # several, none focused: ask
    focused = node("", EDIT, focused=True)
    assert find_field(None, [ROOT, search, focused])[0] is focused
    assert find_field("phone", nodes) == (None, 0)


# -- type -------------------------------------------------------------------------------------------------

def test_type_sets_a_single_line_field_in_one_step():
    tool, _, backend, mouse = make([node("Search", EDIT)])
    backend.settable.add("Search")
    result = run(tool, action="type", target="search", text="weather in Pune")
    assert result.ok and result.data["method"] == "set" and result.data["verified"] is True
    assert backend.values["Search"] == "weather in Pune"
    assert mouse.clicks == [] and tool.keys.typed == []
    assert result.untrusted and "Typed into" in result.message


def test_type_says_when_it_replaced_existing_text():
    tool, _, backend, _ = make([node("Name", EDIT)])
    backend.settable.add("Name")
    backend.values["Name"] = "old"
    result = run(tool, action="type", target="Name", text="Subhash")
    assert result.ok and result.message.startswith("Replaced the text in")


def test_type_never_replaces_a_document_with_text_in_it():
    doc = node("Text editor", DOCUMENT, rect=(0, 50, 900, 700))
    keys = FakeKeys()
    tool, _, backend, mouse = make([doc], keys=keys)
    keys.backend, keys.field = backend, "Text editor"
    backend.settable.add("Text editor")
    backend.values["Text editor"] = "My important notes. "
    result = run(tool, action="type", target="text editor", text="Hello")
    assert result.ok and result.data["method"] == "typed"
    assert ("set", "Text editor") not in backend.log            # no one-step replace
    assert ("focus", "Text editor") in backend.log and mouse.clicks == []  # a click would move the caret
    assert backend.values["Text editor"] == "My important notes. Hello"


def test_type_falls_back_to_click_and_keyboard():
    keys = FakeKeys()
    tool, _, backend, mouse = make([node("Message", EDIT)], keys=keys)
    keys.backend, keys.field = backend, "Message"
    result = run(tool, action="type", target="message", text="hi there")
    assert result.ok and result.data["method"] == "typed" and keys.typed == ["hi there"]
    assert mouse.clicks == [(150, 120)]


def test_type_refuses_password_fields():
    tool, _, backend, _ = make([node("Password", EDIT, password=True)])
    backend.settable.add("Password")
    result = run(tool, action="type", target="password", text="hunter2")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED
    assert backend.log == [] and "Password" not in backend.values


def test_type_reports_text_that_did_not_land():
    tool, _, backend, _ = make([node("Search", EDIT)])
    backend.settable.add("Search")
    backend.landing = False
    backend.values["Search"] = ""
    result = run(tool, action="type", target="Search", text="cats")
    assert result.ok and result.data["verified"] is False and "may not have gone in" in result.message


def test_type_asks_which_field_and_reports_missing_ones():
    tool, *_ = make([node("First", EDIT), node("Second", EDIT, rect=(100, 200, 200, 240))])
    result = run(tool, action="type", text="x")
    assert not result.ok and "say which one" in result.message
    result = run(tool, action="type", target="zip code", text="x")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND


def test_type_stops_when_the_window_loses_the_front():
    keys = FakeKeys(problem="another window took the front")
    tool, *_ = make([node("Message", EDIT)], keys=keys)
    result = run(tool, action="type", target="message", text="hello")
    assert not result.ok and "Stopped typing" in result.message


def test_type_refuses_terminals():
    term = W(11, "PowerShell", "powershell.exe", cls="ConsoleWindowClass")
    tool, *_ = make([node("Input", EDIT)], windows=[term])
    result = run(tool, action="type", target="input", text="rm -rf")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED


# -- select ------------------------------------------------------------------------------------------------

def test_select_opens_a_drop_down_picks_the_option_and_closes_it():
    tool, _, backend, _ = make([node("Country", COMBO)])
    backend.expandable.add("Country")
    backend.after_expand = [node("India", LIST_ITEM, depth=2), node("Indonesia", LIST_ITEM, depth=2)]
    backend.selectable.add("India")
    result = run(tool, action="select", target="Country", text="india")
    assert result.ok and result.data["method"] == "selected"
    assert backend.log == [("expand", "Country"), ("select", "India"), ("collapse", "Country")]
    assert 'Chose "India" in "Country"' in result.message


def test_select_an_option_with_no_box_named():
    tool, _, backend, _ = make([node("Results", LIST), node("Wi-Fi", LIST_ITEM, depth=2)])
    backend.selectable.add("Wi-Fi")
    result = run(tool, action="select", target="wi-fi")
    assert result.ok and ("select", "Wi-Fi") in backend.log


def test_select_missing_option_closes_the_drop_down():
    tool, _, backend, _ = make([node("Size", COMBO)])
    backend.expandable.add("Size")
    backend.after_expand = [node("Small", LIST_ITEM, depth=2)]
    result = run(tool, action="select", target="Size", text="huge")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND
    assert backend.log[-1] == ("collapse", "Size")


# -- toggle ------------------------------------------------------------------------------------------------

def test_toggle_turns_a_checkbox_on():
    tool, _, backend, _ = make([node("Remember me", CHECKBOX)])
    backend.states["Remember me"] = "off"
    result = run(tool, action="toggle", target="remember me", text="on")
    assert result.ok and result.data == {"state": "on", "changed": True}


def test_toggle_leaves_a_switch_that_is_already_right():
    tool, _, backend, _ = make([node("Bluetooth", BUTTON)])
    backend.states["Bluetooth"] = "on"
    result = run(tool, action="toggle", target="Bluetooth", text="on")
    assert result.ok and "already on" in result.message and ("toggle", "Bluetooth") not in backend.log


def test_toggle_flips_without_a_state_and_rejects_nonsense():
    tool, _, backend, _ = make([node("Dark theme", CHECKBOX)])
    backend.states["Dark theme"] = "on"
    assert run(tool, action="toggle", target="dark theme").data["state"] == "off"
    bad = run(tool, action="toggle", target="dark theme", text="maybe")
    assert not bad.ok and bad.error_type is ErrorType.INVALID_COMMAND


# -- menu ----------------------------------------------------------------------------------------------------

def test_menu_walks_a_path_into_a_popup():
    tool, _, backend, _ = make([node("File", MENU_ITEM)], popups=[99])
    backend.expandable.add("File")
    backend.after_expand = [node("Save as", MENU_ITEM, depth=2)]
    result = run(tool, action="menu", target="File > Save as")
    assert result.ok and result.data["path"] == ["File", "Save as"]
    assert backend.log == [("expand", "File")]
    assert [a.name for a in backend.activated] == ["Save as"]
    assert any(w["hwnd"] == 99 for w in backend.walks)  # the popup window was read too


def test_menu_reports_a_missing_item_and_the_open_menu():
    tool, _, backend, _ = make([node("File", MENU_ITEM)])
    backend.expandable.add("File")
    result = run(tool, action="menu", target="File > Print preview")
    assert not result.ok and "still open" in result.message


def test_menu_risk_follows_the_item():
    tool, *_ = make([])
    assert tool.assess_risk(ScreenArgs(action="menu", target="File > Delete")) is RiskLevel.SENSITIVE
    assert tool.assess_risk(ScreenArgs(action="menu", target="View > Zoom in")) is RiskLevel.LOW
    assert tool.assess_risk(ScreenArgs(action="select", target="Action", text="Delete account")) is RiskLevel.SENSITIVE
    assert tool.assess_risk(ScreenArgs(action="type", target="Search", text="send money")) is RiskLevel.LOW
    for action in ("read", "wait", "look"):
        assert tool.assess_risk(ScreenArgs(action=action)) is RiskLevel.READ_ONLY


# -- wait ----------------------------------------------------------------------------------------------------

def test_wait_returns_once_the_element_appears():
    tool, _, backend, _ = make([])
    backend.later = [[ROOT], [ROOT, node("Download complete", TEXT)]]
    result = run(tool, action="wait", target="download complete")
    assert result.ok and len(backend.walks) == 2


def test_wait_gives_up(monkeypatch):
    monkeypatch.setattr(dt, "_WAIT_S", 0.2)
    tool, *_ = make([])
    result = run(tool, action="wait", target="never")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND


# -- look ----------------------------------------------------------------------------------------------------

class FakeVision:
    def __init__(self, answer="A login form with two fields.", error: VisionError | None = None):
        self.answer, self.error = answer, error
        self.questions: list[str] = []

    def ask(self, png, question, check=lambda: None):
        self.questions.append(question)
        if self.error:
            raise self.error
        return self.answer, "gemini:test"


def test_look_photographs_the_front_window_and_asks():
    shots = []
    vision = FakeVision()
    tool, *_ = make([], vision=vision, capture=lambda w: shots.append(w) or b"png")
    result = run(tool, action="look", text="what is on the screen?")
    assert result.ok and result.message == vision.answer and result.untrusted
    assert shots == [APP] and vision.questions == ["what is on the screen?"]


def test_look_uses_the_whole_screen_when_jarvis_is_in_front():
    shots = []
    console = W(12, "Jarvis", "Jarvis.exe", pid=555)
    tool, desktop, *_ = make([], windows=[console], vision=FakeVision(), capture=lambda w: shots.append(w) or b"png")
    desktop.protected = {555}
    assert run(tool, action="look", text="read the error").ok
    assert shots == [None]


def test_look_never_photographs_password_managers():
    shots = []
    vault = W(13, "Bitwarden", "Bitwarden.exe")
    tool, *_ = make([], windows=[vault], vision=FakeVision(), capture=lambda w: shots.append(w) or b"png")
    result = run(tool, action="look", text="what's my password")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED and shots == []


def test_look_explains_missing_setup_and_service_failures():
    tool, *_ = make([], vision=None)
    assert not run(tool, action="look").ok
    tool, *_ = make([], vision=FakeVision(error=VisionError("needs a key", "no_key")), capture=lambda w: b"png")
    result = run(tool, action="look", text="?")
    assert not result.ok and "needs a key" in result.message


def test_read_suggests_look_when_nothing_is_readable():
    tool, *_ = make([], vision=FakeVision())
    result = run(tool, action="read")
    assert not result.ok and "look" in result.message


# -- clipboard: selection and paste ----------------------------------------------------------------------------

class Seq:
    def __init__(self):
        self.n = 1

    def __call__(self):
        return self.n


def clip_tool(front, clipboard, on_keys=None, protected=()):
    desktop = FakeDesktop([front], protected=protected)
    seq = Seq()
    sent: list[list[int]] = []

    def send(vks):
        sent.append(vks)
        if on_keys:
            on_keys(vks, clipboard, seq)
        return True

    return ClipboardTool(backend=clipboard, desktop=desktop, send_keys=send, sequence=seq), sent


def test_selection_copies_and_puts_the_clipboard_back():
    def copy(vks, clipboard, seq):
        clipboard.text = "the selected paragraph"
        seq.n += 1

    clipboard = FakeClipboard("what the user copied earlier")
    tool, sent = clip_tool(W(20, "Article - Chrome", "chrome.exe"), clipboard, copy)
    result = tool.execute(tool.Args(action="selection"), CTX)
    assert result.ok and result.data["text"] == "the selected paragraph" and result.untrusted
    assert sent == [[dt.win.VK_CONTROL, 0x43]]
    assert clipboard.text == "what the user copied earlier"


def test_selection_with_nothing_selected():
    clipboard = FakeClipboard("old")
    tool, _ = clip_tool(W(20, "Page - Chrome", "chrome.exe"), clipboard)
    result = tool.execute(tool.Args(action="selection"), CTX)
    assert not result.ok and "Nothing seems to be selected" in result.message and clipboard.text == "old"


@pytest.mark.parametrize("front", [W(21, "PowerShell", "powershell.exe", cls="ConsoleWindowClass"),
                                   W(22, "main.py - Visual Studio Code", "Code.exe")])
def test_selection_and_paste_refuse_terminals_and_code_editors(front):
    tool, sent = clip_tool(front, FakeClipboard("x"))
    assert not tool.execute(tool.Args(action="selection"), CTX).ok
    assert not tool.execute(tool.Args(action="paste", text="ls"), CTX).ok
    assert sent == []


def test_selection_refuses_jarvis_own_window():
    tool, sent = clip_tool(W(23, "Jarvis", "Jarvis.exe", pid=777), FakeClipboard(), protected={777})
    assert not tool.execute(tool.Args(action="selection"), CTX).ok and sent == []


def test_paste_puts_text_in_and_restores_the_clipboard():
    clipboard = FakeClipboard("keep me")
    tool, sent = clip_tool(W(24, "Untitled - Notepad", "Notepad.exe"), clipboard)
    result = tool.execute(tool.Args(action="paste", text="line one\nline two"), CTX)
    assert result.ok and sent == [[dt.win.VK_CONTROL, 0x56]]
    assert clipboard.sets[0] == "line one\r\nline two" and clipboard.text == "keep me"


# -- the keyboard typer ------------------------------------------------------------------------------------------

def test_typer_types_short_text_and_pastes_long_text(monkeypatch):
    events = []
    monkeypatch.setattr(dt.win, "send_input", lambda ev: events.append(len(ev)) or True)
    monkeypatch.setattr(dt.win, "modifiers_down", lambda: False)
    clipboard = FakeClipboard("previous")
    typer = KeyTyper(clipboard)
    assert typer.type("hi", lambda: True, CTX) is None
    assert len(events) == 2  # one key event pair per character
    events.clear()
    assert typer.type("x" * 200, lambda: True, CTX) is None
    assert len(events) == 1 and clipboard.sets[0] == "x" * 200 and clipboard.text == "previous"


def test_typer_stops_when_focus_moves(monkeypatch):
    monkeypatch.setattr(dt.win, "send_input", lambda ev: True)
    monkeypatch.setattr(dt.win, "modifiers_down", lambda: False)
    calls = iter([True, False])
    assert KeyTyper(FakeClipboard()).type("abc", lambda: next(calls), CTX) == "another window took the front"


class PictureClipboard(FakeClipboard):
    """The user has a picture copied: no text, but not empty."""

    def holds_other_content(self):
        return self.text is None


def test_typer_types_instead_of_pasting_over_a_copied_picture(monkeypatch):
    events = []
    monkeypatch.setattr(dt.win, "send_input", lambda ev: events.append(len(ev)) or True)
    monkeypatch.setattr(dt.win, "modifiers_down", lambda: False)
    monkeypatch.setattr(CTX.cancel, "sleep", lambda s: False)
    clipboard = PictureClipboard(None)
    assert KeyTyper(clipboard).type("y" * 160, lambda: True, CTX) is None
    assert len(events) == 160 and clipboard.sets == []   # typed key by key; the picture stays


def test_paste_action_refuses_to_lose_a_copied_picture():
    clipboard = PictureClipboard(None)
    tool, sent = clip_tool(W(25, "Untitled - Notepad", "Notepad.exe"), clipboard)
    result = tool.execute(tool.Args(action="paste", text="hello"), CTX)
    assert not result.ok and "picture" in result.message and sent == [] and clipboard.sets == []
