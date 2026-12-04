"""Regression tests for the audit's WhatsApp, browser, files, clipboard, toggle and volume findings.

Everything is a fake: no WhatsApp, browser, clipboard, Recycle Bin, audio device or network is touched."""

from __future__ import annotations

import contextlib
import ctypes
import sys
import types
from types import SimpleNamespace

import pytest
import pywintypes

import app.tools.desktop as dt
from app.agent.cancellation import CancelToken
from app.errors import ErrorType, ToolError
from app.tools import controls, files, whatsapp_ui as wa_ui
from app.tools.base import ToolContext
from app.tools.browser import Tab, match_tab, match_tab_strict, refetchable
from app.tools.desktop import KeyTyper, Win32Clipboard
from app.tools.files import FilesArgs, FilesTool
from app.tools.whatsapp_ui import UiaWhatsAppUi
from tests import test_browser as tb
from tests.test_desktop_tools import CHECKBOX, W, node
from tests.test_screen_actions import CTX, clip_tool, make, run as screen_run
from tests.test_whatsapp import FakeUi, ctx as wa_ctx, edit, number_tool, tool_with


# -- WhatsApp: a phone-number send is checked before Enter ----------------------------------------------------

def test_a_number_send_is_not_reported_when_the_chat_cannot_be_verified():
    ui = FakeUi([], fail_on="verify", fail_with="The message box doesn't hold the message I was given.")
    tool, links, enters, _ = number_tool(ui=ui)
    result = tool.execute(tool.Args(action="send", to="98765 43210", text="hi"), wa_ctx())
    assert not result.ok and result.data["sent"] is False and "didn't press send" in result.message
    assert "Sent" not in result.message and enters == []             # Enter was never pressed


def test_a_number_send_without_a_driver_presses_nothing():
    from app.config.settings import WhatsAppSettings
    from app.tools.whatsapp import WhatsAppTool

    enters = []
    window = SimpleNamespace(title="WhatsApp", process_name="WhatsApp.Root.exe")
    tool = WhatsAppTool(WhatsAppSettings(open_wait_s=1.0), ui=None, opener=lambda link: None,
                        press_enter=lambda c: enters.append(1), foreground=lambda: window)
    result = tool.execute(tool.Args(action="send", to="98765 43210", text="hi"), wa_ctx())
    assert not result.ok and result.data["sent"] is False and enters == []


def test_the_number_is_passed_on_so_the_chat_title_can_be_checked():
    seen = []

    class Ui(FakeUi):
        def verify_draft(self, text, ctx, number=None):
            seen.append((text, number))

    tool, *_ = number_tool(ui=Ui([]))
    assert tool.execute(tool.Args(action="send", to="98765 43210", text="hi"), wa_ctx()).ok
    assert seen == [("hi", "919876543210")]


@pytest.fixture
def draft_ui(monkeypatch):
    monkeypatch.setattr(wa_ui, "_DRAFT_WAIT_S", 0.05)
    ui = UiaWhatsAppUi(None, None, None)
    ui._session = contextlib.nullcontext
    state = SimpleNamespace(nodes=[], shown="Running late")
    ui._snapshot = lambda c, region=None: (SimpleNamespace(hwnd=1), state.nodes)
    monkeypatch.setattr(UiaWhatsAppUi, "_box_text", staticmethod(lambda n: state.shown))
    return ui, state


def test_the_draft_is_accepted_when_the_box_of_that_chat_holds_the_message(draft_ui):
    ui, state = draft_ui
    state.nodes = [edit("Type a message to +91 98765 43210")]
    ui.verify_draft("Running late", wa_ctx(), "919876543210")
    assert ui._box_name == "Type a message to +91 98765 43210"


def test_a_chat_titled_with_the_same_number_in_another_format_is_accepted(draft_ui):
    ui, state = draft_ui
    state.nodes = [edit("Type a message to 98765 43210")]
    ui.verify_draft("Running late", wa_ctx(), "919876543210")


def test_a_saved_contact_name_is_accepted_for_a_number(draft_ui):
    ui, state = draft_ui
    state.nodes = [edit("Type a message to Ramesh Kumar")]
    ui.verify_draft("Running late", wa_ctx(), "919876543210")


@pytest.mark.parametrize("shown, nodes, problem", [
    ("an older draft", [edit("Type a message to Ramesh Kumar")], "doesn't hold the message"),
    ("", [edit("Type a message to Ramesh Kumar")], "doesn't hold the message"),
    (None, [edit("Type a message to Ramesh Kumar")], "couldn't read"),
    ("Running late", [], "couldn't see WhatsApp's message box"),
    ("Running late", [edit("Type a message to +91 91234 99999")], "isn't the one for that number"),
])
def test_nothing_is_sent_unless_the_right_chat_holds_the_message(draft_ui, shown, nodes, problem):
    ui, state = draft_ui
    state.nodes, state.shown = nodes, shown
    with pytest.raises(ToolError) as caught:
        ui.verify_draft("Running late", wa_ctx(), "919876543210")
    assert problem in str(caught.value)


# -- WhatsApp: a partial name is confirmed by the full name ----------------------------------------------------

def test_a_partial_name_is_confirmed_by_the_full_name_before_anything_is_opened():
    tool, ui = tool_with("Ramesh Kumar", "Priya Shah")
    result = tool.execute(tool.Args(action="send", to="Ram", text="hi"), wa_ctx())
    assert not result.ok and result.message == "Did you mean Ramesh Kumar?" and result.data["sent"] is False
    assert result.untrusted and not any(n in ui.names for n in ("open", "write", "send"))
    pick = tool.answer_pending("yes")
    assert pick == {"action": "send", "to": "Ramesh Kumar", "text": "hi", "video": False}
    args = tool.Args(**pick)
    assert not tool.always_confirm(args)                             # the yes was the confirmation
    assert tool.execute(args, wa_ctx()).message == "Sent to Ramesh Kumar."
    again = tool.execute(tool.Args(action="send", to="Ram", text="later"), wa_ctx())
    assert again.ok and again.message == "Sent to Ramesh Kumar."     # said yes once: no second question


def test_a_partial_name_for_a_call_asks_too_and_opening_does_not():
    tool, ui = tool_with("Ramesh Kumar")
    asked = tool.execute(tool.Args(action="call", to="Ram"), wa_ctx())
    assert not asked.ok and asked.message == "Did you mean Ramesh Kumar?" and "call" not in ui.names
    assert tool.execute(tool.Args(action="open", to="Ram"), wa_ctx()).ok and "open" in ui.names


def test_the_exact_name_in_any_case_still_sends_at_once():
    tool, ui = tool_with("Ramesh Kumar")
    assert tool.execute(tool.Args(action="send", to="ramesh  KUMAR", text="hi"), wa_ctx()).ok
    assert ui.names[-1] == "send"


# -- browser: closing a tab ------------------------------------------------------------------------------------

MOTION = ("Motion - Wikipedia", "https://en.wikipedia.org/wiki/Motion")
BANK = ("Bankrate.com | Compare rates", "https://www.bankrate.com/")


@pytest.mark.parametrize("target, near", [("notion", "Motion - Wikipedia"), ("bank", "Bankrate.com")])
def test_close_never_closes_a_tab_that_only_looks_like_the_name(target, near):
    b = tb.chrome(active=0, pages=(tb.GMAIL, MOTION, BANK))
    tool, _, backend, keys, _ = tb.setup(b)
    result = tb.run(tool, action="close_tab", target=target)
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND and near in result.message
    assert "closed nothing" in result.message and result.untrusted
    assert keys.pressed == [] and backend.selects == [] and len(b.tabs) == 3


def test_close_still_takes_a_whole_word_of_the_title():
    b = tb.chrome(active=0, pages=(tb.GMAIL, MOTION, BANK))
    tool, *_ = tb.setup(b)
    result = tb.run(tool, action="close_tab", target="wikipedia")
    assert result.ok and [p.title for p in b.tabs] == [tb.GMAIL[0], BANK[0]]


def test_switching_tabs_still_forgives_a_near_spelling():
    b = tb.chrome(active=0, pages=(tb.GMAIL, MOTION))
    tool, *_ = tb.setup(b)
    assert tb.run(tool, action="switch", target="notion").ok and b.active.title == MOTION[0]


def test_strict_matching_is_whole_titles_or_whole_words():
    tabs = [Tab(t, i, None) for i, t in enumerate(("Motion - Wikipedia", "Bankrate.com", "Python 3 documentation"))]
    assert match_tab_strict("motion wikipedia", tabs).tab is tabs[0]
    assert match_tab_strict("python documentation", tabs).tab is tabs[2]
    assert match_tab_strict("notion", tabs).tab is None and match_tab_strict("bank", tabs).tab is None
    assert match_tab("bank", tabs).tab is tabs[1]                      # the forgiving matcher still does


# -- browser: reading a page ------------------------------------------------------------------------------------

def test_read_page_reads_the_screen_before_asking_the_site_again():
    fetcher = tb.FakeFetcher(title=tb.DOCS[0], text="The site's own copy.")
    tool, *_ = tb.setup(tb.chrome(active=2), fetcher=fetcher)
    result = tb.run(tool, action="read_page")
    assert result.ok and result.data["source"] == "screen" and fetcher.urls == []


@pytest.mark.parametrize("url", [
    "https://example.com/verify?token=abc123", "https://example.com/account/reset-password",
    "https://example.com/inbox#section", "https://example.com/unsubscribe/42", "https://example.com/magic/login",
    "https://example.com/auth/callback", "https://shop.example.com/activate/xyz", "https://example.com/confirm-order",
])
def test_read_page_never_asks_the_site_again_for_a_single_use_link(url):
    fetcher = tb.FakeFetcher(title="Welcome", text="Welcome. Your code was used up by this request.")
    tool, *_ = tb.setup(tb.chrome(pages=(("Welcome", url, ""),)), fetcher=fetcher)
    result = tb.run(tool, action="read_page")
    assert fetcher.urls == [] and not result.ok and "couldn't get any text" in result.message


def test_read_page_fetches_an_ordinary_address_when_the_screen_gives_nothing():
    fetcher = tb.FakeFetcher(title="Docs", text="Plain documentation text.")
    tool, *_ = tb.setup(tb.chrome(pages=(("Docs", "https://docs.example.com/guide/", ""),)), fetcher=fetcher)
    result = tb.run(tool, action="read_page")
    assert result.ok and result.data["source"] == "web" and fetcher.urls == ["https://docs.example.com/guide/"]


@pytest.mark.parametrize("url, expected", [
    ("https://docs.python.org/3/", True), ("http://example.com/a/b.html", True),
    ("https://example.com/?x=1", False), ("https://example.com/#top", False),
    ("https://example.com/Verify-email", False), ("https://example.com/user/logout-all", True),
    ("https://example.com/login", False), ("ftp://example.com/file", False), ("chrome://newtab/", False),
])
def test_only_harmless_addresses_are_refetchable(url, expected):
    assert refetchable(url) is expected


# -- files: delete never silently destroys ----------------------------------------------------------------------

class FakeShell:
    """shell32 for recycle(): records the flags and answers like Windows does."""

    def __init__(self, aborted=0, code=0, counts=(2, 3)):
        self.flags, self.aborted, self.code, self.counts = [], aborted, code, list(counts)

        def SHFileOperationW(ref):
            op = ref._obj
            self.flags.append(op.fFlags)
            op.fAnyOperationsAborted = self.aborted
            return self.code

        def SHQueryRecycleBinW(root, ref):
            if not self.counts:
                return 1
            ref._obj.i64NumItems = self.counts.pop(0)
            return 0

        self.SHFileOperationW, self.SHQueryRecycleBinW = SHFileOperationW, SHQueryRecycleBinW


@pytest.fixture
def shell(monkeypatch):
    def install(has_bin=True, **kw):
        fake = FakeShell(**kw)
        monkeypatch.setattr(ctypes, "WinDLL", lambda name: fake)
        monkeypatch.setattr(files, "has_recycle_bin", lambda path: has_bin)
        return fake

    return install


def test_windows_is_asked_to_warn_before_a_delete_for_good(shell, tmp_path):
    fake = shell()
    assert files.recycle(tmp_path / "x.txt") is True
    assert fake.flags[0] & 0x40 and fake.flags[0] & 0x4000 and not fake.flags[0] & 0x10   # UNDO, NUKEWARNING, no silent yes


def test_a_drive_without_a_bin_keeps_the_single_question_the_user_already_answered(shell, tmp_path):
    fake = shell(has_bin=False)
    files.recycle(tmp_path / "x.txt")
    assert fake.flags[0] & 0x10 and not fake.flags[0] & 0x4000


def test_a_declined_permanent_delete_is_an_error_not_a_recycle(shell, tmp_path):
    shell(aborted=1)
    with pytest.raises(ToolError) as caught:
        files.recycle(tmp_path / "big.iso")
    assert "wasn't confirmed" in str(caught.value) and "Nothing was deleted" in str(caught.value)


def test_a_delete_that_did_not_reach_the_bin_is_reported_as_one(shell, tmp_path):
    shell(counts=(5, 5))                                              # the bin did not gain an item
    assert files.recycle(tmp_path / "big.iso") is False


def test_a_bin_that_cannot_be_counted_is_taken_as_recycled(shell, tmp_path):
    shell(counts=())
    assert files.recycle(tmp_path / "x.txt") is True


def test_the_tool_says_so_when_something_was_deleted_for_good(tmp_path):
    home = tmp_path.resolve() / "home"
    folders = {n: home / n.title() for n in ("desktop", "documents", "downloads", "pictures", "music", "videos")}
    for folder in folders.values():
        folder.mkdir(parents=True)
    big = folders["documents"] / "big.iso"
    big.write_text("x")
    tool = FilesTool(home=home, folders=folders, recycler=lambda path: path.unlink() or False)
    result = tool.execute(FilesArgs(action="delete", path="Documents\\big.iso"),
                          ToolContext(cancel=CancelToken(), timeout_s=10))
    assert result.ok and result.data["recycled"] is False
    assert "for good" in result.message and "Moved" not in result.message


# -- clipboard: formats survive being borrowed --------------------------------------------------------------------

class FakeWin32Clipboard:
    """win32clipboard over a dict, patched onto the real module."""

    def __init__(self, items):
        self.items = dict(items)
        self.refuse_set: set[int] = set()

    def install(self, monkeypatch):
        import win32clipboard

        for name in ("OpenClipboard", "CloseClipboard", "EmptyClipboard", "EnumClipboardFormats", "GetClipboardData",
                     "SetClipboardData", "IsClipboardFormatAvailable", "CountClipboardFormats"):
            monkeypatch.setattr(win32clipboard, name, getattr(self, name))

    def OpenClipboard(self, *_): pass
    def CloseClipboard(self): pass
    def EmptyClipboard(self): self.items.clear()
    def CountClipboardFormats(self): return len(self.items)
    def IsClipboardFormatAvailable(self, fmt): return fmt in self.items

    def EnumClipboardFormats(self, fmt=0):
        order = list(self.items)
        if fmt == 0:
            return order[0] if order else 0
        index = order.index(fmt) + 1
        return order[index] if index < len(order) else 0

    def GetClipboardData(self, fmt):
        if fmt not in self.items:
            raise pywintypes.error(1168, "GetClipboardData", "not found")
        return self.items[fmt]

    def SetClipboardData(self, fmt, data):
        if fmt in self.refuse_set:
            raise pywintypes.error(5, "SetClipboardData", "denied")
        if self.invalid_handle_times > 0:
            self.invalid_handle_times -= 1
            raise pywintypes.error(6, "SetClipboardData", "The handle is invalid.")
        self.items[fmt] = data

    invalid_handle_times = 0


HTML, RTF = 0xC0A0, 0xC0A1


def test_snapshot_keeps_the_formats_other_than_plain_text(monkeypatch):
    FakeWin32Clipboard({13: "cells", 1: b"cells", 7: b"cells", 16: b"\x09\x04\x00\x00", HTML: b"<table>",
                        RTF: b"{\\rtf1}"}).install(monkeypatch)
    assert Win32Clipboard().snapshot() == [(HTML, b"<table>"), (RTF, b"{\\rtf1}")]


def test_restore_puts_the_text_and_the_formats_back(monkeypatch):
    fake = FakeWin32Clipboard({13: "cells", HTML: b"<table>", RTF: b"{\\rtf1}"})
    fake.install(monkeypatch)
    clip = Win32Clipboard()
    text, formats = clip.get_text(), clip.snapshot()
    clip.set_text("pasted by Jarvis")
    assert fake.items == {13: "pasted by Jarvis"}
    clip.restore(text, formats)
    assert fake.items == {13: "cells", HTML: b"<table>", RTF: b"{\\rtf1}"}


def test_restore_keeps_going_when_one_format_is_refused(monkeypatch):
    fake = FakeWin32Clipboard({13: "cells", HTML: b"<table>", RTF: b"{\\rtf1}"})
    fake.install(monkeypatch)
    fake.refuse_set = {HTML}
    Win32Clipboard().restore("cells", [(HTML, b"<table>"), (RTF, b"{\\rtf1}")])
    assert fake.items == {13: "cells", RTF: b"{\\rtf1}"}


def test_a_refused_clipboard_write_is_tried_again(monkeypatch):
    """Seen live: SetClipboardData failed once with "The handle is invalid"."""
    fake = FakeWin32Clipboard({13: "old"})
    fake.install(monkeypatch)
    fake.invalid_handle_times = 1
    Win32Clipboard(delay_s=0.001).set_text("new")
    assert fake.items == {13: "new"}
    fake.invalid_handle_times = 1
    Win32Clipboard(delay_s=0.001).restore("cells", [(HTML, b"<table>")])
    assert fake.items == {13: "cells", HTML: b"<table>"}


def test_a_clipboard_that_keeps_refusing_gives_a_tool_error_not_a_crash(monkeypatch):
    fake = FakeWin32Clipboard({})
    fake.install(monkeypatch)
    fake.invalid_handle_times = 99
    with pytest.raises(ToolError):
        Win32Clipboard(delay_s=0.001).set_text("new")


def test_a_paste_that_worked_is_not_failed_by_putting_the_clipboard_back(monkeypatch):
    """The text was pasted, then restoring the user's clipboard raised a raw pywintypes.error and
    type_text reported a crash; the model then pasted the same text somewhere else."""
    from app.config.settings import KeyboardToolSettings
    from app.tools.applications import AppResolver
    from app.tools.keyboard import TypeTextTool

    class Broken(RichClipboard):
        def restore(self, text, formats):
            raise pywintypes.error(6, "SetClipboardData", "The handle is invalid.")

    tool = TypeTextTool(AppResolver({}), KeyboardToolSettings())
    tool.clipboard = Broken()
    monkeypatch.setattr(tool, "_send", lambda events, window, ctx, check_modifiers=True: None)
    monkeypatch.setattr(CTX.cancel, "sleep", lambda s: False)
    assert tool._paste("hello there", SimpleNamespace(hwnd=1), CTX) is None


@pytest.mark.parametrize("items, other", [
    ({2: 1234}, True),                                       # a copied picture (a bitmap handle)
    ({15: ("C:\\a.txt",), 0xC0B0: b"ids"}, True),            # copied files
    ({13: "alt text", 2: 1234}, True),                       # a picture that also carries text
    ({13: "cells", HTML: b"<table>"}, False),                # rich text can be read back and put again
    ({13: "plain"}, False), ({}, False),
])
def test_only_what_cannot_be_put_back_counts_as_other_content(monkeypatch, items, other):
    FakeWin32Clipboard(items).install(monkeypatch)
    assert Win32Clipboard().holds_other_content() is other


def test_snapshot_gives_up_on_a_handle_format(monkeypatch):
    FakeWin32Clipboard({13: "x", 2: 1234}).install(monkeypatch)
    assert Win32Clipboard().snapshot() is None


class RichClipboard:
    """Text plus other formats, like cells copied from a spreadsheet. set_text() drops the formats, as Windows does."""

    def __init__(self, text="copied cells", formats=((HTML, b"<table>"),), other=False):
        self.text, self.formats, self.other = text, list(formats), other
        self.log: list[tuple] = []

    def get_text(self):
        return self.text

    def set_text(self, text):
        self.log.append(("set_text", text))
        self.text, self.formats = text or None, []

    def snapshot(self):
        return list(self.formats)

    def restore(self, text, formats):
        self.log.append(("restore", text, list(formats)))
        self.text, self.formats = text, list(formats)

    def holds_other_content(self):
        return self.other


NOTEPAD = W(24, "Untitled - Notepad", "Notepad.exe")


def test_pasting_puts_every_format_back_not_just_the_text():
    clipboard = RichClipboard()
    tool, sent = clip_tool(NOTEPAD, clipboard)
    assert tool.execute(tool.Args(action="paste", text="hello"), CTX).ok and sent
    assert clipboard.text == "copied cells" and clipboard.formats == [(HTML, b"<table>")]


def test_the_selection_tool_puts_the_formats_back_even_when_the_text_is_the_same():
    def copy(vks, clipboard, seq):
        clipboard.formats = [(HTML, b"<p>selected</p>")]          # Ctrl+C replaced what was there
        seq.n += 1

    clipboard = RichClipboard(text="same words")
    clipboard.text = "same words"
    tool, _ = clip_tool(NOTEPAD, clipboard, copy)
    result = tool.execute(tool.Args(action="selection"), CTX)
    assert result.ok and clipboard.formats == [(HTML, b"<table>")] and clipboard.text == "same words"


def test_the_selection_tool_does_not_overwrite_a_copied_picture_or_files():
    clipboard = RichClipboard(text=None, formats=(), other=True)
    tool, sent = clip_tool(NOTEPAD, clipboard)
    result = tool.execute(tool.Args(action="selection"), CTX)
    assert not result.ok and "picture or files" in result.message and sent == [] and clipboard.log == []


def test_the_screen_typers_paste_puts_every_format_back(monkeypatch):
    monkeypatch.setattr(dt.win, "send_input", lambda ev: True)
    monkeypatch.setattr(dt.win, "modifiers_down", lambda: False)
    monkeypatch.setattr(CTX.cancel, "sleep", lambda s: False)
    clipboard = RichClipboard()
    assert KeyTyper(clipboard).type("x" * 200, lambda: True, CTX) is None
    assert clipboard.formats == [(HTML, b"<table>")] and clipboard.text == "copied cells"


def test_the_keyboard_tools_paste_puts_every_format_back(monkeypatch):
    from app.config.settings import KeyboardToolSettings
    from app.tools.applications import AppResolver
    from app.tools.keyboard import TypeTextTool

    tool = TypeTextTool(AppResolver({}), KeyboardToolSettings())
    tool.clipboard = RichClipboard()
    monkeypatch.setattr(tool, "_send", lambda events, window, ctx, check_modifiers=True: None)
    monkeypatch.setattr(CTX.cancel, "sleep", lambda s: False)
    assert tool._paste("hello there", SimpleNamespace(hwnd=1), CTX) is None
    assert tool.clipboard.formats == [(HTML, b"<table>")] and tool.clipboard.text == "copied cells"


# -- screen: a switch whose state cannot be read ------------------------------------------------------------------

def test_toggle_does_not_click_blindly_when_the_state_cannot_be_read():
    tool, _, backend, _ = make([node("Dark theme", CHECKBOX)])       # no state is exposed for it
    result = screen_run(tool, action="toggle", target="dark theme", text="on")
    assert not result.ok and result.error_type is ErrorType.UNKNOWN_STATE and "can't tell" in result.message
    assert ("toggle", "Dark theme") not in backend.log and backend.activated == []


def test_toggle_without_a_wanted_state_still_flips_it():
    tool, _, backend, _ = make([node("Dark theme", CHECKBOX)])
    backend.states["Dark theme"] = "on"
    assert screen_run(tool, action="toggle", target="dark theme").data["state"] == "off"


# -- volume: COM is set up and torn down every time ----------------------------------------------------------------

def test_every_volume_call_balances_its_com_setup(monkeypatch):
    events: list = []

    class Endpoint:
        def GetMasterVolumeLevelScalar(self): return 0.4
        def GetMute(self): return 0
        def SetMasterVolumeLevelScalar(self, level, ctx): events.append(("volume", level))
        def SetMute(self, muted, ctx): events.append(("mute", muted))

    fake = types.ModuleType("pycaw.pycaw")
    fake.AudioUtilities = SimpleNamespace(GetSpeakers=lambda: SimpleNamespace(EndpointVolume=Endpoint()))
    monkeypatch.setitem(sys.modules, "pycaw", types.ModuleType("pycaw"))
    monkeypatch.setitem(sys.modules, "pycaw.pycaw", fake)

    @contextlib.contextmanager
    def com():
        events.append("init")
        try:
            yield
        finally:
            events.append("done")

    monkeypatch.setattr(controls.win, "com_initialized", com)
    backend = controls.SystemBackend()
    assert backend.volume() == (40, False)
    backend.set_volume(25)
    backend.set_mute(True)
    assert events == ["init", "done", "init", ("volume", 0.25), "done", "init", ("mute", 1), "done"]


def test_a_failing_volume_call_still_tears_com_down(monkeypatch):
    events: list = []

    class Endpoint:
        def SetMute(self, muted, ctx):
            raise OSError("device gone")

    fake = types.ModuleType("pycaw.pycaw")
    fake.AudioUtilities = SimpleNamespace(GetSpeakers=lambda: SimpleNamespace(EndpointVolume=Endpoint()))
    monkeypatch.setitem(sys.modules, "pycaw", types.ModuleType("pycaw"))
    monkeypatch.setitem(sys.modules, "pycaw.pycaw", fake)

    @contextlib.contextmanager
    def com():
        events.append("init")
        try:
            yield
        finally:
            events.append("done")

    monkeypatch.setattr(controls.win, "com_initialized", com)
    with pytest.raises(OSError):
        controls.SystemBackend().set_mute(True)
    assert events == ["init", "done"]
