"""End-to-end tool test on the real desktop (README §60 Test 1). Opt-in: pytest -m desktop

Opens Notepad through the open_application tool, checks it, then closes only the
window it opened. Skipped if Notepad is already running, so existing work is never touched.
"""

import pytest

from app.agent.cancellation import CancelToken
from app.config.settings import load_settings
from app.tools import windows as win
from app.tools.applications import AppNameArgs, AppResolver, IsApplicationRunningTool, OpenAppArgs, OpenApplicationTool
from app.tools.base import ToolContext

pytestmark = pytest.mark.desktop


def test_open_verify_and_close_notepad():
    if win.pids_by_name(["Notepad.exe"]):
        pytest.skip("Notepad is already running; not touching the user's windows")
    settings = load_settings().tools.applications
    resolver = AppResolver(settings.catalog)
    ctx = ToolContext(cancel=CancelToken(), timeout_s=30)

    result = OpenApplicationTool(resolver, settings).execute(OpenAppArgs(application="note pad"), ctx)
    print(result)
    assert result.ok and result.data["verified"], result.message

    check = IsApplicationRunningTool(resolver, settings).execute(AppNameArgs(application="Notepad"), ctx)
    assert check.data["running"] and check.data["window_count"] >= 1

    pids = win.pids_by_name(["Notepad.exe"])
    for window in win.windows_for(pids):
        win.post_close(window.hwnd)


def _notepad_text(hwnd: int) -> str:
    """The text of Notepad's editor control (Windows 11: RichEditD2DPT; classic: Edit)."""
    import win32con
    import win32gui

    found: list[str] = []

    def visit(child, _):
        if win32gui.GetClassName(child) in ("RichEditD2DPT", "Edit") and win32gui.IsWindowVisible(child):
            length = win32gui.SendMessage(child, win32con.WM_GETTEXTLENGTH, 0, 0)
            buffer = win32gui.PyMakeBuffer((length + 1) * 2)
            win32gui.SendMessage(child, win32con.WM_GETTEXT, length + 1, buffer)
            found.append(buffer.tobytes().decode("utf-16-le").split("\x00", 1)[0])
        return True

    win32gui.EnumChildWindows(hwnd, visit, None)
    return found[0] if found else ""


def test_type_into_notepad_and_read_it_back(tmp_path):
    """type_text / press_keys against the real Windows input stack (README §23).

    Windows 11 Notepad restores the user's previous tabs, so "a new Notepad" can show the
    user's own documents. This test therefore types only into a tab for a temporary file
    it creates, and checks the active window title before every key press.
    """
    import subprocess
    import time
    import uuid

    from app.tools.keyboard import PressKeysArgs, PressKeysTool, TypeTextArgs, TypeTextTool

    path = tmp_path / f"jarvis-typing-test-{uuid.uuid4().hex[:8]}.txt"
    path.write_text("", encoding="utf-8")
    subprocess.Popen(["notepad.exe", str(path)])

    def test_tab_is_active() -> bool:
        current = win.foreground_window()
        return bool(current and current.process_name.lower() == "notepad.exe" and path.stem in current.title)

    def guard() -> None:
        current = win.foreground_window()
        assert test_tab_is_active(), f"active window is {current and current.title!r}, not the test file - stopping"

    deadline = time.monotonic() + 15
    while not test_tab_is_active() and time.monotonic() < deadline:
        window = next((w for w in win.windows_for(win.pids_by_name(["Notepad.exe"])) if path.stem in w.title), None)
        if window:
            win.focus_window(window.hwnd)
        time.sleep(0.3)
    guard()

    settings = load_settings()
    resolver = AppResolver(settings.tools.applications.catalog)
    ctx = ToolContext(cancel=CancelToken(), timeout_s=60)
    keys = PressKeysTool(resolver, settings.tools.keyboard)
    text = "Hello from Jarvis.\nSecond line: café ✓ (typed one character at a time)"
    result = TypeTextTool(resolver, settings.tools.keyboard).execute(TypeTextArgs(application="notepad", text=text), ctx)
    print(result)
    assert result.ok, result.message
    time.sleep(0.5)
    guard()
    window = win.foreground_window()
    typed = _notepad_text(window.hwnd).replace("\r\n", "\n").replace("\r", "\n")
    print(repr(typed))
    assert typed == text

    # Save into the temporary file (so closing never prompts) and close only that tab.
    guard()
    assert keys.execute(PressKeysArgs(application="notepad", keys="ctrl+s"), ctx).ok
    time.sleep(1.0)
    guard()
    if win.foreground_window().title.startswith("*"):
        # Notepad with formatting enabled asks "Save as Markdown to keep formatting?":
        # Tab moves from "Save as Markdown" to "Save as text file". The dialog belongs to
        # the test tab, which guard() has just confirmed is active.
        assert keys.execute(PressKeysArgs(application="notepad", keys="tab"), ctx).ok
        guard()
        assert keys.execute(PressKeysArgs(application="notepad", keys="enter"), ctx).ok
        time.sleep(1.0)
        guard()
    assert not win.foreground_window().title.startswith("*"), "the test file wasn't saved"
    assert keys.execute(PressKeysArgs(application="notepad", keys="ctrl+w"), ctx).ok
    time.sleep(0.5)
    assert path.read_text(encoding="utf-8").replace("\r\n", "\n") == text
