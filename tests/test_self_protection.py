"""Jarvis never closes the terminal it runs in, even when that terminal is not one of its parent processes
(a double-clicked Jarvis.exe: parent Explorer, window drawn by Windows Terminal). From real use, 2026-11-27."""

from __future__ import annotations

import ctypes
import os
import sys

import pytest

from app.tools import windows as win

pytestmark = pytest.mark.skipif(sys.platform != "win32" or not win.HAVE_WIN32, reason="Windows only")

CONSOLE, TERMINAL_WINDOW = 1111, 2222
TERMINAL_PID = 424242


class FakeKernel32:
    def __init__(self, console):
        self.console = console

    def GetConsoleWindow(self):
        return self.console


@pytest.fixture
def fake_console(monkeypatch):
    def install(console=CONSOLE, owner=TERMINAL_WINDOW):
        monkeypatch.setattr(ctypes.windll, "kernel32", FakeKernel32(console))
        monkeypatch.setattr(win.win32gui, "GetWindow", lambda hwnd, kind: owner if hwnd == CONSOLE else 0)
        monkeypatch.setattr(win, "_root_owner", lambda hwnd: owner)
        pids = {CONSOLE: os.getpid(), TERMINAL_WINDOW: TERMINAL_PID}
        monkeypatch.setattr(win.win32process, "GetWindowThreadProcessId", lambda hwnd: (1, pids.get(hwnd, 0)))
    return install


def test_the_terminal_drawing_the_console_is_protected(fake_console):
    fake_console()
    assert win.console_host_pids() == {TERMINAL_PID}
    assert TERMINAL_PID in win.protected_pids() and os.getpid() in win.protected_pids()


def test_no_console_adds_nothing(fake_console):
    fake_console(console=0)
    assert win.console_host_pids() == set()


def test_a_failing_lookup_never_breaks_the_tools(fake_console, monkeypatch):
    fake_console()

    def boom(hwnd):
        raise OSError("access denied")

    monkeypatch.setattr(win.win32process, "GetWindowThreadProcessId", boom)
    assert win.console_host_pids() == set()
    assert os.getpid() in win.protected_pids()



# The close, window, typing, click and force-quit tools already refuse any window whose process is in
# protected_pids() (tests/test_applications.py, test_keyboard.py, test_desktop_tools.py, test_pc.py), so the
# host terminal being in that set is what makes them all refuse it.
