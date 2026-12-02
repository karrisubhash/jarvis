"""Thin helpers over Win32 (pywin32, ctypes) and psutil: processes, top-level windows,
installed apps and synthetic keyboard input."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
from ctypes import wintypes
from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

import psutil

log = logging.getLogger("jarvis.windows")

try:  # pywin32 is Windows-only; everything degrades to "no windows found" without it.
    import pythoncom
    import pywintypes
    import win32api
    import win32com.client
    import win32con
    import win32gui
    import win32process

    HAVE_WIN32 = True
except ImportError:  # pragma: no cover - non-Windows
    HAVE_WIN32 = False

# Desktop / taskbar windows that must never be treated as an application window
# (WM_CLOSE to "Progman" opens the Shut Down dialog).
SHELL_WINDOW_CLASSES = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}
# Store (UWP) apps draw their windows inside this host process.
FRAME_HOSTS = {"applicationframehost.exe"}
# Console and terminal windows: typing into them would run commands.
CONSOLE_WINDOW_CLASSES = {"ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS", "PseudoConsoleWindow"}


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    pid: int
    title: str
    class_name: str
    process_name: str


def running_processes() -> dict[int, str]:
    """pid -> process name for every process we can see."""
    result: dict[int, str] = {}
    for proc in psutil.process_iter(["pid", "name"]):
        name = proc.info.get("name")
        if name:
            result[proc.info["pid"]] = name
    return result


def pids_by_name(names: Iterable[str], processes: dict[int, str] | None = None) -> set[int]:
    wanted = {n.lower() for n in names}
    processes = running_processes() if processes is None else processes
    return {pid for pid, name in processes.items() if name.lower() in wanted}


def protected_pids() -> set[int]:
    """Jarvis's own process and the processes hosting it (terminal, editor), but not the shell.

    Closing any of these would kill Jarvis mid-task.
    """
    pids: set[int] = set()
    try:
        proc: psutil.Process | None = psutil.Process(os.getpid())
        for _ in range(16):
            if proc is None or proc.name().lower() == "explorer.exe":
                break
            pids.add(proc.pid)
            proc = proc.parent()
    except psutil.Error:
        pass
    return pids | console_host_pids()


def console_host_pids() -> set[int]:
    """The processes drawing Jarvis's console window. Started by a double-click, Jarvis's parent is
    Explorer, yet its window belongs to Windows Terminal (or conhost), which is not an ancestor: on
    2026-11-27 "close all windows" closed Windows Terminal and with it Jarvis. The console window
    Windows gives Jarvis is owned by the terminal's real window (checked on Windows 11 with Windows
    Terminal), so the owners of that window are protected too."""
    if not HAVE_WIN32:
        return set()
    pids: set[int] = set()
    try:
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        candidates = [hwnd]
        if hwnd:
            candidates.append(win32gui.GetWindow(hwnd, win32con.GW_OWNER))
            candidates.append(_root_owner(hwnd))
        for handle in candidates:
            if handle:
                pid = win32process.GetWindowThreadProcessId(handle)[1]
                if pid and pid != os.getpid():
                    pids.add(pid)
    except Exception:  # never let a lookup failure stop a tool; the parent walk above still applies
        log.debug("Console window lookup failed", exc_info=True)
    return pids


def _root_owner(hwnd: int) -> int:
    get_ancestor = ctypes.windll.user32.GetAncestor
    get_ancestor.restype = ctypes.c_void_p
    get_ancestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    return int(get_ancestor(hwnd, 3) or 0)  # 3 = GA_ROOTOWNER


def _is_cloaked(hwnd: int) -> bool:
    cloaked = ctypes.c_int(0)
    result = ctypes.windll.dwmapi.DwmGetWindowAttribute(
        ctypes.c_void_p(hwnd), 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked)  # 14 = DWMWA_CLOAKED
    )
    return result == 0 and cloaked.value != 0


def app_windows() -> list[WindowInfo]:
    """Visible, titled, unowned, uncloaked top-level windows that aren't part of the shell."""
    if not HAVE_WIN32:
        return []
    names = running_processes()
    found: list[WindowInfo] = []

    def visit(hwnd: int, _: object) -> bool:
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd)
            if not title or win32gui.GetWindow(hwnd, win32con.GW_OWNER):
                return True
            if win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE) & win32con.WS_EX_TOOLWINDOW:
                return True
            class_name = win32gui.GetClassName(hwnd)
            if class_name in SHELL_WINDOW_CLASSES or _is_cloaked(hwnd):
                return True
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            found.append(WindowInfo(hwnd, pid, title, class_name, names.get(pid, "")))
        except pywintypes.error:
            pass
        return True

    win32gui.EnumWindows(visit, None)
    return found


def windows_for(pids: set[int], frame_title: str | None = None) -> list[WindowInfo]:
    """Application windows owned by `pids`. Store apps are hosted by ApplicationFrameHost,
    so for those a window also matches when its title contains `frame_title`."""
    hint = frame_title.lower() if frame_title else None
    matches = []
    for window in app_windows():
        if window.pid in pids:
            matches.append(window)
        elif hint and window.process_name.lower() in FRAME_HOSTS and hint in window.title.lower():
            matches.append(window)
    return matches


def foreground_window() -> WindowInfo | None:
    """The window that currently receives keyboard input."""
    if not HAVE_WIN32:
        return None
    hwnd = win32gui.GetForegroundWindow()
    if not hwnd:
        return None
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        title, class_name = win32gui.GetWindowText(hwnd), win32gui.GetClassName(hwnd)
    except pywintypes.error:
        return None
    try:
        process_name = psutil.Process(pid).name()
    except psutil.Error:
        process_name = ""
    return WindowInfo(hwnd, pid, title, class_name, process_name)


def foreground_hwnd() -> int:
    """Cheap check of which window has keyboard focus (0 if none)."""
    return int(win32gui.GetForegroundWindow() or 0) if HAVE_WIN32 else 0


def wait_until_responsive(hwnd: int, timeout_ms: int = 2000) -> bool:
    """True once the window's UI thread is processing messages again (it answers a
    WM_NULL). False if it stays busy or hung for `timeout_ms`."""
    if os.name != "nt":  # pragma: no cover
        return True
    result = ctypes.c_size_t()
    sent = ctypes.windll.user32.SendMessageTimeoutW(
        ctypes.c_void_p(hwnd), 0x0000, 0, 0, 0x0002, timeout_ms, ctypes.byref(result))  # WM_NULL, SMTO_ABORTIFHUNG
    return bool(sent)


def wait_for_startup(pid: int, timeout_ms: int = 5000) -> None:
    """Wait for a just-started app to finish initialising (WaitForInputIdle). Only has an
    effect during startup; returns at once for an app that has been idle before."""
    if not HAVE_WIN32:
        return
    import win32event

    try:
        handle = win32api.OpenProcess(0x1000 | 0x00100000 | 0x0400, False, pid)  # query (limited) + synchronize
    except pywintypes.error:
        return
    try:
        win32event.WaitForInputIdle(handle, timeout_ms)
    except pywintypes.error:
        pass  # console apps and some hosts have no input queue to wait for
    finally:
        win32api.CloseHandle(handle)


def process_age_s(pid: int) -> float:
    try:
        import time as _time

        return _time.time() - psutil.Process(pid).create_time()
    except psutil.Error:
        return 1e9


def window_exists(hwnd: int) -> bool:
    return bool(HAVE_WIN32 and win32gui.IsWindow(hwnd) and win32gui.IsWindowVisible(hwnd))


def focus_window(hwnd: int) -> bool:
    """Best-effort bring-to-front. Returns whether the window ended up in the foreground."""
    if not HAVE_WIN32:
        return False
    try:
        if win32gui.GetForegroundWindow() == hwnd:
            return True  # already in front: nothing to do, and nothing that could disturb the app
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        # Windows only lets the process that last received input change the foreground window.
        # Borrow the input queue of the window that is in front. (A synthetic Alt tap, used before,
        # puts Win32 apps into menu mode, where the next key typed is swallowed.)
        front = win32gui.GetForegroundWindow()
        front_thread = win32process.GetWindowThreadProcessId(front)[0] if front else 0
        mine = win32api.GetCurrentThreadId()
        attached = bool(front_thread and front_thread != mine
                        and win32process.AttachThreadInput(mine, front_thread, True))
        try:
            win32gui.BringWindowToTop(hwnd)
            win32gui.SetForegroundWindow(hwnd)
        finally:
            if attached:
                win32process.AttachThreadInput(mine, front_thread, False)
        if win32gui.GetForegroundWindow() != hwnd:
            # Last resort: any input event lets this process change the foreground window.
            # F24 does nothing in practically every app.
            win32api.keybd_event(0x87, 0, 0, 0)
            win32api.keybd_event(0x87, 0, win32con.KEYEVENTF_KEYUP, 0)
            win32gui.SetForegroundWindow(hwnd)
    except pywintypes.error as exc:
        log.debug("focus_window(%s) failed: %s", hwnd, exc)
    return win32gui.GetForegroundWindow() == hwnd


def process_aumid(pid: int) -> str | None:
    """The AppUserModelID of a packaged (Store / WinUI) app's process, e.g.
    '5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App', or None. It is the same id Windows lists the app
    under, so it finds an app whose process name has nothing to do with its title (WhatsApp.Root.exe)."""
    if os.name != "nt":  # pragma: no cover
        return None
    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.GetApplicationUserModelId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_wchar_p]
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        length = ctypes.c_uint32(256)
        buffer = ctypes.create_unicode_buffer(256)
        return buffer.value if kernel32.GetApplicationUserModelId(handle, ctypes.byref(length), buffer) == 0 else None
    finally:
        kernel32.CloseHandle(handle)


def pids_by_aumid(aumid: str, processes: dict[int, str] | None = None) -> set[int]:
    """Running processes belonging to the packaged app with this AppUserModelID."""
    wanted = aumid.lower()
    processes = running_processes() if processes is None else processes
    return {pid for pid in processes if (process_aumid(pid) or "").lower() == wanted}


def post_close(hwnd: int) -> None:
    """Ask a window to close, exactly like clicking its X button (the app may prompt to save)."""
    if HAVE_WIN32:
        win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)


@contextlib.contextmanager
def com_initialized() -> Iterator[None]:
    """COM must be initialised on every thread that uses it (tools run on worker threads)."""
    if not HAVE_WIN32:
        yield
        return
    pythoncom.CoInitialize()
    try:
        yield
    finally:
        pythoncom.CoUninitialize()


# Every valid .lnk starts with HeaderSize 0x4C and the ShellLink CLSID {00021401-0000-0000-C000-000000000046}.
_LNK_HEADER = bytes.fromhex("4c000000" "0114020000000000c000000000000046")


def is_shell_link(path: str) -> bool:
    try:
        with open(path, "rb") as handle:
            return handle.read(len(_LNK_HEADER)) == _LNK_HEADER
    except OSError:
        return False


def shortcut_target(lnk_path: str) -> str | None:
    """Resolve a .lnk file to its target path (None for Store-app shortcuts or on error)."""
    # Corrupt or empty .lnk files can crash the COM shortcut parser, so check the header first.
    if not HAVE_WIN32 or not is_shell_link(lnk_path):
        return None
    try:
        with com_initialized():
            shell = win32com.client.Dispatch("WScript.Shell")
            target = shell.CreateShortcut(lnk_path).TargetPath
        return target or None
    except pywintypes.com_error:
        return None


def installed_apps() -> list[tuple[str, str]]:
    """(name, app id) for every app in Start's "All apps" list, Store apps included.
    Start one with os.startfile("shell:AppsFolder\\" + app_id)."""
    if not HAVE_WIN32:
        return []
    try:
        with com_initialized():
            folder = win32com.client.Dispatch("Shell.Application").NameSpace("shell:AppsFolder")
            if folder is None:
                return []
            return [(str(item.Name), str(item.Path)) for item in folder.Items() if item.Name and item.Path]
    except pywintypes.com_error as exc:
        log.warning("Could not list installed apps: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Synthetic keyboard input (SendInput)
# ---------------------------------------------------------------------------

VK_SHIFT, VK_CONTROL, VK_MENU, VK_RETURN = 0x10, 0x11, 0x12, 0x0D
_MODIFIER_VKS = (VK_SHIFT, VK_CONTROL, VK_MENU, 0x5B, 0x5C)  # shift, ctrl, alt, left/right Windows key
_INPUT_KEYBOARD = 1
_KEYEVENTF_EXTENDEDKEY, _KEYEVENTF_KEYUP, _KEYEVENTF_UNICODE = 0x0001, 0x0002, 0x0004
# Navigation keys must carry the "extended" flag, or apps see the numeric-keypad versions.
_EXTENDED_VKS = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E}


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _MOUSEINPUT(ctypes.Structure):  # only here so the union has the size Windows expects
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class KeyInput(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


def _key(vk: int, up: bool) -> KeyInput:
    flags = (_KEYEVENTF_KEYUP if up else 0) | (_KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_VKS else 0)
    return KeyInput(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(wVk=vk, dwFlags=flags))


def _unicode(unit: int, up: bool) -> KeyInput:
    flags = _KEYEVENTF_UNICODE | (_KEYEVENTF_KEYUP if up else 0)
    return KeyInput(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(wScan=unit, dwFlags=flags))


def combo_events(vks: Sequence[int]) -> list[KeyInput]:
    """Press keys in order and release them in reverse: [ctrl, s] -> Ctrl+S."""
    return [_key(vk, False) for vk in vks] + [_key(vk, True) for vk in reversed(vks)]


def text_events(text: str) -> list[KeyInput]:
    """Each character as a Unicode key press, independent of the keyboard layout and Caps
    Lock. A line break becomes Shift+Enter, which starts a new line without sending."""
    events: list[KeyInput] = []
    for char in text:
        if char == "\n":
            events += combo_events([VK_SHIFT, VK_RETURN])
            continue
        data = char.encode("utf-16-le")  # characters outside the BMP become two code units
        for i in range(0, len(data), 2):
            unit = int.from_bytes(data[i:i + 2], "little")
            events += [_unicode(unit, False), _unicode(unit, True)]
    return events


def send_input(events: Sequence[KeyInput]) -> bool:
    """Inject the events. False if Windows rejected them (e.g. the target runs elevated)."""
    if not events:
        return True
    if os.name != "nt":  # pragma: no cover
        return False
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(KeyInput), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT
    array = (KeyInput * len(events))(*events)
    return user32.SendInput(len(events), array, ctypes.sizeof(KeyInput)) == len(events)


def modifiers_down() -> bool:
    """Whether the user is physically holding Shift, Ctrl, Alt or the Windows key. Typed
    characters would combine with it (holding Ctrl turns "s" into Ctrl+S)."""
    if os.name != "nt":  # pragma: no cover
        return False
    return any(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000 for vk in _MODIFIER_VKS)
