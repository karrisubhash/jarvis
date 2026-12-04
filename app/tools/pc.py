"""Computer controls (`pc`): power, dark mode, screenshots, Recycle Bin, wallpaper, Wi-Fi,
Bluetooth, network info, the busiest apps and force quit.

Every real Windows call lives in `PcBackend`; tests replace it with a fake. Safety:
- shutdown, restart, sleep and sign out close the user's work and Jarvis itself: SENSITIVE and
  always confirmed. All four wait on a Jarvis timer ("cancel shutdown" stops it; at least a few
  seconds, so the reply is spoken first). Shutdown/restart then run `shutdown /t 0` without /f, so
  apps with unsaved work can still ask (any /t above 0 would imply /f and close them unasked).
- force quit never touches protected system processes or the processes Jarvis runs in, and is
  always confirmed. Emptying the Recycle Bin is DESTRUCTIVE.
- the wallpaper must be an existing image outside credential and system folders (the Windows
  wallpaper folder is allowed).
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
import socket
import subprocess
import threading
from ctypes import wintypes
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

from pydantic import Field

from app.errors import ErrorType, TaskCancelled, ToolError
from app.security.risk import RiskLevel
from app.tools import capture
from app.tools import windows as win
from app.tools.applications import AppResolver, AppTarget, app_pids, validate_app_name
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.files import credential_reason, is_system_location, known_folders, resolve_path

log = logging.getLogger("jarvis.tools.pc")

_CREATE_NO_WINDOW = 0x08000000
_SYSTEM32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
_POWERSHELL = _SYSTEM32 / "WindowsPowerShell" / "v1.0" / "powershell.exe"  # 5.1: has the WinRT projection

DEFAULT_SHUTDOWN_DELAY_S = 30
GRACE_S = 5             # sleep / sign out: time to speak the reply first
SAMPLE_S = 0.5          # CPU sampling window for top_processes
RADIO_TIMEOUT_S = 20
_now = datetime.now     # replaced in tests

# shutdown.exe exit codes
_SHUTDOWN_ALREADY_SCHEDULED = 1190
_NO_SHUTDOWN_SCHEDULED = 1116

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

# ---------------------------------------------------------------------------
# Small pure helpers (tested directly)
# ---------------------------------------------------------------------------


def delay_text(seconds: int) -> str:
    """30 -> 'in 30 seconds', 600 -> 'in 10 minutes', 90 -> 'in 1 minute and 30 seconds', 0 -> 'now'."""
    if seconds <= 0:
        return "now"

    def unit(n: int, word: str) -> str:
        return f"{n} {word}" if n == 1 else f"{n} {word}s"

    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    parts = [unit(n, w) for n, w in ((hours, "hour"), (minutes, "minute"), (secs, "second")) if n]
    return "in " + " and ".join(parts)


def size_text(size: int) -> str:
    value = float(size)
    for name in ("bytes", "KB", "MB", "GB"):
        if value < 1024 or name == "GB":
            return f"{int(value)} {name}" if name == "bytes" else f"{value:.1f} {name}".replace(".0 ", " ")
        value /= 1024
    return f"{size} bytes"  # pragma: no cover


def _plural(n: int, noun: str) -> str:
    if n == 1:
        return f"{n} {noun}"
    return f"{n} {noun}es" if noun.endswith(("s", "x", "ch")) else f"{n} {noun}s"


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


_LINE = re.compile(r"^\s*([^:]+?)\s+:\s?(.*?)\s*$")


def parse_wlan_interfaces(text: str) -> list[dict[str, str]]:
    """`netsh wlan show interfaces` (English) -> one dict per interface with lower-case keys
    ('name', 'state', 'ssid', 'signal', ...). Unknown or missing fields are simply absent."""
    interfaces: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in text.splitlines():
        match = _LINE.match(line)
        if not match:
            continue
        key, value = match.group(1).strip().lower(), match.group(2).strip()
        if key == "name" or current is None:
            current = {}
            interfaces.append(current)
        current.setdefault(key, value)
    return [i for i in interfaces if i]


def radio_script(kind: Literal["WiFi", "Bluetooth"], want: Literal["On", "Off"] | None) -> str:
    """PowerShell 5.1 script over WinRT Windows.Devices.Radios. Prints 'access|<status>', then per radio
    'radio|<state>|<name>'; when switching, 'set|<result>|<name>' and, re-read, 'after|<state>|<name>'.
    Only fixed values are put into it, never user text; it has no double quotes so it survives the
    command line as one argument."""
    if kind not in ("WiFi", "Bluetooth") or want not in (None, "On", "Off"):
        raise ValueError("bad radio request")
    ns = "Windows.Devices.Radios"
    load = ", Windows.System.Devices, ContentType=WindowsRuntime]"
    status = f"([{ns}.RadioAccessStatus])"
    radios = (f"@(Await ([{ns}.Radio]::GetRadiosAsync()) "
              f"([System.Collections.Generic.IReadOnlyList[{ns}.Radio]])) | Where-Object {{ $_.Kind -eq '{kind}' }}")
    lines = [
        "$ErrorActionPreference = 'Stop'",
        "[Console]::OutputEncoding = [Text.Encoding]::UTF8",
        "Add-Type -AssemblyName System.Runtime.WindowsRuntime",
        "$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' "
        "-and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' }"
        " | Select-Object -First 1",
        "function Await($op, [Type]$type) { $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); "
        "if (-not $t.Wait(15000)) { throw 'timed out' }; $t.Result }",
        f"$null = [{ns}.Radio{load}",
        f"$null = [{ns}.RadioState{load}",
        f"$null = [{ns}.RadioAccessStatus{load}",
        f"$access = Await ([{ns}.Radio]::RequestAccessAsync()) {status}",
        "'access|' + $access",
        f"$want = {'$null' if want is None else f'[{ns}.RadioState]::{want}'}",
        "$changed = $false",
        f"foreach ($r in @({radios})) {{ 'radio|' + $r.State + '|' + $r.Name; "
        f"if ($null -ne $want -and $r.State -ne $want) {{ $res = Await ($r.SetStateAsync($want)) {status}; "
        "'set|' + $res + '|' + $r.Name; $changed = $true } }",
        f"if ($changed) {{ Start-Sleep -Milliseconds 400; foreach ($r in @({radios})) {{ 'after|' + $r.State + '|' + $r.Name }} }}",
    ]
    return "; ".join(lines)


@dataclass
class RadioInfo:
    name: str
    before: str
    after: str
    result: str = ""  # RadioAccessStatus of the switch, '' when nothing was switched


@dataclass
class RadioReport:
    access: str = ""
    radios: list[RadioInfo] = field(default_factory=list)


def parse_radio_output(text: str) -> RadioReport:
    report = RadioReport()
    by_name: dict[str, RadioInfo] = {}
    for line in text.splitlines():
        parts = line.strip().split("|", 2)
        if len(parts) == 2 and parts[0] == "access":
            report.access = parts[1]
        elif len(parts) == 3 and parts[0] == "radio":
            info = RadioInfo(name=parts[2], before=parts[1], after=parts[1])
            report.radios.append(info)
            by_name.setdefault(parts[2], info)
        elif len(parts) == 3 and parts[0] in ("set", "after") and parts[2] in by_name:
            if parts[0] == "set":
                by_name[parts[2]].result = parts[1]
            else:
                by_name[parts[2]].after = parts[1]
    return report


# ---------------------------------------------------------------------------
# Windows calls (replaced by a fake in tests)
# ---------------------------------------------------------------------------

class _SHQUERYRBINFO(ctypes.Structure):
    if ctypes.sizeof(ctypes.c_void_p) == 4:
        _pack_ = 1  # shellapi.h packs its structures on 32-bit Windows
    _fields_ = [("cbSize", wintypes.DWORD), ("i64Size", ctypes.c_longlong), ("i64NumItems", ctypes.c_longlong)]


_PERSONALIZE = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"


class PcBackend:
    """The real Windows calls."""

    # -- power ---------------------------------------------------------------------

    def run_shutdown(self, args: list[str]) -> int:
        """Run shutdown.exe with these switches; returns its exit code."""
        try:
            done = subprocess.run([str(_SYSTEM32 / "shutdown.exe"), *args], capture_output=True, timeout=15,
                                  stdin=subprocess.DEVNULL, creationflags=_CREATE_NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ToolError(f"Windows couldn't run the shutdown command: {exc}.", ErrorType.APPLICATION) from exc
        return done.returncode

    def suspend(self) -> None:
        """Sleep (not hibernate). Returns when the computer wakes up."""
        powrprof = ctypes.WinDLL("powrprof", use_last_error=True)
        powrprof.SetSuspendState.argtypes = [wintypes.BOOLEAN, wintypes.BOOLEAN, wintypes.BOOLEAN]
        powrprof.SetSuspendState.restype = wintypes.BOOLEAN
        if not powrprof.SetSuspendState(False, False, False):
            log.warning("SetSuspendState failed: error %s", ctypes.get_last_error())

    def log_off(self) -> None:
        """Sign out like the Start menu does: apps may still ask to save their work."""
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.ExitWindowsEx.argtypes = [wintypes.UINT, wintypes.DWORD]
        user32.ExitWindowsEx.restype = wintypes.BOOL
        if not user32.ExitWindowsEx(0, 0x80000000):  # EWX_LOGOFF, SHTDN_REASON_FLAG_PLANNED
            log.warning("ExitWindowsEx failed: error %s", ctypes.get_last_error())

    def later(self, delay_s: float, action: Callable[[], None]) -> Callable[[], None]:
        """Run `action` after `delay_s` seconds on a background thread; returns a cancel function."""
        timer = threading.Timer(delay_s, action)
        timer.daemon = True
        timer.start()
        return timer.cancel

    # -- appearance ----------------------------------------------------------------

    def theme(self) -> tuple[bool, bool]:
        """(apps use light theme, Windows uses light theme). Missing values mean light (the default)."""
        import winreg

        values = []
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _PERSONALIZE) as key:
                for name in ("AppsUseLightTheme", "SystemUsesLightTheme"):
                    try:
                        values.append(bool(winreg.QueryValueEx(key, name)[0]))
                    except OSError:
                        values.append(True)
        except OSError:
            return True, True
        return values[0], values[1]

    def set_theme(self, light: bool) -> None:
        import winreg

        try:
            with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, _PERSONALIZE, 0, winreg.KEY_SET_VALUE) as key:
                for name in ("AppsUseLightTheme", "SystemUsesLightTheme"):
                    winreg.SetValueEx(key, name, 0, winreg.REG_DWORD, int(light))
        except OSError as exc:
            raise ToolError(f"Windows didn't let me change the theme: {exc.strerror or exc}.",
                            ErrorType.APPLICATION) from exc
        user32 = ctypes.WinDLL("user32")
        send = user32.SendMessageTimeoutW
        send.argtypes = [ctypes.c_void_p, wintypes.UINT, ctypes.c_size_t, ctypes.c_wchar_p, wintypes.UINT,
                         wintypes.UINT, ctypes.POINTER(ctypes.c_size_t)]
        send.restype = ctypes.c_size_t
        result = ctypes.c_size_t()
        # HWND_BROADCAST, WM_SETTINGCHANGE, SMTO_ABORTIFHUNG: open windows and the taskbar repaint.
        send(ctypes.c_void_p(0xFFFF), 0x001A, 0, "ImmersiveColorSet", 0x0002, 1000, ctypes.byref(result))

    def wallpaper(self) -> str:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        buffer = ctypes.create_unicode_buffer(1024)
        if not user32.SystemParametersInfoW(0x0073, len(buffer), buffer, 0):  # SPI_GETDESKWALLPAPER
            return ""
        return buffer.value

    def is_fixed_drive(self, letter: str) -> bool:
        """True for a disk inside this computer (not a network share, USB stick, CD or RAM disk)."""
        return ctypes.WinDLL("kernel32").GetDriveTypeW(f"{letter}:\\") == 3  # DRIVE_FIXED

    def set_wallpaper(self, path: str) -> bool:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        # SPI_SETDESKWALLPAPER, SPIF_UPDATEINIFILE | SPIF_SENDWININICHANGE
        return bool(user32.SystemParametersInfoW(0x0014, 0, ctypes.c_wchar_p(path), 0x01 | 0x02))

    # -- screenshots ---------------------------------------------------------------

    def known_folders(self) -> dict[str, Path]:
        return known_folders()

    def foreground_window(self) -> win.WindowInfo | None:
        return win.foreground_window()

    def capture_screen(self) -> capture.Image:
        return capture.capture_screen()

    def capture_window(self, hwnd: int) -> capture.Image:
        return capture.capture_window(hwnd)

    def save_png(self, image: capture.Image, path: Path) -> None:
        capture.save_png(image, path)

    def copy_image(self, image: capture.Image) -> None:
        capture.copy_image_to_clipboard(image)

    def open_file(self, path: Path) -> None:
        os.startfile(str(path))

    # -- Recycle Bin -----------------------------------------------------------------

    def recycle_bin(self) -> tuple[int, int]:
        """(items, bytes) in the Recycle Bins of all drives."""
        shell32 = ctypes.WinDLL("shell32")
        query = shell32.SHQueryRecycleBinW
        query.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(_SHQUERYRBINFO)]
        query.restype = ctypes.c_long
        info = _SHQUERYRBINFO()
        info.cbSize = ctypes.sizeof(_SHQUERYRBINFO)
        hr = query(None, ctypes.byref(info))
        if hr != 0:
            raise ToolError("Windows didn't tell me what's in the Recycle Bin.", ErrorType.APPLICATION)
        return int(info.i64NumItems), int(info.i64Size)

    def empty_recycle_bin(self) -> None:
        shell32 = ctypes.WinDLL("shell32")
        empty = shell32.SHEmptyRecycleBinW
        empty.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, wintypes.DWORD]
        empty.restype = ctypes.c_long
        hr = empty(None, None, 0x1 | 0x2 | 0x4)  # SHERB_NOCONFIRMATION | SHERB_NOPROGRESSUI | SHERB_NOSOUND
        if hr != 0:
            log.warning("SHEmptyRecycleBinW returned 0x%08X", hr & 0xFFFFFFFF)

    # -- processes -------------------------------------------------------------------

    def process_usage(self, sample_s: float, cancel: Any) -> list[tuple[str, float, int]]:
        """(process name, CPU % of the whole machine over the sample, working set bytes) per process."""
        import psutil

        procs = []
        for proc in psutil.process_iter(["name"]):
            if proc.pid == 0:  # System Idle Process
                continue
            try:
                proc.cpu_percent(None)
                procs.append(proc)
            except psutil.Error:
                continue
        if cancel.sleep(sample_s):
            raise TaskCancelled(cancel.reason)
        cores = psutil.cpu_count() or 1
        usage = []
        for proc in procs:
            try:
                with proc.oneshot():
                    usage.append((proc.info.get("name") or "", proc.cpu_percent(None) / cores, proc.memory_info().rss))
            except psutil.Error:
                continue
        return usage

    def app_pids(self, target: AppTarget | None, name: str) -> set[int]:
        return app_pids(target, name, strict=True)

    def process_names(self) -> dict[int, str]:
        return win.running_processes()

    def protected_pids(self) -> set[int]:
        return win.protected_pids()

    def kill(self, expected: dict[int, str], timeout_s: float = 3.0) -> set[int]:
        """Kill each pid whose process still has the expected name; returns the pids still running."""
        import psutil

        procs, stuck = [], set()
        for pid, name in expected.items():
            try:
                proc = psutil.Process(pid)
                if proc.name().lower() != name.lower():
                    continue  # the pid now belongs to something else
                proc.kill()
                procs.append(proc)
            except psutil.NoSuchProcess:
                continue
            except psutil.Error:
                stuck.add(pid)
        _, alive = psutil.wait_procs(procs, timeout=timeout_s)
        return stuck | {p.pid for p in alive}

    # -- radios and network ------------------------------------------------------------

    def radio(self, kind: Literal["WiFi", "Bluetooth"], want: Literal["On", "Off"] | None) -> RadioReport:
        argv = [str(_POWERSHELL), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-Command", radio_script(kind, want)]
        try:
            done = subprocess.run(argv, capture_output=True, timeout=RADIO_TIMEOUT_S, stdin=subprocess.DEVNULL,
                                  creationflags=_CREATE_NO_WINDOW)
        except subprocess.TimeoutExpired as exc:
            raise ToolError("Windows took too long to answer about the radio.", ErrorType.TIMEOUT) from exc
        except OSError as exc:
            raise ToolError(f"Windows couldn't start PowerShell: {exc.strerror or exc}.", ErrorType.APPLICATION) from exc
        report = parse_radio_output(done.stdout.decode("utf-8", errors="replace"))
        if done.returncode != 0 and not report.access:
            log.warning("Radio script failed (%s): %s", done.returncode,
                        done.stderr.decode("utf-8", errors="replace")[-500:])
            raise ToolError("Windows couldn't reach the radio controls.", ErrorType.APPLICATION)
        return report

    def wlan_interfaces(self) -> str:
        try:
            done = subprocess.run([str(_SYSTEM32 / "netsh.exe"), "wlan", "show", "interfaces"], capture_output=True,
                                  timeout=10, stdin=subprocess.DEVNULL, creationflags=_CREATE_NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.warning("netsh failed: %s", exc)
            return ""
        return done.stdout.decode("oem", errors="replace")

    def local_ipv4(self) -> str | None:
        """The address of the interface that carries the default route (no packet is sent)."""
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(("192.0.2.1", 9))  # TEST-NET-1: only a route lookup, UDP connect sends nothing
                address = sock.getsockname()[0]
                if address and not address.startswith(("0.", "127.")):
                    return address
        except OSError:
            pass
        import psutil

        stats = psutil.net_if_stats()
        for name, addresses in psutil.net_if_addrs().items():
            if not stats.get(name) or not stats[name].isup:
                continue
            for address in addresses:
                if address.family == socket.AF_INET and not address.address.startswith(("127.", "169.254.")):
                    return address.address
        return None


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------

Action = Literal["shutdown", "restart", "cancel_shutdown", "sleep", "sign_out", "dark_mode", "light_mode",
                 "screenshot", "empty_recycle_bin", "wallpaper", "wifi", "bluetooth", "network",
                 "top_processes", "force_quit"]

_RISK: dict[str, RiskLevel] = {
    "shutdown": RiskLevel.SENSITIVE, "restart": RiskLevel.SENSITIVE, "sleep": RiskLevel.SENSITIVE,
    "sign_out": RiskLevel.SENSITIVE, "cancel_shutdown": RiskLevel.LOW, "dark_mode": RiskLevel.LOW,
    "light_mode": RiskLevel.LOW, "screenshot": RiskLevel.LOW, "empty_recycle_bin": RiskLevel.DESTRUCTIVE,
    "wallpaper": RiskLevel.LOW, "wifi": RiskLevel.LOW, "bluetooth": RiskLevel.LOW, "network": RiskLevel.READ_ONLY,
    "top_processes": RiskLevel.READ_ONLY, "force_quit": RiskLevel.SENSITIVE,
}
_ALWAYS_CONFIRM = {"shutdown", "restart", "sleep", "sign_out", "force_quit"}
_RADIO = {"wifi": ("WiFi", "Wi-Fi"), "bluetooth": ("Bluetooth", "Bluetooth")}


class PcArgs(ToolArgs):
    action: Action
    delay_s: int | None = Field(None, ge=0, le=3600, description="Seconds to wait (shutdown, restart, sleep).")
    target: Literal["screen", "window"] | None = Field(None, description="Screenshot: screen or front window.")
    path: str | None = Field(None, min_length=1, max_length=500, description="Image for wallpaper.")
    state: Literal["on", "off", "status"] | None = Field(None, description="For wifi/bluetooth.")
    application: str | None = Field(None, min_length=1, max_length=80, description="App for force_quit.")
    open: bool = Field(False, description="Open the screenshot.")


class PcTool(Tool):
    name = "pc"
    description = ("Computer: shut down, restart, sleep (the PC, not Jarvis), sign out, dark/light mode, screenshot, "
                   "empty Recycle Bin, wallpaper, Wi-Fi, Bluetooth, network info, busiest apps, force quit an app.")
    risk_level = RiskLevel.LOW  # raised or lowered per action in assess_risk
    Args = PcArgs
    timeout_s = 30
    exclusive_gui = False
    parallel_safe = False

    def __init__(self, backend: PcBackend | None = None, resolver: AppResolver | None = None,
                 protected_processes: Iterable[str] = ()):
        self.backend = backend or PcBackend()
        self._resolver = resolver
        self._protected = {p.lower() for p in protected_processes}
        self._pending: tuple[str, Callable[[], None]] | None = None  # a scheduled sleep / sign out
        self._lock = threading.Lock()

    @property
    def resolver(self) -> AppResolver:
        if self._resolver is None:
            self._resolver = AppResolver({})
        return self._resolver

    # -- policy ----------------------------------------------------------------------

    def assess_risk(self, args: PcArgs) -> RiskLevel:
        if args.action in _RADIO and args.state in (None, "status"):
            return RiskLevel.READ_ONLY
        return _RISK[args.action]

    def always_confirm(self, args: PcArgs) -> bool:
        return args.action in _ALWAYS_CONFIRM

    def preflight(self, args: PcArgs) -> ToolResult | None:
        try:
            if args.action == "empty_recycle_bin" and self.backend.recycle_bin()[0] == 0:
                return ToolResult.success("The Recycle Bin is already empty.", items=0, bytes=0)
            if args.action == "force_quit" and args.application:
                label, _, pids = self._locate(args.application)
                if not pids:
                    return ToolResult.success(f"{label} isn't running.", running=False)
        except ToolError as exc:
            return ToolResult.failure(str(exc), exc.error_type)  # e.g. a path instead of an app name
        except Exception:
            return None
        return None

    def confirm_question(self, args: PcArgs) -> str | None:
        delay = self._delay(args)
        if args.action == "shutdown":
            return f"Shut down the computer {delay_text(delay)}? Unsaved work in open apps may be lost."
        if args.action == "restart":
            return f"Restart the computer {delay_text(delay)}? Unsaved work in open apps may be lost."
        if args.action == "sleep":
            return "Put the computer to sleep?"
        if args.action == "sign_out":
            return "Sign out of Windows? Your apps will close."
        if args.action == "force_quit" and args.application:
            return f"Force quit {args.application}? Anything unsaved in it will be lost."
        return None

    def describe(self, args: PcArgs) -> str:
        action, delay = args.action, self._delay(args)
        if action == "shutdown":
            return f"shut down the computer {delay_text(delay)}"
        if action == "restart":
            return f"restart the computer {delay_text(delay)}"
        if action == "sleep":
            return "put the computer to sleep"
        if action == "sign_out":
            return "sign you out of Windows, closing your apps"
        if action == "cancel_shutdown":
            return "cancel the scheduled shutdown"
        if action in ("dark_mode", "light_mode"):
            return f"turn on {action.replace('_', ' ')}"
        if action == "screenshot":
            return f"take a screenshot of the {'front window' if args.target == 'window' else 'screen'}"
        if action == "empty_recycle_bin":
            try:
                count, size = self.backend.recycle_bin()
                return f"empty the Recycle Bin, permanently deleting {_plural(count, 'item')} ({size_text(size)})"
            except Exception:
                return "empty the Recycle Bin, permanently deleting everything in it"
        if action == "wallpaper":
            return f"change the desktop wallpaper to {Path(args.path).name if args.path else 'a picture'}"
        if action in _RADIO:
            label = _RADIO[action][1]
            return f"turn {label} {args.state}" if args.state in ("on", "off") else f"check {label}"
        if action == "network":
            return "check the network connection"
        if action == "top_processes":
            return "check which apps use the most CPU and memory"
        if action == "force_quit":
            return f"force quit {args.application or 'an app'}; anything unsaved in it is lost"
        return f"run pc {action}"  # pragma: no cover

    @staticmethod
    def _delay(args: PcArgs) -> int:
        if args.delay_s is not None:
            return args.delay_s
        return DEFAULT_SHUTDOWN_DELAY_S if args.action in ("shutdown", "restart") else GRACE_S

    # -- execution ---------------------------------------------------------------------

    def execute(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        handler = getattr(self, f"_do_{args.action}")
        return handler(args, ctx)

    # power

    def _power(self, args: PcArgs, switch: str, verb: str) -> ToolResult:
        """Jarvis waits out the delay itself, then runs `shutdown /t 0`. Windows treats any `/t` above 0
        as `/f` (force: apps are closed without being asked to save); with /t 0 and no /f an app with
        unsaved work can still stop the shutdown and ask. A new request replaces a pending one."""
        delay = max(self._delay(args), GRACE_S)  # at least long enough to say the reply

        def go() -> None:
            try:
                code = self.backend.run_shutdown([switch, "/t", "0"])
                if code != 0:
                    log.warning("shutdown %s failed with code %s", switch, code)
            except ToolError as exc:
                log.warning("shutdown %s failed: %s", switch, exc)

        self._schedule("restart" if switch == "/r" else "shutdown", delay, go)
        return ToolResult.success(f"The computer will {verb} {delay_text(delay)}. Apps can still ask to save. "
                                  "To stop it, say cancel shutdown.", delay_s=delay)

    def _do_shutdown(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        return self._power(args, "/s", "shut down")

    def _do_restart(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        return self._power(args, "/r", "restart")

    def _schedule(self, kind: str, delay: int, action: Callable[[], None]) -> None:
        def run() -> None:
            with self._lock:
                if self._pending is None or self._pending[0] != kind:
                    return
                self._pending = None
            action()

        with self._lock:
            if self._pending is not None:
                self._pending[1]()
            self._pending = (kind, self.backend.later(delay, run))

    def _do_sleep(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        delay = self._delay(args)
        self._schedule("sleep", delay, self.backend.suspend)
        tail = " To stop it, say cancel shutdown." if delay >= 30 else ""
        return ToolResult.success(f"The computer will go to sleep {delay_text(max(delay, 1))}.{tail}", delay_s=delay)

    def _do_sign_out(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        delay = self._delay(args)
        self._schedule("sign out", delay, self.backend.log_off)
        tail = " To stop it, say cancel shutdown." if delay >= 30 else ""
        return ToolResult.success(f"Signing you out {delay_text(max(delay, 1))}. Apps may ask to save first.{tail}",
                                  delay_s=delay)

    def cancel_pending(self) -> str | None:
        """Cancel a scheduled shutdown / restart / sleep / sign out (the kill switch and 'stop everything'
        call this). Returns what was cancelled, or None when nothing was pending."""
        with self._lock:
            if self._pending is None:
                return None
            kind, cancel = self._pending
            self._pending = None
        cancel()
        return kind

    def _do_cancel_shutdown(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        cancelled: list[str] = []
        with self._lock:
            if self._pending is not None:
                kind, cancel = self._pending
                cancel()
                self._pending = None
                cancelled.append(kind)
        code = self.backend.run_shutdown(["/a"])
        if code == 0:
            cancelled.insert(0, "shutdown")
        elif code != _NO_SHUTDOWN_SCHEDULED and not cancelled:
            return ToolResult.failure(f"Windows couldn't cancel it (error {code}).", ErrorType.APPLICATION)
        if not cancelled:
            return ToolResult.success("Nothing was scheduled, so there was nothing to cancel.", cancelled=[])
        return ToolResult.success(f"Cancelled the scheduled {_join(cancelled)}.", cancelled=cancelled)

    # appearance

    def _theme(self, light: bool) -> ToolResult:
        name = "Light mode" if light else "Dark mode"
        apps, system = self.backend.theme()
        if apps == light and system == light:
            return ToolResult.success(f"{name} was already on.", changed=False)
        self.backend.set_theme(light)
        if self.backend.theme() != (light, light):
            return ToolResult.failure(f"I switched to {name.lower()}, but Windows didn't keep the setting.",
                                      ErrorType.UNKNOWN_STATE)
        return ToolResult.success(f"{name} is on.", changed=True)

    def _do_dark_mode(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        return self._theme(light=False)

    def _do_light_mode(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        return self._theme(light=True)

    def _do_wallpaper(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        if not args.path:
            return ToolResult.failure("Say which picture to use as the wallpaper.", ErrorType.INVALID_COMMAND)
        # Before anything touches the path: even resolving a UNC path contacts that host and sends it credentials.
        raw = os.path.expandvars(args.path.strip().strip("\"'").strip()).replace("/", "\\")
        if raw.startswith("\\\\") or (raw[1:2] == ":" and raw[0].isalpha() and not self.backend.is_fixed_drive(raw[0])):
            return ToolResult.failure("That picture isn't on a disk inside this computer, so I won't use it.",
                                      ErrorType.PERMISSION_DENIED)
        folders = self.backend.known_folders()
        path = resolve_path(args.path, home=folders.get("home"), folders=folders)
        if credential_reason(path):
            return ToolResult.failure("That is a credential or key location, so I won't use it.",
                                      ErrorType.PERMISSION_DENIED)
        windows_dir = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        if is_system_location(path) and not _is_under(path, windows_dir / "Web"):
            return ToolResult.failure("That is inside a protected Windows folder, so I won't use it.",
                                      ErrorType.PERMISSION_DENIED)
        if path.suffix.lower() not in _IMAGE_SUFFIXES:
            return ToolResult.failure("The wallpaper has to be a JPG, PNG or BMP picture.", ErrorType.INVALID_COMMAND)
        if not path.is_file():
            return ToolResult.failure(f"I couldn't find the picture {path.name}.", ErrorType.NOT_FOUND)
        previous = self.backend.wallpaper()
        if not self.backend.set_wallpaper(str(path)):
            return ToolResult.failure("Windows didn't accept that picture as the wallpaper.", ErrorType.APPLICATION)
        return ToolResult.success(f"The wallpaper is now {path.name}.", path=str(path), previous=previous or None)

    # screenshots

    def _do_screenshot(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        b = self.backend
        target, note = args.target or "screen", ""
        if target == "window":
            window = b.foreground_window()
            if window is None or window.class_name in win.SHELL_WINDOW_CLASSES:
                target, note = "screen", " No app window was in front, so I took the whole screen."
                image = b.capture_screen()
            else:
                image = b.capture_window(window.hwnd)
        else:
            image = b.capture_screen()
        folder = Path(b.known_folders()["pictures"]) / "Screenshots"
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return ToolResult.failure(f"I couldn't create the Screenshots folder: {exc.strerror or exc}.",
                                      ErrorType.APPLICATION)
        stem = f"Jarvis_{_now():%Y-%m-%d_%H-%M-%S}"
        path, n = folder / f"{stem}.png", 2
        while path.exists():
            path, n = folder / f"{stem}_{n}.png", n + 1
        b.save_png(image, path)
        try:
            b.copy_image(image)
            copied = True
        except ToolError as exc:
            log.info("Screenshot not copied to the clipboard: %s", exc)
            copied = False
        opened = False
        if args.open:
            try:
                b.open_file(path)
                opened = True
            except OSError as exc:
                log.info("Couldn't open the screenshot: %s", exc)
        what = "the front window" if target == "window" else "the screen"
        message = f"Saved a screenshot of {what} in Pictures, Screenshots"
        message += ", and it's on the clipboard." if copied else ". I couldn't put it on the clipboard."
        if args.open:
            message += " It's open now." if opened else " I couldn't open it."
        return ToolResult.success(message + note, path=str(path), width=image.width, height=image.height,
                                  target=target, copied=copied, opened=opened)

    # Recycle Bin

    def _do_empty_recycle_bin(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        count, size = self.backend.recycle_bin()
        if count == 0:
            return ToolResult.success("The Recycle Bin is already empty.", items=0, bytes=0)
        self.backend.empty_recycle_bin()
        left, left_size = self.backend.recycle_bin()
        if left >= count:
            return ToolResult.failure("Windows didn't empty the Recycle Bin.", ErrorType.APPLICATION, items=left)
        freed_items, freed = count - left, max(size - left_size, 0)
        message = f"Emptied the Recycle Bin: {_plural(freed_items, 'item')}, {size_text(freed)} freed."
        if left:
            message += f" {_plural(left, 'item')} couldn't be deleted."
        return ToolResult.success(message, items=freed_items, bytes=freed, remaining=left)

    # processes

    def _do_top_processes(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        merged: dict[str, dict[str, Any]] = {}
        for name, cpu, rss in self.backend.process_usage(SAMPLE_S, ctx.cancel):
            label = name[:-4] if name.lower().endswith(".exe") else name
            if not label:
                continue
            entry = merged.setdefault(label.lower(), {"name": label, "cpu": 0.0, "memory": 0, "processes": 0})
            entry["cpu"] += cpu
            entry["memory"] += rss
            entry["processes"] += 1
        apps = list(merged.values())
        by_cpu = sorted(apps, key=lambda a: a["cpu"], reverse=True)[:5]
        by_memory = sorted(apps, key=lambda a: a["memory"], reverse=True)[:5]

        def row(app: dict[str, Any]) -> dict[str, Any]:
            return {"name": app["name"], "cpu_percent": round(app["cpu"], 1),
                    "memory_mb": round(app["memory"] / 1024**2), "processes": app["processes"]}

        busy = [f"{a['name']} {a['cpu']:.0f}%" for a in by_cpu[:3] if a["cpu"] >= 1]
        text = f"Most CPU: {_join(busy)}." if busy else "The processor is mostly idle."
        heavy = [f"{a['name']} {size_text(a['memory'])}" for a in by_memory[:3]]
        if heavy:
            text += f" Most memory: {_join(heavy)}."
        return ToolResult.success(text, cpu=[row(a) for a in by_cpu], memory=[row(a) for a in by_memory])

    def _locate(self, raw: str) -> tuple[str, AppTarget | None, set[int]]:
        name = validate_app_name(raw)
        target = self.resolver.resolve(name)
        return (target.name if target else name), target, self.backend.app_pids(target, name)

    def _do_force_quit(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        if not args.application:
            return ToolResult.failure("Say which app to force quit.", ErrorType.INVALID_COMMAND)
        label, target, pids = self._locate(args.application)
        protected = f"{label} is a protected system process, so I won't force quit it."
        if target is not None and any(p.lower() in self._protected for p in target.processes):
            return ToolResult.failure(protected, ErrorType.PERMISSION_DENIED)
        names = self.backend.process_names()
        allowed = {pid: names[pid] for pid in pids if pid in names and names[pid].lower() not in self._protected}
        if pids and not allowed and any(names.get(pid, "").lower() in self._protected for pid in pids):
            return ToolResult.failure(protected, ErrorType.PERMISSION_DENIED)
        if not allowed:
            return ToolResult.success(f"{label} isn't running.", running=False)
        if set(allowed) & self.backend.protected_pids():
            return ToolResult.failure(f"I can't force quit {label} because I'm running inside it.",
                                      ErrorType.PERMISSION_DENIED)
        ctx.cancel.raise_if_cancelled()
        alive = self.backend.kill(allowed)
        if alive >= set(allowed):
            return ToolResult.failure(f"Windows wouldn't let me end {label}. It may be running as administrator.",
                                      ErrorType.PERMISSION_DENIED, still_running=len(alive))
        if alive:
            verb = "is" if len(alive) == 1 else "are"
            return ToolResult.failure(f"I ended most of {label}, but {_plural(len(alive), 'process')} {verb} "
                                      "still running.", ErrorType.APPLICATION, still_running=len(alive))
        return ToolResult.success(f"Force quit {label}.", ended_processes=len(allowed))

    # radios and network

    def _radio(self, args: PcArgs) -> ToolResult:
        kind, label = _RADIO[args.action]
        state = args.state or "status"
        want: Literal["On", "Off"] | None = None if state == "status" else ("On" if state == "on" else "Off")
        report = self.backend.radio(kind, want)
        if report.access and report.access != "Allowed":
            return ToolResult.failure(f"Windows isn't letting apps switch {label}. Allow it under Settings, Privacy, "
                                      "Radios.", ErrorType.PERMISSION_DENIED, access=report.access)
        if not report.radios:
            return ToolResult.failure(f"I couldn't find a {label} radio on this computer.", ErrorType.NOT_FOUND)
        afters = [r.after for r in report.radios]
        now_on = "On" in afters
        if want is None:
            if now_on:
                return ToolResult.success(f"{label} is on.", on=True)
            if "Disabled" in afters:
                return ToolResult.success(f"{label} is turned off in Device Manager or by a hardware switch.",
                                          on=False, disabled=True)
            return ToolResult.success(f"{label} is off.", on=False)
        if all(r.before == want for r in report.radios):
            return ToolResult.success(f"{label} was already {state}.", on=now_on, changed=False)
        denied = [r.result for r in report.radios if r.result and r.result != "Allowed"]
        if (want == "On") != now_on:
            reason = " Windows refused." if denied else ""
            if "Disabled" in afters:
                reason = f" The {label} adapter is disabled in Device Manager or by a hardware switch."
            return ToolResult.failure(f"I asked Windows to turn {label} {state}, but it's still "
                                      f"{'on' if now_on else 'off'}.{reason}", ErrorType.UNKNOWN_STATE, on=now_on)
        message = f"{label} is {state}."
        if args.action == "wifi" and want == "Off":
            message += " My online AI won't work until it's back on, but you can still say turn on Wi-Fi."
        return ToolResult.success(message, on=now_on, changed=True)

    def _do_wifi(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        return self._radio(args)

    def _do_bluetooth(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        return self._radio(args)

    def _do_network(self, args: PcArgs, ctx: ToolContext) -> ToolResult:
        text = self.backend.wlan_interfaces()
        interfaces = parse_wlan_interfaces(text)
        connected = next((i for i in interfaces if i.get("state", "").lower() == "connected"), None)
        data: dict[str, Any] = {"wifi_connected": connected is not None}
        parts: list[str] = []
        if connected is not None:
            ssid = connected.get("ssid") or connected.get("profile") or ""
            signal = connected.get("signal", "")
            match = re.match(r"(\d+)\s*%", signal)
            data.update(ssid=ssid or None, signal_percent=int(match.group(1)) if match else None,
                        band=connected.get("band") or None)
            if ssid:
                parts.append(f"You're on the Wi-Fi network {ssid}" + (f", signal {match.group(1)}%." if match else "."))
            else:
                parts.append("Wi-Fi is connected" + (f", signal {match.group(1)}%." if match else "."))
        elif "location" in text.lower() and "permission" in text.lower():
            parts.append("Windows hides the Wi-Fi details unless Location is turned on in privacy settings.")
            data["wifi_connected"] = None
        elif interfaces:
            parts.append("Wi-Fi isn't connected.")
        ip = self.backend.local_ipv4()
        data["ip"] = ip
        if ip:
            parts.append(f"Your local IP address is {ip}.")
        elif connected is None:
            parts.append("This computer doesn't seem to be on any network.")
        return ToolResult.success(" ".join(parts), **data)


def _is_under(path: Path, root: Path) -> bool:
    a = [os.path.normcase(p) for p in path.parts]
    b = [os.path.normcase(p) for p in root.parts]
    return len(a) >= len(b) and a[: len(b)] == b
