"""Websites, Settings pages and laptop controls (README §22 "open website / search web").

- open_website: a web page or a web search, in the default browser. Only http(s)
  addresses are accepted.
- open_settings: a page of the Windows Settings app (Bluetooth, Wi-Fi, display...).
- system_control: volume, mute, media keys, screen brightness and locking the computer.
  Volume and brightness are read back after every change, so the reply states the actual level.
"""

from __future__ import annotations

import ctypes
import difflib
import gc
import logging
import os
import re
import time
from typing import Callable, Literal
from urllib.parse import quote_plus, urlsplit

from pydantic import Field

from app.config.settings import WebToolSettings
from app.errors import ErrorType, TaskCancelled, ToolError
from app.security.risk import RiskLevel
from app.tools import windows as win
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult

log = logging.getLogger("jarvis.tools.controls")

_OBSERVE_S = 5.0

# ---------------------------------------------------------------------------
# Websites
# ---------------------------------------------------------------------------

_SCHEME = re.compile(r"^[a-z][a-z0-9+.\-]*:(?!\d)", re.IGNORECASE)  # "javascript:", not "localhost:8000"
_DOWNLOADS = re.compile(r"\.(exe|msi|msix|appx|bat|cmd|ps1|vbs|js|jar|scr|com)$", re.IGNORECASE)


def normalize_url(raw: str) -> str:
    """'YouTube.com.' -> 'https://YouTube.com'. Only http(s) web addresses are accepted."""
    text = (raw or "").strip().strip(".,;!?\"'")
    if not text or any(c.isspace() for c in text):
        raise ToolError("Give a web address like 'youtube.com', or use search for a phrase.", ErrorType.INVALID_COMMAND)
    if "://" not in text:
        if _SCHEME.match(text):
            raise ToolError("Only web pages (http or https addresses) can be opened.", ErrorType.INVALID_COMMAND)
        text = "https://" + text
    parts = urlsplit(text)
    if parts.scheme.lower() not in ("http", "https"):
        raise ToolError("Only web pages (http or https addresses) can be opened.", ErrorType.INVALID_COMMAND)
    if "@" in parts.netloc:
        raise ToolError("Web addresses containing a user name or password aren't allowed.", ErrorType.INVALID_COMMAND)
    host = parts.hostname or ""
    if not host or ("." not in host and host != "localhost"):
        raise ToolError(f"'{raw}' doesn't look like a web address.", ErrorType.INVALID_COMMAND)
    return parts.geturl()


class OpenWebsiteArgs(ToolArgs):
    url: str = Field("", max_length=500, description="Address, e.g. 'youtube.com'.")
    search: str = Field("", max_length=300, description="Web search query, instead of url.")


class OpenWebsiteTool(Tool):
    name = "open_website"
    description = "Open a website or a web search in the browser."
    risk_level = RiskLevel.LOW
    Args = OpenWebsiteArgs

    def __init__(self, settings: WebToolSettings, opener: Callable[[str], None] | None = None,
                 foreground: Callable[[], win.WindowInfo | None] | None = None):
        self.settings = settings
        self._open = opener or os.startfile
        self._foreground = foreground or win.foreground_window

    def _address(self, args: OpenWebsiteArgs) -> tuple[str, str]:
        if bool(args.url) == bool(args.search):
            raise ToolError("Give either a web address (url) or something to search for (search).",
                            ErrorType.INVALID_COMMAND)
        if args.search:
            return self.settings.search_url.replace("{query}", quote_plus(args.search)), f"a web search for {args.search}"
        url = normalize_url(args.url)
        return url, urlsplit(url).hostname or url

    def assess_risk(self, args: OpenWebsiteArgs) -> RiskLevel:
        try:
            url, _ = self._address(args)
        except ToolError:
            return self.risk_level
        return RiskLevel.SENSITIVE if _DOWNLOADS.search(urlsplit(url).path) else self.risk_level

    def describe(self, args: OpenWebsiteArgs) -> str:
        if args.search:
            return f"search the web for {args.search}"
        return f"open {args.url}" + (" (it looks like a program download)" if _DOWNLOADS.search(args.url) else "")

    def execute(self, args: OpenWebsiteArgs, ctx: ToolContext) -> ToolResult:
        url, label = self._address(args)
        before = self._foreground()
        log.info("Opening %s", url)
        try:
            self._open(url)
        except OSError as exc:
            return ToolResult.failure(f"Windows couldn't open {label}: {exc.strerror or exc}.", ErrorType.APPLICATION)
        # Observe: the browser should come to the front, or its title should change to the new page.
        deadline = time.monotonic() + _OBSERVE_S
        while time.monotonic() < deadline:
            if ctx.cancel.sleep(0.25):
                raise TaskCancelled(ctx.cancel.reason)
            now = self._foreground()
            if now and (before is None or now.hwnd != before.hwnd or now.title != before.title):
                return ToolResult.success(f"Opened {label} in the browser.", url=url, verified=True)
        return ToolResult.success(f"Asked the browser to open {label}, but couldn't confirm it came up.",
                                  url=url, verified=False)


# ---------------------------------------------------------------------------
# Settings pages
# ---------------------------------------------------------------------------

SETTINGS_PAGES = {
    "home": "ms-settings:", "display": "ms-settings:display", "night light": "ms-settings:nightlight",
    "sound": "ms-settings:sound", "bluetooth": "ms-settings:bluetooth", "wifi": "ms-settings:network-wifi",
    "network": "ms-settings:network-status", "airplane mode": "ms-settings:network-airplanemode",
    "vpn": "ms-settings:network-vpn", "mobile hotspot": "ms-settings:network-mobilehotspot",
    "battery": "ms-settings:batterysaver", "power": "ms-settings:powersleep", "storage": "ms-settings:storagesense",
    "notifications": "ms-settings:notifications", "apps": "ms-settings:appsfeatures",
    "default apps": "ms-settings:defaultapps", "startup apps": "ms-settings:startupapps",
    "personalization": "ms-settings:personalization", "background": "ms-settings:personalization-background",
    "colors and dark mode": "ms-settings:colors", "themes": "ms-settings:themes", "lock screen": "ms-settings:lockscreen",
    "taskbar": "ms-settings:taskbar", "mouse": "ms-settings:mousetouchpad", "touchpad": "ms-settings:devices-touchpad",
    "keyboard": "ms-settings:typing", "printers": "ms-settings:printers", "date and time": "ms-settings:dateandtime",
    "language": "ms-settings:regionlanguage", "privacy": "ms-settings:privacy",
    "microphone privacy": "ms-settings:privacy-microphone", "camera privacy": "ms-settings:privacy-webcam",
    "windows update": "ms-settings:windowsupdate", "accounts": "ms-settings:yourinfo",
    "sign-in options": "ms-settings:signinoptions", "about": "ms-settings:about", "multitasking": "ms-settings:multitasking",
}
_SETTINGS_ALIASES = {
    "wi fi": "wifi", "wireless": "wifi", "internet": "network", "ethernet": "network", "dark mode": "colors and dark mode",
    "light mode": "colors and dark mode", "colors": "colors and dark mode", "colours": "colors and dark mode",
    "theme": "themes", "wallpaper": "background", "desktop background": "background", "update": "windows update",
    "updates": "windows update", "volume": "sound", "audio": "sound", "speakers": "sound", "screen": "display",
    "brightness": "display", "resolution": "display", "night mode": "night light", "blue light": "night light",
    "devices": "bluetooth", "bluetooth and devices": "bluetooth", "battery saver": "battery",
    "power and battery": "battery", "sleep": "power", "hotspot": "mobile hotspot", "flight mode": "airplane mode",
    "installed apps": "apps", "time": "date and time", "region": "language", "printer": "printers",
    "microphone": "microphone privacy", "camera": "camera privacy", "system": "home", "settings": "home",
    "your info": "accounts", "account": "accounts", "password": "sign-in options", "pin": "sign-in options",
}


def settings_page(raw: str) -> str | None:
    """'Wi-Fi settings' -> 'wifi', 'dark mode' -> 'colors and dark mode'; None if unknown."""
    text = " ".join(re.sub(r"[^a-z0-9 ]+", " ", raw.lower().replace("-", " ")).split())
    text = re.sub(r"^(the|my)\s+|\s+(settings?|page|options?)$", "", text).strip() or "home"
    for candidate in (text, text.replace(" ", "")):
        if candidate in SETTINGS_PAGES:
            return candidate
        if candidate in _SETTINGS_ALIASES:
            return _SETTINGS_ALIASES[candidate]
    names = list(SETTINGS_PAGES) + list(_SETTINGS_ALIASES)
    close = difflib.get_close_matches(text, names, n=1, cutoff=0.8)
    return (_SETTINGS_ALIASES.get(close[0], close[0])) if close else None


class OpenSettingsArgs(ToolArgs):
    # Free text rather than an enum: the page list would cost tokens on every model call.
    page: str = Field(..., min_length=1, max_length=60, description="e.g. 'bluetooth', 'wifi', 'display', 'dark mode'.")


class OpenSettingsTool(Tool):
    name = "open_settings"
    description = "Open a Windows Settings page."
    risk_level = RiskLevel.LOW
    Args = OpenSettingsArgs

    def __init__(self, opener: Callable[[str], None] | None = None):
        self._open = opener or os.startfile

    def describe(self, args: OpenSettingsArgs) -> str:
        return f"open the {settings_page(args.page) or args.page} settings"

    def execute(self, args: OpenSettingsArgs, ctx: ToolContext) -> ToolResult:
        page = settings_page(args.page)
        if page is None:
            return ToolResult.failure(f"There's no '{args.page}' settings page I know. Pages: {', '.join(SETTINGS_PAGES)}.",
                                      ErrorType.INVALID_COMMAND)
        try:
            self._open(SETTINGS_PAGES[page])
        except OSError as exc:
            return ToolResult.failure(f"Windows couldn't open Settings: {exc.strerror or exc}.", ErrorType.APPLICATION)
        deadline = time.monotonic() + _OBSERVE_S
        while time.monotonic() < deadline:
            if win.windows_for(win.pids_by_name(["SystemSettings.exe"]), frame_title="Settings"):
                return ToolResult.success(f"Opened the {page} settings.", verified=True)
            if ctx.cancel.sleep(0.25):
                raise TaskCancelled(ctx.cancel.reason)
        return ToolResult.success(f"Asked Windows to open the {page} settings, but couldn't see the window.",
                                  verified=False)


# ---------------------------------------------------------------------------
# Volume, media, brightness, lock
# ---------------------------------------------------------------------------

_MEDIA_KEYS = {"play_pause": (0xB3, "play/pause"), "next_track": (0xB0, "next track"),
               "previous_track": (0xB1, "previous track")}
_STEP = 10


class SystemBackend:
    """The real Windows calls (Core Audio via pycaw, WMI, user32). Replaced by a fake in tests."""

    def _with_endpoint(self, use: Callable):
        """Run `use(endpoint)` with the speakers' volume endpoint, on a thread whose COM is set up and torn down
        again (tools run on worker threads)."""
        try:
            from pycaw.pycaw import AudioUtilities
        except ImportError as exc:
            raise ToolError("Volume control needs the 'pycaw' package (pip install pycaw).") from exc
        with win.com_initialized():
            endpoint = AudioUtilities.GetSpeakers().EndpointVolume
            try:
                return use(endpoint)
            finally:
                del endpoint
                gc.collect()   # release the COM pointer while COM is still initialised

    def volume(self) -> tuple[int, bool]:
        return self._with_endpoint(lambda e: (round(e.GetMasterVolumeLevelScalar() * 100), bool(e.GetMute())))

    def set_volume(self, percent: int) -> None:
        self._with_endpoint(lambda e: e.SetMasterVolumeLevelScalar(percent / 100, None))

    def set_mute(self, muted: bool) -> None:
        self._with_endpoint(lambda e: e.SetMute(int(muted), None))

    @staticmethod
    def _wmi():
        import win32com.client

        return win32com.client.Dispatch("WbemScripting.SWbemLocator").ConnectServer(".", "root\\WMI")

    def brightness(self) -> int | None:
        with win.com_initialized():
            for item in self._wmi().ExecQuery("SELECT CurrentBrightness FROM WmiMonitorBrightness WHERE Active=TRUE"):
                return int(item.CurrentBrightness)
        return None

    def set_brightness(self, percent: int) -> None:
        with win.com_initialized():
            methods = list(self._wmi().ExecQuery("SELECT * FROM WmiMonitorBrightnessMethods WHERE Active=TRUE"))
            if not methods:
                raise ToolError("This screen's brightness can't be set from Windows (external monitors usually can't).",
                                ErrorType.APPLICATION)
            # Called through ExecMethod_: pywin32's late binding treats the method as a property.
            target = methods[0]
            params = target.Methods_("WmiSetBrightness").InParameters.SpawnInstance_()
            params.Properties_.Item("Timeout").Value = 0
            params.Properties_.Item("Brightness").Value = percent
            target.ExecMethod_("WmiSetBrightness", params)

    def media_key(self, vk: int) -> bool:
        return win.send_input(win.combo_events([vk]))

    def lock(self) -> bool:
        return bool(ctypes.windll.user32.LockWorkStation())


Action = Literal["status", "set_volume", "volume_up", "volume_down", "mute", "unmute", "play_pause",
                 "next_track", "previous_track", "set_brightness", "brightness_up", "brightness_down", "lock_screen"]


class SystemControlArgs(ToolArgs):
    action: Action = Field(..., description="'status' reads volume and brightness.")
    level: int | None = Field(None, ge=0, le=100, description="Percent for set_*; the amount for *_up/*_down.")


class SystemControlTool(Tool):
    name = "system_control"
    description = "Volume, mute, media playback, screen brightness, lock screen."
    risk_level = RiskLevel.LOW
    Args = SystemControlArgs

    def __init__(self, backend: SystemBackend | None = None):
        self.backend = backend or SystemBackend()

    def assess_risk(self, args: SystemControlArgs) -> RiskLevel:
        return RiskLevel.READ_ONLY if args.action == "status" else self.risk_level

    def describe(self, args: SystemControlArgs) -> str:
        level = f" to {args.level}%" if args.level is not None else ""
        return f"{args.action.replace('_', ' ')}{level}"

    def _volume_message(self, prefix: str) -> ToolResult:
        level, muted = self.backend.volume()
        return ToolResult.success(f"{prefix} Volume is {level}%{' and muted' if muted else ''}.",
                                  volume=level, muted=muted)

    def _brightness_message(self, prefix: str) -> ToolResult:
        level = self.backend.brightness()
        if level is None:
            return ToolResult.failure("Couldn't read the screen brightness.", ErrorType.UNKNOWN_STATE)
        return ToolResult.success(f"{prefix} Brightness is {level}%.", brightness=level)

    def execute(self, args: SystemControlArgs, ctx: ToolContext) -> ToolResult:
        action = args.action
        if action in ("set_volume", "set_brightness") and args.level is None:
            return ToolResult.failure(f"{action} needs a level from 0 to 100.", ErrorType.INVALID_COMMAND)
        b = self.backend

        if action == "status":
            level, muted = b.volume()
            brightness = b.brightness()
            text = f"Volume is {level}%{' (muted)' if muted else ''}."
            if brightness is not None:
                text += f" Screen brightness is {brightness}%."
            return ToolResult.success(text, volume=level, muted=muted, brightness=brightness)
        if action in ("set_volume", "volume_up", "volume_down"):
            current, _ = b.volume()
            step = args.level if args.level else _STEP
            target = {"set_volume": args.level, "volume_up": current + step, "volume_down": current - step}[action]
            b.set_volume(max(0, min(100, target)))
            if action != "volume_down":
                b.set_mute(False)  # asking for sound means wanting to hear it
            return self._volume_message("Done.")
        if action in ("mute", "unmute"):
            b.set_mute(action == "mute")
            return self._volume_message("Done.")
        if action in _MEDIA_KEYS:
            vk, label = _MEDIA_KEYS[action]
            if not b.media_key(vk):
                return ToolResult.failure("Windows blocked the media key.", ErrorType.APPLICATION)
            return ToolResult.success(f"Pressed the {label} media key (I can't see what's playing).", verified=False)
        if action in ("set_brightness", "brightness_up", "brightness_down"):
            current = b.brightness()
            if current is None:
                return ToolResult.failure("This screen's brightness can't be read or set from Windows.",
                                          ErrorType.APPLICATION)
            step = args.level if args.level else _STEP
            target = {"set_brightness": args.level, "brightness_up": current + step,
                      "brightness_down": current - step}[action]
            b.set_brightness(max(0, min(100, target)))
            return self._brightness_message("Done.")
        if action == "lock_screen":
            if not b.lock():
                return ToolResult.failure("Windows didn't lock the computer.", ErrorType.APPLICATION)
            return ToolResult.success("Locked the computer.")
        return ToolResult.failure(f"Unknown action {action}.", ErrorType.INVALID_COMMAND)  # pragma: no cover
