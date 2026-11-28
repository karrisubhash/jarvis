"""Websites, Settings pages and system controls, with Windows replaced by fakes."""

import pytest

from app.agent.cancellation import CancelToken
from app.config.settings import WebToolSettings
from app.errors import ErrorType, ToolError
from app.security.risk import RiskLevel
from app.tools import controls
from app.tools import windows as win
from app.tools.base import ToolContext
from app.tools.controls import (
    OpenSettingsArgs,
    OpenSettingsTool,
    OpenWebsiteArgs,
    OpenWebsiteTool,
    SystemControlArgs,
    SystemControlTool,
    normalize_url,
)


@pytest.fixture
def ctx():
    return ToolContext(cancel=CancelToken(), timeout_s=10)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(controls, "_OBSERVE_S", 0.6)


# -- websites --------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("youtube.com", "https://youtube.com"),
    ("YouTube.com.", "https://YouTube.com"),
    ("https://chatgpt.com/", "https://chatgpt.com/"),
    ("http://localhost:8000/docs", "http://localhost:8000/docs"),
    ("localhost:8000", "https://localhost:8000"),
    ("en.wikipedia.org/wiki/Jarvis", "https://en.wikipedia.org/wiki/Jarvis"),
])
def test_normalize_url(raw, expected):
    assert normalize_url(raw) == expected


@pytest.mark.parametrize("raw", ["javascript:alert(1)", "file:///C:/Windows/system.ini", "ftp://example.com",
                                 "mailto:a@b.com", "https://user:pw@evil.com", "hello world", "notadomain", ""])
def test_normalize_url_rejects(raw):
    with pytest.raises(ToolError):
        normalize_url(raw)


class Foreground:
    def __init__(self, changes=True):
        self.calls, self.changes = 0, changes

    def __call__(self):
        self.calls += 1
        title = "Old page" if self.calls == 1 or not self.changes else "New page"
        return win.WindowInfo(1, 1, title, "Chrome_WidgetWin_1", "chrome.exe")


def test_open_website_and_observe(ctx):
    opened = []
    tool = OpenWebsiteTool(WebToolSettings(), opener=opened.append, foreground=Foreground())
    result = tool.execute(OpenWebsiteArgs(url="youtube.com"), ctx)
    assert result.ok and result.data["verified"] and opened == ["https://youtube.com"]
    assert result.message == "Opened youtube.com in the browser."


def test_web_search(ctx):
    opened = []
    tool = OpenWebsiteTool(WebToolSettings(), opener=opened.append, foreground=Foreground())
    assert tool.execute(OpenWebsiteArgs(search="weather in Pune & rain"), ctx).ok
    assert opened == ["https://www.google.com/search?q=weather+in+Pune+%26+rain"]


def test_open_website_unconfirmed_is_reported_honestly(ctx):
    tool = OpenWebsiteTool(WebToolSettings(), opener=lambda url: None, foreground=Foreground(changes=False))
    result = tool.execute(OpenWebsiteArgs(url="example.com"), ctx)
    assert result.ok and not result.data["verified"] and "couldn't confirm" in result.message


def test_open_website_needs_exactly_one_of_url_or_search(ctx):
    tool = OpenWebsiteTool(WebToolSettings(), opener=lambda url: None, foreground=Foreground())
    for args in (OpenWebsiteArgs(), OpenWebsiteArgs(url="a.com", search="b")):
        with pytest.raises(ToolError):
            tool.execute(args, ctx)


def test_program_downloads_need_confirmation():
    tool = OpenWebsiteTool(WebToolSettings(), opener=lambda url: None)
    assert tool.assess_risk(OpenWebsiteArgs(url="example.com/setup.exe")) is RiskLevel.SENSITIVE
    assert tool.assess_risk(OpenWebsiteArgs(url="example.com/docs")) is RiskLevel.LOW


# -- settings ----------------------------------------------------------------------------

def test_open_settings_page(ctx, monkeypatch):
    opened = []
    monkeypatch.setattr(win, "pids_by_name", lambda names, processes=None: {4})
    monkeypatch.setattr(win, "windows_for", lambda pids, frame_title=None: [win.WindowInfo(4, 4, "Settings", "X", "")])
    result = OpenSettingsTool(opener=opened.append).execute(OpenSettingsArgs(page="bluetooth"), ctx)
    assert result.ok and result.data["verified"] and opened == ["ms-settings:bluetooth"]


@pytest.mark.parametrize("raw, expected", [
    ("bluetooth", "bluetooth"), ("Wi-Fi settings", "wifi"), ("WiFi", "wifi"), ("dark mode", "colors and dark mode"),
    ("the display", "display"), ("brightness", "display"), ("Windows Update", "windows update"),
    ("updates", "windows update"), ("blutooth", "bluetooth"), ("settings", "home"), ("registry", None),
])
def test_settings_page_matching(raw, expected):
    assert controls.settings_page(raw) == expected


def test_unknown_settings_page_lists_the_pages(ctx):
    opened = []
    result = OpenSettingsTool(opener=opened.append).execute(OpenSettingsArgs(page="registry"), ctx)
    assert not result.ok and "bluetooth" in result.message and opened == []


# -- volume, media, brightness, lock --------------------------------------------------

class FakeBackend:
    def __init__(self, volume=50, muted=False, brightness=60):
        self._volume, self.muted, self._brightness = volume, muted, brightness
        self.keys, self.locked = [], False

    def volume(self):
        return self._volume, self.muted

    def set_volume(self, percent):
        self._volume = percent

    def set_mute(self, muted):
        self.muted = muted

    def brightness(self):
        return self._brightness

    def set_brightness(self, percent):
        self._brightness = percent

    def media_key(self, vk):
        self.keys.append(vk)
        return True

    def lock(self):
        self.locked = True
        return True


def run(backend, ctx, action, level=None):
    return SystemControlTool(backend).execute(SystemControlArgs(action=action, level=level), ctx)


def test_volume(ctx):
    backend = FakeBackend(volume=95, muted=True)
    assert run(backend, ctx, "volume_up").message == "Done. Volume is 100%."   # clamped, unmuted
    assert run(backend, ctx, "set_volume", 30).data == {"volume": 30, "muted": False}
    assert run(backend, ctx, "mute").message == "Done. Volume is 30% and muted."
    backend.set_volume(5)
    assert run(backend, ctx, "volume_down").data["volume"] == 0
    result = run(backend, ctx, "set_volume")
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND


def test_brightness(ctx):
    backend = FakeBackend(brightness=86)
    assert run(backend, ctx, "brightness_up").message == "Done. Brightness is 96%."
    assert run(backend, ctx, "set_brightness", 40).data == {"brightness": 40}
    backend._brightness = None  # an external monitor
    assert not run(backend, ctx, "brightness_down").ok


def test_media_lock_and_status(ctx):
    backend = FakeBackend(volume=40, brightness=70)
    assert run(backend, ctx, "play_pause").ok and backend.keys == [0xB3]
    assert run(backend, ctx, "status").message == "Volume is 40%. Screen brightness is 70%."
    assert run(backend, ctx, "lock_screen").ok and backend.locked


def test_system_control_risk():
    tool = SystemControlTool(FakeBackend())
    assert tool.assess_risk(SystemControlArgs(action="status")) is RiskLevel.READ_ONLY
    assert tool.assess_risk(SystemControlArgs(action="set_volume", level=10)) is RiskLevel.LOW
