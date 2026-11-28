"""The `pc` tool with every Windows call replaced by a fake backend. Nothing here shuts down, sleeps,
changes the theme or wallpaper, empties the Recycle Bin, switches radios or kills processes."""

from datetime import datetime
from pathlib import Path

import pytest

from app.agent.cancellation import CancelToken
from app.config.settings import AppEntry
from app.errors import ErrorType, ToolError
from app.security.risk import RiskLevel
from app.tools import pc
from app.tools import windows as win
from app.tools.applications import AppResolver
from app.tools.base import ToolContext
from app.tools.capture import Image
from app.tools.pc import (
    PcArgs,
    PcTool,
    RadioInfo,
    RadioReport,
    delay_text,
    parse_radio_output,
    parse_wlan_interfaces,
    radio_script,
    size_text,
)


@pytest.fixture
def ctx():
    return ToolContext(cancel=CancelToken(), timeout_s=30)


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    monkeypatch.setattr(pc, "_now", lambda: datetime(2026, 11, 27, 9, 5, 7))


class FakeBackend:
    def __init__(self, tmp_path: Path):
        self.folders = {"home": tmp_path, "pictures": tmp_path / "Pictures", "documents": tmp_path / "Documents",
                        "desktop": tmp_path / "Desktop", "downloads": tmp_path / "Downloads",
                        "music": tmp_path / "Music", "videos": tmp_path / "Videos"}
        self.shutdown_calls: list[list[str]] = []
        self.shutdown_codes: list[int] = []
        self.scheduled: list[tuple[float, object]] = []
        self.cancelled = 0
        self.suspended = self.logged_off = 0
        self.light = (True, True)
        self.keep_theme = True
        self.wallpaper_path = r"C:\old.jpg"
        self.wallpaper_ok = True
        self.removable_drives = {"E", "Z"}   # a USB stick and a network drive
        self.foreground: win.WindowInfo | None = None
        self.captured: list[object] = []
        self.saved: list[Path] = []
        self.copied: list[Image] = []
        self.copy_fails = False
        self.opened: list[Path] = []
        self.bin = [(3, 5 * 1024**2), (0, 0)]
        self.emptied = 0
        self.usage: list[tuple[str, float, int]] = []
        self.pids: set[int] = set()
        self.names: dict[int, str] = {}
        self.own: set[int] = set()
        self.alive: set[int] = set()
        self.killed: list[dict[int, str]] = []
        self.radio_reports: list[RadioReport] = []
        self.radio_calls: list[tuple[str, str | None]] = []
        self.wlan = ""
        self.ip: str | None = "192.168.1.20"

    # power
    def run_shutdown(self, args):
        self.shutdown_calls.append(args)
        return self.shutdown_codes.pop(0) if self.shutdown_codes else 0

    def suspend(self):
        self.suspended += 1

    def log_off(self):
        self.logged_off += 1

    def later(self, delay_s, action):
        entry = (delay_s, action)
        self.scheduled.append(entry)

        def cancel():
            self.cancelled += 1
            self.scheduled.remove(entry)
        return cancel

    def fire(self):
        _, action = self.scheduled.pop(0)
        action()

    # appearance
    def theme(self):
        return self.light

    def set_theme(self, light):
        if self.keep_theme:
            self.light = (light, light)

    def wallpaper(self):
        return self.wallpaper_path

    def set_wallpaper(self, path):
        if self.wallpaper_ok:
            self.wallpaper_path = path
        return self.wallpaper_ok

    def is_fixed_drive(self, letter):
        return letter.upper() not in self.removable_drives

    # screenshots
    def known_folders(self):
        return dict(self.folders)

    def foreground_window(self):
        return self.foreground

    def capture_screen(self):
        self.captured.append("screen")
        return Image(4, 2, bytes(32))

    def capture_window(self, hwnd):
        self.captured.append(hwnd)
        return Image(2, 2, bytes(16))

    def save_png(self, image, path):
        Path(path).write_bytes(b"png")
        self.saved.append(Path(path))

    def copy_image(self, image):
        if self.copy_fails:
            raise ToolError("busy")
        self.copied.append(image)

    def open_file(self, path):
        self.opened.append(path)

    # Recycle Bin
    def recycle_bin(self):
        return self.bin[0] if not self.emptied else self.bin[1]

    def empty_recycle_bin(self):
        self.emptied += 1

    # processes
    def process_usage(self, sample_s, cancel):
        return list(self.usage)

    def app_pids(self, target, name):
        return set(self.pids)

    def process_names(self):
        return dict(self.names)

    def protected_pids(self):
        return set(self.own)

    def kill(self, expected):
        self.killed.append(dict(expected))
        return set(self.alive)

    # radios and network
    def radio(self, kind, want):
        self.radio_calls.append((kind, want))
        return self.radio_reports.pop(0)

    def wlan_interfaces(self):
        return self.wlan

    def local_ipv4(self):
        return self.ip


@pytest.fixture
def backend(tmp_path):
    return FakeBackend(tmp_path)


def resolver():
    catalog = {"chrome": AppEntry(display_name="Chrome", processes=["chrome.exe"]),
               "defender": AppEntry(processes=["MsMpEng.exe"])}
    return AppResolver(catalog, start_menu_dirs=[], use_system_lookup=False, installed_apps=lambda: [])


@pytest.fixture
def tool(backend):
    return PcTool(backend=backend, resolver=resolver(), protected_processes=["MsMpEng.exe", "svchost.exe"])


def run(tool, ctx, **kwargs):
    return tool.execute(PcArgs(**kwargs), ctx)


# -- policy --------------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs, risk, confirm", [
    ({"action": "shutdown"}, RiskLevel.SENSITIVE, True),
    ({"action": "restart"}, RiskLevel.SENSITIVE, True),
    ({"action": "sleep"}, RiskLevel.SENSITIVE, True),
    ({"action": "sign_out"}, RiskLevel.SENSITIVE, True),
    ({"action": "cancel_shutdown"}, RiskLevel.LOW, False),
    ({"action": "dark_mode"}, RiskLevel.LOW, False),
    ({"action": "light_mode"}, RiskLevel.LOW, False),
    ({"action": "screenshot"}, RiskLevel.LOW, False),
    ({"action": "empty_recycle_bin"}, RiskLevel.DESTRUCTIVE, False),
    ({"action": "wallpaper", "path": "a.jpg"}, RiskLevel.LOW, False),
    ({"action": "wifi", "state": "off"}, RiskLevel.LOW, False),
    ({"action": "wifi", "state": "status"}, RiskLevel.READ_ONLY, False),
    ({"action": "bluetooth"}, RiskLevel.READ_ONLY, False),
    ({"action": "bluetooth", "state": "on"}, RiskLevel.LOW, False),
    ({"action": "network"}, RiskLevel.READ_ONLY, False),
    ({"action": "top_processes"}, RiskLevel.READ_ONLY, False),
    ({"action": "force_quit", "application": "chrome"}, RiskLevel.SENSITIVE, True),
])
def test_risk_and_confirmation(tool, kwargs, risk, confirm):
    args = PcArgs(**kwargs)
    assert tool.assess_risk(args) is risk
    assert tool.always_confirm(args) is confirm


def test_schema_is_compact():
    schema = PcTool.input_schema()
    assert set(schema["properties"]) == {"action", "delay_s", "target", "path", "state", "application", "open"}
    assert schema["required"] == ["action"]
    assert len(PcTool.description) < 200
    with pytest.raises(Exception):
        PcArgs(action="shutdown", delay_s=4000)
    with pytest.raises(Exception):
        PcArgs(action="format_disk")


def test_describe_and_questions(tool):
    assert tool.describe(PcArgs(action="shutdown")) == "shut down the computer in 30 seconds"
    assert tool.describe(PcArgs(action="restart", delay_s=600)) == "restart the computer in 10 minutes"
    assert tool.describe(PcArgs(action="shutdown", delay_s=0)) == "shut down the computer now"
    assert tool.describe(PcArgs(action="empty_recycle_bin")) == \
        "empty the Recycle Bin, permanently deleting 3 items (5 MB)"
    assert tool.describe(PcArgs(action="wifi", state="off")) == "turn Wi-Fi off"
    assert tool.confirm_question(PcArgs(action="force_quit", application="Chrome")) == \
        "Force quit Chrome? Anything unsaved in it will be lost."
    assert "in 30 seconds" in tool.confirm_question(PcArgs(action="shutdown"))


@pytest.mark.parametrize("seconds, text", [(0, "now"), (1, "in 1 second"), (30, "in 30 seconds"),
                                           (60, "in 1 minute"), (90, "in 1 minute and 30 seconds"),
                                           (600, "in 10 minutes"), (3600, "in 1 hour")])
def test_delay_text(seconds, text):
    assert delay_text(seconds) == text


@pytest.mark.parametrize("size, text", [(512, "512 bytes"), (2048, "2 KB"), (5 * 1024**2, "5 MB"),
                                        (int(1.5 * 1024**3), "1.5 GB")])
def test_size_text(size, text):
    assert size_text(size) == text


# -- power -----------------------------------------------------------------------------------

def test_shutdown_waits_then_shuts_down_without_forcing(tool, backend, ctx):
    # Jarvis waits; `shutdown /t N` with N > 0 would force-close apps without letting them save.
    result = run(tool, ctx, action="shutdown")
    assert backend.shutdown_calls == [] and backend.scheduled[0][0] == 30
    assert result.ok and "in 30 seconds" in result.message and "say cancel shutdown" in result.message
    backend.fire()
    assert backend.shutdown_calls == [["/s", "/t", "0"]]


def test_a_new_power_request_replaces_the_pending_one(tool, backend, ctx):
    run(tool, ctx, action="shutdown")
    result = run(tool, ctx, action="restart", delay_s=600)
    assert "in 10 minutes" in result.message and [d for d, _ in backend.scheduled] == [600]
    backend.fire()
    assert backend.shutdown_calls == [["/r", "/t", "0"]]


def test_cancel_stops_a_pending_shutdown(tool, backend, ctx):
    run(tool, ctx, action="shutdown", delay_s=120)
    backend.shutdown_codes = [1116]
    result = run(tool, ctx, action="cancel_shutdown")
    assert result.message == "Cancelled the scheduled shutdown." and backend.scheduled == []
    assert backend.shutdown_calls == [["/a"]]  # nothing was ever started


def test_cancel_shutdown(tool, backend, ctx):
    result = run(tool, ctx, action="cancel_shutdown")
    assert backend.shutdown_calls == [["/a"]] and result.message == "Cancelled the scheduled shutdown."
    backend.shutdown_codes = [1116]
    assert run(tool, ctx, action="cancel_shutdown").message == "Nothing was scheduled, so there was nothing to cancel."


def test_sleep_waits_so_the_reply_can_be_spoken(tool, backend, ctx):
    result = run(tool, ctx, action="sleep")
    assert result.ok and backend.suspended == 0 and backend.scheduled[0][0] == pc.GRACE_S
    backend.fire()
    assert backend.suspended == 1


def test_cancel_stops_a_pending_sleep_or_sign_out(tool, backend, ctx):
    run(tool, ctx, action="sign_out", delay_s=60)
    backend.shutdown_codes = [1116]
    result = run(tool, ctx, action="cancel_shutdown")
    assert result.message == "Cancelled the scheduled sign out." and backend.scheduled == []
    assert backend.logged_off == 0


def test_a_cancelled_timer_that_fires_anyway_does_nothing(tool, backend, ctx):
    run(tool, ctx, action="sleep")
    _, action = backend.scheduled[0]
    backend.shutdown_codes = [1116]
    run(tool, ctx, action="cancel_shutdown")
    action()  # the race: the timer fired just as it was cancelled
    assert backend.suspended == 0


# -- appearance --------------------------------------------------------------------------------

def test_dark_and_light_mode(tool, backend, ctx):
    result = run(tool, ctx, action="dark_mode")
    assert result.message == "Dark mode is on." and backend.light == (False, False)
    assert run(tool, ctx, action="dark_mode").message == "Dark mode was already on."
    backend.light = (True, False)  # only apps are light: still switches both
    assert run(tool, ctx, action="light_mode").message == "Light mode is on." and backend.light == (True, True)
    backend.keep_theme = False
    assert not run(tool, ctx, action="dark_mode").ok


def test_wallpaper(tool, backend, ctx, tmp_path):
    picture = tmp_path / "Pictures" / "beach.jpg"
    picture.parent.mkdir()
    picture.write_bytes(b"jpg")
    result = run(tool, ctx, action="wallpaper", path="Pictures\\beach.jpg")
    assert result.ok and result.message == "The wallpaper is now beach.jpg."
    assert result.data == {"path": str(picture.resolve()), "previous": r"C:\old.jpg"}
    assert backend.wallpaper_path == str(picture.resolve())


@pytest.mark.parametrize("raw, error", [
    ("Pictures\\missing.jpg", ErrorType.NOT_FOUND),
    ("Documents\\notes.txt", ErrorType.INVALID_COMMAND),
    ("~\\.ssh\\id_rsa.png", ErrorType.PERMISSION_DENIED),
    (r"C:\Windows\System32\oobe\background.bmp", ErrorType.PERMISSION_DENIED),
])
def test_wallpaper_refusals(tool, backend, ctx, tmp_path, raw, error):
    (tmp_path / "Documents").mkdir()
    (tmp_path / "Documents" / "notes.txt").write_text("x")
    result = run(tool, ctx, action="wallpaper", path=raw)
    assert not result.ok and result.error_type is error and backend.wallpaper_path == r"C:\old.jpg"


def test_wallpaper_needs_a_path(tool, ctx):
    assert run(tool, ctx, action="wallpaper").error_type is ErrorType.INVALID_COMMAND


# -- screenshots ----------------------------------------------------------------------------------

def test_screenshot_of_the_screen(tool, backend, ctx, tmp_path):
    result = run(tool, ctx, action="screenshot")
    expected = tmp_path / "Pictures" / "Screenshots" / "Jarvis_2026-11-27_09-05-07.png"
    assert result.ok and backend.saved == [expected] and result.data["path"] == str(expected)
    assert backend.captured == ["screen"] and len(backend.copied) == 1 and backend.opened == []
    assert result.message == "Saved a screenshot of the screen in Pictures, Screenshots, and it's on the clipboard."
    # Same second again: a new name, never an overwrite.
    second = run(tool, ctx, action="screenshot", open=True)
    assert second.data["path"].endswith("Jarvis_2026-11-27_09-05-07_2.png")
    assert backend.opened == [Path(second.data["path"])] and "It's open now." in second.message


def test_screenshot_of_the_front_window(tool, backend, ctx):
    backend.foreground = win.WindowInfo(77, 5, "Doc - Notepad", "Notepad", "notepad.exe")
    result = run(tool, ctx, action="screenshot", target="window")
    assert backend.captured == [77] and result.data["target"] == "window" and "front window" in result.message
    assert (result.data["width"], result.data["height"]) == (2, 2)


def test_screenshot_window_falls_back_to_the_screen_on_the_desktop(tool, backend, ctx):
    backend.foreground = win.WindowInfo(1, 1, "", "Progman", "explorer.exe")
    result = run(tool, ctx, action="screenshot", target="window")
    assert backend.captured == ["screen"] and "whole screen" in result.message


def test_screenshot_still_saved_when_the_clipboard_is_busy(tool, backend, ctx):
    backend.copy_fails = True
    result = run(tool, ctx, action="screenshot")
    assert result.ok and not result.data["copied"] and "couldn't put it on the clipboard" in result.message


# -- Recycle Bin -------------------------------------------------------------------------------------

def test_empty_recycle_bin(tool, backend, ctx):
    assert tool.preflight(PcArgs(action="empty_recycle_bin")) is None
    result = run(tool, ctx, action="empty_recycle_bin")
    assert result.message == "Emptied the Recycle Bin: 3 items, 5 MB freed." and backend.emptied == 1


def test_empty_recycle_bin_when_already_empty(tool, backend, ctx):
    backend.bin = [(0, 0), (0, 0)]
    early = tool.preflight(PcArgs(action="empty_recycle_bin"))
    assert early.ok and early.message == "The Recycle Bin is already empty."
    assert run(tool, ctx, action="empty_recycle_bin").ok and backend.emptied == 0


def test_empty_recycle_bin_that_fails(tool, backend, ctx):
    backend.bin = [(3, 100), (3, 100)]
    assert not run(tool, ctx, action="empty_recycle_bin").ok


# -- processes ---------------------------------------------------------------------------------------

def test_top_processes_merges_by_app(tool, backend, ctx):
    gb = 1024**3
    backend.usage = [("chrome.exe", 10.0, gb), ("chrome.exe", 5.5, gb), ("Code.exe", 8.0, gb // 2),
                     ("python.exe", 2.0, 100 * 1024**2), ("svchost.exe", 0.2, 50 * 1024**2),
                     ("idle.exe", 0.0, 1024), ("", 50.0, 1)]
    result = run(tool, ctx, action="top_processes")
    assert result.message == "Most CPU: chrome 16%, Code 8% and python 2%. Most memory: chrome 2 GB, Code 512 MB and python 100 MB."
    assert result.data["cpu"][0] == {"name": "chrome", "cpu_percent": 15.5, "memory_mb": 2048, "processes": 2}
    assert len(result.data["cpu"]) == 5 and len(result.data["memory"]) == 5


def test_top_processes_idle(tool, backend, ctx):
    backend.usage = [("a.exe", 0.4, 10), ("b.exe", 0.1, 20)]
    assert run(tool, ctx, action="top_processes").message.startswith("The processor is mostly idle.")


def test_force_quit(tool, backend, ctx):
    backend.pids, backend.names = {10, 11}, {10: "chrome.exe", 11: "chrome.exe", 12: "code.exe"}
    result = run(tool, ctx, action="force_quit", application="chrome")
    assert result.ok and result.message == "Force quit Chrome." and backend.killed == [{10: "chrome.exe", 11: "chrome.exe"}]


def test_force_quit_not_running_is_answered_without_asking(tool, backend, ctx):
    early = tool.preflight(PcArgs(action="force_quit", application="chrome"))
    assert early.ok and early.message == "Chrome isn't running."
    backend.pids, backend.names = {10}, {10: "chrome.exe"}
    assert tool.preflight(PcArgs(action="force_quit", application="chrome")) is None


def test_force_quit_never_kills_protected_processes(tool, backend, ctx):
    backend.pids, backend.names = {4}, {4: "MsMpEng.exe"}
    result = run(tool, ctx, action="force_quit", application="defender")
    assert result.error_type is ErrorType.PERMISSION_DENIED and backend.killed == []
    backend.pids, backend.names = {5, 6}, {5: "svchost.exe", 6: "svchost.exe"}
    result = run(tool, ctx, action="force_quit", application="svchost")
    assert result.error_type is ErrorType.PERMISSION_DENIED and backend.killed == []


def test_force_quit_never_kills_jarvis_or_its_host(tool, backend, ctx):
    backend.pids, backend.names, backend.own = {20, 21}, {20: "Code.exe", 21: "Code.exe"}, {21, 99}
    result = run(tool, ctx, action="force_quit", application="code")
    assert result.error_type is ErrorType.PERMISSION_DENIED and "running inside it" in result.message
    assert backend.killed == []


def test_force_quit_reports_survivors(tool, backend, ctx):
    backend.pids, backend.names = {10, 11, 12}, {10: "chrome.exe", 11: "chrome.exe", 12: "chrome.exe"}
    backend.alive = {12}
    result = run(tool, ctx, action="force_quit", application="chrome")
    assert not result.ok and "1 process is still running" in result.message
    backend.alive = {10, 11, 12}
    result = run(tool, ctx, action="force_quit", application="chrome")
    assert result.error_type is ErrorType.PERMISSION_DENIED and "administrator" in result.message


def test_force_quit_validates_the_name(tool, ctx):
    assert run(tool, ctx, action="force_quit").error_type is ErrorType.INVALID_COMMAND
    early = tool.preflight(PcArgs(action="force_quit", application="C:\\Windows\\explorer.exe"))
    assert not early.ok and early.error_type is ErrorType.INVALID_COMMAND
    with pytest.raises(ToolError):
        run(tool, ctx, action="force_quit", application="C:\\Windows\\explorer.exe")


# -- radios ---------------------------------------------------------------------------------------------

def report(*radios, access="Allowed"):
    return RadioReport(access=access, radios=[RadioInfo(*r) for r in radios])


def test_wifi_status(tool, backend, ctx):
    backend.radio_reports = [report(("Wi-Fi", "On", "On"))]
    result = run(tool, ctx, action="wifi")
    assert result.message == "Wi-Fi is on." and backend.radio_calls == [("WiFi", None)]


def test_wifi_off_warns_about_the_online_ai(tool, backend, ctx):
    backend.radio_reports = [report(("Wi-Fi", "On", "Off", "Allowed"))]
    result = run(tool, ctx, action="wifi", state="off")
    assert backend.radio_calls == [("WiFi", "Off")] and result.ok
    assert "online AI won't work" in result.message and "turn on Wi-Fi" in result.message


def test_bluetooth_on_and_already_on(tool, backend, ctx):
    backend.radio_reports = [report(("Bluetooth", "Off", "On", "Allowed")), report(("Bluetooth", "On", "On"))]
    assert run(tool, ctx, action="bluetooth", state="on").message == "Bluetooth is on."
    assert run(tool, ctx, action="bluetooth", state="on").message == "Bluetooth was already on."
    assert backend.radio_calls == [("Bluetooth", "On"), ("Bluetooth", "On")]


def test_radio_problems(tool, backend, ctx):
    backend.radio_reports = [report(access="DeniedByUser"), report(), report(("Bluetooth", "Off", "Off", "DeniedBySystem")),
                             report(("Wi-Fi", "Disabled", "Disabled"))]
    assert run(tool, ctx, action="bluetooth", state="on").error_type is ErrorType.PERMISSION_DENIED
    assert run(tool, ctx, action="bluetooth").error_type is ErrorType.NOT_FOUND
    result = run(tool, ctx, action="bluetooth", state="on")
    assert not result.ok and "still off" in result.message
    assert "Device Manager" in run(tool, ctx, action="wifi").message


def test_radio_script_is_fixed_text():
    script = radio_script("WiFi", "Off")
    assert "$_.Kind -eq 'WiFi'" in script and "RadioState]::Off" in script and '"' not in script
    assert "$want = $null" in radio_script("Bluetooth", None)
    with pytest.raises(ValueError):
        radio_script("WiFi; Remove-Item", None)


def test_parse_radio_output():
    text = "access|Allowed\r\nradio|Off|Bluetooth\r\nset|Allowed|Bluetooth\r\nafter|On|Bluetooth\r\nnoise\r\n"
    parsed = parse_radio_output(text)
    assert parsed.access == "Allowed"
    assert parsed.radios == [RadioInfo(name="Bluetooth", before="Off", after="On", result="Allowed")]
    assert parse_radio_output("access|Allowed\nradio|On|My|Radio").radios[0].name == "My|Radio"


# -- network --------------------------------------------------------------------------------------------

NETSH = """
There is 1 interface on the system:

    Name                   : Wi-Fi
    Description            : Intel(R) Wi-Fi 6 AX201 160MHz
    Physical address       : aa:bb:cc:dd:ee:ff
    State                  : connected
    SSID                   : Home Net
    AP BSSID               : 11:22:33:44:55:66
    Band                   : 5 GHz
    Receive rate (Mbps)    : 1201
    Signal                 : 89%
    Profile                : Home Net

    Hosted network status  : Not available
"""


def test_parse_wlan_interfaces():
    (interface,) = parse_wlan_interfaces(NETSH)
    assert interface["ssid"] == "Home Net" and interface["signal"] == "89%" and interface["state"] == "connected"
    assert interface["ap bssid"] == "11:22:33:44:55:66" and interface["receive rate (mbps)"] == "1201"
    assert parse_wlan_interfaces("There is no wireless interface on the system.") == []


def test_network(tool, backend, ctx):
    backend.wlan = NETSH
    result = run(tool, ctx, action="network")
    assert result.message == "You're on the Wi-Fi network Home Net, signal 89%. Your local IP address is 192.168.1.20."
    assert result.data["signal_percent"] == 89 and result.data["band"] == "5 GHz"


def test_network_tolerates_missing_fields(tool, backend, ctx):
    backend.wlan = "    Name : Wi-Fi\n    State : connected\n"
    assert run(tool, ctx, action="network").message.startswith("Wi-Fi is connected.")
    backend.wlan = "    Name : Wi-Fi\n    State : disconnected\n"
    backend.ip = None
    assert run(tool, ctx, action="network").message == ("Wi-Fi isn't connected. "
                                                        "This computer doesn't seem to be on any network.")
    backend.wlan, backend.ip = "", "10.0.0.5"
    assert run(tool, ctx, action="network").message == "Your local IP address is 10.0.0.5."


def test_network_when_windows_hides_wifi_details(tool, backend, ctx):
    backend.wlan = ("Network shell commands need location permission to access WLAN information. "
                    "Turn on Location services on the Location page in Privacy & security settings.")
    result = run(tool, ctx, action="network")
    assert "Location" in result.message and result.data["wifi_connected"] is None
