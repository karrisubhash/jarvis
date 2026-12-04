"""Application tool tests against a simulated desktop (no real apps are touched)."""

import pytest

from app.agent.cancellation import CancelToken
from app.config.settings import AppEntry, ApplicationToolSettings
from app.errors import ErrorType, ToolError
from app.security.risk import RiskLevel
from app.tools import applications
from app.tools import windows as win
from app.tools.applications import (
    AppNameArgs,
    AppResolver,
    CloseAppArgs,
    CloseApplicationTool,
    IsApplicationRunningTool,
    OpenAppArgs,
    OpenApplicationTool,
    match_windows,
    normalize,
    process_matches_name,
    validate_app_name,
)
from app.tools.base import ToolContext


# -- names --------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("The V.S.-Code app", "vs code"),
    ("v s code", "vs code"),
    ("Paint 3D", "paint 3d"),
    ("  Google   Chrome ", "google chrome"),
    ("Notepad++", "notepad++"),
    ("my Spotify application", "spotify"),
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize("bad", [
    r"C:\Windows\System32\cmd.exe", "notepad & del *", "calc; shutdown /s", "../secrets", "",
    "x" * 81, "powershell -c `whoami`", "%COMSPEC%", "app|other",
])
def test_validate_rejects_paths_and_shell_syntax(bad):
    with pytest.raises(ToolError) as info:
        validate_app_name(bad)
    assert info.value.error_type is ErrorType.INVALID_COMMAND


@pytest.mark.parametrize("good", ["Notepad++", "Paint 3D", "VS Code", "Microsoft Teams (work or school)"])
def test_validate_accepts_app_names(good):
    assert validate_app_name(good) == good


def test_process_matching():
    assert process_matches_name("Spotify.exe", "Spotify", strict=True)
    assert process_matches_name("ms-teams.exe", "Microsoft Teams", strict=False)
    assert not process_matches_name("ms-teams.exe", "Microsoft Teams", strict=True)
    assert not process_matches_name("MicrosoftEdgeUpdate.exe", "Microsoft Teams", strict=False)


# -- resolution -----------------------------------------------------------------

@pytest.fixture
def start_menu(tmp_path):
    folder = tmp_path / "Start Menu"
    (folder / "Python 3.13").mkdir(parents=True)
    for name in ["Spotify.lnk", "Uninstall Spotify.lnk", "Microsoft Teams.lnk", "Python 3.13/Python 3.13 (64-bit).lnk",
                 "Python 3.13/Python 3.13 Module Docs (64-bit).lnk", "Slack.lnk"]:
        (folder / name).write_bytes(b"")
    return folder


@pytest.fixture
def fake_exe(tmp_path):
    exe = tmp_path / "bin" / "Code.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"")
    return exe


INSTALLED = [
    ("WhatsApp", "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"),
    ("Camera", "Microsoft.WindowsCamera_8wekyb3d8bbwe!App"),
    ("Spotify", "SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify"),
    ("WSL Settings", r"{6D809377-6AF0-444B-8957-A3773F02200E}\WSL\wslsettings\wslsettings.exe"),
    ("Uninstall Foo", "Foo.Uninstaller"),
]


def make_resolver(start_menu, fake_exe, installed=None):
    catalog = {
        "vscode": AppEntry(display_name="VS Code", aliases=["vs code", "visual studio code"],
                           launch=[r"%NOPE_NOT_SET%\Code.exe", str(fake_exe)], processes=["Code.exe"]),
        "settings": AppEntry(launch=["ms-settings:"], processes=["SystemSettings.exe"]),
        "slack": AppEntry(aliases=["slack app"], processes=["slack.exe"]),
        "word": AppEntry(processes=["WINWORD.EXE"]),
        "registry editor": AppEntry(aliases=["regedit"], launch=[str(fake_exe)], risk="sensitive"),
    }
    return AppResolver(catalog, start_menu_dirs=[start_menu], use_system_lookup=False,
                       installed_apps=installed or (lambda: list(INSTALLED)))


def test_installed_store_apps(start_menu, fake_exe):
    resolver = make_resolver(start_menu, fake_exe)
    whatsapp = resolver.resolve("whats app")
    assert (whatsapp.name, whatsapp.kind, whatsapp.source) == ("WhatsApp", "uri", "installed_apps")
    assert whatsapp.launch == r"shell:AppsFolder\5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"
    assert whatsapp.processes == ()                          # unknown for Store apps
    assert resolver.resolve("wsl settings").processes == ("wslsettings.exe",)
    assert resolver.resolve("spotify").source == "start_menu"  # a shortcut still wins: it gives the .exe
    # An exact installed name beats a partial shortcut match ("Microsoft Teams" contains "teams").
    resolver._installed = {**resolver.installed(), "teams": ("Teams", "MSTeams_8wekyb3d8bbwe!MSTeams")}
    assert resolver.resolve("teams").name == "Teams"
    assert resolver.resolve("uninstall foo") is None
    assert "Camera" in resolver.suggestions("camra")


def test_installed_list_is_reread_for_newly_installed_apps(start_menu, fake_exe):
    apps, calls = list(INSTALLED), []

    def lister():
        calls.append(1)
        return list(apps)

    resolver = make_resolver(start_menu, fake_exe, installed=lister)
    assert resolver.resolve("zoom") is None and len(calls) == 1  # fresh list: not re-read
    apps.append(("Zoom Workplace", "zoom.us.Zoom"))
    resolver._installed_at -= 3600                                # a minute or more later
    assert resolver.resolve("zoom").name == "Zoom Workplace" and len(calls) == 2


def test_catalog_resolution(start_menu, fake_exe):
    resolver = make_resolver(start_menu, fake_exe)
    target = resolver.resolve("Visual Studio Code")
    assert (target.name, target.launch, target.kind, target.source) == ("VS Code", str(fake_exe), "exe", "catalog")
    assert resolver.resolve("V.S.-Code").name == "VS Code"
    assert resolver.resolve("settings").kind == "uri"
    assert resolver.resolve("regedit").risk is RiskLevel.SENSITIVE


def test_catalog_entry_without_launch_falls_back_to_start_menu(start_menu, fake_exe):
    resolver = make_resolver(start_menu, fake_exe)
    slack = resolver.resolve("slack")
    assert slack.source == "catalog+start_menu" and slack.launch.endswith("Slack.lnk")
    assert slack.processes == ("slack.exe",)
    word = resolver.resolve("word")
    assert word.launch is None and word.processes == ("WINWORD.EXE",)


@pytest.mark.parametrize("query, shortcut", [
    ("spotify", "Spotify"),
    ("spotfy", "Spotify"),           # STT typo -> close match
    ("python", "Python 3.13 (64-bit)"),
    ("teams", "Microsoft Teams"),
])
def test_start_menu_resolution(start_menu, fake_exe, query, shortcut):
    target = make_resolver(start_menu, fake_exe).resolve(query)
    assert target.name == shortcut and target.kind == "shortcut" and target.source == "start_menu"


def test_unknown_app_and_suggestions(start_menu, fake_exe):
    resolver = make_resolver(start_menu, fake_exe)
    assert resolver.resolve("zzzzzz") is None
    assert "Uninstall Spotify" not in {p.stem for p in resolver.shortcuts().values()}
    assert "Spotify" in resolver.suggestions("spotifi")


# -- tools on a simulated desktop -----------------------------------------------

class FakeDesktop:
    def __init__(self, monkeypatch):
        self.processes: dict[int, str] = {}
        self.windows: list[win.WindowInfo] = []
        self.own: set[int] = set()
        self.focused, self.closed, self.launched = [], [], []
        self.on_launch = None
        self.windows_close = True
        monkeypatch.setattr(win, "running_processes", lambda: dict(self.processes))
        monkeypatch.setattr(win, "app_windows", lambda: list(self.windows))
        monkeypatch.setattr(win, "windows_for", self._windows_for)
        monkeypatch.setattr(win, "focus_window", lambda hwnd: self.focused.append(hwnd) or True)
        monkeypatch.setattr(win, "post_close", self._post_close)
        monkeypatch.setattr(win, "window_exists", lambda hwnd: any(w.hwnd == hwnd for w in self.windows))
        monkeypatch.setattr(win, "protected_pids", lambda: set(self.own))
        monkeypatch.setattr(applications, "launch", self._launch)

    def add(self, pid, name, title=None):
        self.processes[pid] = name
        if title:
            self.windows.append(win.WindowInfo(hwnd=pid * 10, pid=pid, title=title, class_name="X", process_name=name))

    def _windows_for(self, pids, frame_title=None):
        hint = (frame_title or "").lower()
        return [w for w in self.windows if w.pid in pids or (
            hint and w.process_name.lower() in win.FRAME_HOSTS and hint in w.title.lower())]

    def _post_close(self, hwnd):
        self.closed.append(hwnd)
        if self.windows_close:
            self.windows = [w for w in self.windows if w.hwnd != hwnd]

    def _launch(self, target):
        self.launched.append(target.name)
        if self.on_launch:
            self.on_launch()


@pytest.fixture
def desktop(monkeypatch):
    return FakeDesktop(monkeypatch)


@pytest.fixture
def tools(start_menu, fake_exe):
    settings = ApplicationToolSettings(verify_timeout_s=0.6, close_timeout_s=0.4, protected_processes=["lsass.exe"])
    resolver = make_resolver(start_menu, fake_exe)
    resolver.catalog["lsass"] = AppEntry(processes=["lsass.exe"])
    resolver._catalog_index["lsass"] = "lsass"
    return (OpenApplicationTool(resolver, settings), CloseApplicationTool(resolver, settings),
            IsApplicationRunningTool(resolver, settings))


@pytest.fixture
def ctx():
    return ToolContext(cancel=CancelToken(), timeout_s=10)


def test_open_launches_and_verifies(desktop, tools, ctx):
    open_tool = tools[0]
    desktop.on_launch = lambda: desktop.add(42, "Code.exe", title="Welcome - Visual Studio Code")
    result = open_tool.execute(OpenAppArgs(application="vs code"), ctx)
    assert result.ok and result.message == "VS Code is open."
    assert result.data["verified"] and result.data["window_visible"]
    assert desktop.launched == ["VS Code"]


def test_open_store_app_verified_by_its_new_window(desktop, tools, ctx):
    # Store apps are hosted by ApplicationFrameHost, so no process name matches "Camera".
    desktop.on_launch = lambda: desktop.add(55, "ApplicationFrameHost.exe", title="Camera")
    result = tools[0].execute(OpenAppArgs(application="camera"), ctx)
    assert result.ok and result.message == "Camera is open." and desktop.launched == ["Camera"]


def test_open_store_app_already_open_is_focused(desktop, tools, ctx):
    desktop.add(55, "ApplicationFrameHost.exe", title="Camera")
    result = tools[0].execute(OpenAppArgs(application="camera"), ctx)
    assert result.ok and result.data["already_running"] and desktop.launched == []


def test_open_unverified_store_app_is_not_claimed_open(desktop, tools, ctx):
    desktop.add(77, "Unrelated.exe", title="Some other window")  # existed before launch
    result = tools[0].execute(OpenAppArgs(application="whatsapp"), ctx)
    assert not result.ok and result.error_type.value == "unknown_state"


def test_open_already_running_focuses_instead_of_launching(desktop, tools, ctx):
    desktop.add(7, "Code.exe", title="project - Visual Studio Code")
    result = tools[0].execute(OpenAppArgs(application="VS Code"), ctx)
    assert result.ok and result.data["already_running"] and desktop.focused == [70]
    assert desktop.launched == []


def test_open_already_running_when_focus_is_refused(desktop, tools, ctx, monkeypatch):
    # Windows often refuses focus changes from background processes. That's still success,
    # and the wording must not lead the model to start a second instance (seen live with gpt-oss).
    monkeypatch.setattr(win, "focus_window", lambda hwnd: False)
    desktop.add(7, "Code.exe", title="project - Visual Studio Code")
    result = tools[0].execute(OpenAppArgs(application="VS Code"), ctx)
    assert result.ok and result.data["already_running"] and not result.data["focused"]
    assert "already open" in result.message and "nothing more is needed" in result.message
    assert desktop.launched == []


def test_open_reports_unverified_launch(desktop, tools, ctx):
    result = tools[0].execute(OpenAppArgs(application="VS Code"), ctx)
    assert not result.ok and result.error_type is ErrorType.UNKNOWN_STATE
    assert desktop.launched == ["VS Code"]


def test_open_unknown_app(desktop, tools, ctx):
    result = tools[0].execute(OpenAppArgs(application="Spotifi Premium"), ctx)
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND


def test_open_sensitive_app_raises_risk(tools):
    assert tools[0].assess_risk(OpenAppArgs(application="regedit")) is RiskLevel.SENSITIVE
    assert tools[0].assess_risk(OpenAppArgs(application="vs code")) is RiskLevel.LOW


def test_close_closes_windows(desktop, tools, ctx):
    desktop.add(5, "Code.exe", title="a - Visual Studio Code")
    desktop.add(6, "Code.exe", title="b - Visual Studio Code")
    assert tools[1].describe(AppNameArgs(application="vs code")) == "close VS Code (2 open windows)"
    result = tools[1].execute(AppNameArgs(application="vs code"), ctx)
    assert result.ok and result.data["closed_windows"] == 2 and sorted(desktop.closed) == [50, 60]


def test_close_reports_window_that_stays_open(desktop, tools, ctx):
    desktop.add(5, "Code.exe", title="unsaved - Visual Studio Code")
    desktop.windows_close = False
    result = tools[1].execute(AppNameArgs(application="vs code"), ctx)
    assert not result.ok and "save" in result.message


def test_close_not_running(desktop, tools, ctx):
    result = tools[1].execute(AppNameArgs(application="vs code"), ctx)
    assert result.ok and result.data["running"] is False


def test_close_refuses_protected_processes(desktop, tools, ctx):
    desktop.add(600, "lsass.exe", title="weird")
    result = tools[1].execute(AppNameArgs(application="lsass"), ctx)
    assert result.error_type is ErrorType.PERMISSION_DENIED and desktop.closed == []


def test_close_refuses_to_close_its_own_host(desktop, tools, ctx):
    desktop.add(9, "Code.exe", title="Jarvis - Visual Studio Code")
    desktop.own = {9}
    result = tools[1].execute(AppNameArgs(application="vs code"), ctx)
    assert result.error_type is ErrorType.PERMISSION_DENIED and "running inside" in result.message
    assert desktop.closed == []


# -- one window, not all of them -----------------------------------------------------------
# In real use "close another VS Code window" closed every VS Code window, "close it" after opening the Projects folder
# found no app called Projects, and "close ai document intelligent window" said it "isn't running".

def test_one_window_of_several_is_closed_by_its_title(desktop, tools, ctx):
    desktop.add(5, "Code.exe", title="search - Visual Studio Code")
    desktop.add(6, "Code.exe", title="placements - Visual Studio Code")
    args = CloseAppArgs(application="VS Code", window="the placements window")
    assert tools[1].describe(args) == "close the VS Code window 'the placements window'"
    result = tools[1].execute(args, ctx)
    assert result.ok and desktop.closed == [60]
    assert result.message == "Closed the window 'placements - Visual Studio Code'."


def test_an_unclear_window_closes_nothing_and_says_which_are_open(desktop, tools, ctx):
    desktop.add(5, "Code.exe", title="search - Visual Studio Code")
    desktop.add(6, "Code.exe", title="placements - Visual Studio Code")
    result = tools[1].execute(CloseAppArgs(application="VS Code", window="another"), ctx)
    assert not result.ok and desktop.closed == []
    assert "'search - Visual Studio Code' or 'placements - Visual Studio Code'" in result.message
    desktop.add(7, "Code.exe", title="search.py - placements - Visual Studio Code")
    result = tools[1].execute(CloseAppArgs(application="VS Code", window="placements"), ctx)
    assert not result.ok and result.message.startswith("Several VS Code windows fit") and desktop.closed == []


def test_a_name_that_is_only_a_window_title_closes_that_window(desktop, tools, ctx):
    desktop.add(8, "explorer.exe", title="Projects - File Explorer")
    desktop.add(9, "explorer.exe", title="Downloads - File Explorer")
    desktop.add(5, "Code.exe", title="ai-document-intelligence-release-1203 - Visual Studio Code")
    assert tools[1].preflight(CloseAppArgs(application="Projects")) is None
    assert tools[1].execute(CloseAppArgs(application="Projects"), ctx).ok and desktop.closed == [80]
    # as speech recognition wrote it: "intelligent" for "intelligence"
    result = tools[1].execute(CloseAppArgs(application="ai document intelligent"), ctx)
    assert result.ok and desktop.closed == [80, 50]


def test_a_title_match_is_never_a_guess_and_never_jarvis(desktop, tools, ctx):
    desktop.add(5, "Code.exe", title="report - Visual Studio Code")
    desktop.add(6, "notepad.exe", title="report.txt - Notepad")
    result = tools[1].execute(CloseAppArgs(application="report"), ctx)
    assert not result.ok and result.message.startswith("Several windows fit") and desktop.closed == []
    desktop.add(9, "WindowsTerminal.exe", title="Jarvis assistant")
    desktop.own = {9}
    assert not tools[1].execute(CloseAppArgs(application="Jarvis assistant"), ctx).ok and desktop.closed == []


@pytest.mark.parametrize("spoken, title, hit", [
    ("placements", "placements - Visual Studio Code", True),
    ("the Projects folder", "Projects - File Explorer", True),
    ("ai document intelligent", "ai-document-intelligence-release-1203 - Visual Studio Code", True),
    ("notes", "Quotes - Word", False),                     # a close spelling of a short word is not enough
    ("place", "placements - Visual Studio Code", False),   # nor is part of a word
    ("window", "placements - Visual Studio Code", False),
])
def test_match_windows(spoken, title, hit):
    window = win.WindowInfo(1, 1, title, "X", "x.exe")
    assert (match_windows(spoken, [window]) == [window]) is hit


def test_is_running(desktop, tools, ctx):
    check = tools[2]
    assert check.execute(AppNameArgs(application="vs code"), ctx).data["running"] is False
    desktop.add(3, "Code.exe", title="x - Visual Studio Code")
    desktop.add(4, "Code.exe")
    result = check.execute(AppNameArgs(application="vs code"), ctx)
    assert result.data == {"running": True, "window_count": 1, "process_count": 2}
    assert "x - Visual Studio Code" not in result.to_observation()  # titles are private


# -- shortcut files ---------------------------------------------------------------------------

def test_only_files_with_a_shell_link_header_count_as_shortcuts(tmp_path):
    empty, junk, real = tmp_path / "empty.lnk", tmp_path / "junk.lnk", tmp_path / "real.lnk"
    empty.write_bytes(b"")
    junk.write_bytes(b"this is not a shortcut at all")
    real.write_bytes(win._LNK_HEADER + b"\x00" * 64)
    assert not win.is_shell_link(str(empty)) and not win.is_shell_link(str(junk))
    assert win.is_shell_link(str(real)) and not win.is_shell_link(str(tmp_path / "missing.lnk"))


def test_an_empty_or_corrupt_shortcut_never_reaches_the_com_parser(tmp_path, monkeypatch):
    def boom():
        raise AssertionError("the COM shortcut parser must not see a corrupt .lnk (it can crash the process)")

    monkeypatch.setattr(win, "com_initialized", boom)
    for content in (b"", b"MZ garbage", b"\x4c\x00\x00\x00"):
        path = tmp_path / "bad.lnk"
        path.write_bytes(content)
        assert win.shortcut_target(str(path)) is None
