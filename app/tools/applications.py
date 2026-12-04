"""Application tools: open, close, and check applications (README §19).

Name resolution order: configured catalog -> Start Menu shortcuts -> Windows' installed-apps
list (Start's "All apps", which includes Store apps like WhatsApp) -> the "App Paths"
registry key -> executables on PATH. Only real installed applications can be started;
model-supplied paths, arguments and shell syntax are rejected outright.
"""

from __future__ import annotations

import difflib
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Literal, Mapping, Sequence

from pydantic import Field

from app.config.settings import AppEntry, ApplicationToolSettings
from app.errors import ErrorType, TaskCancelled, ToolError
from app.security.risk import RiskLevel
from app.tools import windows as win
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult

log = logging.getLogger("jarvis.tools.applications")

# ---------------------------------------------------------------------------
# Name handling
# ---------------------------------------------------------------------------

_FORBIDDEN = re.compile(r'[\\/:*?"<>|&;%$`^]|\.\.')
_FILLER_PREFIX = re.compile(r"^(the|my|a|an)\s+")
_FILLER_SUFFIX = re.compile(r"\s+(app|application|program|window|windows)$")
_SKIP_SHORTCUTS = re.compile(
    r"\b(uninstall|readme|read me|help|documentation|manual|release notes|website|license|"
    r"what'?s new|support|changelog)\b",
    re.IGNORECASE,
)
_URI = re.compile(r"^[a-z][a-z0-9+.\-]+:(?![\\/])", re.IGNORECASE)
# Words too generic to identify a process by.
_GENERIC_WORDS = {"microsoft", "windows", "google", "desktop", "player", "studio", "the", "app"}


def normalize(name: str, strip_filler: bool = True) -> str:
    """Canonical form for matching: 'The V.S.-Code app' -> 'vs code'."""
    text = name.lower().replace("&", " and ")
    text = re.sub(r"[._\-]", " ", text)
    text = re.sub(r"[^\w+ ]", " ", text)
    text = " ".join(text.split())
    # Spelled-out letters from speech recognition: "v s code" -> "vs code".
    text = re.sub(r"\b([a-z0-9]) (?=[a-z0-9]\b)", r"\1", text)
    if strip_filler:
        text = _FILLER_PREFIX.sub("", text)
        text = _FILLER_SUFFIX.sub("", text)
    return text.strip()


def validate_app_name(raw: str) -> str:
    """Reject anything that is not a plain application name (paths, shell syntax, ...)."""
    name = (raw or "").strip()
    if not name or len(name) > 80:
        raise ToolError("Give the application's name, for example 'Chrome' or 'VS Code'.", ErrorType.INVALID_COMMAND)
    if _FORBIDDEN.search(name):
        raise ToolError(
            "Application names can't contain paths or special characters; use the app's name, like 'Chrome'.",
            ErrorType.INVALID_COMMAND,
        )
    if not normalize(name):
        raise ToolError(f"'{name}' isn't a valid application name.", ErrorType.INVALID_COMMAND)
    return name


def process_matches_name(process_name: str, app_name: str, strict: bool) -> bool:
    """Heuristic process-name match for apps without known process names."""
    stem = re.sub(r"[^a-z0-9]", "", process_name.lower().removesuffix(".exe"))
    compact = re.sub(r"[^a-z0-9]", "", normalize(app_name))
    if not stem or not compact:
        return False
    if stem == compact:
        return True
    if strict:
        return False
    words = [w for w in normalize(app_name).split() if len(w) >= 4 and w not in _GENERIC_WORDS]
    return any(w == stem or w in stem for w in words)


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AppTarget:
    name: str                                         # display name
    launch: str | None                                # exe path, .lnk path or URI; None = cannot start it
    kind: Literal["exe", "shortcut", "uri"] | None
    processes: tuple[str, ...] = ()                   # process names, for verification and closing
    source: str = "catalog"
    risk: RiskLevel = RiskLevel.LOW


def default_start_menu_dirs() -> list[Path]:
    dirs = []
    for env, sub in (("ProgramData", r"Microsoft\Windows\Start Menu\Programs"),
                     ("APPDATA", r"Microsoft\Windows\Start Menu\Programs")):
        base = os.environ.get(env)
        if base:
            dirs.append(Path(base) / sub)
    return dirs


def _one_edit_apart(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long = sorted((a, b), key=len)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def _fuzzy_key(query: str, keys: Sequence[str]) -> str | None:
    """Best index key for a spoken name: exact, then 'query ...' prefix, then whole-word match, then a
    one-letter typo of a longer name. The shortest candidate wins ('word' -> 'word', not 'wordpad').
    Looser spelling guesses never launch anything ('Teams' is not 'Steam'); they only make suggestions."""
    if query in keys:
        return query
    if len(query) < 3:
        return None
    compact = query.replace(" ", "")
    spaced = [k for k in keys if k.replace(" ", "") == compact]  # "power point" -> "powerpoint"
    if spaced:
        return spaced[0]
    candidates = [k for k in keys if k.startswith(query + " ")]
    if not candidates:
        word = re.compile(rf"\b{re.escape(query)}\b")
        candidates = [k for k in keys if word.search(k)]
    if candidates:
        return min(candidates, key=len)
    if len(compact) >= 5:   # a speech-to-text slip like "spotfy"; shorter names differ by one letter too easily
        typos = [k for k in keys if k[:1] == query[:1] and len(k.replace(" ", "")) >= 5 and _one_edit_apart(query, k)]
        if len(typos) == 1:
            return typos[0]
    return None


_INSTALLED_REFRESH_S = 60.0  # re-read the installed-apps list on a miss, at most this often


class AppResolver:
    def __init__(
        self,
        catalog: Mapping[str, AppEntry],
        start_menu_dirs: Sequence[Path] | None = None,
        use_system_lookup: bool = True,
        installed_apps: Callable[[], list[tuple[str, str]]] | None = None,
    ):
        self.catalog = dict(catalog)
        self._catalog_index: dict[str, str] = {}
        for key, entry in self.catalog.items():
            for alias in (key, *entry.aliases):
                self._catalog_index.setdefault(normalize(alias), key)
        self._start_menu_dirs = list(start_menu_dirs) if start_menu_dirs is not None else default_start_menu_dirs()
        self._use_system_lookup = use_system_lookup
        if installed_apps is None:
            installed_apps = win.installed_apps if use_system_lookup else (lambda: [])
        self._list_installed = installed_apps
        self._shortcuts: dict[str, Path] | None = None
        self._installed: dict[str, tuple[str, str]] | None = None
        self._installed_at = 0.0
        self._lock = threading.Lock()

    # -- public ------------------------------------------------------------

    def resolve(self, name: str) -> AppTarget | None:
        # "the Spotify app" -> "spotify", but "whats app" must keep its "app" to find WhatsApp.
        for query in dict.fromkeys([normalize(name), normalize(name, strip_filler=False)]):
            if not query:
                continue
            key = self._catalog_index.get(query)
            if key is not None:
                return self._from_catalog(key)
            # An exact name from any source beats a partial one: "media player" is the Media
            # Player app, not "Windows Media Player Legacy".
            target = (self._from_start_menu(query, exact_only=True) or self._from_installed(query, exact_only=True)
                      or self._from_start_menu(query) or self._from_installed(query))
            if target is None and self._use_system_lookup:
                target = self._from_app_paths(query) or self._from_path(query)
            if target is not None:
                return target
        return None

    def confident(self, name: str) -> AppTarget | None:
        """Like resolve(), but only for a name that clearly is the app: a catalog alias, the
        app's own name (ignoring spaces), or a whole leading/trailing word of it ('chrome' for
        'Google Chrome'). Spelling-based guesses return None."""
        target = self.resolve(name)
        if target is None:
            return None
        own = normalize(target.name)
        for query in {normalize(name), normalize(name, strip_filler=False)}:
            if not query:
                continue
            if query in self._catalog_index or query.replace(" ", "") == own.replace(" ", ""):
                return target
            if own.startswith(query + " ") or own.endswith(" " + query):
                return target
        return None

    def suggestions(self, name: str, limit: int = 3) -> list[str]:
        query = normalize(name)
        pool = {**{k: display for k, (display, _) in self.installed().items()},
                **{k: self.display_name(v) for k, v in self._catalog_index.items()},
                **{k: p.stem for k, p in self.shortcuts().items()}}
        close = difflib.get_close_matches(query, list(pool), n=limit, cutoff=0.6)
        return list(dict.fromkeys(pool[c] for c in close))

    def installed(self, refresh: bool = False) -> dict[str, tuple[str, str]]:
        """normalized name -> (display name, app id) from Windows' installed-apps list."""
        with self._lock:
            stale = time.monotonic() - self._installed_at > _INSTALLED_REFRESH_S
            if self._installed is None or (refresh and stale):
                index: dict[str, tuple[str, str]] = {}
                for display, app_id in self._list_installed():
                    key = normalize(display)
                    if key and not _SKIP_SHORTCUTS.search(display):
                        index.setdefault(key, (display, app_id))
                self._installed = index
                self._installed_at = time.monotonic()
            return self._installed

    def display_name(self, key: str) -> str:
        entry = self.catalog.get(key)
        if entry is not None and entry.display_name:
            return entry.display_name
        return key.title() if key.islower() else key

    def shortcuts(self) -> dict[str, Path]:
        with self._lock:
            if self._shortcuts is None:
                index: dict[str, Path] = {}
                for directory in self._start_menu_dirs:
                    if not directory.is_dir():
                        continue
                    for path in sorted(directory.rglob("*.lnk")):
                        if _SKIP_SHORTCUTS.search(path.stem):
                            continue
                        key = normalize(path.stem)
                        if key:
                            index.setdefault(key, path)
                self._shortcuts = index
            return self._shortcuts

    # -- sources -----------------------------------------------------------

    def _from_catalog(self, key: str) -> AppTarget:
        entry = self.catalog[key]
        display = self.display_name(key)
        risk = RiskLevel.SENSITIVE if entry.risk == "sensitive" else RiskLevel.LOW
        processes = tuple(entry.processes)
        for candidate in entry.launch:
            located = self._locate(candidate)
            if located:
                return AppTarget(display, located[0], located[1], processes, "catalog", risk)
        # Not at the configured locations: look it up by name, keep the catalog's process names.
        for alias in (key, *entry.aliases):
            query = normalize(alias)
            found = self._from_start_menu(query, exact_only=True) or self._from_installed(query, exact_only=True)
            if found:
                return replace(found, name=display, processes=processes or found.processes,
                               source=f"catalog+{found.source}", risk=risk)
        return AppTarget(display, None, None, processes, "catalog", risk)

    def _locate(self, candidate: str) -> tuple[str, Literal["exe", "uri"]] | None:
        if _URI.match(candidate):
            return candidate, "uri"
        expanded = os.path.expandvars(candidate)
        if "%" in expanded:  # an environment variable that isn't set
            return None
        path = Path(expanded)
        if path.is_absolute():
            return (str(path), "exe") if path.is_file() else None
        if not self._use_system_lookup:
            return None
        found = shutil.which(expanded)
        if found and found.lower().endswith(".exe"):
            return found, "exe"
        return None

    def _from_start_menu(self, query: str, exact_only: bool = False) -> AppTarget | None:
        index = self.shortcuts()
        key = query if exact_only else _fuzzy_key(query, list(index))
        path = index.get(key) if key else None
        if path is None:
            return None
        target = win.shortcut_target(str(path))
        processes = (Path(target).name,) if target and target.lower().endswith(".exe") else ()
        return AppTarget(path.stem, str(path), "shortcut", processes, "start_menu")

    def _from_installed(self, query: str, exact_only: bool = False) -> AppTarget | None:
        found = None
        for refresh in (False, True):  # an app installed since startup shows up on a re-read
            index = self.installed(refresh=refresh)
            key = query if exact_only else _fuzzy_key(query, list(index))
            found = index.get(key) if key else None
            if found:
                break
        if found is None:
            return None
        display, app_id = found
        processes = (Path(app_id).name,) if app_id.lower().endswith(".exe") else ()
        # Store apps have no .exe path; the shell starts them by their AppUserModelID.
        return AppTarget(display, f"shell:AppsFolder\\{app_id}", "uri", processes, "installed_apps")

    def _from_app_paths(self, query: str) -> AppTarget | None:
        if " " in query:
            return None
        try:
            import winreg
        except ImportError:  # pragma: no cover
            return None
        exe = query if query.endswith(".exe") else f"{query}.exe"
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                with winreg.OpenKey(hive, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe}") as key:
                    value, _ = winreg.QueryValueEx(key, "")
            except OSError:
                continue
            path = Path(os.path.expandvars(str(value).strip('"')))
            if path.is_file() and path.suffix.lower() == ".exe":
                return _path_target(query, str(path), "app_paths")
        return None

    def _from_path(self, query: str) -> AppTarget | None:
        if " " in query:
            return None
        found = shutil.which(query if query.endswith(".exe") else f"{query}.exe")
        if found and found.lower().endswith(".exe"):
            return _path_target(query, found, "path")
        return None


# GUI programs in the Windows folder that do nothing until the user acts in them. Every other program there
# (logoff, shutdown, taskkill, cmd ...) is a command-line tool, not an app, and is never opened by name.
_WINDOWS_PROGRAMS = {"notepad.exe", "calc.exe", "mspaint.exe", "snippingtool.exe", "charmap.exe", "osk.exe",
                     "magnify.exe", "mstsc.exe", "explorer.exe", "wordpad.exe"}


def _path_target(query: str, found: str, source: str) -> AppTarget | None:
    """An .exe found on PATH or under App Paths. Programs outside the Windows folder need the user's yes."""
    path = Path(found)
    windows_dir = Path(os.environ.get("SystemRoot") or os.environ.get("windir") or r"C:\Windows")
    try:
        inside = path.resolve().is_relative_to(windows_dir)
    except OSError:
        inside = False
    if inside and path.name.lower() not in _WINDOWS_PROGRAMS:
        return None
    return AppTarget(query, found, "exe", (path.name,), source, RiskLevel.LOW if inside else RiskLevel.SENSITIVE)


def launch(target: AppTarget) -> None:
    """Start the target through the Windows shell (handles shortcuts, URIs and UAC prompts)."""
    if target.launch is None:
        raise ToolError(f"{target.name} can't be started from here.", ErrorType.NOT_FOUND)
    if target.kind == "exe":
        os.startfile(target.launch, cwd=str(Path(target.launch).parent))
    else:
        os.startfile(target.launch)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


class AppNameArgs(ToolArgs):
    application: str = Field(
        ...,
        min_length=1,
        max_length=80,
        description="App name as the user said it, e.g. 'Chrome', 'WhatsApp'.",
    )


class OpenAppArgs(AppNameArgs):
    new_window: bool = Field(
        False,
        description="True only if the user asks for another window. Never to retry: already open counts as success.",
    )


@dataclass
class _Located:
    name: str
    target: AppTarget | None
    pids: set[int] = field(default_factory=set)


class _AppTool(Tool):
    def __init__(self, resolver: AppResolver, settings: ApplicationToolSettings):
        self.resolver = resolver
        self.settings = settings

    def _locate(self, raw: str, strict: bool) -> _Located:
        name = validate_app_name(raw)
        target = self.resolver.resolve(name)
        return _Located(name=target.name if target else name, target=target, pids=self._pids(target, name, strict))

    @staticmethod
    def _pids(target: AppTarget | None, name: str, strict: bool) -> set[int]:
        return app_pids(target, name, strict)


def app_pids(target: AppTarget | None, name: str, strict: bool) -> set[int]:
    """Running processes that belong to the app (by known process names, else by name heuristics)."""
    processes = win.running_processes()
    if target is not None and target.processes:
        return win.pids_by_name(target.processes, processes)
    label = target.name if target else name
    pids = {pid for pid, pname in processes.items() if process_matches_name(pname, label, strict)}
    if not pids and target is not None and (target.launch or "").lower().startswith("shell:appsfolder\\"):
        # A Store app: its process may be named anything (WhatsApp.Root.exe), but it carries the same
        # AppUserModelID Windows lists the app under, which is what we launched it by.
        pids = win.pids_by_aumid(target.launch.split("\\", 1)[1], processes)
    return pids


def _window_titled(name: str) -> "win.WindowInfo | None":
    """A visible window whose title contains the app's name (4+ letters), if there is one."""
    wanted = normalize(name)
    if len(wanted) < 4:
        return None
    return next((w for w in win.app_windows() if wanted in normalize(w.title)), None)


# Words that say which kind of thing is meant, not which one: "the Projects folder window".
_TITLE_FILLER = {"the", "my", "a", "an", "window", "windows", "folder", "app", "application", "program", "one"}


def match_windows(spoken: str, windows: Sequence["win.WindowInfo"]) -> list["win.WindowInfo"]:
    """The windows whose title the user named: the words in order ("placements" in "placements - Visual Studio
    Code"), else every spoken word in the title, a close spelling allowed for longer words ("ai document
    intelligent" -> "ai-document-intelligence-release - Visual Studio Code"). Several equally good matches all come
    back, so the caller can ask which one; nothing is guessed."""
    words = [w for w in normalize(spoken).split() if w not in _TITLE_FILLER] or normalize(spoken).split()
    if not words:
        return []
    phrase = " ".join(words)
    titled = [(w, normalize(w.title, strip_filler=False)) for w in windows if w.title]
    exact = [w for w, title in titled if re.search(rf"(?:^|\s){re.escape(phrase)}(?:\s|$)", title)]
    if exact:
        return exact

    def close(word: str, title_words: list[str]) -> bool:
        if word in title_words:
            return True
        return len(word) >= 5 and bool(difflib.get_close_matches(word, title_words, n=1, cutoff=0.8))

    return [w for w, title in titled if all(close(word, title.split()) for word in words)]


def _titles(windows: Sequence["win.WindowInfo"], limit: int = 4) -> str:
    names = [f"'{w.title[:60]}'" for w in windows[:limit]]
    return ", ".join(names[:-1]) + f" or {names[-1]}" if len(names) > 1 else (names[0] if names else "")


class OpenApplicationTool(_AppTool):
    name = "open_application"
    description = "Open an installed app, or bring it to the front if it's already open, and check it started."
    risk_level = RiskLevel.LOW
    Args = OpenAppArgs
    exclusive_gui = True  # it changes the foreground window, which would derail concurrent typing

    def assess_risk(self, args: OpenAppArgs) -> RiskLevel:
        try:
            target = self.resolver.resolve(validate_app_name(args.application))
        except ToolError:
            return self.risk_level
        return target.risk if target else self.risk_level

    def describe(self, args: OpenAppArgs) -> str:
        return f"open {args.application}"

    def execute(self, args: OpenAppArgs, ctx: ToolContext) -> ToolResult:
        name = validate_app_name(args.application)
        target = self.resolver.resolve(name)
        if target is None:
            suggestions = self.resolver.suggestions(name)
            hint = f" Did you mean {suggestions[0]}? Ask the user before opening a different app." if suggestions else ""
            return ToolResult.failure(
                f"No installed application called '{name}' was found.{hint}",
                ErrorType.NOT_FOUND,
                suggestions=suggestions,
            )

        running = self._pids(target, name, strict=False)
        if not args.new_window:
            # Store apps may not match by process name, but their frame window has their title.
            open_windows = win.windows_for(running, frame_title=target.name)
            if open_windows:
                focused = win.focus_window(open_windows[0].hwnd)
                # When focus is refused, the wording must not invite the model to "fix" it
                # by starting another instance: the request is already satisfied.
                return ToolResult.success(
                    f"{target.name} is open." if focused else
                    f"{target.name} is already open, but Windows kept it behind another window; "
                    "nothing more is needed.",
                    application=target.name, already_running=True, verified=True, window_visible=True, focused=focused,
                )

        if target.launch is None:
            return ToolResult.failure(
                f"{target.name} doesn't appear to be installed on this computer.", ErrorType.NOT_FOUND,
                application=target.name,
            )

        ctx.cancel.raise_if_cancelled()
        before = set(win.running_processes())
        before_windows = {w.hwnd for w in win.app_windows()}
        log.info("Launching %s via %s (%s)", target.name, target.source, target.launch)
        try:
            launch(target)
        except OSError as exc:
            return ToolResult.failure(
                f"Windows could not start {target.name}: {exc.strerror or exc}.", ErrorType.APPLICATION,
                application=target.name,
            )

        process_seen, window_seen = self._verify(target, name, before, before_windows, ctx)
        data = {"application": target.name, "resolved_via": target.source, "already_running": bool(running)}
        if window_seen:
            return ToolResult.success(f"{target.name} is open.", verified=True, window_visible=True, **data)
        if process_seen:
            return ToolResult.success(
                f"{target.name} started; its process is running but no window has appeared yet.",
                verified=True, window_visible=False, **data,
            )
        return ToolResult.failure(
            f"Asked Windows to start {target.name}, but couldn't confirm it is running "
            f"after {self.settings.verify_timeout_s:.0f} seconds.",
            ErrorType.UNKNOWN_STATE, verified=False, **data,
        )

    def _verify(self, target: AppTarget, name: str, before: set[int], before_windows: set[int],
                ctx: ToolContext) -> tuple[bool, bool]:
        """Observe after acting (README §74 Principle 2): wait for the process and a window.

        Apps whose process names aren't known (most Store apps) count as open when a new
        window carrying their name appears."""
        timeout = max(1.0, min(self.settings.verify_timeout_s, ctx.timeout_s - 2))
        deadline = time.monotonic() + timeout
        title = target.name.lower()
        process_seen = False
        while True:
            pids = self._pids(target, name, strict=False)
            if not target.processes:
                pids -= before  # heuristic match: only trust processes that appeared after launch
            process_seen = process_seen or bool(pids)
            if win.windows_for(pids, frame_title=target.name):
                return True, True
            if any(w.hwnd not in before_windows and title in w.title.lower() for w in win.app_windows()):
                return True, True
            if time.monotonic() >= deadline:
                return process_seen, False
            if ctx.cancel.sleep(0.3):
                raise TaskCancelled(ctx.cancel.reason)


class CloseAppArgs(AppNameArgs):
    window: str | None = Field(None, min_length=1, max_length=80, description="Words of one window's title: close only it.")


class CloseApplicationTool(_AppTool):
    name = "close_application"
    description = "Close an app's windows as if clicking X; it may ask to save unsaved work."
    risk_level = RiskLevel.SENSITIVE
    Args = CloseAppArgs

    def preflight(self, args: CloseAppArgs) -> ToolResult | None:
        """Closing something that isn't running needs no permission: say so and stop."""
        try:
            located = self._locate(args.application, strict=True)
            if located.pids or win.windows_for(located.pids, frame_title=located.name):
                return None
            if _window_titled(located.name) is not None:
                return None  # a lookalike window is open: execute() reports it
            if located.target is None and match_windows(located.name, self._closable(win.app_windows())):
                return None  # not an app, but a window's title: execute() closes that window
        except Exception:
            return None
        return ToolResult.success(f"{located.name} isn't running.", running=False)

    def describe(self, args: CloseAppArgs) -> str:
        try:
            located = self._locate(args.application, strict=True)
            window = getattr(args, "window", None)  # callers may pass plain AppNameArgs
            if window:
                return f"close the {located.name} window '{window}'"
            count = len(win.windows_for(located.pids, frame_title=located.name))
        except Exception:
            return f"close {args.application}"
        if count > 1:
            return f"close {located.name} ({count} open windows)"
        return f"close {located.name}"

    def _closable(self, windows: Sequence["win.WindowInfo"]) -> list["win.WindowInfo"]:
        """Windows Jarvis may close: not its own (or its terminal's), not a protected process's."""
        protected = {p.lower() for p in self.settings.protected_processes}
        own = win.protected_pids()
        return [w for w in windows if w.pid not in own and w.process_name.lower() not in protected]

    def execute(self, args: CloseAppArgs, ctx: ToolContext) -> ToolResult:
        located = self._locate(args.application, strict=True)
        wanted = getattr(args, "window", None)  # callers may pass plain AppNameArgs
        protected = {p.lower() for p in self.settings.protected_processes}
        if located.target and any(p.lower() in protected for p in located.target.processes):
            return ToolResult.failure(
                f"{located.name} is a protected system process; I won't close it.", ErrorType.PERMISSION_DENIED
            )
        names = win.running_processes()
        pids = {pid for pid in located.pids if names.get(pid, "").lower() not in protected}

        windows = win.windows_for(pids, frame_title=located.name)
        own = win.protected_pids()
        hosting_jarvis = [w for w in windows if w.pid in own]
        windows = [w for w in windows if w.pid not in own]
        label = located.name
        if windows and wanted:
            # One window of several ("close the placements window"): never all of them.
            chosen = match_windows(wanted, windows)
            if len(chosen) != 1:
                return self._which(located.name, wanted, chosen or windows)
            windows, label = chosen, f"the window '{chosen[0].title[:60]}'"
        if not windows:
            if hosting_jarvis:
                return ToolResult.failure(
                    f"I can't close {located.name} because I'm running inside it.", ErrorType.PERMISSION_DENIED
                )
            if pids:
                return ToolResult.failure(
                    f"{located.name} is running in the background with no open windows; "
                    "I only close applications through their windows.",
                    ErrorType.APPLICATION, running=True,
                )
            if located.target is None:
                # Not an app at all, but maybe what a window is called: "close the Projects folder" (File Explorer),
                # "close the ai document intelligence window" (VS Code). Only a single clear match is closed.
                titled = match_windows(wanted or located.name, self._closable(win.app_windows()))
                if len(titled) > 1:
                    return self._which(None, wanted or located.name, titled)
                if titled:
                    windows, label = titled, f"the window '{titled[0].title[:60]}'"
            if not windows:
                lookalike = _window_titled(located.name)
                if lookalike is not None:
                    # Never say "not running" while a window with its name is open: say what is there.
                    return ToolResult.failure(
                        f"I couldn't match {located.name} to a running app, but a window titled "
                        f"'{lookalike.title[:60]}' ({lookalike.process_name}) is open.", ErrorType.UNKNOWN_STATE)
                return ToolResult.success(f"{located.name} isn't running.", running=False)

        for window in windows:
            win.post_close(window.hwnd)

        deadline = time.monotonic() + self.settings.close_timeout_s
        remaining = windows
        while remaining and time.monotonic() < deadline:
            if ctx.cancel.sleep(0.25):
                raise TaskCancelled(ctx.cancel.reason)
            remaining = [w for w in remaining if win.window_exists(w.hwnd)]

        closed = len(windows) - len(remaining)
        if not remaining:
            return ToolResult.success(f"Closed {label}.", closed_windows=closed)
        return ToolResult.failure(
            f"{label[0].upper() + label[1:]} is still open - it may be asking to save changes.",
            ErrorType.APPLICATION, closed_windows=closed, remaining_windows=len(remaining),
        )

    @staticmethod
    def _which(app: str | None, spoken: str, candidates: Sequence["win.WindowInfo"]) -> ToolResult:
        """Nothing closed: the words fit several windows, or none. Say which ones are open, so the user can choose."""
        kind = f"{app} windows" if app else "windows"
        if len(match_windows(spoken, candidates)) > 1:
            return ToolResult.failure(f"Several {kind} fit '{spoken}': {_titles(candidates)}. Which one should I "
                                      "close? I closed nothing.", ErrorType.INVALID_COMMAND)
        return ToolResult.failure(f"No {app + ' ' if app else ''}window is called '{spoken}', so I closed nothing. "
                                  f"Open: {_titles(candidates)}. Which one?", ErrorType.NOT_FOUND)


class IsApplicationRunningTool(_AppTool):
    name = "is_application_running"
    description = "Check whether an app is running and how many windows it has open."
    risk_level = RiskLevel.READ_ONLY
    Args = AppNameArgs

    def execute(self, args: AppNameArgs, ctx: ToolContext) -> ToolResult:
        located = self._locate(args.application, strict=False)
        if not located.pids:
            return ToolResult.success(f"{located.name} is not running.", running=False, window_count=0)
        # Window titles are deliberately not returned: they can contain document names (README §77).
        count = len(win.windows_for(located.pids, frame_title=located.name))
        if count:
            plural = "s" if count != 1 else ""
            message = f"{located.name} is running with {count} open window{plural}."
        else:
            message = f"{located.name} is running in the background with no open windows."
        return ToolResult.success(message, running=True, window_count=count, process_count=len(located.pids))
