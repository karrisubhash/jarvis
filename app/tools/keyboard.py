"""Keyboard tools: type text and press keys in a named application (README §23).

Deterministic safety rules (README §74, Principle 5):
- Input only goes to the application the model names. Its window is brought to the front
  and checked to be the foreground window before anything is sent, and again between
  chunks: if focus moves (the user clicked somewhere else), typing stops.
- Terminals, consoles, the Registry Editor, password managers and sign-in prompts are
  never typed into: that would turn typing into running commands or handling credentials.
- Enter can send a message or submit a prompt, so pressing it needs confirmation (level 2).
  Line breaks inside typed text become Shift+Enter, which starts a new line without sending.
- In code editors with a built-in terminal, any typing needs confirmation.
- Delete keys in File Explorer delete files (level 3).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from pydantic import Field

from app.config.settings import KeyboardToolSettings
from app.errors import ErrorType, TaskCancelled, ToolError
from app.security.risk import RiskLevel
from app.tools import windows as win
from app.tools.applications import AppResolver, app_pids, normalize, validate_app_name
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult

_FOCUS_SETTLE_S = 0.3
# Characters are sent one at a time, each only after the app's UI thread has shown it is
# processing messages. Typed characters reach apps as VK_PACKET messages; when several
# queue up in a busy app they can all turn into the last character - typing into a
# Notepad that was still loading produced "Hello kkkkkkkk...". Measured in Windows 11
# Notepad over 174 characters: 10 ms apart lost or garbled 75; 20, 30 and 50 ms lost none.
# (Windows sleeps in ~16 ms steps, so 30 ms is about 30 characters per second.)
_CHAR_DELAY_S = 0.03
_RESPONSIVE_MS = 2000
_YOUNG_APP_S = 10.0       # an app started this recently may still be loading
_STARTUP_SETTLE_S = 1.0

# Apps that are never typed into, recognised by name before anything is resolved.
_BLOCKED_NAMES = re.compile(
    r"\b(terminal|command prompt|cmd|powershell|pwsh|console|bash|wsl|registry|regedit|"
    r"password|keepass|keepassxc|bitwarden|1password|lastpass|credential)s?\b",
    re.IGNORECASE,
)

_MODIFIERS = {"ctrl": win.VK_CONTROL, "control": win.VK_CONTROL, "shift": win.VK_SHIFT, "alt": win.VK_MENU}
_KEYS = {
    "enter": 0x0D, "return": 0x0D, "tab": 0x09, "escape": 0x1B, "esc": 0x1B, "space": 0x20,
    "backspace": 0x08, "delete": 0x2E, "del": 0x2E, "insert": 0x2D, "home": 0x24, "end": 0x23,
    "pageup": 0x21, "pagedown": 0x22, "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "=": 0xBB, "-": 0xBD,  # Ctrl+= / Ctrl+- zoom in and out in browsers and most apps
    **{f"f{n}": 0x6F + n for n in range(1, 13)},
    **{c: ord(c.upper()) for c in "abcdefghijklmnopqrstuvwxyz0123456789"},
}
_REFUSED_COMBOS = {
    ("alt", "f4"): "Use close_application to close an app.",
    ("alt", "tab"): "Use open_application to switch to an app.",
    ("alt", "esc"): "Use open_application to switch to an app.",
    ("ctrl", "esc"): "The Start menu isn't available; use open_application.",
    ("ctrl", "shift", "esc"): "Use open_application to open Task Manager.",
}
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

# Names for "whichever browser is open".
_ANY_BROWSER = {"browser", "web browser", "internet browser", "default browser", "internet", "browser window"}
# A page that is still loading has no title yet: Chrome shows "Untitled". Text typed then is lost.
_LOADING_TITLE = re.compile(r"^(?:untitled|loading\b)", re.IGNORECASE)
# The browser's own error pages: nowhere to type (in real use a prompt was typed into Chrome's "Privacy error" page).
_ERROR_PAGE = re.compile(
    r"^(?:privacy error|your connection is(?: not|n't) private|this site can't be reached|this page isn't working|"
    r"no internet|can't reach this page|hmm, we can't reach this page|problem loading page|server not found|"
    r"warning: potential security risk)", re.IGNORECASE)
_PAGE_LOAD_WAIT_S = 8.0


@dataclass(frozen=True)
class KeyCombo:
    modifiers: tuple[str, ...]  # canonical: "ctrl", "shift", "alt" (in that order)
    key: str

    @property
    def vks(self) -> list[int]:
        return [_MODIFIERS[m] for m in self.modifiers] + [_KEYS[self.key]]

    @property
    def label(self) -> str:
        return "+".join([m.title() for m in self.modifiers] + [self.key.title() if len(self.key) > 1 else self.key.upper()])


def parse_keys(spec: str) -> KeyCombo:
    """'ctrl+shift+t' -> KeyCombo(('ctrl', 'shift'), 't'). Raises ToolError for anything else."""
    parts = [p.strip().lower().replace(" ", "") for p in (spec or "").split("+")]
    if not parts or any(not p for p in parts):
        raise ToolError("Give a key or shortcut such as 'enter', 'tab' or 'ctrl+s'.", ErrorType.INVALID_COMMAND)
    if any(p in {"win", "windows", "super", "cmd", "meta", "lwin", "rwin"} for p in parts):
        raise ToolError("Shortcuts with the Windows key aren't available.", ErrorType.INVALID_COMMAND)
    *mods, key = parts
    key = {"pgup": "pageup", "pgdn": "pagedown", "escape": "esc", "return": "enter", "del": "delete",
           "control": "ctrl"}.get(key, key)
    canonical = []
    for mod in mods:
        mod = "ctrl" if mod == "control" else mod
        if mod not in _MODIFIERS:
            raise ToolError(f"'{mod}' isn't a modifier key; use ctrl, shift or alt.", ErrorType.INVALID_COMMAND)
        canonical.append(mod)
    if key in _MODIFIERS or key not in _KEYS:
        raise ToolError(f"'{spec}' isn't a key I can press.", ErrorType.INVALID_COMMAND)
    modifiers = tuple(m for m in ("ctrl", "shift", "alt") if m in canonical)
    if "ctrl" in modifiers and "alt" in modifiers:
        raise ToolError("Ctrl+Alt shortcuts aren't allowed; type characters with type_text.", ErrorType.INVALID_COMMAND)
    refusal = _REFUSED_COMBOS.get((*modifiers, key))
    if refusal:
        raise ToolError(refusal, ErrorType.INVALID_COMMAND)
    return KeyCombo(modifiers, key)


def clean_text(text: str) -> str:
    """Normalise line breaks, expand tabs and drop control characters, which some apps
    would treat as editing commands (backspace, escape...)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    return _CONTROL_CHARS.sub("", text)


def _page(window: win.WindowInfo) -> str:
    """The page title in a browser window's title, with straight apostrophes ("This site can’t be reached")."""
    from app.tools.browser import window_page_title

    return window_page_title(window.title).replace("’", "'").strip()


def _preview(text: str, limit: int = 60) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


class TypeTextArgs(ToolArgs):
    application: str = Field(..., min_length=1, max_length=80, description="The open app, e.g. 'Notepad'.")
    text: str = Field(..., min_length=1, description="Text to type; line breaks don't send.")
    press_enter: bool = Field(False, description="Press Enter after, which sends/submits. Only if the user asked.")


class PressKeysArgs(ToolArgs):
    application: str = Field(..., min_length=1, max_length=80, description="The open app.")
    keys: str = Field(..., min_length=1, max_length=40, description="One key or shortcut, e.g. 'tab', 'ctrl+s'.")
    times: int = Field(1, ge=1, le=20, description="Repeat count.")


class _KeyboardTool(Tool):
    exclusive_gui = True  # focus + keystrokes: never interleaved with another GUI action
    def __init__(self, resolver: AppResolver, settings: KeyboardToolSettings):
        self.resolver = resolver
        self.settings = settings
        self._blocked = {p.lower() for p in settings.blocked_apps}
        self._confirm = {p.lower() for p in settings.confirm_apps}

    # -- risk ----------------------------------------------------------------

    def _target_risk(self, application: str) -> RiskLevel:
        if _BLOCKED_NAMES.search(application):
            return RiskLevel.RESTRICTED
        try:
            target = self.resolver.resolve(validate_app_name(application))
        except ToolError:
            return self.risk_level
        processes = {p.lower() for p in (target.processes if target else ())}
        if target and _BLOCKED_NAMES.search(target.name):
            return RiskLevel.RESTRICTED
        if processes & self._blocked:
            return RiskLevel.RESTRICTED
        if processes & self._confirm:
            return RiskLevel.SENSITIVE
        return RiskLevel.LOW

    def _is_explorer(self, application: str) -> bool:
        target = self.resolver.resolve(application) if application else None
        return bool(target and "explorer.exe" in {p.lower() for p in target.processes})

    # -- focus ---------------------------------------------------------------

    def _refused(self, window: win.WindowInfo) -> str | None:
        if window.class_name in win.CONSOLE_WINDOW_CLASSES or window.process_name.lower() in self._blocked:
            return "I don't type into terminals, consoles or security windows."
        if window.pid in win.protected_pids():
            return "That's the window I'm running in, so I won't type into it."
        return None

    def _windows(self, name: str) -> tuple[str, list[win.WindowInfo]]:
        """The named app's label and windows. "The browser" is whichever browser is open, the one in front or
        used last first (the model wrote application="Browser" and got "Browser isn't open")."""
        if normalize(name) in _ANY_BROWSER:
            from app.tools.browser import browser_kind, browser_windows  # browser.py imports this module

            windows = browser_windows(win.app_windows(), win.foreground_window())  # the one in front first
            if not windows:
                return "The browser", []
            kind = browser_kind(windows[0].process_name)
            return kind.label, [w for w in windows if browser_kind(w.process_name) is kind]
        target = self.resolver.resolve(name)
        label = target.name if target else name
        return label, win.windows_for(app_pids(target, name, strict=False), frame_title=label)

    def preflight(self, args) -> ToolResult | None:
        """Refuse before asking: typing into a window that isn't open, or into Jarvis's own window or a
        terminal, can never work, so the user shouldn't be asked to approve it."""
        try:
            label, windows = self._windows(validate_app_name(args.application))
        except ToolError:
            return None
        if not windows:
            return ToolResult.failure(
                f"{label} isn't open, so there's nothing to type into. Open it first.", ErrorType.NOT_FOUND)
        current = win.foreground_window()
        window = next((w for w in windows if current and w.hwnd == current.hwnd), windows[0])
        refusal = self._refused(window)
        return ToolResult.failure(refusal, ErrorType.PERMISSION_DENIED) if refusal else None

    def _focus(self, application: str, ctx: ToolContext) -> tuple[win.WindowInfo | None, str, ToolResult | None]:
        """Find the app's window, bring it to the front and confirm it has keyboard focus."""
        label, windows = self._windows(validate_app_name(application))
        if not windows:
            return None, label, ToolResult.failure(
                f"{label} isn't open, so there's nothing to type into. Open it first.", ErrorType.NOT_FOUND)
        current = win.foreground_window()
        window = next((w for w in windows if current and w.hwnd == current.hwnd), windows[0])
        refusal = self._refused(window)
        if refusal:
            return None, label, ToolResult.failure(refusal, ErrorType.PERMISSION_DENIED)
        if win.process_age_s(window.pid) < _YOUNG_APP_S:
            # Just launched: its window can appear before it is ready for input.
            win.wait_for_startup(window.pid)
            if ctx.cancel.sleep(_STARTUP_SETTLE_S):
                raise TaskCancelled(ctx.cancel.reason)
        if not (current and current.hwnd == window.hwnd):
            win.focus_window(window.hwnd)
            if ctx.cancel.sleep(_FOCUS_SETTLE_S):
                raise TaskCancelled(ctx.cancel.reason)
            current = win.foreground_window()
            if not (current and current.hwnd == window.hwnd):
                return None, label, ToolResult.failure(
                    f"Windows didn't let me bring {label} to the front, so I didn't type anything.",
                    ErrorType.APPLICATION)
        if not win.wait_until_responsive(window.hwnd, _RESPONSIVE_MS):
            return None, label, ToolResult.failure(f"{label} isn't responding, so I didn't type anything.",
                                                   ErrorType.APPLICATION)
        return current or window, label, None

    def _still_focused(self, window: win.WindowInfo) -> bool:
        return win.foreground_hwnd() == window.hwnd

    def _wait_for_modifiers(self, ctx: ToolContext, timeout_s: float = 1.5) -> bool:
        deadline = time.monotonic() + timeout_s
        while win.modifiers_down():
            if time.monotonic() >= deadline:
                return False
            if ctx.cancel.sleep(0.05):
                raise TaskCancelled(ctx.cancel.reason)
        return True

    def _send(self, events: list, window: win.WindowInfo, ctx: ToolContext, check_modifiers: bool = True) -> str | None:
        """Send one key press or character, after checking it still goes where it should
        and that the app is keeping up. Returns why not."""
        ctx.cancel.raise_if_cancelled()
        if check_modifiers and not self._wait_for_modifiers(ctx):
            return "a Shift, Ctrl, Alt or Windows key was being held down"
        if not self._still_focused(window):
            return "another window took the focus"
        if not win.wait_until_responsive(window.hwnd, _RESPONSIVE_MS):
            return "the app stopped responding"
        if not self._still_focused(window):
            return "another window took the focus"
        if not win.send_input(events):
            return "Windows blocked the input (the app may be running as administrator)"
        return None


class TypeTextTool(_KeyboardTool):
    name = "type_text"
    description = "Type text into an open app's active document or field: notes, messages, prompts, searches."
    risk_level = RiskLevel.LOW
    Args = TypeTextArgs
    timeout_s = 180  # characters are paced to what apps can take: about 30 per second
    paste_from = 150  # longer text is pasted through the clipboard instead
    clipboard = None  # app.tools.desktop.Win32Clipboard (a fake in tests); made on first paste

    def __init__(self, resolver: AppResolver, settings: KeyboardToolSettings, check_pages: bool = True):
        super().__init__(resolver, settings)
        # Off for the browser tool's own typing (its address and find bars), which is never into the page.
        self.check_pages = check_pages

    def assess_risk(self, args: TypeTextArgs) -> RiskLevel:
        risk = self._target_risk(args.application)
        return max(risk, RiskLevel.SENSITIVE) if args.press_enter else risk

    def describe(self, args: TypeTextArgs) -> str:
        action = f'type "{_preview(args.text)}" into {args.application}'
        return action + (" and press Enter to send it" if args.press_enter else "")

    def execute(self, args: TypeTextArgs, ctx: ToolContext) -> ToolResult:
        text = clean_text(args.text)
        if not text.strip():
            return ToolResult.failure("There's no text to type.", ErrorType.INVALID_COMMAND)
        if len(text) > self.settings.max_text_length:
            return ToolResult.failure(
                f"That's {len(text)} characters; I type at most {self.settings.max_text_length} at a time.",
                ErrorType.INVALID_COMMAND)
        if self.assess_risk(args) >= RiskLevel.RESTRICTED:  # also enforced by the permission policy
            return ToolResult.failure("I don't type into terminals, consoles or security windows.",
                                      ErrorType.PERMISSION_DENIED)

        window, label, failure = self._focus(args.application, ctx)
        if failure:
            return failure
        window, failure = self._ready_page(window, label, ctx)
        if failure:
            return failure
        # Which window got the text - with no screen reading this is how the user can tell
        # it went into the right document or chat.
        where = f'{label} (window "{window.title}")' if window.title else label
        typed = 0
        if len(text) >= self.paste_from and self._may_paste():
            # Long text (a letter, an essay) is pasted in one go: typing runs at about 30 characters a second.
            problem = self._paste(text, window, ctx)
            if problem:
                return ToolResult.failure(f"Couldn't paste the text into {where}: {problem}.", ErrorType.APPLICATION,
                                          typed=0, pressed_enter=False, window=window.title)
            typed = len(text)
        for index, char in enumerate(text if typed == 0 else ""):
            problem = self._send(win.text_events(char), window, ctx, check_modifiers=index % 10 == 0)
            if problem:
                return ToolResult.failure(
                    f"Stopped after typing {typed} of {len(text)} characters into {where}: {problem}.",
                    ErrorType.APPLICATION, typed=typed, pressed_enter=False, window=window.title)
            typed += 1
            if ctx.cancel.sleep(_CHAR_DELAY_S):
                raise TaskCancelled(ctx.cancel.reason)

        if args.press_enter:
            problem = self._send(win.combo_events([win.VK_RETURN]), window, ctx)
            if problem:
                return ToolResult.failure(f"Typed the text into {where} but didn't press Enter: {problem}.",
                                          ErrorType.APPLICATION, typed=typed, pressed_enter=False, window=window.title)
            return ToolResult.success(f"Typed {typed} characters into {where} and pressed Enter.",
                                      typed=typed, pressed_enter=True, window=window.title)
        return ToolResult.success(f"Typed {typed} characters into {where}.",
                                  typed=typed, pressed_enter=False, window=window.title)

    def _ready_page(self, window: win.WindowInfo, label: str,
                    ctx: ToolContext) -> tuple[win.WindowInfo, ToolResult | None]:
        """In a browser, type only into a page that has loaded and isn't an error page. Right after open_website the
        tab is still "Untitled" and typed text is lost (in real use "Typed 117 characters into Chrome" was reported
        while nothing reached the page), so wait for it to load; a "Privacy error" page is never typed into."""
        from app.tools.browser import browser_kind, window_page_title  # browser.py imports this module

        if not self.check_pages or browser_kind(window.process_name) is None:
            return window, None
        deadline = time.monotonic() + _PAGE_LOAD_WAIT_S
        while _LOADING_TITLE.match(_page(window)):
            if time.monotonic() >= deadline:
                return window, ToolResult.failure(
                    f"The page in {label} still hasn't loaded, so I didn't type anything. Try again in a moment.",
                    ErrorType.APPLICATION, typed=0, pressed_enter=False, window=window.title)
            if ctx.cancel.sleep(0.25):
                raise TaskCancelled(ctx.cancel.reason)
            current = win.foreground_window()
            if current is None or current.hwnd != window.hwnd:
                return window, ToolResult.failure(
                    f"Another window took the focus while the page in {label} was loading, so I didn't type anything.",
                    ErrorType.APPLICATION, typed=0, pressed_enter=False, window=window.title)
            window = current
        page = window_page_title(window.title)
        if _ERROR_PAGE.match(_page(window)):
            return window, ToolResult.failure(
                f"{label} is showing an error page ('{page[:60]}'), not a place to type, so I didn't type anything. "
                "The address may be wrong.", ErrorType.APPLICATION, typed=0, pressed_enter=False, window=window.title)
        return window, None

    def _may_paste(self) -> bool:
        """Pasting borrows the clipboard; only text can be put back afterwards, so when the user has a
        picture or files copied the text is typed instead."""
        from app.tools.desktop import Win32Clipboard, clipboard_holds_other

        if self.clipboard is None:
            self.clipboard = Win32Clipboard()
        return not clipboard_holds_other(self.clipboard)

    def _paste(self, text: str, window: win.WindowInfo, ctx: ToolContext) -> str | None:
        """Put the text on the clipboard, press Ctrl+V in the (checked) window, then put the user's
        clipboard text back. Returns why not, or None."""
        from app.tools.desktop import clipboard_restore, clipboard_save

        clip = self.clipboard
        saved = clipboard_save(clip)
        try:
            clip.set_text(text.replace("\n", "\r\n"))
        except ToolError as exc:
            return str(exc).rstrip(".")
        try:
            problem = self._send(win.combo_events([win.VK_CONTROL, 0x56]), window, ctx)  # Ctrl+V
            if problem:
                return problem
            if ctx.cancel.sleep(0.4):  # apps read the clipboard after the key arrives
                raise TaskCancelled(ctx.cancel.reason)
            return None
        finally:
            clipboard_restore(clip, saved)


class PressKeysTool(_KeyboardTool):
    name = "press_keys"
    description = "Press a key or shortcut in an open app: 'ctrl+n' new, 'ctrl+f' search, 'tab'/arrows to move, 'enter'."
    risk_level = RiskLevel.LOW
    Args = PressKeysArgs

    def assess_risk(self, args: PressKeysArgs) -> RiskLevel:
        risk = self._target_risk(args.application)
        try:
            combo = parse_keys(args.keys)
        except ToolError:
            return risk  # rejected in execute()
        if combo.key == "enter":
            risk = max(risk, RiskLevel.SENSITIVE)  # may send a message or submit a form
        if combo.key == "delete" or combo == KeyCombo(("ctrl",), "d"):
            if self._is_explorer(args.application):
                risk = max(risk, RiskLevel.DESTRUCTIVE)  # deletes the selected files
        return risk

    def describe(self, args: PressKeysArgs) -> str:
        try:
            label = parse_keys(args.keys).label
        except ToolError:
            label = args.keys
        times = f" {args.times} times" if args.times > 1 else ""
        return f"press {label}{times} in {args.application}"

    def execute(self, args: PressKeysArgs, ctx: ToolContext) -> ToolResult:
        combo = parse_keys(args.keys)
        if self.assess_risk(args) >= RiskLevel.RESTRICTED:
            return ToolResult.failure("I don't send keys to terminals, consoles or security windows.",
                                      ErrorType.PERMISSION_DENIED)
        window, label, failure = self._focus(args.application, ctx)
        if failure:
            return failure
        deletes = combo.key == "delete" or combo == KeyCombo(("ctrl",), "d")
        if deletes and window.process_name.lower() == "explorer.exe" and not self._is_explorer(args.application):
            # The name didn't identify File Explorer, so the risk check didn't ask for confirmation.
            return ToolResult.failure("That would delete files in File Explorer; I won't do that this way.",
                                      ErrorType.PERMISSION_DENIED)
        for count in range(args.times):
            problem = self._send(win.combo_events(combo.vks), window, ctx)
            if problem:
                return ToolResult.failure(f"Pressed {combo.label} {count} times in {label}, then stopped: {problem}.",
                                          ErrorType.APPLICATION, presses=count)
            if ctx.cancel.sleep(0.05):
                raise TaskCancelled(ctx.cancel.reason)
        times = f" {args.times} times" if args.times > 1 else ""
        return ToolResult.success(f"Pressed {combo.label}{times} in {label}.", presses=args.times)
