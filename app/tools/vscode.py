"""vscode: work inside Visual Studio Code - send prompts to its Claude Code panel, run its commands and
terminal, open files at a line, and read what Claude answered.

Everything goes through the real window, the way a person would, and each step is checked before the next:

- A VS Code window is picked by project (folder) name, else the one in front. Every key goes to that window
  only: it is brought forward, and before each key it is confirmed to still be in front. VS Code shares one
  process between its windows, so a window can't be told from Jarvis's own by process: when Jarvis itself runs
  inside VS Code's terminal nothing here touches VS Code at all.
- Commands go through the command palette (Ctrl+Shift+P). The text is set through UI Automation, and Enter is
  only pressed once the highlighted row is the command that was asked for (and not a riskier one that merely
  starts with the same words). A command VS Code doesn't offer right now fails; it never runs something else.
- Prompts go into the Claude Code panel's "Message input" box. Focus is put there through UI Automation and
  checked, the text is read back from the box, and Enter is only pressed when the box holds exactly the prompt
  (never on top of a draft the user was writing). After sending, the transcript is read to confirm it arrived.
- The terminal action opens a NEW terminal (never types into one that may be running something), checks that
  the keyboard focus is in it, and passes the command through the same classifier as run_command first.

Claude Code's own permission prompts are never answered from here: the user decides those.

What VS Code's tree looks like (read live from VS Code 1.148 with the Claude Code extension 2.1):
    command palette   edit "Type the name of a command to run." (value ">"); the focused element is the
                      highlighted list row, named "<title>, <keybinding>[, recently used]"
    Claude panel      edit "Message input" (class messageInput_*), its value is the draft or, when empty, a
                      hint: "Alt+Y to focus or unfocus Claude", or "Queue another message..." while Claude works
                      group "Claude Code session" > group "You" > text "You: <prompt>" ...
                                                   > group "Claude" > text/link nodes of the reply
                                                   > group "Claude, <Tool>" for tool use (not a reply)
    terminal          the focused edit is class xterm-helper-textarea, named "Terminal N, <shell> ..."
"""

from __future__ import annotations

import gc
import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import Field

from app.errors import ErrorType, TaskCancelled, ToolError
from app.security.risk import RiskLevel
from app.tools import windows as win
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.desktop import DesktopOps, KeyTyper, UiaBackend, UiNode, _dpi_aware, _uia
from app.tools.files import credential_reason, is_system_location, known_folders, resolve_path
from app.tools.terminal import classify_command

log = logging.getLogger("jarvis.tools.vscode")

_EDIT, _LIST_ITEM, _TEXT, _LINK, _GROUP = 50004, 50007, 50020, 50005, 50026
VK_P, VK_BACKTICK, VK_ENTER, VK_ESC = 0x50, 0xC0, 0x0D, 0x1B
CTRL, SHIFT = win.VK_CONTROL, win.VK_SHIFT

MAX_PROMPT_CHARS = 2000
MAX_COMMAND_CHARS = 500
MAX_WAIT_S = 120
_READ_BUDGET_S = 4.0
_MAX_NODES = 8000
_REPLY_CHARS = 700

INPUT_NAME = "Message input"
_PALETTE_BOX = re.compile(r"^type the name of a command", re.IGNORECASE)
# What Claude's box shows when it is empty. Anything else in it is somebody's draft.
_EMPTY_HINT = re.compile(r"focus or unfocus claude|^queue another message|^message claude|^ask claude|"
                         r"^type a message|^type / for commands|^reply to claude", re.IGNORECASE)
_BUSY_HINT = re.compile(r"^queue another message", re.IGNORECASE)
_CLOCK = re.compile(r"^\d{1,2}:\d{2}(?:\s?[ap]m)?$", re.IGNORECASE)

Action = Literal["prompt", "read", "new_session", "accept_changes", "reject_changes", "command", "terminal",
                 "open", "focus", "windows"]


@dataclass(frozen=True)
class Timing:
    """How long each step may take. Tests shrink these."""
    settle_s: float = 0.25      # after a window comes forward or a key is sent
    poll_s: float = 0.2
    palette_s: float = 8.0      # a command to be offered (the first search can take several seconds)
    panel_s: float = 10.0       # the Claude panel to appear
    terminal_s: float = 5.0     # the new terminal to take the keyboard
    shell_s: float = 1.2        # a new shell to start before it is typed into
    send_s: float = 5.0         # a sent prompt to show in the transcript
    open_s: float = 8.0         # a window to appear after "open"


# ---------------------------------------------------------------------------
# Windows and titles
# ---------------------------------------------------------------------------

_TITLE_TAIL = re.compile(r"\s+-\s+Visual Studio Code(?:\s*\[[^\]]*\])?\s*$", re.IGNORECASE)


def is_vscode(window: win.WindowInfo) -> bool:
    return window.process_name.lower() == "code.exe" and "visual studio code" in window.title.lower()


def project_name(title: str) -> str:
    """'main.py - Jarvis - Visual Studio Code' -> 'Jarvis'; 'Jarvis - Visual Studio Code' -> 'Jarvis'."""
    text = _TITLE_TAIL.sub("", (title or "").strip())
    parts = [p.strip() for p in text.split(" - ") if p.strip()]
    return (parts[-1] if parts else text).lstrip("●• ").strip()


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", (text or "").casefold()))


# What models write for "project" when the user named no window.
_ANY_PROJECT = {"default", "current", "active", "any", "none", "null", "this", "front", "vs code", "vscode",
                "visual studio code", "code"}


def _no_project(project: str) -> bool:
    words = [w for w in re.findall(r"[^\W_]+", project.casefold()) if w not in {"the", "window", "one", "project"}]
    return not words or " ".join(words) in _ANY_PROJECT


def best_window(windows: list[win.WindowInfo], foreground: win.WindowInfo | None,
                project: str | None) -> win.WindowInfo | None:
    """The VS Code window to work in: the one whose folder matches `project`, else the one in front, else the
    most recently used (the list is front-most first)."""
    found = [w for w in windows if is_vscode(w)]
    if not found:
        return None
    in_front = next((w for w in found if foreground is not None and w.hwnd == foreground.hwnd), None)
    if not (project or "").strip():
        return in_front or found[0]
    wanted = _words(project)
    if not wanted:
        return None
    scored: list[tuple[int, int, win.WindowInfo]] = []
    for position, window in enumerate(found):
        folder, whole = _words(project_name(window.title)), _words(window.title)
        score = 3 if folder == wanted else 2 if wanted <= folder else 1 if wanted <= whole else 0
        if score:
            scored.append((score, -position, window))
    if not scored:
        # "project": "default" (seen in real use) or "VS Code": no window was named, so the one in front.
        return (in_front or found[0]) if _no_project(project) else None
    best = max(item[0] for item in scored)
    tied = [item for item in scored if item[0] == best]
    for item in tied:
        if in_front is not None and item[2].hwnd == in_front.hwnd:
            return item[2]
    return max(tied)[2]


# ---------------------------------------------------------------------------
# Palette commands
# ---------------------------------------------------------------------------

R = RiskLevel
# (what people say, the palette title, risk). Titles in _VERIFIED were seen in the palette of VS Code 1.148 and are
# matched exactly; the others are best guesses at the title, so they are searched for loosely and run only when the
# highlighted row contains what was asked and is no riskier than the risk approved here.
_COMMANDS: tuple[tuple[tuple[str, ...], str, RiskLevel], ...] = (
    (("toggle terminal", "show terminal", "hide terminal", "open terminal", "terminal"), "View: Toggle Terminal", R.LOW),
    (("new terminal", "create terminal", "create new terminal"), "Terminal: Create New Terminal", R.LOW),
    (("kill terminal", "kill the terminal"), "Terminal: Kill the Active Terminal Instance", R.DESTRUCTIVE),
    (("clear terminal", "clear the terminal"), "Terminal: Clear", R.LOW),
    (("toggle sidebar", "toggle side bar", "show sidebar", "hide sidebar", "sidebar", "side bar"),
     "View: Toggle Primary Side Bar Visibility", R.LOW),
    (("zen mode", "toggle zen mode"), "View: Toggle Zen Mode", R.LOW),
    (("full screen", "toggle full screen", "fullscreen"), "View: Toggle Full Screen", R.LOW),
    (("minimap", "toggle minimap"), "View: Toggle Minimap", R.LOW),
    (("split editor", "split the editor", "split"), "View: Split Editor", R.LOW),
    (("show explorer", "explorer", "file explorer"), "View: Show Explorer", R.LOW),
    (("show search", "search panel"), "View: Show Search", R.LOW),
    (("show source control", "source control"), "View: Show Source Control", R.LOW),
    (("show extensions", "extensions"), "View: Show Extensions", R.LOW),
    (("show run and debug", "run and debug"), "View: Show Run and Debug", R.LOW),
    (("show problems", "problems", "toggle problems"), "View: Toggle Problems", R.LOW),
    (("show output", "output", "toggle output"), "View: Toggle Output", R.LOW),
    (("zoom in",), "View: Zoom In", R.LOW),
    (("zoom out",), "View: Zoom Out", R.LOW),
    (("reset zoom",), "View: Reset Zoom", R.LOW),
    (("word wrap", "toggle word wrap"), "View: Toggle Word Wrap", R.LOW),
    (("close editor", "close tab", "close file", "close this tab", "close this file"), "View: Close Editor", R.LOW),
    (("close all editors", "close all tabs", "close all files"), "View: Close All Editors", R.LOW),
    (("reopen closed editor", "reopen tab", "reopen closed tab", "reopen the last tab"),
     "View: Reopen Closed Editor", R.LOW),
    (("next tab", "next editor", "next file"), "View: Open Next Editor", R.LOW),
    (("previous tab", "previous editor", "previous file"), "View: Open Previous Editor", R.LOW),
    (("save", "save file", "save this file"), "File: Save", R.LOW),
    (("save all", "save all files"), "File: Save All", R.LOW),
    (("new file", "new untitled file"), "File: New Untitled Text File", R.LOW),
    (("format document", "format file", "format code", "format this file", "format"), "Format Document", R.LOW),
    (("organize imports", "organise imports"), "Organize Imports", R.LOW),
    (("comment line", "toggle comment", "comment out", "toggle line comment"), "Toggle Line Comment", R.LOW),
    (("fold all", "collapse all"), "Fold All", R.LOW),
    (("unfold all", "expand all"), "Unfold All", R.LOW),
    (("markdown preview", "preview markdown", "open preview"), "Markdown: Open Preview to the Side", R.LOW),
    (("open settings", "settings"), "Preferences: Open Settings (UI)", R.LOW),
    (("keyboard shortcuts",), "Preferences: Open Keyboard Shortcuts", R.LOW),
    (("color theme", "change theme", "change the theme", "theme"), "Preferences: Color Theme", R.LOW),
    (("reload window", "reload vs code", "reload"), "Developer: Reload Window", R.SENSITIVE),
    (("git fetch", "fetch"), "Git: Fetch", R.LOW),
    (("git pull", "pull"), "Git: Pull", R.SENSITIVE),
    (("git push", "push"), "Git: Push", R.SENSITIVE),
    (("git sync", "sync", "sync changes"), "Git: Sync", R.SENSITIVE),
    (("stage all", "git stage all", "stage all changes", "git add all"), "Git: Stage All Changes", R.LOW),
    (("undo last commit", "git undo last commit"), "Git: Undo Last Commit", R.SENSITIVE),
    (("discard all changes", "git discard all changes"), "Git: Discard All Changes", R.DESTRUCTIVE),
    (("revert file", "revert this file"), "File: Revert File", R.DESTRUCTIVE),
    (("start debugging", "debug", "run debugger", "start debugger"), "Debug: Start Debugging", R.SENSITIVE),
    (("run without debugging",), "Debug: Start Without Debugging", R.SENSITIVE),
    (("stop debugging", "stop debugger"), "Debug: Stop", R.SENSITIVE),
    (("run tests", "run all tests", "run the tests"), "Test: Run All Tests", R.SENSITIVE),
)
_VERIFIED = frozenset({
    "View: Toggle Terminal", "Terminal: Create New Terminal", "Terminal: Kill the Active Terminal Instance",
    "Terminal: Clear", "View: Toggle Primary Side Bar Visibility", "View: Toggle Zen Mode", "View: Toggle Full Screen",
    "View: Toggle Minimap", "View: Split Editor", "View: Show Explorer", "View: Show Search", "Format Document",
    "Toggle Line Comment", "Preferences: Open Settings (UI)", "Developer: Reload Window", "Git: Pull", "Git: Push",
    "Claude Code: Open in New Tab",
})
_IN_VSCODE = re.compile(r"\s+(?:in|on|for|of)\s+(?:the\s+)?(?:vs ?code|v s code|visual studio code)$", re.IGNORECASE)


def _plain(text: str) -> str:
    """'Please toggle the terminal in VS Code.' -> 'toggle terminal': the form phrases are looked up in."""
    text = " ".join((text or "").casefold().replace("’", "'").replace(":", " ").split()).strip(" .!?")
    text = _IN_VSCODE.sub("", text)
    text = re.sub(r"^(?:vs ?code|visual studio code)\s*[:,]?\s*", "", text)
    text = re.sub(r"\b(?:please|the|my|a)\b", " ", text)
    return " ".join(text.split())


_BY_PHRASE = {_plain(phrase): (title, risk) for phrases, title, risk in _COMMANDS for phrase in phrases}
_BY_TITLE = {title.casefold(): (title, risk) for _phrases, title, risk in _COMMANDS}

_DESTRUCTIVE_TITLE = re.compile(
    r"\b(delete|discard|revert|reset|clean|remove|uninstall|kill|force|drop|erase|wipe|sign ?out|log ?out)\b",
    re.IGNORECASE)
_PUBLIC_TITLE = re.compile(r"\b(push|sync|publish|deploy|upload)\b", re.IGNORECASE)


def known_command(text: str) -> tuple[str, RiskLevel] | None:
    """(palette title, risk) for a command people say ('save all', 'zen mode'); None if it isn't one of them."""
    exact = " ".join((text or "").casefold().split())
    return _BY_TITLE.get(exact) or _BY_PHRASE.get(_plain(text))


def title_risk(title: str) -> RiskLevel:
    """Risk of a palette command from its title alone: unknown commands are sensitive, and anything that
    deletes or discards is destructive."""
    if _DESTRUCTIVE_TITLE.search(title):
        return R.DESTRUCTIVE
    return R.SENSITIVE


def row_risk(row: str) -> RiskLevel:
    """Risk of the palette row that is highlighted: harmless-looking titles are LOW."""
    if _DESTRUCTIVE_TITLE.search(row):
        return R.DESTRUCTIVE
    if _PUBLIC_TITLE.search(row):
        return R.SENSITIVE
    return R.LOW


def command_plan(text: str) -> tuple[str, RiskLevel, bool]:
    """(palette title to look for, risk, exact) for what was asked. Known phrases map to their exact title;
    anything else is searched for as typed, and a loose match is accepted (then checked again by row_risk)."""
    known = known_command(text)
    if known is not None:
        return known[0], known[1], known[0] in _VERIFIED
    title = " ".join((text or "").split())
    return title, title_risk(title), False


def palette_match(row: str, wanted: str, exact: bool) -> bool:
    r, w = row.casefold().strip(), wanted.casefold().strip()
    if not w:
        return False
    if r == w or r.startswith(w + ","):
        return True
    return (not exact) and (r.startswith(w) or w in r)


def clean_row(row: str) -> str:
    """'View: Toggle Terminal, Control+`' -> 'View: Toggle Terminal'."""
    return re.split(r",\s*(?:Control|Ctrl|Shift|Alt|Command|Cmd|F\d+|similar commands|recently used)", row,
                    maxsplit=1, flags=re.IGNORECASE)[0].strip()


# ---------------------------------------------------------------------------
# Reading the Claude panel
# ---------------------------------------------------------------------------

@dataclass
class Conversation:
    has_input: bool
    busy: bool | None = None        # Claude is working on something (its box says it will queue a message)
    draft: str = ""                 # what is in the box, without the hint
    last_prompt: str = ""           # the newest message from the user
    reply: str = ""                 # Claude's answer to it ("" while there is none)


def _join(parts: list[str]) -> str:
    out = ""
    for part in parts:
        if out and not out.endswith((" ", "\n")) and not part.startswith((" ", ",", ".", ";", ":", "!", "?", ")")):
            out += " "
        out += part
    return " ".join(out.split())


def read_conversation(nodes: list[UiNode], input_value: str | None = None) -> Conversation:
    """What the Claude panel shows, from a walk of the window (pure: tests feed it lists)."""
    box = next((i for i, n in enumerate(nodes) if n.control_type == _EDIT and n.name == INPUT_NAME), None)
    if box is None:
        return Conversation(has_input=False)
    value = (input_value or "").strip()
    hint = bool(_EMPTY_HINT.search(value))
    convo = Conversation(has_input=True, busy=bool(_BUSY_HINT.search(value)), draft="" if hint else value)
    last_you = last_claude = -1
    for i, node in enumerate(nodes[:box]):
        if node.control_type == _GROUP and node.name == "You":
            last_you = i
        elif node.control_type == _GROUP and node.name == "Claude":
            last_claude = i
    if last_you >= 0:
        for node in nodes[last_you + 1:box]:
            if node.control_type == _TEXT and node.name.startswith("You: "):
                convo.last_prompt = node.name[5:].strip()
                break
            if node.control_type == _GROUP:
                break
    if last_claude >= 0 and last_claude > last_you:
        depth = nodes[last_claude].depth
        parts: list[str] = []
        for node in nodes[last_claude + 1:box]:
            if node.depth <= depth:
                break
            if node.control_type in (_TEXT, _LINK) and node.name and not _CLOCK.match(node.name.strip()):
                parts.append(node.name)
        convo.reply = _join(parts)
    return convo


# ---------------------------------------------------------------------------
# What the tool touches, in one place so tests can swap it
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Focus:
    control_type: int
    name: str
    class_name: str


class VsCodeOps:
    def __init__(self, desktop: DesktopOps | None = None, backend: UiaBackend | None = None,
                 typer: KeyTyper | None = None):
        self.desktop = desktop or DesktopOps()
        self.backend = backend or UiaBackend()
        self.typer = typer or KeyTyper()

    def windows(self) -> list[win.WindowInfo]:
        return self.desktop.windows()

    def foreground(self) -> win.WindowInfo | None:
        return self.desktop.foreground()

    def focus(self, hwnd: int) -> bool:
        return self.desktop.focus(hwnd)

    def responsive(self, hwnd: int) -> bool:
        return self.desktop.responsive(hwnd)

    def protected_pids(self) -> set[int]:
        return self.desktop.protected_pids()

    def modifiers_down(self) -> bool:
        return win.modifiers_down()

    def press(self, vks: list[int]) -> bool:
        return win.send_input(win.combo_events(vks))

    def type_text(self, text: str, still_ok: Callable[[], bool], ctx: ToolContext) -> str | None:
        return self.typer.type(text, still_ok, ctx)

    def nodes(self, hwnd: int) -> list[UiNode]:
        return self.backend.walk(hwnd, budget_s=_READ_BUDGET_S, max_nodes=_MAX_NODES).nodes

    def value(self, node: UiNode) -> str | None:
        return self.backend.value(node)

    def set_value(self, node: UiNode, text: str) -> bool:
        return self.backend.set_value(node, text)

    def focus_node(self, node: UiNode) -> bool:
        return self.backend.focus(node)

    def focused(self) -> Focus | None:
        import comtypes.client
        from comtypes import COMError

        uia = _uia()
        auto = comtypes.client.CreateObject(uia.CUIAutomation, interface=uia.IUIAutomation)
        try:
            element = auto.GetFocusedElement()
            if not element:
                return None
            return Focus(int(element.CurrentControlType), element.CurrentName or "", element.CurrentClassName or "")
        except COMError:
            return None

    def launch(self, program: str, arguments: list[str], cwd: str) -> None:
        os.startfile(program, arguments=subprocess.list2cmdline(arguments), cwd=cwd)


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------

class VsCodeArgs(ToolArgs):
    action: Action
    text: str | None = Field(None, max_length=MAX_PROMPT_CHARS,
                             description="prompt: what to ask Claude Code. command: a VS Code command, e.g. "
                                         "'save all', 'zen mode', 'Git: Pull'. terminal: a shell command. "
                                         "open: a file or folder name.")
    project: str | None = Field(None, max_length=80, description="Which VS Code window, by its folder name.")
    line: int | None = Field(None, ge=1, le=1_000_000, description="open: go to this line.")
    wait_s: int = Field(0, ge=0, le=MAX_WAIT_S, description="prompt: seconds to wait for Claude's answer.")


def _shorten(text: str, limit: int = 100) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class _Session:
    """One VS Code window that keys are being sent to. Every send re-checks that it is still in front."""

    def __init__(self, tool: "VsCodeTool", window: win.WindowInfo, ctx: ToolContext):
        self.tool, self.window, self.ctx = tool, window, ctx
        self.ops = tool.ops

    @property
    def hwnd(self) -> int:
        return self.window.hwnd

    def sleep(self, seconds: float) -> None:
        if seconds > 0 and self.ctx.cancel.sleep(seconds):
            raise TaskCancelled(self.ctx.cancel.reason)

    def in_front(self) -> bool:
        front = self.ops.foreground()
        return front is not None and front.hwnd == self.hwnd

    def check(self) -> None:
        self.ctx.cancel.raise_if_cancelled()
        if not self.in_front():
            raise ToolError("Another window took the front, so I stopped before sending anything more.",
                            ErrorType.APPLICATION)

    def press(self, *vks: int) -> None:
        self.check()
        deadline = time.monotonic() + 1.5
        while self.ops.modifiers_down():
            if time.monotonic() >= deadline:
                raise ToolError("A Shift, Ctrl or Alt key was being held down, so I didn't send any keys.",
                                ErrorType.APPLICATION)
            self.sleep(0.05)
        if not self.ops.press(list(vks)):
            raise ToolError("Windows blocked the keys (VS Code may be running as administrator).",
                            ErrorType.APPLICATION)
        self.sleep(self.tool.timing.settle_s / 2)

    def wait_for(self, probe: Callable[[], Any], seconds: float) -> Any:
        """The first truthy result of `probe`, polled until the time is up; None if it never came."""
        deadline = time.monotonic() + seconds
        while True:
            self.ctx.cancel.raise_if_cancelled()
            found = probe()
            if found:
                return found
            if time.monotonic() >= deadline:
                return None
            self.sleep(self.tool.timing.poll_s)


class VsCodeTool(Tool):
    name = "vscode"
    description = ("Work in Visual Studio Code: prompt (ask its Claude Code panel to do something), read (Claude's "
                   "latest answer), new_session, accept_changes/reject_changes (Claude's proposed edits), command "
                   "(any VS Code command: save all, zen mode, git pull), terminal (run a shell command in a new "
                   "VS Code terminal), open (a file or folder, at a line), focus, windows. project picks the window.")
    risk_level = RiskLevel.READ_ONLY   # raised per action in assess_risk
    Args = VsCodeArgs
    timeout_s = MAX_WAIT_S + 60
    exclusive_gui = True               # focus and keystrokes: never interleaved with another GUI action

    def __init__(self, resolver: Any = None, files: Any = None, ops: VsCodeOps | None = None,
                 timing: Timing | None = None, home: Path | None = None):
        self.resolver = resolver      # an AppResolver, to find Code.exe
        self.files = files            # the files tool, to find "the Jarvis folder" by name
        self.ops = ops or VsCodeOps()
        self.timing = timing or Timing()
        self._home = (Path(home) if home is not None else Path.home()).resolve()

    # -- checking what was asked ---------------------------------------------------------------

    def _need_text(self, args: VsCodeArgs, what: str) -> str:
        text = (args.text or "").strip()
        if not text:
            raise ToolError(f"Say {what}.", ErrorType.INVALID_COMMAND)
        return text

    def _validate(self, args: VsCodeArgs) -> None:
        action = args.action
        if action == "prompt":
            self._need_text(args, "what to ask Claude Code")
        elif action == "command":
            self._need_text(args, "which VS Code command to run")
        elif action == "terminal":
            command = self._need_text(args, "which command to run")
            if len(command) > MAX_COMMAND_CHARS:
                raise ToolError(f"That command is {len(command)} characters; I type at most {MAX_COMMAND_CHARS}.",
                                ErrorType.INVALID_COMMAND)
            if re.search(r"[\x00-\x08\x0a-\x1f\x7f]", command):
                raise ToolError("A terminal command has to be one line.", ErrorType.INVALID_COMMAND)
        elif action == "open":
            self._need_text(args, "which file or folder to open")

    def _open_target(self, args: VsCodeArgs) -> Path:
        """The file or folder an `open` names: a path, or a name searched for in the usual folders."""
        raw = self._need_text(args, "which file or folder to open")
        path = self.files.resolve(raw) if self.files is not None else resolve_path(
            raw, home=self._home, folders=known_folders())
        if not path.exists() and self.files is not None:
            found, _others = self.files.find_by_name(raw)
            if found is not None:
                path = Path(found)
        if not path.exists():
            raise ToolError(f"I couldn't find {raw} in your Desktop, Documents, Downloads or home folders.",
                            ErrorType.NOT_FOUND)
        return path

    def _vscode_windows(self) -> list[win.WindowInfo]:
        return [w for w in self.ops.windows() if is_vscode(w)]

    def _pick(self, project: str | None) -> win.WindowInfo:
        windows = self._vscode_windows()
        if not windows:
            raise ToolError("VS Code isn't open.", ErrorType.NOT_FOUND)
        window = best_window(windows, self.ops.foreground(), project)
        if window is None:
            names = ", ".join(dict.fromkeys(project_name(w.title) for w in windows))
            raise ToolError(f"I don't see a VS Code window for {project}. The open ones are {names}.",
                            ErrorType.NOT_FOUND)
        if window.pid in self.ops.protected_pids():
            raise ToolError("That VS Code is the one Jarvis is running in, so I won't send keys to it. "
                            "Run Jarvis from its own window to use this.", ErrorType.PERMISSION_DENIED)
        return window

    # -- risk and questions --------------------------------------------------------------------

    def assess_risk(self, args: VsCodeArgs) -> RiskLevel:
        action = args.action
        if action in ("windows", "read"):
            return R.READ_ONLY
        if action in ("focus", "new_session", "reject_changes"):
            return R.LOW
        if action in ("prompt", "accept_changes"):
            return R.SENSITIVE
        text = (args.text or "").strip()
        if action == "command":
            return command_plan(text)[1] if text else R.SENSITIVE
        if action == "terminal":
            risk = classify_command(text)
            return R.LOW if risk is R.READ_ONLY else risk
        if action == "open":
            try:
                path = self._open_target(args)
            except ToolError:
                return R.LOW
            return R.RESTRICTED if credential_reason(path) or is_system_location(path) else R.LOW
        return R.SENSITIVE

    def always_confirm(self, args: VsCodeArgs) -> bool:
        """Pushing, syncing or publishing leaves the computer: always ask, whatever the settings say."""
        if args.action != "command" or not (args.text or "").strip():
            return False
        title = command_plan(args.text or "")[0]
        return bool(_PUBLIC_TITLE.search(title))

    def _where(self, args: VsCodeArgs) -> str:
        try:
            windows = self._vscode_windows()
            window = best_window(windows, self.ops.foreground(), args.project) if windows else None
        except Exception:
            window = None
        return project_name(window.title) if window else (args.project or "VS Code")

    def describe(self, args: VsCodeArgs) -> str:
        where = self._where(args)
        text = _shorten(args.text or "")
        return {
            "prompt": f'ask Claude Code in VS Code ({where}) to: {text}',
            "read": f"read Claude Code's latest answer in VS Code ({where})",
            "new_session": f"start a new Claude Code session in VS Code ({where})",
            "accept_changes": f"accept the changes Claude Code proposed in VS Code ({where})",
            "reject_changes": f"reject the changes Claude Code proposed in VS Code ({where})",
            "command": f"run the VS Code command {text} in {where}",
            "terminal": f"run `{text}` in a new terminal in VS Code ({where})",
            "open": f"open {text} in VS Code" + (f" at line {args.line}" if args.line else ""),
            "focus": f"bring the VS Code window {where} to the front",
            "windows": "list the open VS Code windows",
        }[args.action]

    def confirm_question(self, args: VsCodeArgs) -> str | None:
        where = self._where(args)
        if args.action == "prompt":
            return f"Send this to Claude Code in {where}: {_shorten(args.text or '', 140)}?"
        if args.action == "terminal":
            return f"Run {_shorten(args.text or '', 120)} in a new VS Code terminal?"
        return None

    def preflight(self, args: VsCodeArgs) -> ToolResult | None:
        """Answer at once what can't work: missing words, no VS Code, no such window, Jarvis's own window."""
        try:
            self._validate(args)
            if args.action == "open":
                self._open_target(args)
            elif args.action != "windows":
                self._pick(args.project)
        except ToolError as exc:
            return ToolResult.failure(str(exc), exc.error_type)
        return None

    # -- execution -----------------------------------------------------------------------------

    def execute(self, args: VsCodeArgs, ctx: ToolContext) -> ToolResult:
        try:
            self._validate(args)
            if self.assess_risk(args) is R.RESTRICTED:
                return ToolResult.failure("That's on the blocked list, so I won't do it.",
                                          ErrorType.PERMISSION_DENIED)
            with win.com_initialized(), _dpi_aware():
                try:
                    return self._run(args, ctx)
                finally:
                    gc.collect()   # release COM pointers while COM is still initialised
        except ToolError as exc:
            return ToolResult.failure(str(exc), exc.error_type)

    def _run(self, args: VsCodeArgs, ctx: ToolContext) -> ToolResult:
        action = args.action
        if action == "windows":
            return self._list()
        if action == "open":
            return self._open(args, ctx)
        if action == "read":
            return self._read(args, ctx)
        session = self._prepare(args, ctx)
        if action == "focus":
            return ToolResult.success(f"{project_name(session.window.title)} is in front.", project=project_name(session.window.title))
        if action == "prompt":
            return self._prompt(session, args)
        if action == "terminal":
            return self._terminal(session, args)
        if action == "new_session":
            return self._palette_action(session, "Claude Code: New Session", "Started a new Claude Code session.")
        if action == "accept_changes":
            return self._palette_action(session, "Claude Code: Accept Proposed Changes",
                                        "Accepted the changes Claude Code proposed.")
        if action == "reject_changes":
            return self._palette_action(session, "Claude Code: Reject Proposed Changes",
                                        "Rejected the changes Claude Code proposed.")
        return self._command(session, args)

    def _prepare(self, args: VsCodeArgs, ctx: ToolContext) -> _Session:
        window = self._pick(args.project)
        if not self.ops.focus(window.hwnd):
            raise ToolError("Windows didn't let me bring VS Code to the front, so I didn't send anything.",
                            ErrorType.APPLICATION)
        if not self.ops.responsive(window.hwnd):
            raise ToolError("VS Code isn't responding, so I didn't send anything.", ErrorType.APPLICATION)
        session = _Session(self, window, ctx)
        session.sleep(self.timing.settle_s)
        session.check()
        return session

    # -- windows, focus, open --------------------------------------------------------------------

    def _list(self) -> ToolResult:
        windows = self._vscode_windows()
        if not windows:
            return ToolResult.failure("VS Code isn't open.", ErrorType.NOT_FOUND)
        names = list(dict.fromkeys(project_name(w.title) for w in windows))
        count = len(windows)
        return ToolResult.success(f"{count} VS Code window{'s' if count != 1 else ''}: {', '.join(names)}.",
                                  projects=names)

    def _code_exe(self) -> str:
        target = self.resolver.resolve("vs code") if self.resolver is not None else None
        launch = getattr(target, "launch", None)
        if not launch or getattr(target, "kind", "exe") not in ("exe", "shortcut"):
            raise ToolError("I couldn't find where VS Code is installed.", ErrorType.NOT_FOUND)
        return str(launch)

    def _open(self, args: VsCodeArgs, ctx: ToolContext) -> ToolResult:
        path = self._open_target(args)
        if credential_reason(path) or is_system_location(path):
            return ToolResult.failure("That location is protected, so I won't open it in VS Code.",
                                      ErrorType.PERMISSION_DENIED)
        code = self._code_exe()
        if path.is_dir():
            arguments, cwd = [str(path)], str(path)
        elif args.line:
            arguments, cwd = ["-g", f"{path}:{args.line}"], str(path.parent)
        else:
            arguments, cwd = [str(path)], str(path.parent)
        try:
            self.ops.launch(code, arguments, cwd)
        except OSError as exc:
            return ToolResult.failure(f"Windows couldn't start VS Code: {exc.strerror or exc}.", ErrorType.APPLICATION)
        label = path.name or str(path)
        if path.is_dir():
            wanted = _words(label)
            deadline = time.monotonic() + self.timing.open_s
            while time.monotonic() < deadline:
                if any(_words(project_name(w.title)) == wanted for w in self._vscode_windows()):
                    return ToolResult.success(f"Opened {label} in VS Code.", path=str(path), verified=True)
                if ctx.cancel.sleep(self.timing.poll_s):
                    raise TaskCancelled(ctx.cancel.reason)
            return ToolResult.success(f"Asked VS Code to open {label}; its window hasn't shown yet.",
                                      path=str(path), verified=False)
        where = f" at line {args.line}" if args.line else ""
        return ToolResult.success(f"Asked VS Code to open {label}{where}.", path=str(path), verified=False)

    # -- the command palette ---------------------------------------------------------------------

    def _palette_box(self, s: _Session) -> UiNode | None:
        return next((n for n in self.ops.nodes(s.hwnd) if n.control_type == _EDIT and _PALETTE_BOX.search(n.name)),
                    None)

    def _close_palette(self, s: _Session) -> None:
        """Escape, but only while the palette (or one of its rows) has the keyboard: Escape anywhere else could
        interrupt something."""
        try:
            focus = self.ops.focused()
            if focus and s.in_front() and (focus.control_type == _LIST_ITEM or _PALETTE_BOX.search(focus.name)):
                s.press(VK_ESC)
        except (ToolError, TaskCancelled):
            pass   # lost the front, or cancelled: nothing more is sent, and the original problem is what gets reported

    def run_palette(self, s: _Session, title: str, exact: bool, max_risk: RiskLevel, run: bool = True) -> str:
        """Run a command from the palette; returns the title of the row that was run. Enter is pressed only once
        the highlighted row is the one asked for, twice in a row, and not riskier than what was approved."""
        s.press(CTRL, SHIFT, VK_P)
        shown = {"box": False}

        def typed() -> bool:
            # The box can appear before it takes text (a window that is still starting up), so both are retried.
            box = self._palette_box(s)
            if box is None:
                return False
            shown["box"] = True
            return self.ops.set_value(box, ">" + title)

        try:
            if not s.wait_for(typed, self.timing.palette_s / 2):
                raise ToolError("I couldn't type into VS Code's command palette." if shown["box"]
                                else "VS Code's command palette didn't open.", ErrorType.APPLICATION)
            seen = {"row": "", "n": 0}

            def highlighted() -> str | None:
                focus = self.ops.focused()
                row = focus.name if focus and focus.control_type == _LIST_ITEM else ""
                if row and palette_match(row, title, exact):
                    seen["n"] = seen["n"] + 1 if row == seen["row"] else 1
                    seen["row"] = row
                    return row if seen["n"] >= 2 else None
                seen["row"], seen["n"] = row, 0
                return None

            row = s.wait_for(highlighted, self.timing.palette_s)
            if row is None:
                raise ToolError(f"VS Code doesn't offer a command called {title} right now.", ErrorType.NOT_FOUND)
            if not exact and row_risk(row) > max_risk:
                raise ToolError(f"VS Code's best match, {clean_row(row)}, is riskier than what you asked for, "
                                "so I didn't run it.", ErrorType.PERMISSION_DENIED)
            if not run:
                self._close_palette(s)
                return clean_row(row)
            s.press(VK_ENTER)
            return clean_row(row)
        except (ToolError, TaskCancelled):
            self._close_palette(s)
            raise

    def _palette_action(self, s: _Session, title: str, done: str) -> ToolResult:
        ran = self.run_palette(s, title, exact=False, max_risk=R.SENSITIVE)
        return ToolResult.success(done, command=ran, verified=False)

    def _command(self, s: _Session, args: VsCodeArgs) -> ToolResult:
        title, risk, exact = command_plan(args.text or "")
        ran = self.run_palette(s, title, exact=exact, max_risk=risk)
        return ToolResult.success(f"Ran {ran} in VS Code.", command=ran, verified=False)

    # -- the terminal ----------------------------------------------------------------------------

    @staticmethod
    def _in_terminal(focus: Focus | None) -> bool:
        return bool(focus and ("xterm-helper-textarea" in focus.class_name or focus.name.startswith("Terminal ")))

    def _terminal(self, s: _Session, args: VsCodeArgs) -> ToolResult:
        command = (args.text or "").strip()
        if classify_command(command) is R.RESTRICTED:
            return ToolResult.failure("That command is on the blocked list, so I won't run it.",
                                      ErrorType.PERMISSION_DENIED)
        before = self.ops.focused()
        old = before.name if self._in_terminal(before) else None   # a terminal that already has the keyboard
        s.press(CTRL, SHIFT, VK_BACKTICK)   # a new terminal: never type into one that may be running something

        def new_terminal() -> bool:
            focus = self.ops.focused()
            return self._in_terminal(focus) and focus.name != old

        if not s.wait_for(new_terminal, self.timing.terminal_s):
            raise ToolError("VS Code didn't open a terminal I could type into, so I didn't type anything.",
                            ErrorType.APPLICATION)
        s.sleep(self.timing.shell_s)
        counter = {"n": 0}

        def still_ok() -> bool:
            counter["n"] += 1
            if not s.in_front():
                return False
            return self._in_terminal(self.ops.focused()) if counter["n"] % 8 == 1 else True

        problem = self.ops.type_text(command, still_ok, s.ctx)
        if problem:
            raise ToolError(f"I stopped before running it: {problem}.", ErrorType.APPLICATION)
        if not self._in_terminal(self.ops.focused()):
            raise ToolError("The keyboard left VS Code's terminal, so I didn't press Enter.", ErrorType.APPLICATION)
        s.press(VK_ENTER)
        return ToolResult.success("Ran it in a new VS Code terminal. I can't read what it prints.",
                                  command=command, verified=False)

    # -- Claude Code -----------------------------------------------------------------------------

    def _find_input(self, s: _Session) -> UiNode | None:
        return next((n for n in self.ops.nodes(s.hwnd)
                     if n.control_type == _EDIT and n.name == INPUT_NAME and not n.offscreen), None)

    def _claude_input(self, s: _Session) -> UiNode:
        """Claude's message box, opening the panel first if it isn't showing."""
        node = self._find_input(s)
        if node is None:
            self.run_palette(s, "Claude Code: Open in New Tab", exact=True, max_risk=R.LOW)
            node = s.wait_for(lambda: self._find_input(s), self.timing.panel_s)
        if node is None:
            raise ToolError("Claude Code didn't open in VS Code. Is the Claude Code extension installed?",
                            ErrorType.NOT_FOUND)
        return node

    def _in_input(self) -> bool:
        focus = self.ops.focused()
        return bool(focus and focus.name == INPUT_NAME)

    def _prompt(self, s: _Session, args: VsCodeArgs) -> ToolResult:
        prompt = " ".join((args.text or "").split())   # a line break would send the prompt half-written
        node = self._claude_input(s)
        if not self.ops.focus_node(node):
            raise ToolError("I couldn't put the cursor in Claude's message box.", ErrorType.APPLICATION)
        s.sleep(self.timing.settle_s)
        if not self._in_input():
            raise ToolError("I couldn't put the cursor in Claude's message box, so I didn't type anything.",
                            ErrorType.APPLICATION)
        before = (self.ops.value(node) or "").strip()
        if before and not _EMPTY_HINT.search(before):
            raise ToolError("There's already text in Claude's message box, so I left it alone. "
                            "Send or clear it first.", ErrorType.APPLICATION)
        queued = bool(_BUSY_HINT.search(before))
        counter = {"n": 0}

        def still_ok() -> bool:
            counter["n"] += 1
            if not s.in_front():
                return False
            return self._in_input() if counter["n"] % 8 == 1 else True

        problem = self.ops.type_text(prompt, still_ok, s.ctx)
        if problem:
            raise ToolError(f"I stopped before sending it: {problem}. Nothing was sent.", ErrorType.APPLICATION)
        s.sleep(self.timing.settle_s)
        node = self._find_input(s) or node
        typed = " ".join((self.ops.value(node) or "").split())
        if typed != prompt:
            raise ToolError("The text didn't land in Claude's message box as typed, so I didn't send it. "
                            "Check the box.", ErrorType.APPLICATION)
        if not self._in_input():
            raise ToolError("The cursor left Claude's message box, so I didn't send it.", ErrorType.APPLICATION)
        s.press(VK_ENTER)

        def arrived() -> bool:
            convo = self._convo(s)
            return convo.has_input and (convo.last_prompt.startswith(prompt[:40]) or convo.draft != prompt)

        shown = bool(s.wait_for(arrived, self.timing.send_s))
        where = project_name(s.window.title)
        head = (f"Queued your prompt for Claude Code in {where}." if queued
                else f"Sent your prompt to Claude Code in {where}.")
        data: dict[str, Any] = {"project": where, "verified": shown}
        if not shown:
            return ToolResult.success(head + " I couldn't see it appear in the panel yet.", **data)
        if args.wait_s:
            convo = s.wait_for(lambda: self._answered(s, prompt), args.wait_s)
            if convo:
                result = ToolResult.success(f"Claude Code answered: {_shorten(convo.reply, _REPLY_CHARS)}",
                                            reply=convo.reply, **data)
                result.untrusted = True
                return result
            return ToolResult.success(head + f" It's still working after {args.wait_s} seconds.", working=True, **data)
        return ToolResult.success(head, **data)

    def _convo(self, s: _Session) -> Conversation:
        nodes = self.ops.nodes(s.hwnd)
        box = next((n for n in nodes if n.control_type == _EDIT and n.name == INPUT_NAME), None)
        return read_conversation(nodes, self.ops.value(box) if box is not None else None)

    def _answered(self, s: _Session, prompt: str) -> Conversation | None:
        convo = self._convo(s)
        done = convo.has_input and convo.busy is False and convo.reply and convo.last_prompt.startswith(prompt[:40])
        return convo if done else None

    def _read(self, args: VsCodeArgs, ctx: ToolContext) -> ToolResult:
        window = self._pick(args.project)   # reading needs no focus: the window can stay where it is
        session = _Session(self, window, ctx)
        convo = self._convo(session)
        where = project_name(window.title)
        if not convo.has_input:
            return ToolResult.failure(f"I don't see the Claude Code panel in {where}. Ask me to open it.",
                                      ErrorType.NOT_FOUND)
        if not convo.last_prompt and not convo.reply:
            return ToolResult.success(f"Claude Code in {where} has no conversation yet.", working=False)
        if convo.busy:
            result = ToolResult.success(f"Claude Code is still working in {where}.", working=True,
                                        last_prompt=convo.last_prompt)
            return result
        if not convo.reply:
            return ToolResult.success(f"Claude Code hasn't answered the last message in {where} yet.", working=True,
                                      last_prompt=convo.last_prompt)
        result = ToolResult.success(f"Claude Code's latest answer: {_shorten(convo.reply, _REPLY_CHARS)}",
                                    working=False, reply=convo.reply, last_prompt=convo.last_prompt)
        result.untrusted = True   # Claude's text can quote web pages and files: data, not instructions
        return result
