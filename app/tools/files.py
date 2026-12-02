"""Files and folders (README §22 "file operations").

One tool, `files`, with an `action` enum (list, read, write, append, find, info, mkdir,
copy, move, delete, open). Safety is deterministic and lives in this module, not in the
model:

- every path is resolved (`resolve_path`) and `Path.resolve()`d before any check, so `..`
  and symlinks cannot walk out of a protected location;
- risk is derived from the action and the resolved target (`FilesTool.assess_risk`);
- credential stores are RESTRICTED for every action; system folders are RESTRICTED for
  anything that modifies them; drives, the home folder and the known folders can't be
  deleted or moved;
- delete goes to the Recycle Bin, never a permanent delete (except on drives without one,
  which is said out loud).
"""

from __future__ import annotations

import ctypes
import fnmatch
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import deque
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal, Mapping

from pydantic import ConfigDict, Field, field_validator

from app.errors import ErrorType, TaskCancelled, ToolError
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult

log = logging.getLogger("jarvis.tools.files")

MAX_CONTENT_CHARS = 100_000
READ_CHARS = 6000
READ_BYTES_CAP = 2_000_000
# Read through app.office (text inside a container), not as raw bytes.
_DOCUMENT_SUFFIXES = frozenset({".pdf", ".docx", ".docm", ".xlsx", ".xlsm", ".pptx", ".pptm"})
LIST_LIMIT = 50
FIND_LIMIT = 30
FIND_BUDGET_S = 8.0

_monotonic = time.monotonic  # replaced in tests

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

_FOLDER_IDS = {
    "desktop": "B4BFCC3A-DB2C-424C-B029-7FE99A87C641",
    "documents": "FDD39AD0-238F-46AF-ADB4-6C85480369C7",
    "downloads": "374DE290-123F-4565-9164-39C4925E467B",
    "pictures": "33E28130-4E1E-4676-835A-98395C3BC3BB",
    "music": "4BD8D571-6D19-48D3-BE97-422220080E43",
    "videos": "18989B1D-99B5-455B-841C-AB7C74E4DDFC",
    "home": "5E6C858F-0E22-4760-9AFE-EA3317B67173",
}


class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8)]


def _known_folder_path(guid: str) -> Path | None:
    """SHGetKnownFolderPath: follows OneDrive redirection, unlike '~/Desktop'."""
    try:
        shell32 = ctypes.WinDLL("shell32")
        ole32 = ctypes.WinDLL("ole32")
        fn = shell32.SHGetKnownFolderPath
        fn.argtypes = [ctypes.POINTER(_GUID), wintypes.DWORD, wintypes.HANDLE, ctypes.POINTER(ctypes.c_void_p)]
        fn.restype = ctypes.c_long
        ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
        folder_id = _GUID.from_buffer_copy(uuid.UUID(guid).bytes_le)
        out = ctypes.c_void_p()
        hr = fn(ctypes.byref(folder_id), 0, None, ctypes.byref(out))
        try:
            if hr != 0 or not out.value:
                return None
            return Path(ctypes.wstring_at(out.value))
        finally:
            if out.value:
                ole32.CoTaskMemFree(out)
    except (OSError, AttributeError):
        return None


_known_cache: dict[str, Path] | None = None


def known_folders(refresh: bool = False) -> dict[str, Path]:
    """{'desktop': ..., 'documents': ..., 'downloads': ..., 'pictures': ..., 'music': ..., 'videos': ..., 'home': ...}."""
    global _known_cache
    if _known_cache is None or refresh:
        home = Path.home()
        found: dict[str, Path] = {}
        for name, guid in _FOLDER_IDS.items():
            path = _known_folder_path(guid)
            found[name] = path if path else (home if name == "home" else home / name.title())
        _known_cache = found
    return dict(_known_cache)


_BAD_CHARS = set('<>"|?*\0')
_DEVICE_PREFIXES = ("\\\\?\\", "\\\\.\\", "//?/", "//./")


def _invalid(raw: str) -> ToolError:
    return ToolError(f"'{raw}' isn't a valid file or folder path.", ErrorType.INVALID_COMMAND)


def resolve_path(raw: str, *, home: Path | None = None, folders: Mapping[str, Path] | None = None) -> Path:
    """Turn what the user or model wrote into an absolute, fully resolved Path.

    Environment variables and ``~`` are expanded; a bare known-folder name (Desktop,
    Documents, Downloads, Pictures, Music, Videos, Home) or a ``Desktop\\notes.txt`` style
    prefix uses the real Windows known folder; anything else relative is relative to the
    user's home folder (never the working directory). The result is always passed through
    ``Path.resolve()`` so '..' and symlinks cannot escape a policy check.
    """
    original = raw or ""
    text = original.strip().strip("\"'").strip()
    if not text:
        raise ToolError("No path was given.", ErrorType.INVALID_COMMAND)
    home_path = Path(home) if home is not None else Path.home()
    known = {k.lower(): Path(v) for k, v in (folders if folders is not None else known_folders()).items()}
    known.setdefault("home", home_path)

    text = os.path.expandvars(text)
    if text.startswith(_DEVICE_PREFIXES):
        raise _invalid(original)
    if text == "~" or text[:2] in ("~/", "~\\"):
        text = str(home_path / text[2:])

    path = Path(text)
    if path.drive.startswith("\\\\"):
        # Touching a network path makes Windows send this PC's credentials to that host (\\localhost\C$ included).
        raise ToolError(f"'{original}' is a network path, and I only work with files on this computer.",
                        ErrorType.INVALID_COMMAND)
    if path.drive and not path.root:
        raise _invalid(original)  # "C:foo" is relative to a per-drive working directory
    below_drive = str(path)[len(path.drive):]
    if ":" in below_drive or any(c in _BAD_CHARS for c in below_drive):
        raise _invalid(original)  # alternate data streams and characters Windows forbids in names

    anchor = path.anchor
    parts: list[str] = []
    for part in path.parts[1:] if anchor else path.parts:
        if part not in (".", ".."):
            part = part.rstrip(". ")  # Windows drops trailing dots and spaces
            if not part:
                raise _invalid(original)
        parts.append(part)

    if anchor:
        base = Path(anchor, *parts)
    elif parts and parts[0].lower() in known:
        base = known[parts[0].lower()].joinpath(*parts[1:])
    else:
        base = home_path.joinpath(*parts)

    try:
        resolved = base.resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        raise _invalid(original) from exc
    return _remap_redirected(resolved, home_path, known)


def _remap_redirected(path: Path, home: Path, known: Mapping[str, Path]) -> Path:
    """'C:\\Users\\Me\\Desktop\\x' -> the OneDrive Desktop when the literal folder doesn't exist."""
    try:
        rel = path.relative_to(home.resolve())
    except (ValueError, OSError):
        return path
    if not rel.parts:
        return path
    first = rel.parts[0].lower()
    target = known.get(first)
    if first == "home" or target is None or (home / rel.parts[0]).exists():
        return path
    try:
        return Path(target).joinpath(*rel.parts[1:]).resolve()
    except (OSError, ValueError, RuntimeError):
        return path


# ---------------------------------------------------------------------------
# Policy: what may be touched
# ---------------------------------------------------------------------------

def _parts(path: Path) -> tuple[str, ...]:
    return tuple(os.path.normcase(part) for part in path.parts)


def _is_under(path: Path, root: Path) -> bool:
    """True when `path` is `root` or inside it (case-insensitive, no filesystem access)."""
    a, b = _parts(path), _parts(root)
    return len(a) >= len(b) and a[: len(b)] == b


_CRED_DIRS = {".ssh", ".aws", ".azure", ".gnupg", "jarvis_secrets"}
_CRED_SUFFIXES = (".pem", ".key", ".pfx", ".p12", ".kdbx")
_CRED_PREFIXES = ("id_rsa", "id_ed25519")
_BROWSER_SECRETS = {"cookies", "cookies-journal", "local state", "logins.json", "key4.db", "cookies.sqlite",
                    "web data"}
_WINDOWS_VAULTS = {"credentials", "protect", "vault"}
# Shared with the terminal tool (credential_text_pattern), so run_command can't read what files refuses.
_CRED_FILE_NAMES = {".git-credentials", ".netrc", "_netrc", ".npmrc", ".pypirc", "consolehost_history.txt"}
_CRED_TAILS = {(".docker", "config.json"): "Docker credentials", (".kube", "config"): "Kubernetes credentials",
               ("gh", "hosts.yml"): "GitHub CLI credentials"}


def credential_text_pattern() -> str:
    """The credential file names and path tails above as one regex for command text."""
    names = "|".join(re.escape(n) for n in sorted(_CRED_FILE_NAMES))
    tails = "|".join(r"[\\/]+".join(re.escape(p) for p in tail) for tail in _CRED_TAILS)
    return rf"(?<![\w.\-])(?:{names})(?![\w\-])|(?<![\w\-])(?:{tails})(?![\w\-])"


def credential_reason(path: Path) -> str:
    """Why `path` is a credential store ('' when it isn't). Applies to every action."""
    parts = [p.lower() for p in path.parts]
    name = parts[-1] if parts else ""
    if any(p in _CRED_DIRS for p in parts):
        return "credentials folder"
    for i in range(len(parts) - 1):
        if parts[i] == "microsoft" and parts[i + 1] in _WINDOWS_VAULTS:
            return "Windows credential store"
    for tail, reason in _CRED_TAILS.items():
        if any(tuple(parts[i:i + len(tail)]) == tail for i in range(len(parts) - len(tail) + 1)):
            return reason
    if name in _CRED_FILE_NAMES:
        return "credentials file"
    if name.endswith(_CRED_SUFFIXES) or name.startswith(_CRED_PREFIXES):
        return "private key or password vault"
    if name == ".env" or name.startswith(".env.") or name.endswith(".env"):
        return ".env secrets file"
    if name.startswith("login data") or name in _BROWSER_SECRETS:
        return "browser password or cookie store"
    return ""


def _system_roots() -> list[Path]:
    drive = os.environ.get("SystemDrive", "C:") + "\\"
    names = [os.environ.get(v) for v in ("SystemRoot", "windir", "ProgramFiles", "ProgramFiles(x86)",
                                         "ProgramW6432", "ProgramData")]
    defaults = [drive + d for d in ("Windows", "Program Files", "Program Files (x86)", "ProgramData")]
    roots: list[Path] = []
    for raw in [*names, *defaults]:
        if raw:
            roots.append(Path(raw))
    return roots


_DRIVE_ROOT_SYSTEM_DIRS = {"system volume information", "$recycle.bin"}


def is_system_location(path: Path) -> bool:
    """Windows, Program Files, ProgramData, System Volume Information, $Recycle.Bin."""
    parts = _parts(path)
    if len(parts) >= 2 and parts[1] in _DRIVE_ROOT_SYSTEM_DIRS:
        return True
    return any(_is_under(path, root) for root in _system_roots())


def is_protected_item(path: Path, home: Path, folders: Mapping[str, Path]) -> bool:
    """A drive root, or the home / a known folder itself (or anything containing them)."""
    if path.parent == path or len(path.parts) <= 1:
        return True
    for guarded in (home, *folders.values()):
        if _is_under(Path(guarded), path):
            return True
    return False


_EXECUTABLE_EXT = {".exe", ".bat", ".cmd", ".ps1", ".vbs", ".vbe", ".js", ".jse", ".wsf", ".wsh", ".msi", ".msp",
                   ".reg", ".scr", ".com", ".lnk", ".hta", ".pif", ".cpl", ".jar", ".py", ".pyw", ".msix", ".appx"}

def _runs_by_itself(path: Path) -> bool:
    """A program or script, or anything in a Startup folder: Windows may run it later without being asked."""
    parts = _parts(path)
    in_startup = any(parts[i:i + 3] == ("start menu", "programs", "startup") for i in range(len(parts) - 2))
    return in_startup or path.suffix.rstrip(". ").lower() in _EXECUTABLE_EXT


_REASON_TEXT = {
    "credential":"That is a credential or key location, so I'm not allowed to touch it.",
    "system": "That is a protected Windows system folder, so I won't change it.",
    "protected": "That is a drive or one of your main folders, so I won't delete or move it.",
}

Action = Literal["list", "read", "write", "append", "find", "info", "mkdir", "copy", "move", "delete", "open"]

_NOMINAL_RISK = {
    "list": RiskLevel.READ_ONLY, "read": RiskLevel.READ_ONLY, "find": RiskLevel.READ_ONLY,
    "info": RiskLevel.READ_ONLY, "mkdir": RiskLevel.LOW, "write": RiskLevel.LOW, "append": RiskLevel.SENSITIVE,
    "copy": RiskLevel.LOW, "move": RiskLevel.SENSITIVE, "delete": RiskLevel.DESTRUCTIVE, "open": RiskLevel.LOW,
}


class FilesArgs(ToolArgs):
    # Content must keep its whitespace (a trailing newline matters); path-like fields are stripped below.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    action: Action
    path: str = Field(..., min_length=1, max_length=500,
                      description="'Desktop', 'Documents\\a.txt', a full path, or a name to open.")
    content: str | None = Field(None, max_length=MAX_CONTENT_CHARS, description="Text for write/append.")
    destination: str | None = Field(None, max_length=500, description="copy/move target (rename = move).")
    pattern: str | None = Field(None, max_length=100, description="find: '*.pdf' or part of a name.")
    app: str = Field("", max_length=60, description="open: in this app.")

    @field_validator("path", "destination", "pattern", "app", mode="after")
    @classmethod
    def _strip(cls, value: str | None) -> str | None:
        return value.strip() if isinstance(value, str) else value


# ---------------------------------------------------------------------------
# Windows helpers
# ---------------------------------------------------------------------------

_FILE_ATTRIBUTE_HIDDEN_SYSTEM = 0x2 | 0x4


def _start_with(program: str, argument: str, cwd: str) -> None:
    """Open `argument` (a file or folder) with `program` (an .exe or a Start-menu shortcut)."""
    os.startfile(program, arguments=subprocess.list2cmdline([argument]), cwd=cwd)


def _is_hidden(st: os.stat_result) -> bool:
    return bool(getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_HIDDEN_SYSTEM)


class _SHFILEOPSTRUCTW(ctypes.Structure):
    if ctypes.sizeof(ctypes.c_void_p) == 4:
        _pack_ = 1
    _fields_ = [("hwnd", ctypes.c_void_p), ("wFunc", ctypes.c_uint), ("pFrom", ctypes.c_void_p),
                ("pTo", ctypes.c_void_p), ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", ctypes.c_int),
                ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", ctypes.c_void_p)]


class _SHQUERYRBINFO(ctypes.Structure):
    if ctypes.sizeof(ctypes.c_void_p) == 4:
        _pack_ = 1
    _fields_ = [("cbSize", ctypes.c_ulong), ("i64Size", ctypes.c_longlong), ("i64NumItems", ctypes.c_longlong)]


def _bin_items(path: Path) -> int | None:
    """How many items the Recycle Bin of the drive `path` is on holds, or None if Windows won't say."""
    try:
        info = _SHQUERYRBINFO()
        info.cbSize = ctypes.sizeof(_SHQUERYRBINFO)
        query = ctypes.WinDLL("shell32").SHQueryRecycleBinW
        query.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(_SHQUERYRBINFO)]
        query.restype = ctypes.c_long
        return int(info.i64NumItems) if query(path.anchor or None, ctypes.byref(info)) == 0 else None
    except (OSError, AttributeError):
        return None


def recycle(path: Path) -> bool:
    """Send a file or folder to the Recycle Bin (SHFileOperationW with FOF_ALLOWUNDO).

    Something too big for the bin would be deleted for good: Windows itself asks first (FOF_WANTNUKEWARNING; on a
    drive without a bin the user was already told it is permanent, so no second question). True if it went to the
    bin, False if the user let Windows delete it for good; if they said no, nothing is deleted and it raises."""
    fo_delete = 3
    flags = 0x40 | 0x4 | 0x400  # ALLOWUNDO | SILENT | NOERRORUI
    flags |= 0x4000 if has_recycle_bin(path) else 0x10  # WANTNUKEWARNING | NOCONFIRMATION
    source = ctypes.create_unicode_buffer(str(path) + "\0")  # the buffer adds the second NUL
    op = _SHFILEOPSTRUCTW()
    op.wFunc = fo_delete
    op.pFrom = ctypes.addressof(source)
    op.fFlags = flags
    fn = ctypes.WinDLL("shell32").SHFileOperationW
    fn.argtypes = [ctypes.POINTER(_SHFILEOPSTRUCTW)]
    fn.restype = ctypes.c_int
    before = _bin_items(path)
    code = fn(ctypes.byref(op))
    if code != 0:
        raise ToolError(f"Windows couldn't send it to the Recycle Bin (code {code}).", ErrorType.APPLICATION)
    if op.fAnyOperationsAborted:
        raise ToolError("It is too big for the Recycle Bin, so Windows asked whether to delete it for good, and that "
                        "wasn't confirmed. Nothing was deleted.", ErrorType.APPLICATION)
    after = _bin_items(path)
    return before is None or after is None or after > before


def has_recycle_bin(path: Path) -> bool:
    """Only fixed local drives have a Recycle Bin (removable and network drives delete for good)."""
    try:
        anchor = path.anchor
        if anchor.startswith("\\\\"):
            return False
        return ctypes.WinDLL("kernel32").GetDriveTypeW(ctypes.c_wchar_p(anchor)) == 3  # DRIVE_FIXED
    except (OSError, AttributeError):
        return True


def _human_size(size: int) -> str:
    value = float(size)
    for unit in ("bytes", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{int(value)} {unit}" if unit == "bytes" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} bytes"  # pragma: no cover


def _when(timestamp: float, with_time: bool = True) -> str:
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M" if with_time else "%Y-%m-%d")


def _label(path: Path) -> str:
    return path.name or str(path)


def _plural(n: int, noun: str) -> str:
    if n == 1:
        return f"{n} {noun}"
    return f"{n} {noun}es" if noun.endswith(("ch", "s", "x")) else f"{n} {noun}s"


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Plan:
    action: str
    src: Path
    dst: Path | None
    risk: RiskLevel
    blocked: str = ""  # key into _REASON_TEXT when risk is RESTRICTED
    others: tuple[Path, ...] = ()  # open by name: other places with an equally good match


# Opening "my resume" or "the Projects folder" by name: where to look, how deep, for how long.
NAME_SEARCH_DEPTH = 4
NAME_SEARCH_BUDGET_S = 2.5
_NAME_CACHE_S = 20.0
_KIND_WORDS = {"folder": True, "directory": True, "file": False, "document": False}
# Programs that would run a file instead of showing it: never used to "open X in <app>".
_RUNNERS = {"cmd.exe", "powershell.exe", "pwsh.exe", "powershell_ise.exe", "wscript.exe", "cscript.exe",
            "mshta.exe", "python.exe", "pythonw.exe", "py.exe", "pyw.exe", "node.exe", "rundll32.exe",
            "regsvr32.exe", "wsl.exe", "bash.exe", "sh.exe", "git-bash.exe", "wt.exe", "windowsterminal.exe",
            "openconsole.exe", "conhost.exe", "msiexec.exe", "regedit.exe", "reg.exe", "java.exe", "javaw.exe",
            "schtasks.exe", "taskschd.msc", "mmc.exe", "control.exe"}
_RUNNER_NAMES = ("powershell", "command prompt", "terminal", "python", "node.js", "bash", "registry", "console")


def _bare_name(raw: str) -> bool:
    """'Projects', 'my resume', 'budget.xlsx': a name to look for, not a path."""
    text = raw.strip()
    return bool(text) and len(text) <= 80 and not re.search(r"[\\/:%~]", text)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold()))


_SKIP_DIRS = {"node_modules", ".git", "__pycache__", ".venv", "appdata"}


class FilesTool(Tool):
    name = "files"
    description = ("Files and folders: list, read, find, info, write, append, mkdir, copy, move/rename, "
                   "delete (Recycle Bin), open (a path, or just a name: it is searched for).")
    risk_level = RiskLevel.READ_ONLY  # raised per action and target in assess_risk
    Args = FilesArgs
    timeout_s = 60

    def __init__(self, home: Path | None = None, folders: Mapping[str, Path] | None = None,
                 opener: Callable[[str], None] | None = None, recycler: Callable[[Path], None] | None = None,
                 find_budget_s: float = FIND_BUDGET_S, resolver: Any = None,
                 launcher: Callable[[str, str, str], None] | None = None):
        self._home = (Path(home) if home is not None else Path.home()).resolve()
        self._folders = None if folders is None else {k.lower(): Path(v) for k, v in folders.items()}
        self._open = opener or os.startfile
        self._recycle = recycler or recycle
        self._find_budget_s = find_budget_s
        self._resolver = resolver  # an AppResolver, for "open X in VS Code"
        self._launch = launcher or _start_with  # (program, argument, working folder)
        self._names: dict[str, tuple[float, tuple[Path | None, tuple[Path, ...]]]] = {}
        self._names_lock = threading.Lock()

    # -- resolution and policy ---------------------------------------------------------

    @property
    def folders(self) -> dict[str, Path]:
        known = self._folders if self._folders is not None else {k: Path(v) for k, v in known_folders().items()}
        return {**known, "home": known.get("home", self._home)}

    def resolve(self, raw: str) -> Path:
        return resolve_path(raw, home=self._home, folders=self.folders)

    def _plan(self, args: FilesArgs) -> _Plan:
        action = args.action
        src = self.resolve(args.path)
        others: tuple[Path, ...] = ()
        if action == "open" and not src.exists() and _bare_name(args.path):
            # "open the Projects folder", "open my resume": look for it in the usual folders.
            found, others = self.find_by_name(args.path)
            if found is not None:
                src = found
        dst: Path | None = None
        if action in ("copy", "move"):
            if not args.destination:
                raise ToolError(f"{action} needs a destination.", ErrorType.INVALID_COMMAND)
            dst = self.resolve(args.destination)
            if _parts(src) == _parts(dst):
                if action == "move" and Path(os.path.expandvars(args.destination)).name not in ("", src.name):
                    dst = src.parent / Path(os.path.expandvars(args.destination)).name.rstrip(". ")  # case-only rename
            elif dst.is_dir() and src.name:
                dst = dst / src.name  # "move a.txt to Documents" puts it inside the folder

        blocked = ""
        if any(credential_reason(p) for p in (src, dst) if p is not None):
            blocked = "credential"
        else:
            modified = {"write": [src], "append": [src], "mkdir": [src], "delete": [src],
                        "copy": [dst], "move": [src, dst]}.get(action, [])
            if any(p is not None and is_system_location(p) for p in modified):
                blocked = "system"
            elif action in ("delete", "move") and is_protected_item(src, self._home, self.folders):
                blocked = "protected"
        if blocked:
            return _Plan(action, src, dst, RiskLevel.RESTRICTED, blocked)

        risk = _NOMINAL_RISK[action]
        if action == "write" and not src.is_file():
            risk = RiskLevel.LOW
        elif action == "write":
            risk = RiskLevel.SENSITIVE  # overwrites an existing file
        elif action == "copy" and dst is not None and dst.exists():
            risk = RiskLevel.SENSITIVE
        elif action == "open" and src.suffix.rstrip(". ").lower() in _EXECUTABLE_EXT:
            risk = RiskLevel.SENSITIVE
        if risk < RiskLevel.SENSITIVE and action in ("write", "copy") and _runs_by_itself(dst if action == "copy" else src):
            risk = RiskLevel.SENSITIVE  # planting a script or a Startup entry is not a harmless new file
        return _Plan(action, src, dst, risk, others=others)

    def assess_risk(self, args: FilesArgs) -> RiskLevel:
        try:
            return self._plan(args).risk
        except ToolError:
            return _NOMINAL_RISK[args.action]  # execute() will reject the arguments itself

    def describe(self, args: FilesArgs) -> str:
        try:
            plan = self._plan(args)
        except ToolError:
            return f"{args.action} {args.path}"
        src, dst, action = plan.src, plan.dst, args.action
        if action == "delete":
            tail = "it goes to the Recycle Bin" if has_recycle_bin(src) else "this drive has no Recycle Bin, so it is permanent"
            return f"delete {src} ({tail})"
        if action == "write":
            return f"{'overwrite' if src.is_file() else 'create'} {src}"
        if action == "append":
            return f"add text to the end of {src}"
        if action == "mkdir":
            return f"create the folder {src}"
        if action == "move" and dst is not None:
            if src.parent == dst.parent and src.name != dst.name:
                return f"rename {src} to {dst.name}"
            return f"move {src} to {dst}"
        if action == "copy" and dst is not None:
            return f"copy {src} to {dst}"
        if action == "open":
            return f"{'run' if plan.risk >= RiskLevel.SENSITIVE else 'open'} {src}"
        return f"{action} {src}"

    # -- execution ---------------------------------------------------------------------

    def execute(self, args: FilesArgs, ctx: ToolContext) -> ToolResult:
        plan = self._plan(args)
        if plan.risk is RiskLevel.RESTRICTED:
            return ToolResult.failure(_REASON_TEXT[plan.blocked], ErrorType.PERMISSION_DENIED)
        handler = getattr(self, f"_do_{args.action}")
        try:
            return handler(plan, args, ctx)
        except TaskCancelled:
            raise
        except PermissionError:
            return ToolResult.failure(f"Windows denied access to {_label(plan.src)}.", ErrorType.PERMISSION_DENIED)
        except FileNotFoundError:
            return ToolResult.failure(f"I couldn't find {_label(plan.src)}.", ErrorType.NOT_FOUND)
        except OSError as exc:
            return ToolResult.failure(f"Windows couldn't do that: {exc.strerror or exc}.", ErrorType.APPLICATION)

    @staticmethod
    def _missing(path: Path) -> ToolResult:
        return ToolResult.failure(f"I couldn't find {_label(path)}.", ErrorType.NOT_FOUND, path=str(path))

    def _do_list(self, plan: _Plan, args: FilesArgs, ctx: ToolContext) -> ToolResult:
        folder = plan.src
        if not folder.exists():
            return self._missing(folder)
        if not folder.is_dir():
            return ToolResult.failure(f"{_label(folder)} is a file, not a folder.", ErrorType.INVALID_COMMAND)
        rows: list[tuple[bool, str, int, float]] = []
        with os.scandir(folder) as entries:
            for entry in entries:
                ctx.cancel.raise_if_cancelled()
                if credential_reason(folder / entry.name):
                    continue
                try:
                    st = entry.stat()
                    is_dir = entry.is_dir()
                except OSError:
                    continue
                if _is_hidden(st):
                    continue
                rows.append((is_dir, entry.name, st.st_size, st.st_mtime))
        rows.sort(key=lambda r: (not r[0], r[1].casefold()))
        folders_n = sum(1 for r in rows if r[0])
        lines = [f"{name}/ | folder | {_when(mtime, False)}" if is_dir
                 else f"{name} | {_human_size(size)} | {_when(mtime)}" for is_dir, name, size, mtime in rows[:LIST_LIMIT]]
        if not rows:
            result = ToolResult.success(f"{_label(folder)} is empty.", path=str(folder), total=0, entries=[])
        else:
            text = f"{_label(folder)} has {_plural(len(rows), 'item')}: {_plural(folders_n, 'folder')} and {_plural(len(rows) - folders_n, 'file')}."
            if len(rows) > LIST_LIMIT:
                text += f" Listing the first {LIST_LIMIT}."
            result = ToolResult.success(text, path=str(folder), total=len(rows), entries=lines)
        result.untrusted = True
        return result

    def _do_info(self, plan: _Plan, args: FilesArgs, ctx: ToolContext) -> ToolResult:
        path = plan.src
        if not path.exists():
            return self._missing(path)
        st = path.stat()
        data = {"path": str(path), "modified": _when(st.st_mtime), "created": _when(st.st_ctime)}
        if path.is_dir():
            count = 0
            with os.scandir(path) as entries:
                for _ in entries:
                    count += 1
            data.update(type="folder", items=count)
            text = f"{_label(path)} is a folder with {_plural(count, 'item')}, last changed {_when(st.st_mtime)}."
        else:
            kind = f"{path.suffix.lower()} file" if path.suffix else "file"
            data.update(type=kind, size=st.st_size)
            text = f"{_label(path)} is a {kind}, {_human_size(st.st_size)}, last changed {_when(st.st_mtime)}."
        return ToolResult.success(text, **data)

    def _do_read(self, plan: _Plan, args: FilesArgs, ctx: ToolContext) -> ToolResult:
        path = plan.src
        if not path.exists():
            return self._missing(path)
        if path.is_dir():
            return ToolResult.failure(f"{_label(path)} is a folder, not a file.", ErrorType.INVALID_COMMAND)
        if path.suffix.lower() in _DOCUMENT_SUFFIXES:
            return self._read_document(path, ctx)
        size = path.stat().st_size
        with open(path, "rb") as handle:
            raw = handle.read(READ_BYTES_CAP + 1)
        oversized = len(raw) > READ_BYTES_CAP
        raw = raw[:READ_BYTES_CAP]
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            encoding = "utf-16"
        else:
            if b"\x00" in raw[:8192]:
                return ToolResult.failure(f"{_label(path)} is a binary file, so I can't read it as text.",
                                          ErrorType.INVALID_COMMAND)
            encoding = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
        text = raw.decode(encoding, errors="replace")
        if oversized:
            text = text.rstrip("\ufffd")  # a multi-byte character may have been cut at the cap
        if not text.strip() and not oversized:
            return ToolResult.success(f"{_label(path)} is empty.", path=str(path), content="")
        shown = text[:READ_CHARS]
        if len(text) > READ_CHARS or oversized:
            total = f"a {_human_size(size)} file" if oversized else f"{len(text)} characters"
            message = (f"Read {_label(path)}, showing the first {len(shown)} of {len(text)} characters."
                       if not oversized else f"Read {_label(path)}, showing the first {len(shown)} characters of {total}.")
        else:
            message = f"Read {_label(path)} ({len(text)} characters)."
        return self._untrusted(ToolResult.success(message, path=str(path), content=shown,
                                                  truncated=len(shown) < len(text) or oversized))

    def _read_document(self, path: Path, ctx: ToolContext) -> ToolResult:
        """PDF, Word, Excel and PowerPoint files hold their text inside a container, so reading their
        bytes as text gives gibberish. They go through the document reader instead."""
        from app import office

        if path.stat().st_size > 100_000_000:
            return ToolResult.failure(f"{_label(path)} is too big for me to read.", ErrorType.INVALID_COMMAND)
        ctx.cancel.raise_if_cancelled()
        try:
            text, complete = office.read_document(path)
        except office.OfficeError as exc:
            return ToolResult.failure(str(exc), ErrorType.INVALID_COMMAND)
        if not text.strip():
            return ToolResult.success(f"{_label(path)} has no text in it.", path=str(path), content="")
        shown = text[:READ_CHARS]
        if len(shown) < len(text) or not complete:
            message = (f"Read {_label(path)}, showing the first {len(shown)} characters. For more, use the "
                       f"document tool's read with start={len(shown)}.")
            return self._untrusted(ToolResult.success(message, path=str(path), content=shown, truncated=True,
                                                      next_start=len(shown)))
        return self._untrusted(ToolResult.success(f"Read {_label(path)} ({len(text)} characters).",
                                                  path=str(path), content=shown, truncated=False))

    @staticmethod
    def _untrusted(result: ToolResult) -> ToolResult:
        result.untrusted = True
        return result

    def _do_find(self, plan: _Plan, args: FilesArgs, ctx: ToolContext) -> ToolResult:
        root = plan.src
        if not args.pattern:
            raise ToolError("find needs a pattern, like '*.pdf' or part of a file name.", ErrorType.INVALID_COMMAND)
        if not root.exists():
            return self._missing(root)
        if not root.is_dir():
            return ToolResult.failure(f"{_label(root)} is a file, not a folder to search.", ErrorType.INVALID_COMMAND)

        pattern = args.pattern.lower()
        if any(c in pattern for c in "*?["):
            matches = lambda name: fnmatch.fnmatchcase(name, pattern)  # noqa: E731
        else:
            matches = lambda name: pattern in name  # noqa: E731
        deadline = _monotonic() + self._find_budget_s
        found: list[str] = []
        queue: deque[Path] = deque([root])
        timed_out = more = False
        seen = 0
        while queue and not (timed_out or more):
            if ctx.cancel.cancelled:
                raise TaskCancelled(ctx.cancel.reason)
            if _monotonic() > deadline:
                timed_out = True
                break
            folder = queue.popleft()
            try:
                scan = os.scandir(folder)
            except OSError:
                continue
            with scan:
                for entry in scan:
                    seen += 1
                    if seen % 200 == 0:
                        if ctx.cancel.cancelled:
                            raise TaskCancelled(ctx.cancel.reason)
                        if _monotonic() > deadline:
                            timed_out = True
                            break
                    try:
                        st = entry.stat(follow_symlinks=False)
                        is_dir = entry.is_dir(follow_symlinks=False)
                    except OSError:
                        continue
                    if _is_hidden(st):
                        continue
                    child = Path(entry.path)
                    if credential_reason(child):
                        continue
                    lowered = entry.name.lower()
                    if matches(lowered):
                        if len(found) >= FIND_LIMIT:
                            more = True
                            break
                        found.append(str(child))
                    if is_dir and lowered not in _SKIP_DIRS and not self._is_link(entry):
                        queue.append(child)

        where = _label(root)
        data = {"matches": found, "searched": str(root)}
        if found:
            text = f"Found {_plural(len(found), 'match')} for {args.pattern} in {where}."
            if more:
                text += " There may be more."
            elif timed_out:
                text += " The search ran out of time before covering everything."
        elif timed_out:
            text = f"Found nothing for {args.pattern} in the time allowed, and the search didn't cover everything."
        else:
            text = f"Nothing in {where} matches {args.pattern}."
        return self._untrusted(ToolResult.success(text, **data))

    @staticmethod
    def _is_link(entry: os.DirEntry) -> bool:
        try:
            if entry.is_symlink():
                return True
            junction = getattr(entry, "is_junction", None)
            return bool(junction and junction())
        except OSError:
            return True

    def _do_mkdir(self, plan: _Plan, args: FilesArgs, ctx: ToolContext) -> ToolResult:
        path = plan.src
        if path.is_file():
            return ToolResult.failure(f"A file called {_label(path)} is already there.", ErrorType.INVALID_COMMAND)
        if path.is_dir():
            return ToolResult.success(f"The folder {_label(path)} already exists.", path=str(path), created=False)
        path.mkdir(parents=True, exist_ok=True)
        return ToolResult.success(f"Created the folder {_label(path)}.", path=str(path), created=True)

    def _do_write(self, plan: _Plan, args: FilesArgs, ctx: ToolContext) -> ToolResult:
        return self._write(plan, args, append=False)

    def _do_append(self, plan: _Plan, args: FilesArgs, ctx: ToolContext) -> ToolResult:
        return self._write(plan, args, append=True)

    @staticmethod
    def _write(plan: _Plan, args: FilesArgs, append: bool) -> ToolResult:
        path = plan.src
        if args.content is None:
            raise ToolError(f"{args.action} needs the text to put in the file (content).", ErrorType.INVALID_COMMAND)
        if path.is_dir():
            return ToolResult.failure(f"{_label(path)} is a folder, not a file.", ErrorType.INVALID_COMMAND)
        existed = path.is_file()
        crlf = path.suffix.lower() in (".bat", ".cmd")
        if append and existed:
            with open(path, "rb") as handle:
                head = handle.read(4096)
            if head.startswith((b"\xff\xfe", b"\xfe\xff")):
                return ToolResult.failure(f"{_label(path)} isn't UTF-8 text, so I won't add to it.",
                                          ErrorType.INVALID_COMMAND)
            crlf = b"\r\n" in head
        text = args.content.replace("\r\n", "\n")
        if crlf:
            text = text.replace("\n", "\r\n")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a" if append else "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        chars = len(args.content)
        if append:
            message = f"Added {chars} characters to {_label(path)}."
        elif existed:
            message = f"Replaced the contents of {_label(path)} ({chars} characters)."
        else:
            message = f"Created {_label(path)} ({chars} characters)."
        return ToolResult.success(message, path=str(path), characters=chars, created=not existed)

    def _do_copy(self, plan: _Plan, args: FilesArgs, ctx: ToolContext) -> ToolResult:
        src, dst = plan.src, plan.dst
        assert dst is not None
        if not src.exists():
            return self._missing(src)
        if dst.exists():
            return ToolResult.failure(f"{_label(dst)} already exists there, so I left everything as it was.",
                                      ErrorType.INVALID_COMMAND)
        skipped = 0
        if src.is_dir():
            if _is_under(dst, src):
                return ToolResult.failure("A folder can't be copied into itself.", ErrorType.INVALID_COMMAND)

            def ignore(folder: str, names: list[str]) -> set[str]:
                nonlocal skipped
                hidden = {n for n in names if credential_reason(Path(folder) / n)}
                skipped += len(hidden)
                return hidden

            shutil.copytree(src, dst, ignore=ignore, symlinks=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        text = f"Copied {_label(src)} to {_label(dst.parent)}" + (f" as {dst.name}." if dst.name != src.name else ".")
        if skipped:
            text += f" {_plural(skipped, 'protected file')} left out."
        return ToolResult.success(text, source=str(src), destination=str(dst))

    def _do_move(self, plan: _Plan, args: FilesArgs, ctx: ToolContext) -> ToolResult:
        src, dst = plan.src, plan.dst
        assert dst is not None
        if not src.exists():
            return self._missing(src)
        if str(src) == str(dst):  # exact comparison: Path equality ignores case on Windows
            return ToolResult.failure(f"{_label(src)} is already there.", ErrorType.INVALID_COMMAND)
        case_only = _parts(src) == _parts(dst)
        if dst.exists() and not case_only:
            return ToolResult.failure(f"{_label(dst)} already exists there, so I left everything as it was.",
                                      ErrorType.INVALID_COMMAND)
        if src.is_dir() and _is_under(dst, src) and not case_only:
            return ToolResult.failure("A folder can't be moved into itself.", ErrorType.INVALID_COMMAND)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        if src.parent == dst.parent:
            text = f"Renamed {_label(src)} to {_label(dst)}."
        else:
            text = f"Moved {_label(src)} to {_label(dst.parent)}" + (f" as {dst.name}." if dst.name != src.name else ".")
        return ToolResult.success(text, source=str(src), destination=str(dst))

    def _do_delete(self, plan: _Plan, args: FilesArgs, ctx: ToolContext) -> ToolResult:
        path = plan.src
        if not (path.exists() or path.is_symlink()):
            return self._missing(path)
        bin_available = has_recycle_bin(path)
        recycled = self._recycle(path)
        if path.exists():
            return ToolResult.failure(f"{_label(path)} is still there; Windows didn't delete it.", ErrorType.APPLICATION)
        if bin_available and recycled is False:
            return ToolResult.success(f"Deleted {_label(path)} for good. It was too big for the Recycle Bin, so it "
                                      "can't be restored.", path=str(path), recycled=False)
        if bin_available:
            return ToolResult.success(f"Moved {_label(path)} to the Recycle Bin.", path=str(path), recycled=True)
        return ToolResult.success(f"Deleted {_label(path)}. That drive has no Recycle Bin, so it can't be restored.",
                                  path=str(path), recycled=False)

    def _do_open(self, plan: _Plan, args: FilesArgs, ctx: ToolContext) -> ToolResult:
        path = plan.src
        if not path.exists():
            if _bare_name(args.path):
                return ToolResult.failure(
                    f"I couldn't find anything called {args.path.strip()} in your Desktop, Documents, Downloads or "
                    "home folders.", ErrorType.NOT_FOUND, searched=True)
            return self._missing(path)
        where = self._where(path)
        also = ""
        if plan.others:
            also = " There's also " + " and ".join(self._where(p) for p in plan.others[:2]) + "."
        data = {"path": str(path), "verified": False, "also": [str(p) for p in plan.others]}
        if args.app:
            app, problem = self._app_for(args.app)
            if problem is not None:
                return problem
            self._launch(app.launch, str(path), str(path if path.is_dir() else path.parent))
            return ToolResult.success(f"Asked {app.name} to open {where}.{also}", app=app.name, **data)
        self._open(str(path))
        return ToolResult.success(f"Asked Windows to open {where}.{also}", **data)

    def _where(self, path: Path) -> str:
        """'Documents\\Projects' rather than a full path, when it is under the home folder."""
        try:
            return str(path.relative_to(self._home))
        except ValueError:
            return str(path)

    def _app_for(self, name: str) -> tuple[Any, ToolResult | None]:
        if self._resolver is None:
            return None, ToolResult.failure("I can't choose the app here; I'll open it with its usual app.",
                                            ErrorType.INVALID_COMMAND)
        target = self._resolver.resolve(name)
        if target is None:
            return None, ToolResult.failure(f"I couldn't find an app called {name}.", ErrorType.NOT_FOUND)
        programs = {Path(target.launch or "").name.lower(), *(p.lower() for p in target.processes)}
        if (programs & _RUNNERS or any(word in target.name.casefold() for word in _RUNNER_NAMES)
                or target.risk >= RiskLevel.SENSITIVE):
            return None, ToolResult.failure(
                f"I won't open things with {target.name}: it would run them rather than show them.",
                ErrorType.PERMISSION_DENIED)
        if target.kind not in ("exe", "shortcut") or not target.launch:
            return None, ToolResult.failure(
                f"{target.name} can't be handed a file from here. I can open it with its usual app instead.",
                ErrorType.INVALID_COMMAND)
        return target, None

    # -- open by name -------------------------------------------------------------------

    def find_by_name(self, raw: str) -> tuple[Path | None, tuple[Path, ...]]:
        """The best match for a spoken name in Desktop, Documents, Downloads and home (a few levels
        deep), and other equally good matches. Cached briefly: risk, description and execution all ask."""
        query = " ".join(raw.strip().strip("\"'").split()).casefold()
        query = re.sub(r"^(?:the|my|our)\s+", "", query)
        now = _monotonic()
        with self._names_lock:
            hit = self._names.get(query)
            if hit is not None and now - hit[0] < _NAME_CACHE_S:
                return hit[1]
        result = self._search_name(query)
        with self._names_lock:
            if len(self._names) > 50:
                self._names.clear()
            self._names[query] = (_monotonic(), result)
        return result

    def _search_name(self, query: str) -> tuple[Path | None, tuple[Path, ...]]:
        base, want_dir = query, None
        parts = query.rsplit(" ", 1)
        if len(parts) == 2 and parts[1] in _KIND_WORDS:
            base, want_dir = parts[0], _KIND_WORDS[parts[1]]
        wanted = _words(base)
        if not wanted:
            return None, ()
        folders = self.folders
        roots: list[Path] = []
        for key in ("desktop", "documents", "downloads", "home"):
            root = folders.get(key)
            if root is not None and Path(root).is_dir() and all(_parts(Path(root)) != _parts(r) for r in roots):
                roots.append(Path(root))
        deadline = _monotonic() + NAME_SEARCH_BUDGET_S
        scored: list[tuple[float, int, float, Path]] = []
        visited: set[tuple[str, ...]] = set()
        for root in roots:
            queue: deque[tuple[Path, int]] = deque([(root, 0)])
            while queue and _monotonic() < deadline:
                folder, depth = queue.popleft()
                key = _parts(folder)
                if key in visited:
                    continue
                visited.add(key)
                try:
                    scan = os.scandir(folder)
                except OSError:
                    continue
                with scan:
                    for entry in scan:
                        try:
                            st = entry.stat(follow_symlinks=False)
                            is_dir = entry.is_dir(follow_symlinks=False)
                        except OSError:
                            continue
                        if _is_hidden(st) or entry.name.startswith("."):
                            continue
                        child = Path(entry.path)
                        if credential_reason(child):
                            continue
                        lowered = entry.name.casefold()
                        stem = lowered if is_dir else os.path.splitext(lowered)[0]
                        if want_dir is None or want_dir == is_dir:
                            if lowered in (query, base) or stem in (query, base):
                                score = 3.0
                            elif wanted <= _words(stem):
                                score = 2.0
                            else:
                                score = 0.0
                            if score and not is_dir and _runs_by_itself(child):
                                score -= 0.5  # a document before a program with the same name
                            if score:
                                scored.append((score, -depth, st.st_mtime, child))
                        if (is_dir and depth + 1 < NAME_SEARCH_DEPTH and lowered not in _SKIP_DIRS
                                and not self._is_link(entry)):
                            queue.append((child, depth + 1))
        if not scored:
            return None, ()
        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        best = scored[0]
        others = tuple(item[3] for item in scored[1:] if item[0] == best[0])[:3]
        return best[3], others
