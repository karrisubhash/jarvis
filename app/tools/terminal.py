"""Terminal commands and Claude Code delegation (README §22 "run commands").

- run_command: one PowerShell command. Hidden by default (output captured, process tree
  killed on timeout or cancel); `visible=True` opens a real terminal window instead and
  returns at once, for servers, interactive programs and long jobs.
- claude_code: opens Windows Terminal in a project folder with the Claude Code CLI already
  started on the task. It never talks to Claude itself; the user stays in control inside
  Claude Code's own permission prompts.

`classify_command` is the deterministic gatekeeper for run_command. It is pure (text in,
RiskLevel out), errs towards the higher level, and is heavily unit-tested. Order matters:
RESTRICTED first, then DESTRUCTIVE, then READ_ONLY (only when *every* statement is on the
allow-list), and SENSITIVE for everything else.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Mapping, Sequence

import psutil
from pydantic import Field

from app.errors import ErrorType, TaskCancelled, ToolError
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.files import (
    credential_reason,
    credential_text_pattern,
    is_system_location,
    known_folders,
    resolve_path,
)

log = logging.getLogger("jarvis.tools.terminal")

MAX_TIMEOUT_S = 300
HEAD_CHARS = 2500
TAIL_CHARS = 1500
_CAPTURE_BYTES = 60_000  # kept from the start and (separately) from the end of the output
_CREATE_NO_WINDOW = 0x08000000
_CREATE_NEW_CONSOLE = 0x00000010
_monotonic = time.monotonic  # replaced in tests

# ---------------------------------------------------------------------------
# Command classification
# ---------------------------------------------------------------------------

_FLATTEN = re.compile(r"[`^\"'+]")  # PowerShell/cmd escapes and string concatenation


def _word(*alternatives: str) -> str:
    """A command word: not part of a longer name, path segment, variable or flag; optional .exe."""
    return r"(?<![\w.\-$])(?:" + "|".join(alternatives) + r")(?:\.exe)?(?![\w.\-])"


def _compile(*patterns: str) -> list[re.Pattern[str]]:
    return [re.compile(p, re.IGNORECASE | re.DOTALL) for p in patterns]


_IEX = re.compile(_word("iex", "invoke-expression"), re.IGNORECASE)
_DOWNLOAD = re.compile(
    _word("iwr", "invoke-webrequest", "irm", "invoke-restmethod", "curl", "wget", "start-bitstransfer", "bitsadmin")
    + r"|downloadstring|downloadfile|downloaddata|webclient", re.IGNORECASE)

_RESTRICTED = _compile(
    # credential theft
    r"mimikatz|sekurlsa|lsadump|kerberos::",
    r"\blsass\b.*(procdump|minidump|comsvcs|createdump|\bdump)",
    r"(procdump|minidump|comsvcs|createdump).*\blsass\b",
    r"comsvcs(\.dll)?[^\n]*minidump|minidump[^\n]*comsvcs",
    r"\breg(\.exe)?\s+(save|export|backup)\b[^\n]*\b(hklm|hkey_local_machine)\\+(sam|system|security)\b",
    r"ntds\.dit|\\system32\\config\\(sam|system|security|software)\b",
    r"\bcmdkey(\.exe)?\s+/(l|list)\b|\bvaultcmd\b|convertfrom-securestring|securestringtobstr",
    r"login data|logins\.json|key4\.db|cookies\.sqlite|\\network\\cookies|\\local state\b|\\web data\b",
    # credential files and secrets (the files tool refuses these too, so the terminal must not be a way around it)
    r"(?<![\w.\-])\.(ssh|aws|azure|gnupg)(?![\w\-])|jarvis_secrets",
    r"\.docker[\\/]+config\.json|microsoft[\\/]+(credentials|protect|vault)\b",
    r"id_(rsa|ed25519|ecdsa|dsa)|\.(pem|pfx|p12|kdbx|ppk)(?![\w])|\.key(?![\w])",
    r"(?<![\w.\-])\.env(\.\w+)?(?![\w\-])|[\w\-]\.env(?![\w])",
    r"env:\w*(api|key|token|secret|passw|pwd|credential)",
    # the whole environment, where Jarvis's API keys live
    r"(?<![\w${])env:|getenvironmentvariable|win32_environment|\bwmic\b[^\n]*\benvironment\b",
    r"\bcmd(\.exe)?\s+/[ck]\s+set(\s+\w+)?\s*($|[|&;>])",
    r"(^|[;|&\r\n(])\s*(set|printenv|env)(\.exe)?(\s+[a-z_]\w*)?\s*(?=$|[;|&\r\n)])",
    # security bypass
    r"\bvssadmin(\.exe)?\s+(delete|resize)\s+shadow|\bwbadmin(\.exe)?\s+(delete|stop)\b|\bbcdedit\b|\bdiskshadow\b",
    r"win32_shadowcopy[^\n]*(delete|remove)|\bwmic\b[^\n]*shadowcopy[^\n]*delete",
    r"set-mppreference\b[^\n]*-disable\w*|add-mppreference\b[^\n]*-exclusion\w*",
    r"disableantispyware|disablerealtimemonitoring",
    r"(stop-service|\bsc(\.exe)?\s+(stop|config|delete)|\bnet\s+stop)\s+[^\n]*(windefend|wdnissvc|wdfilter|mpssvc|securityhealthservice)",
    r"\bnetsh\b[^\n]*firewall\b[^\n]*(state\s+off|mode\s*=?\s*disable)",
    r"set-netfirewallprofile\b[^\n]*-enabled\s+(false|0|\$false)",
    # hidden payloads and download-and-execute
    r"(?<![\w-])-(enc|ec|encodedcommand)(?![\w-])",
    r"(?<![\w-])-e\s+[a-z0-9+/=]{16,}",
    r"frombase64string.*(?<![\w.\-$])(iex|invoke-expression)(?![\w.\-])",
    r"(?<![\w.\-$])(iex|invoke-expression)(?![\w.\-]).*frombase64string",
    r"\|\s*(iex|invoke-expression)(?![\w.\-])",
    r"\bcertutil\b[^\n]*-(urlcache|decode)|\bmshta\b[^\n]*(http|javascript|vbscript)",
    r"\bregsvr32\b[^\n]*(/i:http|scrobj)|\brundll32\b[^\n]*javascript|\bbitsadmin\b[^\n]*/transfer",
    # disk and log destruction
    r"\bcipher(\.exe)?\s+/w|(?<![\w.\-$])format(\.com)?\s+[a-z]:|\bdiskpart\b",
    r"\bwevtutil(\.exe)?\s+(cl|clear-log)\b|clear-eventlog|remove-eventlog",
)
_RESTRICTED += _compile(credential_text_pattern())  # the files tool's credential names, so the terminal can't read them

_DESTRUCTIVE = _compile(
    _word(r"remove-[a-z]+", r"uninstall-[a-z]+", "rm", "del", "erase", "rd", "rmdir", "ri", "clear-content", "clc",
          "clear-recyclebin", "clear-disk", "format-volume", "stop-computer", "restart-computer", "shutdown",
          "logoff"),
    r"\breg(\.exe)?\s+delete\b|\bsc(\.exe)?\s+delete\b|\bschtasks\b[^\n]*/delete|\bnet\s+user\b[^\n]*/delete",
    r"\bwmic\b[^\n]*\b(delete|call\s+uninstall)\b|\bmsiexec\b[^\n]*\s/(x|uninstall)\b",
    r"::delete\b|\.delete\s*\(|\bos\.(remove|unlink|rmdir)\b|shutil\.rmtree|\brmtree\b",
    r"\b(winget|choco|scoop|pip3?|npm|pnpm|yarn|conda|cargo|gem|dotnet)\b[^\n;|&]*(?<=\s)(uninstall|remove|rm|un|r)(?=\s|$)",
    r"\bgit\b[^\n;|&]*\breset\b[^\n;|&]*--hard",
    r"\bgit\b[^\n;|&]*\b(clean|restore|filter-branch)\b",
    r"\bgit\b[^\n;|&]*\bpush\b[^\n;|&]*(--force|(?<=\s)-[a-z]*f[a-z]*(?=\s|$)|\s\+\w)",
    r"\bgit\b[^\n;|&]*\bstash\s+(drop|clear)\b",
    r"\bgit\b[^\n;|&]*\bcheckout\b[^\n;|&]*(\s--(\s|$)|--force|(?<=\s)-[a-z]*f[a-z]*(?=\s|$)|\s\.(\s|$))",
    r"\bgit\b[^\n;|&]*\bswitch\b[^\n;|&]*(--force|--discard-changes|(?<=\s)-[a-z]*f[a-z]*(?=\s|$))",
)
_DESTRUCTIVE_WORDS = _DESTRUCTIVE[0]
# `git branch -D` is case-sensitive: -d (safe delete) is only sensitive.
_GIT_FORCE_DELETE_BRANCH = re.compile(
    r"(?i:\bgit\b[^\n;|&]*\bbranch\b[^\n;|&]*)(?<=\s)-[a-zA-Z]*D[a-zA-Z]*(?=\s|$)")


def _blank_quotes(text: str) -> str:
    """Replace the contents of quoted strings with nothing, keeping the quote marks."""
    out: list[str] = []
    quote = ""
    for ch in text:
        if quote:
            if ch == quote:
                quote = ""
                out.append(ch)
        else:
            out.append(ch)
            if ch in "'\"":
                quote = ch
    return "".join(out)


def _split_statements(text: str) -> list[str]:
    """Split on ; | & && || and newlines that are not inside quotes."""
    parts: list[str] = []
    buf: list[str] = []
    quote = ""
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
            buf.append(ch)
        elif ch in ";|&\r\n":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def _tokenize(statement: str) -> list[str]:
    """Whitespace-split a statement, honouring quotes (which are removed)."""
    tokens: list[str] = []
    buf: list[str] = []
    quote = ""
    started = False
    for ch in statement:
        if quote:
            if ch == quote:
                quote = ""
            else:
                buf.append(ch)
        elif ch in "'\"":
            quote = ch
            started = True
        elif ch.isspace():
            if started or buf:
                tokens.append("".join(buf))
                buf, started = [], False
        else:
            buf.append(ch)
    if started or buf:
        tokens.append("".join(buf))
    return tokens


_READ_ONLY_COMMANDS = {
    # cmdlets and their aliases
    "test-path", "test-connection", "test-netconnection", "resolve-dnsname", "select-string", "select-object", "select",
    "where-object", "where", "?", "sort-object", "sort", "measure-object", "measure", "group-object", "group",
    "foreach-object", "%", "format-table", "ft", "format-list", "fl", "format-wide", "fw", "format-custom",
    "out-string", "out-host", "convertto-json", "convertfrom-json", "convertto-csv", "convertfrom-csv",
    "write-output", "write-host", "echo", "dir", "ls", "gci", "cat", "type", "gc", "pwd", "gl",
    "gps", "ps", "gsv", "gcm", "gi", "gp", "gal", "gm", "gv", "gwmi", "gcim",
    # native programs
    "whoami", "hostname", "ping", "tracert", "nslookup", "systeminfo", "tasklist", "netstat",
}
_GET_DENY = {"get-credential", "get-clipboard", "get-secret", "get-secretinfo", "get-storedcredential",
             "get-keepasscredential", "get-secretvault"}
_BRACE_OK = {"where-object", "where", "?", "select-object", "select", "sort-object", "sort", "group-object", "group",
             "foreach-object", "%", "measure-object", "measure"}
_ENV_LISTING = re.compile(r"(?<![$\w])env:(?![\w])", re.IGNORECASE)
# `% Kill` / `ForEach-Object Delete` call that method on every item, so these need a checked { } block.
_BLOCK_ONLY = {"foreach-object", "%"}
# The registry holds secrets (Winlogon passwords, saved keys): never read-only.
_REGISTRY_PATH = re.compile(r"(?<![\w.\-])(?:hk(?:lm|cu|cr|u|cc)|hkey_[a-z_]+)(?::|\\)|registry::", re.IGNORECASE)
_BARE_WORD = re.compile(r"(?<![\w$.\-:@])[A-Za-z_]\w*")
_METHOD_CALL = re.compile(r"\.[A-Za-z_]\w*\s*\(")
_IPCONFIG_OK = {"/all", "-all", "/displaydns", "/showclassid", "/allcompartments", "/?"}
_GIT_BRANCH_FLAGS = {"-a", "-r", "-v", "-vv", "-l", "--list", "--all", "--remotes", "--verbose", "--show-current",
                     "--no-color", "--color"}
_GIT_BRANCH_VALUE_FLAG = re.compile(r"^--(sort|format|contains|merged|no-merged|points-at)=\S+$")
_GIT_READ_SUBS = {"status", "log", "diff", "show", "rev-parse"}


def _git_read_only(args: list[str]) -> bool:
    i = 0
    while i < len(args) and args[i].startswith("-"):
        if args[i] == "-C" and i + 1 < len(args):
            i += 2
        elif args[i] in ("--no-pager", "--no-optional-locks"):
            i += 1
        else:
            return False  # e.g. -c core.pager=... would run a program
    if i >= len(args):
        return False
    sub, rest = args[i].lower(), args[i + 1:]
    if sub in _GIT_READ_SUBS:
        return not any(a.lower().startswith(("--output", "--ext-diff", "--open-files-in-pager")) for a in rest)
    if sub == "remote":
        return all(a in ("-v", "--verbose") for a in rest)
    if sub == "branch":
        has_list = any(a in ("-l", "--list") for a in rest)
        for a in rest:
            if a.startswith("-"):
                if a not in _GIT_BRANCH_FLAGS and not _GIT_BRANCH_VALUE_FLAG.match(a):
                    return False
            elif not has_list:
                return False  # "git branch name" creates a branch
        return True
    return False


def _pip_read_only(args: list[str]) -> bool:
    return bool(args) and (args[0] == "--version" or args[0].lower() in ("list", "show", "freeze"))


def _native_read_only(name: str, args: list[str]) -> bool | None:
    """Verdict for programs that are read-only only with certain arguments; None if `name` isn't one."""
    lower = [a.lower() for a in args]
    if name == "git":
        return _git_read_only(args)
    if name in ("python", "python3", "py"):
        if args in (["--version"], ["-V"], ["-VV"]):
            return True
        return len(args) >= 2 and args[0] == "-m" and args[1].lower() == "pip" and _pip_read_only(args[2:])
    if name == "node":
        return args in (["-v"], ["--version"])
    if name == "code":
        return args in (["-v"], ["--version"])
    if name == "npm":
        return args in (["-v"], ["--version"]) or (bool(lower) and lower[0] in ("ls", "list"))
    if name in ("pip", "pip3"):
        return _pip_read_only(args)
    if name == "winget":
        return bool(lower) and lower[0] in ("list", "search", "show")
    if name == "ipconfig":
        return all(a in _IPCONFIG_OK for a in lower)
    return None


def _scriptblock_ok(skeleton: str) -> bool:
    """Braces are allowed only around plain comparisons: `{ $_.CPU -gt 10 }`, never commands or method calls."""
    if skeleton.count("{") != skeleton.count("}"):
        return False
    start, end = skeleton.index("{"), skeleton.rindex("}")
    if start > end:
        return False
    inner = skeleton[start + 1:end]
    if "{" in inner or "}" in inner or "::" in inner or _METHOD_CALL.search(inner):
        return False
    return all(word.lower() in ("true", "false", "null") for word in _BARE_WORD.findall(inner))


def _statement_read_only(statement: str) -> bool:
    tokens = _tokenize(statement)
    if not tokens:
        return True
    name = tokens[0].lower()
    if name.endswith(".exe"):
        name = name[:-4]
    if "\\" in name or "/" in name:
        return False  # path-qualified programs could be anything
    skeleton = _blank_quotes(statement)
    if "{" in skeleton or "}" in skeleton:
        if name not in _BRACE_OK or "{" not in skeleton or not _scriptblock_ok(skeleton):
            return False
    if name in _BLOCK_ONLY and "{" not in skeleton:
        return False
    if name in _READ_ONLY_COMMANDS:
        return True
    if name.startswith("get-"):
        return name not in _GET_DENY
    verdict = _native_read_only(name, tokens[1:])
    return bool(verdict)


def _read_only(text: str) -> bool:
    if "`" in text or "$(" in text:
        return False
    skeleton = _blank_quotes(text)
    if "<" in skeleton or ">" in skeleton or "::" in skeleton or _ENV_LISTING.search(skeleton):
        return False
    if "(" in skeleton or ")" in skeleton:
        return False  # grouping runs what is inside: `echo (Stop-Process x)`
    if any(_REGISTRY_PATH.search(variant) for variant in (text, _FLATTEN.sub("", text))):
        return False
    statements = _split_statements(text)
    return bool(statements) and all(_statement_read_only(s) for s in statements)


def _restricted(variant: str) -> bool:
    if any(p.search(variant) for p in _RESTRICTED):
        return True
    return bool(_IEX.search(variant) and _DOWNLOAD.search(variant))


def classify_command(command: str) -> RiskLevel:
    """Risk of a PowerShell/cmd command line, from its text alone."""
    text = (command or "").strip()
    if not text:
        return RiskLevel.SENSITIVE
    lowered = text.lower()
    flat = _FLATTEN.sub("", lowered)
    variants = (lowered,) if flat == lowered else (lowered, flat)
    if any(_restricted(v) for v in variants):
        return RiskLevel.RESTRICTED
    if _GIT_FORCE_DELETE_BRANCH.search(text) or any(p.search(v) for v in variants for p in _DESTRUCTIVE):
        return RiskLevel.DESTRUCTIVE
    if _read_only(text):
        return RiskLevel.READ_ONLY
    return RiskLevel.SENSITIVE


# ---------------------------------------------------------------------------
# Launching things
# ---------------------------------------------------------------------------

# (argv, working directory, new_console) - replaced by a recorder in tests.
Launcher = Callable[[Sequence[str], str, bool], None]


def default_launcher(argv: Sequence[str], cwd: str, new_console: bool) -> None:
    if new_console:
        # The child must inherit the new console, so its standard handles are left alone.
        subprocess.Popen(list(argv), cwd=cwd, creationflags=_CREATE_NEW_CONSOLE, close_fds=True)
    else:
        subprocess.Popen(list(argv), cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, close_fds=True)


def wt_arg(value: str) -> str:
    """Windows Terminal treats ';' as its own command separator; '\\;' passes a literal one."""
    return value.replace(";", "\\;")


def wt_directory(path: Path) -> str:
    text = str(path)
    return text if len(path.parts) <= 1 else text.rstrip("\\")  # wt mis-parses a trailing backslash before a quote


def _launch_in_terminal(launcher: Launcher, which: Callable[[str], str | None], cwd: Path,
                        program: Sequence[str]) -> None:
    """Open `program` in Windows Terminal at `cwd`, or in a plain new console window if wt isn't there."""
    wt = which("wt.exe") or which("wt")
    if wt:
        argv = [wt, "-d", wt_directory(cwd), *(wt_arg(a) for a in program)]
        try:
            launcher(argv, str(cwd), False)
            return
        except OSError as exc:
            log.warning("Windows Terminal failed to start (%s); using a console window", exc)
    try:
        launcher(list(program), str(cwd), True)
    except OSError as exc:
        raise ToolError(f"Windows couldn't open a terminal window: {exc.strerror or exc}.", ErrorType.APPLICATION) from exc


def _resolve_dir(raw: str | None, home: Path, folders: Mapping[str, Path] | None, label: str) -> Path:
    path = resolve_path(raw, home=home, folders=folders if folders is not None else known_folders()) if raw else home
    if not path.exists():
        raise ToolError(f"The {label} {path.name or path} doesn't exist.", ErrorType.NOT_FOUND)
    if not path.is_dir():
        raise ToolError(f"{path.name} is a file, not a folder.", ErrorType.INVALID_COMMAND)
    return path


def _shorten(text: str, limit: int = 120) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _shorten_ends(text: str, limit: int) -> str:
    """Like _shorten but keeps the end too: what a long command does is often said last."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    tail = min(40, limit // 3)
    return text[: max(limit - tail - 3, 1)].rstrip() + "..." + text[-tail:].lstrip()


_SENSITIVE_VERBS = re.compile(
    _word("set-content", "add-content", "out-file", "new-item", "move-item", "copy-item", "rename-item",
          "stop-process", "taskkill", "start-process", "set-itemproperty", "new-itemproperty", "invoke-expression",
          "iex", "invoke-webrequest", "iwr", "irm", "curl", "wget", "kill"), re.IGNORECASE)


def _hidden_effects(command: str, shown: str) -> list[str]:
    """Risky verbs (and file redirection) in `command` that the shortened text doesn't show."""
    lowered = shown.lower()
    found: list[str] = []
    for pattern in (_DESTRUCTIVE_WORDS, _SENSITIVE_VERBS):
        for match in pattern.finditer(command):
            verb = match.group(0).lower()
            if verb not in lowered and verb not in found:
                found.append(verb)
    if ">" in _blank_quotes(command) and ">" not in shown:
        found.append("a redirect to a file")
    return found[:3]


# ---------------------------------------------------------------------------
# run_command
# ---------------------------------------------------------------------------

class RunCommandArgs(ToolArgs):
    command: str = Field(..., min_length=1, max_length=2000, description="PowerShell command line.")
    cwd: str | None = Field(None, max_length=300, description="Folder to run in (default: home).")
    timeout_s: int = Field(30, ge=1, le=MAX_TIMEOUT_S, description="Seconds before it is stopped, 1-300.")
    visible: bool = Field(False, description="Open a terminal window and return at once.")


class _Capture:
    """Drains a pipe on a thread, keeping the start and the end of the output but not all of it."""

    def __init__(self, stream) -> None:
        self.head = bytearray()
        self.tail = bytearray()
        self.total = 0
        self._stream = stream
        self.thread = threading.Thread(target=self._pump, daemon=True, name="run_command-output")
        self.thread.start()

    def _pump(self) -> None:
        try:
            while True:
                chunk = self._stream.read1(8192) if hasattr(self._stream, "read1") else self._stream.read(8192)
                if not chunk:
                    return
                self.total += len(chunk)
                room = _CAPTURE_BYTES - len(self.head)
                if room > 0:
                    self.head += chunk[:room]
                    chunk = chunk[room:]
                if chunk:
                    self.tail += chunk
                    if len(self.tail) > _CAPTURE_BYTES:
                        del self.tail[: len(self.tail) - _CAPTURE_BYTES]
        except (OSError, ValueError):
            return  # the pipe was closed under us after a kill

    def text(self) -> str:
        dropped = self.total - len(self.head) - len(self.tail)
        text = bytes(self.head).decode("utf-8", errors="replace") + bytes(self.tail).decode("utf-8", errors="replace")
        return _tidy_output(text, dropped)


_CLIXML = re.compile(r"#< CLIXML\r?\n(<Objs[\s\S]*?</Objs>)?", re.IGNORECASE)


def _tidy_output(text: str, dropped_bytes: int = 0) -> str:
    text = _CLIXML.sub("", text.lstrip("﻿")).replace("\r\n", "\n").replace("\r", "\n").strip()
    limit = HEAD_CHARS + TAIL_CHARS
    if len(text) > limit or dropped_bytes > 0:
        omitted = max(len(text) - limit, 0) + dropped_bytes
        if len(text) > limit:
            text = f"{text[:HEAD_CHARS]}\n[... {omitted} characters omitted ...]\n{text[-TAIL_CHARS:]}"
        else:
            text = f"{text}\n[... {omitted} characters omitted ...]"
    return text


def kill_process_tree(proc: subprocess.Popen) -> None:
    try:
        parent = psutil.Process(proc.pid)
        victims = [*parent.children(recursive=True), parent]
    except psutil.NoSuchProcess:
        victims = []
    for victim in victims:
        try:
            victim.kill()
        except psutil.Error:
            pass
    if victims:
        psutil.wait_procs(victims, timeout=3)
    try:
        proc.kill()
    except OSError:
        pass


_PS_PREFIX = "[Console]::OutputEncoding=[Text.Encoding]::UTF8; $ProgressPreference='SilentlyContinue'; "
_SECRET_ENV_NAME = re.compile(r"key|token|secret|passw|credential|api", re.IGNORECASE)


def scrubbed_environment(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """What a command runs with: not Jarvis's own API keys, nor anything else named like a secret."""
    source = os.environ if environ is None else environ
    return {name: value for name, value in source.items() if not _SECRET_ENV_NAME.search(name)}


class RunCommandTool(Tool):
    name = "run_command"
    description = ("Run a PowerShell command and return its output. Use visible=true for servers, interactive or "
                   "long jobs. Prefer the files, app and web tools for those jobs.")
    risk_level = RiskLevel.READ_ONLY  # raised by classify_command in assess_risk
    Args = RunCommandArgs
    timeout_s = MAX_TIMEOUT_S + 10

    def __init__(self, home: Path | None = None, folders: Mapping[str, Path] | None = None,
                 launcher: Launcher | None = None, which: Callable[[str], str | None] | None = None,
                 powershell: str | None = None):
        self._home = (Path(home) if home is not None else Path.home()).resolve()
        self._folders = folders
        self._launch = launcher or default_launcher
        self._which = which or shutil.which
        self._powershell = powershell or shutil.which("powershell.exe") or "powershell.exe"

    def _cwd(self, args: RunCommandArgs) -> Path:
        return _resolve_dir(args.cwd, self._home, self._folders, "folder")

    def assess_risk(self, args: RunCommandArgs) -> RiskLevel:
        risk = classify_command(args.command)
        if args.visible:
            risk = max(risk, RiskLevel.LOW)
        try:
            if args.cwd and credential_reason(resolve_path(args.cwd, home=self._home, folders=self._folders
                                                           if self._folders is not None else known_folders())):
                return RiskLevel.RESTRICTED  # nothing runs inside a credentials folder
        except ToolError:
            pass
        return RiskLevel(risk)

    def describe(self, args: RunCommandArgs) -> str:
        try:
            where = str(resolve_path(args.cwd, home=self._home, folders=self._folders
                                     if self._folders is not None else known_folders())) if args.cwd else str(self._home)
        except ToolError:
            where = args.cwd or str(self._home)
        suffix = f"` in {where}"
        budget = max(120 - len("run `") - len(suffix), 30)
        shown = _shorten_ends(args.command, budget)
        hidden = _hidden_effects(args.command, shown) if shown != " ".join(args.command.split()) else []
        note = f" - the part I cut uses: {', '.join(hidden)}" if hidden else ""
        return f"run `{shown}{suffix}{note}"

    def execute(self, args: RunCommandArgs, ctx: ToolContext) -> ToolResult:
        if self.assess_risk(args) is RiskLevel.RESTRICTED:
            return ToolResult.failure("That command is on the blocked list, so I won't run it.",
                                      ErrorType.PERMISSION_DENIED)
        cwd = self._cwd(args)
        if args.visible:
            return self._run_visible(args, cwd)
        return self._run_hidden(args, cwd, ctx)

    def _run_visible(self, args: RunCommandArgs, cwd: Path) -> ToolResult:
        program = ["powershell", "-NoExit", "-Command", args.command]
        _launch_in_terminal(self._launch, self._which, cwd, program)
        return ToolResult.success("Started it in a new terminal window. I can't see what it prints.",
                                  cwd=str(cwd), visible=True)

    def _run_hidden(self, args: RunCommandArgs, cwd: Path, ctx: ToolContext) -> ToolResult:
        argv = [self._powershell, "-NoProfile", "-NonInteractive", "-Command", _PS_PREFIX + args.command]
        try:
            proc = subprocess.Popen(argv, cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, creationflags=_CREATE_NO_WINDOW,
                                    env=scrubbed_environment())
        except OSError as exc:
            return ToolResult.failure(f"Windows couldn't start PowerShell: {exc.strerror or exc}.", ErrorType.APPLICATION)
        capture = _Capture(proc.stdout)
        deadline = _monotonic() + args.timeout_s
        stopped = ""
        try:
            while proc.poll() is None:
                if ctx.cancel.sleep(0.05):
                    stopped = "cancelled"
                    break
                if _monotonic() >= deadline:
                    stopped = "timeout"
                    break
        finally:
            if proc.poll() is None:
                kill_process_tree(proc)
            capture.thread.join(timeout=2)
            try:
                proc.stdout.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:  # pragma: no cover
                pass
        output = capture.text()
        if stopped == "cancelled":
            raise TaskCancelled(ctx.cancel.reason or "cancelled")
        if stopped == "timeout":
            result = ToolResult.failure(f"The command was still running after {args.timeout_s} seconds, so I stopped it.",
                                        ErrorType.TIMEOUT, exit_code=None, output=output, cwd=str(cwd))
        else:
            code = proc.returncode
            if code == 0:
                text = "The command finished with exit code 0." + ("" if output else " It printed nothing.")
                result = ToolResult.success(text, exit_code=0, output=output, cwd=str(cwd))
            else:
                result = ToolResult.failure(f"The command failed with exit code {code}.", ErrorType.TOOL_FAILURE,
                                            exit_code=code, output=output, cwd=str(cwd))
        result.untrusted = True
        return result


# ---------------------------------------------------------------------------
# claude_code
# ---------------------------------------------------------------------------

class ClaudeCodeArgs(ToolArgs):
    task: str = Field(..., min_length=1, max_length=4000, description="What Claude Code should do.")
    folder: str = Field(..., min_length=1, max_length=300, description="Project folder to work in.")


class ClaudeCodeTool(Tool):
    name = "claude_code"
    description = ("Hand a coding task to Claude Code in a new terminal window, inside a project folder. "
                   "For writing or changing code. Returns at once.")
    risk_level = RiskLevel.SENSITIVE  # Claude Code can edit files; its own permission prompts stay in force
    Args = ClaudeCodeArgs

    def __init__(self, claude_path: str | None = None, home: Path | None = None,
                 folders: Mapping[str, Path] | None = None, launcher: Launcher | None = None,
                 which: Callable[[str], str | None] | None = None):
        self._home = (Path(home) if home is not None else Path.home()).resolve()
        self._folders = folders
        self._launch = launcher or default_launcher
        self._which = which or shutil.which
        self._claude = claude_path

    def _folder_path(self, args: ClaudeCodeArgs) -> Path:
        return resolve_path(args.folder, home=self._home,
                            folders=self._folders if self._folders is not None else known_folders())

    def find_claude(self) -> str | None:
        if self._claude:
            return self._claude
        found = self._which("claude")
        if found:
            return found
        fallback = self._home / ".local" / "bin" / "claude.exe"
        return str(fallback) if fallback.exists() else None

    def assess_risk(self, args: ClaudeCodeArgs) -> RiskLevel:
        try:
            folder = self._folder_path(args)
        except ToolError:
            return self.risk_level
        if credential_reason(folder) or is_system_location(folder):
            return RiskLevel.RESTRICTED
        return self.risk_level

    def describe(self, args: ClaudeCodeArgs) -> str:
        try:
            where = str(self._folder_path(args))
        except ToolError:
            where = args.folder
        return f"start Claude Code in {where} to work on: {_shorten(args.task, 100)}"

    def execute(self, args: ClaudeCodeArgs, ctx: ToolContext) -> ToolResult:
        if self.assess_risk(args) is RiskLevel.RESTRICTED:
            return ToolResult.failure("That folder is protected, so I won't start Claude Code there.",
                                      ErrorType.PERMISSION_DENIED)
        folder = _resolve_dir(args.folder, self._home, self._folders, "project folder")
        claude = self.find_claude()
        if not claude:
            return ToolResult.failure("Claude Code isn't installed on this computer.", ErrorType.NOT_FOUND)
        task = args.task
        if task.startswith("-"):
            task = "Task: " + task  # the CLI would otherwise read the task as one of its own options
        _launch_in_terminal(self._launch, self._which, folder, [claude, task])
        return ToolResult.success(f"Claude Code is working on it in a new terminal window ({folder.name or folder}).",
                                  folder=str(folder), verified=False)
