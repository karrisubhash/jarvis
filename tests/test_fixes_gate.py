"""Regression tests for the safety-gate audit: the terminal's read-only check, files that run by themselves,
credential lists, network paths, "don't ask again", and tool timeouts."""

from __future__ import annotations

import re
import threading
import time

import pytest

from app.agent.state import Task, TaskStatus
from app.errors import ErrorType, ToolError
from app.llm.base import ToolCall
from app.security.confirmation import Answer
from app.security.permissions import PermissionPolicy
from app.security.risk import RiskLevel as R
from app.tools import terminal
from app.tools.base import ToolResult
from app.tools.files import FilesArgs, FilesTool, credential_reason, credential_text_pattern, resolve_path
from app.tools.terminal import RunCommandArgs, RunCommandTool, classify_command
from tests.conftest import EchoTool

STARTUP = "AppData\\Roaming\\Microsoft\\Windows\\Start Menu\\Programs\\Startup"


# -- 1. the terminal's read-only check ---------------------------------------------------------------

@pytest.mark.parametrize("command", [
    "Get-Process notepad | % Kill",
    "ls Downloads | ForEach-Object Delete",
    "Get-Process | foreach-object Kill",
    "echo (iex 'calc')",
    "echo (Stop-Process -Name x)",
    "dir (Set-Content x hi)",
    "echo (Move-Item a b)",
    "echo ((New-Object -ComObject WScript.Shell).Run('calc'))",
    "Write-Output @(Stop-Process x)",
])
def test_a_command_hidden_in_a_read_only_one_needs_confirmation(command):
    assert classify_command(command) >= R.SENSITIVE, command


@pytest.mark.parametrize("command", [
    "gp 'HKLM:\\SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Winlogon'",
    "Get-ItemProperty HKCU:\\Software\\x",
    "Get-ChildItem Registry::HKEY_LOCAL_MACHINE\\SOFTWARE",
    "gi HKLM:\\SYSTEM",
])
def test_registry_reads_are_not_read_only(command):
    assert classify_command(command) >= R.SENSITIVE, command


@pytest.mark.parametrize("command", [
    "Get-Process | ForEach-Object { $_.Name }", "Get-Process | % { $_.Name }", "Write-Output 'a (b)'",
    "gp C:\\x\\file.txt", "Get-Process | Where-Object { $_.CPU -gt 10 }", "where python",
])
def test_the_safe_forms_stay_read_only(command):
    assert classify_command(command) is R.READ_ONLY, command


# -- 5. what a long command's confirmation shows ------------------------------------------------------

def test_a_cut_command_still_names_the_risky_verb_at_its_end(tmp_path):
    tool = RunCommandTool(home=tmp_path)
    shown = tool.describe(RunCommandArgs(command="Write-Output " + "x" * 300 + "; Set-Content thesis.docx hi"))
    assert "..." in shown and "set-content" in shown.lower()


def test_a_cut_command_keeps_its_end():
    shown = terminal._shorten_ends("a" * 200 + "END-OF-COMMAND", 100)
    assert len(shown) <= 100 and shown.endswith("END-OF-COMMAND") and "..." in shown


def test_hidden_effects_ignore_what_is_already_shown():
    assert terminal._hidden_effects("echo a > b.txt", "echo a ...") == ["a redirect to a file"]
    assert terminal._hidden_effects("x; Remove-Item y", "x; Remove-Item y") == []
    assert terminal._hidden_effects("x; Remove-Item y", "x...") == ["remove-item"]


# -- 2. files that run by themselves ---------------------------------------------------------------------

@pytest.fixture
def home(tmp_path):
    folder = tmp_path.resolve() / "home"
    for name in ("Desktop", "Documents", STARTUP):
        (folder / name).mkdir(parents=True)
    return folder


@pytest.fixture
def files(home):
    return FilesTool(home=home, folders={"desktop": home / "Desktop", "documents": home / "Documents", "home": home},
                     opener=lambda path: None)


@pytest.mark.parametrize("path", [
    "Desktop\\run.vbs", "Documents\\evil.bat", "Documents\\x.lnk", "Documents\\WindowsPowerShell\\profile.ps1",
    "Desktop\\setup.exe", STARTUP + "\\note.txt",
])
def test_writing_a_new_program_script_or_startup_entry_asks(files, path):
    assert files.assess_risk(FilesArgs(action="write", path=path, content="x")) is R.SENSITIVE


def test_copying_a_program_in_asks_but_a_plain_copy_does_not(files, home):
    (home / "Desktop" / "a.txt").write_text("x")
    (home / "Desktop" / "setup.exe").write_bytes(b"MZ")
    assert files.assess_risk(FilesArgs(action="copy", path="Desktop\\setup.exe", destination=STARTUP)) is R.SENSITIVE
    assert files.assess_risk(FilesArgs(action="copy", path="Desktop\\a.txt", destination="Documents\\b.bat")) is R.SENSITIVE
    assert files.assess_risk(FilesArgs(action="copy", path="Desktop\\a.txt", destination="Documents\\b.txt")) is R.LOW


def test_an_ordinary_new_file_is_still_low_risk(files):
    assert files.assess_risk(FilesArgs(action="write", path="Desktop\\notes.txt", content="x")) is R.LOW


# -- 6. credential files, shared with the terminal; network paths -------------------------------------------

@pytest.mark.parametrize("name", [
    ".netrc", ".git-credentials", ".npmrc", ".pypirc", ".kube\\config", ".config\\gh\\hosts.yml",
    "AppData\\Local\\Google\\Chrome\\User Data\\Default\\Web Data",
    "AppData\\Roaming\\Microsoft\\Windows\\PowerShell\\PSReadLine\\ConsoleHost_history.txt",
])
def test_more_credential_stores_are_refused(home, name):
    assert credential_reason(home / name)


@pytest.mark.parametrize("name", ["notes.txt", "config", ".config\\other\\hosts.yml", "npmrc.md", "Desktop\\web data.txt"])
def test_ordinary_files_are_not_credentials(home, name):
    assert credential_reason(home / name) == ""


def test_the_files_tool_blocks_them_for_every_action(files):
    assert files.assess_risk(FilesArgs(action="read", path=".npmrc")) is R.RESTRICTED


@pytest.mark.parametrize("command", [
    "cat ~/.netrc", "Get-Content $HOME\\.git-credentials", "type .npmrc", "gc ~\\.pypirc", "cat ~/.kube/config",
    "Get-Content C:\\Users\\a\\.config\\gh\\hosts.yml", "cat ConsoleHost_history.txt",
])
def test_the_terminal_refuses_the_same_files(command):
    assert classify_command(command) is R.RESTRICTED, command


def test_the_terminal_pattern_does_not_flag_look_alikes():
    pattern = re.compile(credential_text_pattern(), re.IGNORECASE)
    assert not pattern.search("npm config get registry") and not pattern.search("cat my.netrc.txt")


@pytest.mark.parametrize("raw", ["\\\\server\\share\\x.txt", "\\\\localhost\\C$\\Windows\\x", "//server/share/x.txt"])
def test_network_paths_are_refused(home, raw):
    with pytest.raises(ToolError) as info:
        resolve_path(raw, home=home, folders={})
    assert "network path" in str(info.value) and info.value.error_type is ErrorType.INVALID_COMMAND


# -- 3. "don't ask again" -------------------------------------------------------------------------------------

class _Remembers:
    def __init__(self):
        self.requests = []

    def confirm(self, request):
        self.requests.append(request)
        return Answer("yes", remember=True)


class _FixedSensitive(EchoTool):
    name = "fixed_sensitive"
    risk_level = R.SENSITIVE


class _ArgDependent(EchoTool):
    name = "arg_dependent"
    risk_level = R.LOW

    def assess_risk(self, args):
        return R.SENSITIVE


def _executor(registry, cancel, confirmer):
    from app.agent.executor import ToolExecutor

    return ToolExecutor(registry, PermissionPolicy(), confirmer, cancel, None, default_timeout_s=2)


def _run(executor, name, text):
    task = Task(goal="test")
    task.set_status(TaskStatus.PLANNING)
    return executor.execute(ToolCall("c", name, {"text": text}), task)


def test_dont_ask_again_still_works_for_a_tool_with_one_fixed_risk(registry, cancel):
    registry.register(_FixedSensitive())
    confirmer = _Remembers()
    executor = _executor(registry, cancel, confirmer)
    assert _run(executor, "fixed_sensitive", "one").ok and _run(executor, "fixed_sensitive", "two").ok
    assert len(confirmer.requests) == 1


def test_dont_ask_again_never_covers_a_tool_whose_risk_depends_on_its_arguments(registry, cancel):
    registry.register(_ArgDependent())
    confirmer = _Remembers()
    executor = _executor(registry, cancel, confirmer)
    assert _run(executor, "arg_dependent", "one").ok and _run(executor, "arg_dependent", "two").ok
    assert len(confirmer.requests) == 2


# -- 4. a timeout stops the worker -------------------------------------------------------------------------------

class _Runaway(EchoTool):
    name = "runaway"
    timeout_s = 0.3

    def __init__(self):
        super().__init__()
        self.finished = threading.Event()

    def execute(self, args, ctx):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not ctx.cancel.cancelled:
            time.sleep(0.02)
        self.finished.set()
        return ToolResult.success("done")


def test_a_timed_out_tool_is_told_to_stop(registry, cancel):
    tool = _Runaway()
    registry.register(tool)
    result = _run(_executor(registry, cancel, _Remembers()), "runaway", "x")
    assert result.error_type is ErrorType.TIMEOUT and result.message.startswith("Timed out after")
    assert tool.finished.wait(2.0)           # it saw its cancel token; it did not run on for 5 s
    assert not cancel.cancelled              # only that call was cancelled, not the whole task
