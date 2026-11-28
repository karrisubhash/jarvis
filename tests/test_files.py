"""The files tool: path resolution, deterministic risk, and every action - all inside tmp_path.

Nothing here touches the user's real files: home and the known folders are injected, the
Recycle Bin and ShellExecute are fakes. Only the real SHFileOperationW test is marked
`desktop`.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.agent.cancellation import CancelToken
from app.errors import ErrorType, TaskCancelled, ToolError
from app.security.risk import RiskLevel
from app.tools import files
from app.tools.base import ToolContext
from app.tools.files import (
    FilesArgs,
    FilesTool,
    credential_reason,
    is_protected_item,
    is_system_location,
    known_folders,
    resolve_path,
)

R = RiskLevel
NO_RETRY = re.compile(r"try again|retry|re-?try|please try", re.IGNORECASE)


@pytest.fixture
def ctx():
    return ToolContext(cancel=CancelToken(), timeout_s=10)


@pytest.fixture
def env(tmp_path):
    home = tmp_path.resolve() / "home"
    folders = {
        "desktop": home / "OneDrive" / "Desktop",  # redirected, as on a OneDrive machine
        "documents": home / "Documents",
        "downloads": home / "Downloads",
        "pictures": home / "Pictures",
        "music": home / "Music",
        "videos": home / "Videos",
    }
    for folder in folders.values():
        folder.mkdir(parents=True)
    opened: list[str] = []
    recycled: list = []

    def recycler(path):
        recycled.append(path)
        if path.is_dir():
            for child in sorted(path.rglob("*"), reverse=True):
                child.unlink() if child.is_file() else child.rmdir()
            path.rmdir()
        else:
            path.unlink()

    tool = FilesTool(home=home, folders=folders, opener=opened.append, recycler=recycler)
    return SimpleNamespace(tool=tool, home=home, folders=folders, opened=opened, recycled=recycled,
                           docs=folders["documents"], desktop=folders["desktop"])


def run(env, ctx, **kwargs):
    return env.tool.execute(FilesArgs(**kwargs), ctx)


def risk(env, **kwargs):
    return env.tool.assess_risk(FilesArgs(**kwargs))


def link_folder(link, target):
    """A symlink if allowed, otherwise a junction (no privileges needed); both are reparse points."""
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
        if done.returncode != 0:
            pytest.skip("could not create a symlink or junction")


def hide(path):
    if not ctypes.windll.kernel32.SetFileAttributesW(str(path), 0x2):
        pytest.skip("could not set the hidden attribute")


# -- path resolution ------------------------------------------------------------------------

def test_bare_known_folder_names_use_the_redirected_location(env):
    resolve = env.tool.resolve
    assert resolve("Desktop") == env.desktop
    assert resolve("desktop") == env.desktop
    assert resolve("Desktop\\notes.txt") == env.desktop / "notes.txt"
    assert resolve("Documents/Reports/q3.docx") == env.docs / "Reports" / "q3.docx"
    assert resolve("Downloads") == env.folders["downloads"]
    assert resolve("Home") == env.home
    for name in ("Pictures", "Music", "Videos"):
        assert resolve(name) == env.folders[name.lower()]


def test_relative_paths_are_relative_to_home_not_the_cwd(env, monkeypatch, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert env.tool.resolve("notes.txt") == env.home / "notes.txt"
    assert env.tool.resolve("Projects\\jarvis") == env.home / "Projects" / "jarvis"


def test_tilde_and_environment_variables(env, monkeypatch):
    monkeypatch.setenv("JARVIS_TEST_DIR", str(env.docs))
    assert env.tool.resolve("~") == env.home
    assert env.tool.resolve("~\\a.txt") == env.home / "a.txt"
    assert env.tool.resolve("~/a/b.txt") == env.home / "a" / "b.txt"
    assert env.tool.resolve("%JARVIS_TEST_DIR%\\x.txt") == env.docs / "x.txt"


def test_quotes_and_trailing_dots_are_cleaned(env):
    assert env.tool.resolve('"Documents\\notes.txt"') == env.docs / "notes.txt"
    assert env.tool.resolve("Documents\\notes.txt.") == env.docs / "notes.txt"


def test_dotdot_cannot_escape_a_policy_check(env):
    resolved = resolve_path("C:\\Users\\..\\Windows\\..\\Windows\\System32\\x.dll")
    assert ".." not in resolved.parts and is_system_location(resolved)
    assert is_system_location(env.tool.resolve("Documents\\" + "..\\" * 40 + "Windows\\x"))  # '..' stops at the root
    assert credential_reason(env.tool.resolve("Documents\\..\\.ssh\\id_rsa"))


def test_symlink_into_a_credential_folder_is_resolved_first(env):
    secret = env.home / ".ssh"
    secret.mkdir()
    (secret / "known_hosts").write_text("x")
    link = env.docs / "innocent"
    link_folder(link, secret)
    assert credential_reason(env.tool.resolve("Documents\\innocent\\known_hosts"))
    assert risk(env, action="read", path="Documents\\innocent\\known_hosts") is R.RESTRICTED


def test_literal_user_folder_follows_the_redirect_only_when_the_literal_folder_is_missing(env):
    literal = env.home / "Desktop" / "x.txt"  # does not exist: the real Desktop lives under OneDrive
    assert env.tool.resolve(str(literal)) == env.desktop / "x.txt"
    (env.home / "Desktop").mkdir()
    assert env.tool.resolve(str(literal)) == literal


@pytest.mark.parametrize("raw", ["", "   ", "C:foo", "\\\\?\\C:\\x", "\\\\.\\PhysicalDrive0", "a*b.txt", "x?.txt",
                                 "notes.txt:hidden", "Documents\\...", 'a"b'])
def test_invalid_paths_are_rejected(env, raw):
    with pytest.raises(ToolError) as err:
        env.tool.resolve(raw)
    assert err.value.error_type is ErrorType.INVALID_COMMAND


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Known Folder API")
def test_real_known_folders_come_from_the_windows_api():
    found = known_folders(refresh=True)
    assert set(found) == {"desktop", "documents", "downloads", "pictures", "music", "videos", "home"}
    assert all(path.is_absolute() for path in found.values())
    assert resolve_path("Desktop") == found["desktop"].resolve()
    assert resolve_path("Home") == found["home"].resolve()


# -- risk -----------------------------------------------------------------------------------

@pytest.fixture
def populated(env):
    (env.docs / "existing.txt").write_text("hello")
    (env.docs / "folder").mkdir()
    return env


@pytest.mark.parametrize("kwargs, expected", [
    (dict(action="list", path="Documents"), R.READ_ONLY),
    (dict(action="read", path="Documents\\existing.txt"), R.READ_ONLY),
    (dict(action="info", path="Documents\\existing.txt"), R.READ_ONLY),
    (dict(action="find", path="Documents", pattern="*.pdf"), R.READ_ONLY),
    (dict(action="mkdir", path="Documents\\new"), R.LOW),
    (dict(action="write", path="Documents\\new.txt", content="x"), R.LOW),
    (dict(action="write", path="Documents\\existing.txt", content="x"), R.SENSITIVE),
    (dict(action="append", path="Documents\\existing.txt", content="x"), R.SENSITIVE),
    (dict(action="append", path="Documents\\new.txt", content="x"), R.SENSITIVE),
    (dict(action="copy", path="Documents\\existing.txt", destination="Desktop\\copy.txt"), R.LOW),
    (dict(action="copy", path="Documents\\existing.txt", destination="Documents\\folder"), R.LOW),
    (dict(action="move", path="Documents\\existing.txt", destination="Desktop"), R.SENSITIVE),
    (dict(action="move", path="Documents\\existing.txt", destination="Documents\\renamed.txt"), R.SENSITIVE),
    (dict(action="delete", path="Documents\\existing.txt"), R.DESTRUCTIVE),
    (dict(action="delete", path="Documents\\folder"), R.DESTRUCTIVE),
    (dict(action="open", path="Documents\\existing.txt"), R.LOW),
    (dict(action="open", path="Documents\\folder"), R.LOW),
    (dict(action="open", path="Documents\\setup.exe"), R.SENSITIVE),
    (dict(action="open", path="Documents\\run.ps1"), R.SENSITIVE),
    (dict(action="open", path="Desktop\\shortcut.LNK"), R.SENSITIVE),
    (dict(action="open", path="Documents\\macro.vbs"), R.SENSITIVE),
    (dict(action="open", path="Documents\\x.msi"), R.SENSITIVE),
    (dict(action="open", path="Documents\\x.hta"), R.SENSITIVE),
])
def test_risk_rules(populated, kwargs, expected):
    assert risk(populated, **kwargs) is expected


def test_copy_over_an_existing_file_is_sensitive(populated):
    (populated.docs / "other.txt").write_text("o")
    assert risk(populated, action="copy", path="Documents\\existing.txt",
                destination="Documents\\other.txt") is R.SENSITIVE


def test_the_tool_declares_the_lowest_level():
    assert FilesTool.risk_level is R.READ_ONLY


@pytest.mark.parametrize("action, path, extra", [
    ("write", "C:\\Windows\\evil.txt", dict(content="x")),
    ("write", "C:\\Windows\\System32\\drivers\\etc\\hosts", dict(content="x")),
    ("append", "C:\\Program Files\\App\\config.ini", dict(content="x")),
    ("mkdir", "C:\\Program Files (x86)\\Thing", {}),
    ("delete", "C:\\ProgramData\\Microsoft\\x.dat", {}),
    ("delete", "C:\\$Recycle.Bin\\S-1-5\\x", {}),
    ("mkdir", "C:\\System Volume Information\\x", {}),
    ("copy", "Documents\\a.txt", dict(destination="C:\\Windows\\a.txt")),
    ("copy", "Documents\\a.txt", dict(destination="C:\\ProgramData")),
    ("move", "C:\\Windows\\notepad.exe", dict(destination="Documents")),
    ("move", "Documents\\a.txt", dict(destination="C:\\Program Files\\a.txt")),
    ("write", "C:\\PROGRA~1\\x.txt", dict(content="x")),
    ("write", "C:\\Windows\\..\\Windows\\x.txt", dict(content="x")),
    ("write", "c:\\windows\\x.txt", dict(content="x")),
])
def test_modifying_system_locations_is_restricted(env, action, path, extra):
    assert risk(env, action=action, path=path, **extra) is R.RESTRICTED


@pytest.mark.parametrize("kwargs", [
    dict(action="read", path="C:\\Windows\\win.ini"),
    dict(action="list", path="C:\\Windows"),
    dict(action="info", path="C:\\Program Files"),
    dict(action="copy", path="C:\\Windows\\win.ini", destination="Documents\\win.ini"),
    dict(action="open", path="C:\\Windows\\win.ini"),
])
def test_reading_system_locations_is_allowed(env, kwargs):
    assert risk(env, **kwargs) < R.RESTRICTED


def test_drives_home_and_known_folders_cannot_be_deleted_or_moved(populated):
    for action in ("delete", "move"):
        extra = dict(destination="Documents\\elsewhere") if action == "move" else {}
        for path in ("C:\\", "C:", "~", "Home", "Desktop", "Documents", "Downloads", "Pictures", "Music", "Videos",
                     str(populated.home), str(populated.home.parent), str(populated.desktop.parent)):
            if path == "C:":
                continue  # drive-relative, rejected earlier
            assert risk(populated, action=action, path=path, **extra) is R.RESTRICTED, (action, path)
    # ... but things inside them are fine
    assert risk(populated, action="delete", path="Documents\\folder") is R.DESTRUCTIVE
    assert risk(populated, action="move", path="Desktop\\a.txt", destination="Documents") is R.SENSITIVE


def test_drive_root_helper():
    assert is_protected_item(resolve_path("C:\\"), resolve_path("~"), {})
    assert not is_protected_item(resolve_path("C:\\Users\\someone\\x"), resolve_path("~"), {})


CREDENTIAL_PATHS = [
    ".ssh", ".ssh\\id_rsa", ".ssh\\config", ".aws\\credentials", ".azure\\accessTokens.json", ".gnupg\\pubring.kbx",
    ".docker\\config.json", "Documents\\server.pem", "Documents\\site.key", "Documents\\cert.pfx",
    "Documents\\cert.p12", "Documents\\id_rsa", "Documents\\id_rsa.pub", "Documents\\id_ed25519",
    "Documents\\vault.kdbx", "Documents\\VAULT.KDBX", "Projects\\app\\.env", "Projects\\app\\.env.local",
    "Projects\\app\\prod.env",
    "AppData\\Local\\Google\\Chrome\\User Data\\Default\\Login Data",
    "AppData\\Local\\Google\\Chrome\\User Data\\Default\\Network\\Cookies",
    "AppData\\Local\\Google\\Chrome\\User Data\\Local State",
    "AppData\\Roaming\\Microsoft\\Credentials\\ABC123",
    "AppData\\Roaming\\Microsoft\\Protect\\S-1-5-21\\key",
]


@pytest.mark.parametrize("path", CREDENTIAL_PATHS)
@pytest.mark.parametrize("action", ["list", "read", "info", "find", "open", "write", "append", "mkdir", "delete"])
def test_credential_stores_are_restricted_for_every_action(env, action, path):
    extra = dict(content="x") if action in ("write", "append") else dict(pattern="*") if action == "find" else {}
    assert risk(env, action=action, path=path, **extra) is R.RESTRICTED


@pytest.mark.parametrize("path", CREDENTIAL_PATHS)
def test_credential_stores_cannot_be_copied_or_moved_in_or_out(env, path):
    assert risk(env, action="copy", path=path, destination="Desktop\\x") is R.RESTRICTED
    assert risk(env, action="copy", path="Documents\\ok.txt", destination=path) is R.RESTRICTED
    assert risk(env, action="move", path="Documents\\ok.txt", destination=path) is R.RESTRICTED


@pytest.mark.parametrize("path", [".docker\\other.json", "Documents\\environment.txt", "Documents\\key.txt",
                                  "Documents\\monkey.pdf", "Documents\\my.envelope", "Documents\\ssh-guide.md",
                                  "Documents\\cookies recipe.docx", "Documents\\rsa_notes.txt"])
def test_ordinary_names_are_not_mistaken_for_credentials(env, path):
    assert risk(env, action="read", path=path) is R.READ_ONLY


def test_restricted_execution_does_nothing_and_reads_nothing(env, ctx):
    secret = env.home / "Projects" / "app" / ".env"
    secret.parent.mkdir(parents=True)
    secret.write_text("API_KEY=hunter2")
    for action, extra in (("read", {}), ("write", dict(content="x")), ("delete", {}),
                          ("copy", dict(destination="Desktop\\leak.txt")), ("info", {}), ("open", {})):
        result = run(env, ctx, action=action, path=str(secret), **extra)
        assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED
        assert "hunter2" not in json.dumps(result.data) + result.message
    assert secret.read_text() == "API_KEY=hunter2"
    assert not (env.desktop / "leak.txt").exists() and env.opened == [] and env.recycled == []


def test_restricted_system_write_does_nothing(env, ctx):
    result = run(env, ctx, action="write", path="C:\\Windows\\jarvis-test-do-not-create.txt", content="x")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED
    assert not os.path.exists("C:\\Windows\\jarvis-test-do-not-create.txt")


# -- list / info ----------------------------------------------------------------------------

def test_list_puts_folders_first_and_hides_hidden_and_credential_entries(env, ctx):
    (env.docs / "b.txt").write_text("12345")
    (env.docs / "A.txt").write_text("")
    (env.docs / "zeta").mkdir()
    (env.docs / "alpha").mkdir()
    (env.docs / "desktop.ini").write_text("x")
    hide(env.docs / "desktop.ini")
    (env.docs / "server.pem").write_text("secret")
    (env.docs / ".env").write_text("secret")
    result = run(env, ctx, action="list", path="Documents")
    assert result.ok and result.untrusted
    names = [line.split(" | ")[0] for line in result.data["entries"]]
    assert names == ["alpha/", "zeta/", "A.txt", "b.txt"]
    assert result.data["total"] == 4
    assert result.message == "Documents has 4 items: 2 folders and 2 files."
    assert " | 5 bytes | " in result.data["entries"][3]


def test_list_caps_at_50_and_reports_the_total(env, ctx):
    for i in range(60):
        (env.docs / f"f{i:02d}.txt").write_text("x")
    result = run(env, ctx, action="list", path="Documents")
    assert result.data["total"] == 60 and len(result.data["entries"]) == 50
    assert "60 items" in result.message and "first 50" in result.message


def test_list_edge_cases(env, ctx):
    assert run(env, ctx, action="list", path="Pictures").message == "Pictures is empty."
    (env.docs / "a.txt").write_text("x")
    not_dir = run(env, ctx, action="list", path="Documents\\a.txt")
    assert not not_dir.ok and not_dir.error_type is ErrorType.INVALID_COMMAND
    missing = run(env, ctx, action="list", path="Documents\\nope")
    assert not missing.ok and missing.error_type is ErrorType.NOT_FOUND


def test_info_for_files_and_folders(env, ctx):
    (env.docs / "a.txt").write_text("x" * 2048)
    (env.docs / "folder").mkdir()
    (env.docs / "folder" / "one.txt").write_text("1")
    (env.docs / "folder" / "two.txt").write_text("2")
    file_info = run(env, ctx, action="info", path="Documents\\a.txt")
    assert file_info.ok and file_info.data["size"] == 2048 and file_info.data["type"] == ".txt file"
    assert "2.0 KB" in file_info.message and {"modified", "created", "path"} <= file_info.data.keys()
    folder_info = run(env, ctx, action="info", path="Documents\\folder")
    assert folder_info.data["type"] == "folder" and folder_info.data["items"] == 2
    assert "2 items" in folder_info.message
    assert run(env, ctx, action="info", path="Documents\\nope").error_type is ErrorType.NOT_FOUND


# -- read -----------------------------------------------------------------------------------

def test_read_plain_text_is_untrusted(env, ctx):
    (env.docs / "a.txt").write_bytes(b"hello world\nline two")
    result = run(env, ctx, action="read", path="Documents\\a.txt")
    assert result.ok and result.untrusted and result.data["content"] == "hello world\nline two"
    assert result.message == "Read a.txt (20 characters)." and result.data["truncated"] is False


@pytest.mark.parametrize("raw", [
    b"\xef\xbb\xbfcaf\xc3\xa9 bar",
    "café bar".encode("utf-16"),            # little-endian with BOM
    b"\xfe\xff" + "café bar".encode("utf-16-be"),
    "café bar".encode("utf-8"),
])
def test_read_handles_bom_encodings(env, ctx, raw):
    (env.docs / "enc.txt").write_bytes(raw)
    result = run(env, ctx, action="read", path="Documents\\enc.txt")
    assert result.ok and result.data["content"] == "café bar"


def test_read_replaces_undecodable_bytes(env, ctx):
    (env.docs / "bad.txt").write_bytes(b"ok \xff\xfe\xfd end")
    result = run(env, ctx, action="read", path="Documents\\bad.txt")
    assert result.ok and result.data["content"].startswith("ok ") and result.data["content"].endswith(" end")


def test_read_refuses_binary_files(env, ctx):
    (env.docs / "pic.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 50 + b"data")
    result = run(env, ctx, action="read", path="Documents\\pic.png")
    assert not result.ok and "binary file" in result.message and result.error_type is ErrorType.INVALID_COMMAND


def test_read_truncates_and_says_so(env, ctx):
    (env.docs / "long.txt").write_text("x" * 7000)
    result = run(env, ctx, action="read", path="Documents\\long.txt")
    assert result.ok and len(result.data["content"]) == 6000 and result.data["truncated"] is True
    assert result.message == "Read long.txt, showing the first 6000 of 7000 characters."


def test_read_of_a_huge_file_only_loads_a_prefix(env, ctx, monkeypatch):
    monkeypatch.setattr(files, "READ_BYTES_CAP", 10_000)
    (env.docs / "huge.txt").write_text("y" * 50_000)
    result = run(env, ctx, action="read", path="Documents\\huge.txt")
    assert result.ok and len(result.data["content"]) == 6000 and "first 6000 characters of a" in result.message


def test_read_edge_cases(env, ctx):
    (env.docs / "empty.txt").write_text("")
    assert run(env, ctx, action="read", path="Documents\\empty.txt").message == "empty.txt is empty."
    assert run(env, ctx, action="read", path="Documents\\nope.txt").error_type is ErrorType.NOT_FOUND
    folder = run(env, ctx, action="read", path="Documents")
    assert not folder.ok and "folder" in folder.message


# -- write / append / mkdir -----------------------------------------------------------------

def test_args_keep_whitespace_in_content_but_strip_paths():
    args = FilesArgs(action="write", path="  Documents\\a.txt  ", content="line\n", destination=" x ", pattern=" *.pdf ")
    assert args.content == "line\n" and args.path == "Documents\\a.txt"
    assert args.destination == "x" and args.pattern == "*.pdf"
    with pytest.raises(ValidationError):
        FilesArgs(action="write", path="a", content="x" * 100_001)
    with pytest.raises(ValidationError):
        FilesArgs(action="delete", path="a", surprise=True)
    with pytest.raises(ValidationError):
        FilesArgs(action="format", path="a")


def test_write_creates_missing_parent_folders(env, ctx):
    result = run(env, ctx, action="write", path="Desktop\\notes\\2026\\todo.txt", content="buy milk\n")
    assert result.ok and result.message == "Created todo.txt (9 characters)."
    assert (env.desktop / "notes" / "2026" / "todo.txt").read_bytes() == b"buy milk\n"


def test_write_overwrites_and_says_so(env, ctx):
    (env.docs / "a.txt").write_text("old old old")
    result = run(env, ctx, action="write", path="Documents\\a.txt", content="new")
    assert result.ok and result.message.startswith("Replaced the contents of a.txt")
    assert (env.docs / "a.txt").read_text() == "new"


def test_write_can_create_an_empty_file(env, ctx):
    assert run(env, ctx, action="write", path="Documents\\empty.txt", content="").ok
    assert (env.docs / "empty.txt").read_bytes() == b""


def test_write_without_content_or_onto_a_folder_fails(env, ctx):
    with pytest.raises(ToolError):
        run(env, ctx, action="write", path="Documents\\a.txt")
    (env.docs / "folder").mkdir()
    result = run(env, ctx, action="write", path="Documents\\folder", content="x")
    assert not result.ok and "folder" in result.message


def test_write_under_a_file_fails_cleanly(env, ctx):
    (env.docs / "a.txt").write_text("x")
    result = run(env, ctx, action="write", path="Documents\\a.txt\\child.txt", content="x")
    assert not result.ok and not NO_RETRY.search(result.message)


def test_batch_files_get_windows_line_endings(env, ctx):
    run(env, ctx, action="write", path="Documents\\go.bat", content="@echo off\necho hi\n")
    assert (env.docs / "go.bat").read_bytes() == b"@echo off\r\necho hi\r\n"
    run(env, ctx, action="write", path="Documents\\go.txt", content="a\nb\n")
    assert (env.docs / "go.txt").read_bytes() == b"a\nb\n"


def test_append_adds_to_the_end_and_creates_if_missing(env, ctx):
    (env.docs / "log.txt").write_text("one\n")
    result = run(env, ctx, action="append", path="Documents\\log.txt", content="two\n")
    assert result.ok and result.message == "Added 4 characters to log.txt."
    assert (env.docs / "log.txt").read_text() == "one\ntwo\n"
    assert run(env, ctx, action="append", path="Documents\\fresh.txt", content="x").data["created"] is True


def test_append_keeps_crlf_files_consistent_and_refuses_utf16(env, ctx):
    (env.docs / "crlf.txt").write_bytes(b"a\r\nb\r\n")
    run(env, ctx, action="append", path="Documents\\crlf.txt", content="c\nd\n")
    assert (env.docs / "crlf.txt").read_bytes() == b"a\r\nb\r\nc\r\nd\r\n"
    (env.docs / "wide.txt").write_bytes("hi".encode("utf-16"))
    result = run(env, ctx, action="append", path="Documents\\wide.txt", content="x")
    assert not result.ok and "UTF-8" in result.message


def test_mkdir(env, ctx):
    result = run(env, ctx, action="mkdir", path="Documents\\Projects\\Jarvis\\logs")
    assert result.ok and (env.docs / "Projects" / "Jarvis" / "logs").is_dir() and result.data["created"]
    again = run(env, ctx, action="mkdir", path="Documents\\Projects")
    assert again.ok and again.data["created"] is False and "already exists" in again.message
    (env.docs / "file.txt").write_text("x")
    assert not run(env, ctx, action="mkdir", path="Documents\\file.txt").ok


# -- copy / move ----------------------------------------------------------------------------

def test_copy_a_file(env, ctx):
    (env.docs / "a.txt").write_text("data")
    result = run(env, ctx, action="copy", path="Documents\\a.txt", destination="Desktop\\backup\\b.txt")
    assert result.ok and result.message == "Copied a.txt to backup as b.txt."
    assert (env.desktop / "backup" / "b.txt").read_text() == "data" and (env.docs / "a.txt").exists()


def test_copy_into_an_existing_folder_keeps_the_name(env, ctx):
    (env.docs / "a.txt").write_text("data")
    result = run(env, ctx, action="copy", path="Documents\\a.txt", destination="Desktop")
    assert result.ok and result.message == "Copied a.txt to Desktop."
    assert (env.desktop / "a.txt").read_text() == "data"


def test_copy_never_overwrites(env, ctx):
    (env.docs / "a.txt").write_text("new")
    (env.desktop / "a.txt").write_text("precious")
    result = run(env, ctx, action="copy", path="Documents\\a.txt", destination="Desktop")
    assert not result.ok and (env.desktop / "a.txt").read_text() == "precious"
    assert not NO_RETRY.search(result.message)


def test_copy_a_folder_leaves_credential_files_behind(env, ctx):
    project = env.docs / "proj"
    (project / "src").mkdir(parents=True)
    (project / "src" / "main.py").write_text("print()")
    (project / ".env").write_text("TOKEN=abc")
    (project / "cert.pem").write_text("KEY")
    result = run(env, ctx, action="copy", path="Documents\\proj", destination="Desktop\\proj-copy")
    assert result.ok and "2 protected files left out" in result.message
    assert (env.desktop / "proj-copy" / "src" / "main.py").exists()
    assert not (env.desktop / "proj-copy" / ".env").exists() and not (env.desktop / "proj-copy" / "cert.pem").exists()


def test_copy_failures(env, ctx):
    assert run(env, ctx, action="copy", path="Documents\\nope.txt", destination="Desktop").error_type is ErrorType.NOT_FOUND
    (env.docs / "folder").mkdir()
    inside = run(env, ctx, action="copy", path="Documents\\folder", destination="Documents\\folder\\sub")
    assert not inside.ok and "itself" in inside.message
    with pytest.raises(ToolError):
        run(env, ctx, action="copy", path="Documents\\folder")


def test_rename_is_a_move_within_the_folder(env, ctx):
    (env.docs / "old.txt").write_text("x")
    result = run(env, ctx, action="move", path="Documents\\old.txt", destination="Documents\\new.txt")
    assert result.ok and result.message == "Renamed old.txt to new.txt."
    assert not (env.docs / "old.txt").exists() and (env.docs / "new.txt").read_text() == "x"


def test_case_only_rename(env, ctx):
    (env.docs / "report.txt").write_text("x")
    result = run(env, ctx, action="move", path="Documents\\report.txt", destination="Documents\\Report.txt")
    assert result.ok and result.message == "Renamed report.txt to Report.txt."
    assert "Report.txt" in os.listdir(env.docs)


def test_move_into_a_folder_and_across_folders(env, ctx):
    (env.docs / "a.txt").write_text("x")
    result = run(env, ctx, action="move", path="Documents\\a.txt", destination="Desktop")
    assert result.ok and result.message == "Moved a.txt to Desktop."
    assert (env.desktop / "a.txt").exists() and not (env.docs / "a.txt").exists()
    (env.desktop / "b.txt").write_text("y")
    assert run(env, ctx, action="move", path="Desktop\\b.txt", destination="Documents\\new\\deep\\c.txt").ok
    assert (env.docs / "new" / "deep" / "c.txt").read_text() == "y"


def test_move_never_overwrites_and_never_nests_a_folder_in_itself(env, ctx):
    (env.docs / "a.txt").write_text("mine")
    (env.desktop / "a.txt").write_text("theirs")
    result = run(env, ctx, action="move", path="Documents\\a.txt", destination="Desktop")
    assert not result.ok and (env.desktop / "a.txt").read_text() == "theirs" and (env.docs / "a.txt").exists()
    (env.docs / "folder").mkdir()
    nested = run(env, ctx, action="move", path="Documents\\folder", destination="Documents\\folder\\sub")
    assert not nested.ok and "itself" in nested.message
    same = run(env, ctx, action="move", path="Documents\\a.txt", destination="Documents")
    assert not same.ok and "already there" in same.message


def test_move_missing_source(env, ctx):
    assert run(env, ctx, action="move", path="Documents\\nope", destination="Desktop").error_type is ErrorType.NOT_FOUND


# -- delete / open --------------------------------------------------------------------------

def test_delete_goes_to_the_recycle_bin_and_says_so(env, ctx):
    (env.docs / "old.txt").write_text("x")
    result = run(env, ctx, action="delete", path="Documents\\old.txt")
    assert result.ok and result.message == "Moved old.txt to the Recycle Bin." and result.data["recycled"] is True
    assert env.recycled == [env.docs / "old.txt"] and not (env.docs / "old.txt").exists()


def test_delete_a_folder_and_a_missing_path(env, ctx):
    (env.docs / "folder" / "sub").mkdir(parents=True)
    (env.docs / "folder" / "sub" / "x.txt").write_text("x")
    assert run(env, ctx, action="delete", path="Documents\\folder").ok and not (env.docs / "folder").exists()
    assert run(env, ctx, action="delete", path="Documents\\nope").error_type is ErrorType.NOT_FOUND


def test_delete_reports_a_file_that_is_still_there(env, ctx):
    (env.docs / "stuck.txt").write_text("x")
    tool = FilesTool(home=env.home, folders=env.folders, recycler=lambda path: None)
    result = tool.execute(FilesArgs(action="delete", path="Documents\\stuck.txt"), ctx)
    assert not result.ok and "still there" in result.message and not NO_RETRY.search(result.message)


def test_delete_on_a_drive_without_a_recycle_bin_is_honest(env, ctx, monkeypatch):
    monkeypatch.setattr(files, "has_recycle_bin", lambda path: False)
    (env.docs / "usb.txt").write_text("x")
    result = run(env, ctx, action="delete", path="Documents\\usb.txt")
    assert result.ok and result.data["recycled"] is False and "no Recycle Bin" in result.message
    assert "permanent" in env.tool.describe(FilesArgs(action="delete", path="Documents\\usb.txt"))


def test_open_uses_the_injected_opener(env, ctx):
    (env.docs / "a.txt").write_text("x")
    result = run(env, ctx, action="open", path="Documents\\a.txt")
    assert result.ok and env.opened == [str(env.docs / "a.txt")] and "Asked Windows to open" in result.message
    assert run(env, ctx, action="open", path="Documents").ok and env.opened[-1] == str(env.docs)
    assert run(env, ctx, action="open", path="Documents\\nope.txt").error_type is ErrorType.NOT_FOUND


def test_open_reports_an_opener_failure_without_inviting_a_retry(env, ctx):
    (env.docs / "a.xyz").write_text("x")

    def refuse(path):
        raise OSError(1155, "No application is associated with the specified file")

    tool = FilesTool(home=env.home, folders=env.folders, opener=refuse)
    result = tool.execute(FilesArgs(action="open", path="Documents\\a.xyz"), ctx)
    assert not result.ok and "associated" in result.message and not NO_RETRY.search(result.message)


@pytest.mark.desktop
def test_real_recycle_bin(tmp_path, ctx):
    victim = tmp_path / "jarvis-recycle-test.txt"
    victim.write_text("delete me")
    assert files.has_recycle_bin(victim)
    files.recycle(victim)
    assert not victim.exists()


# -- find -----------------------------------------------------------------------------------

def make_tree(env):
    root = env.docs
    for rel in ("a.pdf", "notes.txt", "sub/b.PDF", "sub/deep/c.pdf", "sub/readme.md", "My Report Final.docx",
                "node_modules/x.pdf", ".git/y.pdf", "__pycache__/z.pdf", ".venv/w.pdf", "AppData/v.pdf",
                "sub/node_modules/u.pdf", "secrets/id_rsa.pdf", "hid/h.pdf"):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x")
    (root / "keys").mkdir()
    (root / "keys" / "server.pem").write_text("x")
    (root / ".ssh").mkdir()
    (root / ".ssh" / "known.pdf").write_text("x")
    hide(root / "hid")
    return root


def found_names(result):
    return sorted(os.path.relpath(p, str(result.data["searched"])).replace("\\", "/") for p in result.data["matches"])


def test_find_by_glob_is_recursive_and_skips_noise(env, ctx):
    make_tree(env)
    result = run(env, ctx, action="find", path="Documents", pattern="*.pdf")
    assert result.ok and result.untrusted
    names = found_names(result)
    assert names == ["a.pdf", "sub/b.PDF", "sub/deep/c.pdf"]
    for skipped in ("node_modules", ".git", "__pycache__", ".venv", "AppData", "hid", ".ssh"):
        assert not any(skipped in name for name in names), skipped
    assert "secrets/id_rsa.pdf" not in names  # credential-looking names are silently dropped
    assert result.message.startswith(f"Found {len(names)} matches for *.pdf in Documents")


def test_find_by_name_substring_is_case_insensitive(env, ctx):
    make_tree(env)
    result = run(env, ctx, action="find", path="Documents", pattern="report")
    assert found_names(result) == ["My Report Final.docx"]
    none = run(env, ctx, action="find", path="Documents", pattern="*.xlsx")
    assert none.ok and none.data["matches"] == [] and "Nothing in Documents matches *.xlsx" in none.message


def test_find_orders_shallow_matches_first_and_caps_at_30(env, ctx):
    for i in range(40):
        (env.docs / f"f{i:02d}.txt").write_text("x")
    (env.docs / "sub").mkdir()
    (env.docs / "sub" / "deep.txt").write_text("x")
    result = run(env, ctx, action="find", path="Documents", pattern="*.txt")
    assert len(result.data["matches"]) == 30 and "There may be more" in result.message
    assert all("sub" not in m for m in result.data["matches"])


def test_find_stops_when_the_time_budget_runs_out(env, ctx, monkeypatch):
    (env.docs / "a.pdf").write_text("x")
    (env.docs / "sub").mkdir()
    (env.docs / "sub" / "b.pdf").write_text("x")
    ticks = iter(range(0, 1000, 5))
    monkeypatch.setattr(files, "_monotonic", lambda: next(ticks))  # 8 s budget: expires on the second folder
    result = run(env, ctx, action="find", path="Documents", pattern="*.pdf")
    assert result.ok and len(result.data["matches"]) == 1
    assert "ran out of time" in result.message and not NO_RETRY.search(result.message)


def test_find_with_no_time_at_all(env, ctx):
    tool = FilesTool(home=env.home, folders=env.folders, find_budget_s=-1)
    result = tool.execute(FilesArgs(action="find", path="Documents", pattern="*"), ctx)
    assert result.ok and result.data["matches"] == [] and "didn't cover everything" in result.message


def test_find_honours_cancellation(env, ctx):
    make_tree(env)
    ctx.cancel.cancel("stop")
    with pytest.raises(TaskCancelled):
        run(env, ctx, action="find", path="Documents", pattern="*.pdf")


def test_find_input_errors(env, ctx):
    (env.docs / "a.txt").write_text("x")
    with pytest.raises(ToolError):
        run(env, ctx, action="find", path="Documents")
    assert not run(env, ctx, action="find", path="Documents\\a.txt", pattern="a").ok
    assert run(env, ctx, action="find", path="Documents\\nope", pattern="a").error_type is ErrorType.NOT_FOUND
    assert risk(env, action="find", path=".ssh", pattern="*") is R.RESTRICTED


def test_find_does_not_follow_symlinked_folders(env, ctx):
    outside = env.home / "outside"
    outside.mkdir()
    (outside / "leak.pdf").write_text("x")
    link_folder(env.docs / "link", outside)
    result = run(env, ctx, action="find", path="Documents", pattern="*.pdf")
    assert result.data["matches"] == []


# -- describe, failures and the token budget ----------------------------------------------

def test_describe_for_confirmation_prompts(populated):
    tool, docs = populated.tool, populated.docs

    def d(**kw):
        return tool.describe(FilesArgs(**kw))

    assert d(action="delete", path="Documents\\existing.txt") == f"delete {docs / 'existing.txt'} (it goes to the Recycle Bin)"
    assert d(action="write", path="Documents\\existing.txt", content="x") == f"overwrite {docs / 'existing.txt'}"
    assert d(action="write", path="Documents\\new.txt", content="x") == f"create {docs / 'new.txt'}"
    assert d(action="append", path="Documents\\existing.txt", content="x") == f"add text to the end of {docs / 'existing.txt'}"
    assert d(action="move", path="Documents\\existing.txt", destination="Documents\\renamed.txt") == \
        f"rename {docs / 'existing.txt'} to renamed.txt"
    assert d(action="move", path="Documents\\existing.txt", destination="Desktop") == \
        f"move {docs / 'existing.txt'} to {populated.desktop / 'existing.txt'}"
    assert d(action="copy", path="Documents\\existing.txt", destination="Desktop") == \
        f"copy {docs / 'existing.txt'} to {populated.desktop / 'existing.txt'}"
    assert d(action="open", path="Documents\\setup.exe") == f"run {docs / 'setup.exe'}"
    assert d(action="open", path="Documents\\existing.txt") == f"open {docs / 'existing.txt'}"
    assert d(action="mkdir", path="Documents\\x") == f"create the folder {docs / 'x'}"


def test_invalid_arguments_still_describe_and_assess(env):
    args = FilesArgs(action="copy", path="Documents\\a.txt")  # no destination
    assert env.tool.assess_risk(args) is R.LOW and "copy" in env.tool.describe(args)
    bad = FilesArgs(action="delete", path="a*b")
    assert env.tool.assess_risk(bad) is R.DESTRUCTIVE


def test_failure_messages_never_invite_a_retry(env, ctx):
    (env.docs / "a.txt").write_text("x")
    (env.docs / "pic.png").write_bytes(b"\x00\x01")
    (env.docs / "folder").mkdir()
    calls = [
        dict(action="read", path="Documents\\nope"), dict(action="read", path="Documents\\pic.png"),
        dict(action="read", path="Documents"), dict(action="list", path="Documents\\a.txt"),
        dict(action="info", path="Documents\\nope"), dict(action="delete", path="Documents\\nope"),
        dict(action="copy", path="Documents\\a.txt", destination="Documents\\folder\\.."),
        dict(action="move", path="Documents\\nope", destination="Desktop"), dict(action="open", path="Documents\\nope"),
        dict(action="read", path="C:\\Users\\x\\.ssh\\id_rsa"), dict(action="write", path="C:\\Windows\\a", content="x"),
        dict(action="delete", path="C:\\"), dict(action="mkdir", path="Documents\\a.txt"),
        dict(action="write", path="Documents\\folder", content="x"), dict(action="find", path="Documents\\a.txt", pattern="a"),
    ]
    for kwargs in calls:
        result = run(env, ctx, **kwargs)
        assert not result.ok, kwargs
        assert not NO_RETRY.search(result.message), result.message
        assert len(result.message) < 160


def test_messages_are_short_plain_sentences(env, ctx):
    (env.docs / "a.txt").write_text("hello")
    for kwargs in (dict(action="read", path="Documents\\a.txt"), dict(action="list", path="Documents"),
                   dict(action="info", path="Documents\\a.txt"), dict(action="mkdir", path="Documents\\n"),
                   dict(action="copy", path="Documents\\a.txt", destination="Desktop"),
                   dict(action="delete", path="Documents\\a.txt")):
        message = run(env, ctx, **kwargs).message
        assert len(message) < 120 and "\n" not in message and str(env.home) not in message


def test_schema_and_description_fit_the_token_budget():
    spec = FilesTool.spec()
    size = len(json.dumps(spec.input_schema)) + len(spec.description)
    assert len(spec.description) < 200 and size < 900, size
    props = spec.input_schema["properties"]
    assert all(len(p.get("description", "")) < 80 for p in props.values())
    assert props["action"]["enum"] == ["list", "read", "write", "append", "find", "info", "mkdir", "copy", "move",
                                       "delete", "open"]
    assert FilesTool.name == "files" and FilesTool.timeout_s == 60
