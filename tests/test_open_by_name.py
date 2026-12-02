"""Opening things the way people ask for them: "open the Projects folder", "open my resume", "open the
Projects folder in VS Code". From real use: Jarvis asked for the full path or gave up.
Everything happens in tmp_path with a fake opener and launcher: nothing is opened on the desktop."""

from __future__ import annotations

import os
import time

import pytest

from app.errors import ErrorType
from app.security.risk import RiskLevel
from app.tools.applications import AppTarget
from app.tools.files import FilesArgs, FilesTool
from tests.test_files import ctx, env  # noqa: F401  (fixtures)


class FakeResolver:
    def __init__(self, **apps):
        self.apps = {k.lower(): v for k, v in apps.items()}

    def resolve(self, name):
        return self.apps.get(name.lower())


VSCODE = AppTarget("VS Code", r"C:\Apps\VS Code\Code.exe", "exe", ("Code.exe",))
POWERSHELL = AppTarget("PowerShell", r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe", "exe",
                       ("powershell.exe",))
REGEDIT = AppTarget("Registry Editor", "regedit.exe", "exe", ("regedit.exe",), risk=RiskLevel.SENSITIVE)
CAMERA = AppTarget("Camera", "shell:AppsFolder\\Microsoft.WindowsCamera_8wekyb3d8bbwe!App", "uri")


@pytest.fixture
def tool(env):
    launched: list[tuple[str, str, str]] = []
    tool = FilesTool(home=env.home, folders=env.folders, opener=env.opened.append, recycler=lambda p: None,
                     resolver=FakeResolver(**{"vs code": VSCODE, "powershell": POWERSHELL,
                                              "registry editor": REGEDIT, "camera": CAMERA}),
                     launcher=lambda program, arg, cwd: launched.append((program, arg, cwd)))
    tool.launched = launched
    return tool


def run(tool, ctx, **kwargs):
    return tool.execute(FilesArgs(action="open", **kwargs), ctx)


def touch(path, age_s=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x") if path.suffix else path.mkdir(exist_ok=True)
    stamp = time.time() - age_s
    os.utime(path, (stamp, stamp))
    return path


def test_a_folder_by_name(env, tool, ctx):
    projects = env.docs / "Projects"
    projects.mkdir()
    result = run(tool, ctx, path="Projects folder")
    assert result.ok and env.opened == [str(projects)]
    assert result.message == "Asked Windows to open Documents\\Projects."


def test_the_and_my_and_case_dont_matter(env, tool, ctx):
    (env.docs / "Projects").mkdir()
    assert run(tool, ctx, path="the projects").ok and run(tool, ctx, path="my PROJECTS").ok
    assert len(env.opened) == 2


def test_a_file_by_a_word_in_its_name_newest_first(env, tool, ctx):
    old = touch(env.docs / "Asha Resume 2024.pdf", age_s=86400 * 300)
    new = touch(env.desktop / "Asha Resume final.pdf", age_s=60)
    result = run(tool, ctx, path="resume")
    assert result.ok and env.opened == [str(new)]
    assert "There's also" in result.message and str(old) in result.data["also"]


def test_an_exact_name_beats_a_partial_one(env, tool, ctx):
    touch(env.docs / "notes for projects.txt")
    exact = env.docs / "work" / "projects"
    exact.mkdir(parents=True)
    assert run(tool, ctx, path="projects").ok and env.opened == [str(exact)]


def test_folder_and_file_words_pick_the_kind(env, tool, ctx):
    touch(env.docs / "Budget.xlsx")
    folder = env.desktop / "Budget"
    folder.mkdir()
    assert run(tool, ctx, path="budget folder").ok and env.opened[-1] == str(folder)
    assert run(tool, ctx, path="budget file").ok and env.opened[-1] == str(env.docs / "Budget.xlsx")


def test_shallow_beats_deep(env, tool, ctx):
    deep = env.docs / "a" / "b" / "Reports"
    deep.mkdir(parents=True)
    shallow = env.desktop / "Reports"
    shallow.mkdir()
    assert run(tool, ctx, path="Reports").ok and env.opened == [str(shallow)]


def test_hidden_skipped_and_credential_folders_are_never_found(env, tool, ctx):
    (env.home / "node_modules" / "Projects").mkdir(parents=True)
    (env.home / ".ssh" / "Projects").mkdir(parents=True)
    result = run(tool, ctx, path="Projects")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND and env.opened == []
    assert "Desktop, Documents, Downloads or home" in result.message


def test_a_program_found_by_name_still_asks_first(env, tool, ctx):
    touch(env.folders["downloads"] / "setup.exe")
    assert tool.assess_risk(FilesArgs(action="open", path="setup")) is RiskLevel.SENSITIVE
    touch(env.docs / "Holiday.pdf")
    assert tool.assess_risk(FilesArgs(action="open", path="holiday")) is RiskLevel.LOW


def test_a_path_is_still_a_path(env, tool, ctx):
    result = run(tool, ctx, path="Documents\\Projects")  # a path that doesn't exist: no search
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND and "couldn't find Projects" in result.message


def test_the_search_is_remembered_briefly(env, tool, ctx, monkeypatch):
    (env.docs / "Projects").mkdir()
    calls = []
    real = tool._search_name
    monkeypatch.setattr(tool, "_search_name", lambda q: calls.append(q) or real(q))
    tool.assess_risk(FilesArgs(action="open", path="Projects"))
    tool.describe(FilesArgs(action="open", path="Projects"))
    run(tool, ctx, path="Projects")
    assert calls == ["projects"]


# --- open in a chosen app ---------------------------------------------------------------------------

def test_open_a_folder_in_vs_code(env, tool, ctx):
    projects = env.docs / "Projects"
    projects.mkdir()
    result = run(tool, ctx, path="Projects folder", app="VS Code")
    assert result.ok and result.message == "Asked VS Code to open Documents\\Projects."
    assert tool.launched == [(VSCODE.launch, str(projects), str(projects))] and env.opened == []


def test_open_a_file_in_an_app_runs_in_its_folder(env, tool, ctx):
    report = touch(env.docs / "report.txt")
    assert run(tool, ctx, path="Documents\\report.txt", app="vs code").ok
    assert tool.launched == [(VSCODE.launch, str(report), str(env.docs))]


@pytest.mark.parametrize("app, words", [
    ("PowerShell", "would run them"),          # a shell runs a script instead of showing it
    ("Registry Editor", "would run them"),     # regedit imports a .reg file
    ("Camera", "can't be handed a file"),      # a Store app takes no file
    ("Paint Pro 9", "couldn't find an app"),
])
def test_apps_that_cant_or_mustnt_open_files(env, tool, ctx, app, words):
    touch(env.docs / "script.txt")
    result = run(tool, ctx, path="Documents\\script.txt", app=app)
    assert not result.ok and words in result.message and tool.launched == [] and env.opened == []
