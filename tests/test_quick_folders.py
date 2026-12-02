"""Quick commands for folders and websites (no model call): from real requests that failed."""

import pytest

from app.agent.quick import QuickCommands
from app.config.settings import AppEntry
from app.tools.applications import AppResolver

TOOLS = {"open_application", "close_application", "files", "browser", "open_website", "system_info", "system_control"}


@pytest.fixture
def quick():
    catalog = {"chrome": AppEntry(aliases=["google chrome"], processes=["chrome.exe"])}
    resolver = AppResolver(catalog, start_menu_dirs=[], use_system_lookup=False)
    return QuickCommands(resolver, TOOLS)


@pytest.mark.parametrize("said, args", [
    ("Open the Projects folder.", {"action": "open", "path": "projects folder"}),
    ("Go to my Reports folder", {"action": "open", "path": "reports folder"}),
    ("Open Documents folder", {"action": "open", "path": "documents"}),
    ("Open my Projects folder in VS Code", {"action": "open", "path": "projects folder", "app": "VS Code"}),
    ("Open the Jarvis project in VS Code", {"action": "open", "path": "jarvis", "app": "VS Code"}),
    ("Open the Projects folder in File Explorer", {"action": "open", "path": "projects folder"}),
])
def test_folders(quick, said, args):
    call = quick.match(said)
    assert call is not None and call.name == "files" and call.arguments == args


@pytest.mark.parametrize("said, site", [("close the YouTube", "youtube"), ("Close Gmail.", "gmail"),
                                        ("close YouTube tab", "youtube"), ("Close the Instagram page", "instagram")])
def test_closing_a_website_closes_its_tab(quick, said, site):
    call = quick.match(said)
    assert call is not None and call.name == "browser" and call.arguments == {"action": "close_tab", "target": site}


def test_an_installed_app_is_still_closed_as_an_app(quick):
    call = quick.match("Close Chrome")
    assert call.name == "close_application"


@pytest.mark.parametrize("said", ["Open that folder in VS Code", "Open File Explorer and go to Projects folder"])
def test_references_and_several_steps_go_to_the_model(quick, said):
    assert quick.match(said) is None
