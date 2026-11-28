"""Quick commands for the v0.6 features: the computer (pc), browser tabs, chance, currency, the world clock,
seeing the screen and running routines. No model, no real tools."""

from __future__ import annotations

import pytest

from app.agent.quick import QuickCommands
from app.config.settings import AppEntry
from app.tools.applications import AppResolver

TOOLS = {"open_application", "close_application", "is_application_running", "system_info", "system_control",
         "open_settings", "open_website", "type_text", "press_keys", "pc", "browser", "chance", "calculate",
         "screen", "routine", "reminder", "lists", "news", "briefing", "voice", "weather", "play_media"}


def routines(phrase: str) -> str | None:
    return {"work mode": "work mode", "run work mode": "work mode", "start my morning routine": "morning"}.get(phrase)


@pytest.fixture(scope="module")
def quick():
    catalog = {
        "notepad": AppEntry(processes=["notepad.exe"]),
        "chrome": AppEntry(aliases=["google chrome"], processes=["chrome.exe"]),
        "spotify": AppEntry(processes=["Spotify.exe"]),
    }
    resolver = AppResolver(catalog, start_menu_dirs=[], use_system_lookup=False, installed_apps=lambda: [])
    return QuickCommands(resolver, TOOLS, routines=routines)


def call(quick, text):
    found = quick.match(text)
    return (found.name, found.arguments) if found else (None, None)


@pytest.mark.parametrize("text,tool,args", [
    # the computer
    ("Shut down the computer.", "pc", {"action": "shutdown"}),
    ("shut down my laptop in 10 minutes", "pc", {"action": "shutdown", "delay_s": 600}),
    ("restart the PC", "pc", {"action": "restart"}),
    ("shut down the computer in 3 hours", None, None),       # beyond the tool's hour: the model explains
    ("put the computer to sleep", "pc", {"action": "sleep"}),
    ("sign me out", "pc", {"action": "sign_out"}),
    ("cancel the shutdown", "pc", {"action": "cancel_shutdown"}),
    ("Take a screenshot.", "pc", {"action": "screenshot"}),
    ("take a screenshot of this window and open it", "pc", {"action": "screenshot", "target": "window", "open": True}),
    ("Turn on dark mode", "pc", {"action": "dark_mode"}),
    ("switch to light mode", "pc", {"action": "light_mode"}),
    ("turn off dark mode", "pc", {"action": "light_mode"}),
    ("empty the recycle bin", "pc", {"action": "empty_recycle_bin"}),
    ("Turn off Wi-Fi.", "pc", {"action": "wifi", "state": "off"}),
    ("turn bluetooth on", "pc", {"action": "bluetooth", "state": "on"}),
    ("wifi on", "pc", {"action": "wifi", "state": "on"}),
    ("enable bluetooth", "pc", {"action": "bluetooth", "state": "on"}),
    ("is bluetooth on", "pc", {"action": "bluetooth", "state": "status"}),
    ("what's my IP address", "pc", {"action": "network"}),
    ("what wifi am I connected to", "pc", {"action": "network"}),
    ("why is my laptop so slow", "pc", {"action": "top_processes"}),
    ("what's slowing down my computer", "pc", {"action": "top_processes"}),
    ("force quit Spotify", "pc", {"action": "force_quit", "application": "spotify"}),
    ("kill time", None, None),                               # not an app
    ("shut down Chrome", "close_application", {"application": "chrome"}),  # an app, not the computer
    # browser
    ("new tab", "browser", {"action": "new_tab"}),
    ("open youtube.com in a new tab", "browser", {"action": "new_tab", "text": "youtube.com"}),
    ("close this tab", "browser", {"action": "close_tab"}),
    ("close the YouTube tab", "browser", {"action": "close_tab", "target": "youtube"}),
    ("switch to the Gmail tab", "browser", {"action": "switch", "target": "gmail"}),
    ("go back", "browser", {"action": "back"}),
    ("go back a song", "system_control", {"action": "previous_track"}),
    ("refresh the page", "browser", {"action": "reload"}),
    ("read this page", "browser", {"action": "read_page"}),
    ("what is this page about", "browser", {"action": "read_page"}),
    ("what tab am I on", "browser", {"action": "current"}),
    ("what tabs are open", "browser", {"action": "tabs"}),
    ("find pricing on this page", "browser", {"action": "find", "text": "pricing"}),
    ("zoom in", "browser", {"action": "zoom_in"}),
    ("bookmark this page", "browser", {"action": "bookmark"}),
    ("reopen the closed tab", "browser", {"action": "reopen_tab"}),
    ("open an incognito window", "browser", {"action": "private"}),
    ("show my downloads", "browser", {"action": "downloads"}),
    # chance
    ("flip a coin", "chance", {"action": "coin"}),
    ("heads or tails?", "chance", {"action": "coin"}),
    ("roll a dice", "chance", {"action": "dice", "count": 1}),
    ("roll two dice", "chance", {"action": "dice", "count": 2}),
    ("pick a random number between 1 and 50", "chance", {"action": "number", "low": 1, "high": 50}),
    # money and time
    ("convert 100 dollars to rupees", "calculate", {"value": 100.0, "from_unit": "dollars", "to_unit": "rupees"}),
    ("how much is 50 euros in INR", "calculate", {"value": 50.0, "from_unit": "euros", "to_unit": "inr"}),
    ("what's the dollar to rupee rate", "calculate", {"value": 1.0, "from_unit": "dollar", "to_unit": "rupee"}),
    ("10 pounds to kg", "calculate", {"value": 10.0, "from_unit": "pounds", "to_unit": "kg"}),
    ("what time is it in London", "system_info", {"category": "time", "place": "London"}),
    ("what's the time in new york", "system_info", {"category": "time", "place": "New York"}),
    ("what time is it in Narnia", None, None),
    # seeing the screen
    ("What's on my screen?", "screen", {"action": "look", "text": "What is on the screen? Say it briefly."}),
    # routines
    ("Work mode.", "routine", {"action": "run", "name": "work mode"}),
    ("Jarvis, run work mode", "routine", {"action": "run", "name": "work mode"}),
    ("start my morning routine", "routine", {"action": "run", "name": "morning"}),
    ("open notepad", "open_application", {"application": "notepad"}),   # ordinary commands are unchanged
])
def test_v06_quick_commands(quick, text, tool, args):
    assert call(quick, text) == (tool, args)


def test_tools_that_are_missing_are_never_called():
    resolver = AppResolver({}, start_menu_dirs=[], use_system_lookup=False, installed_apps=lambda: [])
    bare = QuickCommands(resolver, {"system_info"}, routines=routines)
    for text in ("take a screenshot", "new tab", "flip a coin", "work mode", "what's on my screen"):
        assert bare.match(text) is None
