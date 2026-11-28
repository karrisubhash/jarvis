"""Opt-in live checks (pytest -m desktop) of the screen tool's type / select / toggle / wait / look on a real
Chromium page. Desktop-safety rule: the test opens its OWN new Chrome window showing a page it wrote (unique
title), the tools can see only that window, and its identity is checked before every action. The window is
closed at the end (WM_CLOSE to that window only). Skipped unless Chrome is already running, so no session
restore can open the user's tabs. `look` sends a screenshot of that test window (and nothing else) to the free
vision service, and is skipped when no vision key is set."""

from __future__ import annotations

import subprocess
import time
import uuid
from urllib.parse import quote

import pytest

from app.tools import windows as win
from app.tools.applications import AppResolver
from app.tools.desktop import ScreenArgs, ScreenTool, WindowFinder
from tests.test_desktop_tools import OnlyWindow, _chrome_exe, _ctx, _Probe, _wait_for_new_window

PAGE = (
    "<title>JarvisFormTest {token}</title><h1>Order form</h1>"
    "<label>City <input id=city aria-label='City' oninput='upd()'></label>"
    "<label>Size <select id=size aria-label='Size' onchange='upd()'>"
    "<option>Small</option><option>Medium</option><option>Large</option></select></label>"
    "<label><input id=sub type=checkbox aria-label='Subscribe' onchange='upd()'> Subscribe</label>"
    "<textarea id=notes aria-label='Notes' rows=5 cols=60>Existing note. </textarea>"
    "<p id=out>Summary: none</p>"
    "<p style='font-size:40px'>The secret word is PINEAPPLE</p>"
    "<button onclick=\"setTimeout(function(){{var b=document.createElement('button');"
    "b.textContent='Late button';document.body.appendChild(b)}},1500)\">Make later</button>"
    "<script>function upd(){{document.getElementById('out').textContent='Summary: '+"
    "document.getElementById('city').value+' / '+document.getElementById('size').value+' / '+"
    "(document.getElementById('sub').checked?'subscribed':'not subscribed')}}</script>"
)


@pytest.mark.desktop
def test_live_form_type_select_toggle_wait_and_look():
    exe = _chrome_exe()
    if not exe or not win.pids_by_name(["chrome.exe"]):
        pytest.skip("Chrome isn't installed or isn't running")
    token = uuid.uuid4().hex[:8]
    before = {w.hwnd for w in win.app_windows()}
    subprocess.Popen([exe, "--new-window", "data:text/html," + quote(PAGE.format(token=token))])
    created = _wait_for_new_window(before, lambda w: token in w.title and w.process_name.lower() == "chrome.exe")
    if created is None:
        pytest.skip("Chrome didn't open the test page window")
    probe = _Probe(created.hwnd, token, {"chrome.exe"})
    finder = WindowFinder(AppResolver({}, start_menu_dirs=[], use_system_lookup=False, installed_apps=lambda: []),
                          OnlyWindow(created.hwnd))
    vision = None
    from app.config.settings import Settings
    from app.vision import Vision

    candidate = Vision.from_settings(Settings())
    if candidate.available():
        vision = candidate
    screen = ScreenTool(finder=finder, vision=vision)
    ctx = _ctx(60)

    def act(**args):
        probe.check()
        result = screen.execute(ScreenArgs(application=token, **args), ctx)
        print(args.get("action"), "->", result.ok, result.message, result.data.get("method", ""))
        return result

    def summary() -> str:
        listing = act(action="read").data.get("screen", "")
        return next((line for line in listing.split("\n") if "Summary:" in line), listing)

    try:
        time.sleep(2.0)
        for _ in range(5):  # Chromium builds its accessibility tree after the first request
            if "Order form" in act(action="read").data.get("screen", ""):
                break
            time.sleep(1.0)

        typed = act(action="type", target="City", text="Pune")
        assert typed.ok, typed.message
        time.sleep(0.5)
        assert "Pune" in summary()

        chosen = act(action="select", target="Size", text="Large")
        assert chosen.ok, chosen.message
        time.sleep(0.5)
        assert "Large" in summary()

        ticked = act(action="toggle", target="Subscribe", text="on")
        assert ticked.ok and ticked.data.get("state") == "on", ticked.message
        time.sleep(0.5)
        assert "/ subscribed" in summary()
        again = act(action="toggle", target="Subscribe", text="on")
        assert again.ok and "already on" in again.message

        # Long text into a field that already has text: never replaced; pasted at the caret in one go.
        from app.tools.desktop import Win32Clipboard, clipboard_holds_other

        clipboard = Win32Clipboard()
        if clipboard_holds_other(clipboard):
            print("paste skipped: the clipboard holds a picture or files")
        else:
            before_clip = clipboard.get_text()
            long_text = "Jarvis paste check " + token + ". " + "lorem ipsum " * 15
            pasted = act(action="type", target="Notes", text=long_text)
            assert pasted.ok and pasted.data["method"] == "pasted", pasted.message
            assert pasted.data["verified"] is True, pasted.message
            assert clipboard.get_text() == before_clip   # the user's clipboard text is back

        assert act(action="click", target="Make later").ok
        waited = act(action="wait", target="Late button")
        assert waited.ok, waited.message

        if vision is None:
            print("look skipped: no Gemini or OpenRouter key")
        else:
            seen = act(action="look", text="What is the secret word written on this page? Answer with the word.")
            assert seen.ok and "pineapple" in seen.message.lower(), seen.message
    finally:
        probe.close()
