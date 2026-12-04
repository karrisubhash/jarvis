"""The browser tool (app/tools/browser.py), with stand-ins for UI Automation, the window manager, the keyboard
tools and the network: nothing here touches a real window, the data folder or the internet.

The fake Chrome tree has the shape Chrome really exposes (read live with UI Automation): background tabs' pages
hang off the window root, the visible page sits inside the browser view, the address bar is an edit called
"Address and search bar" inside the toolbar, and tab items carry "- Memory usage - N MB" in their names. The
fake Firefox tree follows Firefox's layout (tab list in the tab toolbar, "Search with Google or enter address"
in the navigation toolbar, a find bar that says "3 of 5 matches")."""

from __future__ import annotations

import json
import re
import socket
from dataclasses import dataclass

import pytest

from app.agent.cancellation import CancelToken
from app.errors import ErrorType
from app.security.risk import RiskLevel
from app.tools import browser as br
from app.tools import windows as win
from app.tools.base import ToolContext, ToolResult
from app.tools.browser import (
    BrowserTool, PageFetcher, Tab, clean_title, find_matches, match_tab, page_text, page_url, parse_view, same_page,
    typed_address, wanted_kind, window_page_title, zoom_level,
)
from app.tools.desktop import DesktopOps, UiNode, Walk
from app.tools.keyboard import parse_keys
from app.tools.web import FetchError

WINDOW, PANE, TOOLBAR, GROUP, BUTTON, EDIT, COMBO, DOC, TEXT, TAB_LIST, TAB, LINK = (
    50032, 50033, 50021, 50026, 50000, 50004, 50003, 50030, 50020, 50018, 50019, 50005)


def ctx(timeout_s: float = 30) -> ToolContext:
    return ToolContext(cancel=CancelToken(), timeout_s=timeout_s)


# ---------------------------------------------------------------------------------------------------------
# A browser whose UI Automation tree is rebuilt from its state on every read
# ---------------------------------------------------------------------------------------------------------

@dataclass(eq=False)
class Page:
    title: str
    url: str
    text: str = "Some words on the page."
    audio: bool = False


class El:
    """Stands in for a live UIA element."""

    def __init__(self, browser=None, tab=None, value=None, text=None):
        self.browser, self.tab, self.value, self.text = browser, tab, value, text


class FakeBrowser:
    def __init__(self, hwnd, kind="chrome", pages=(), active=0):
        self.hwnd, self.kind = hwnd, kind
        self.tabs = [Page(*p) if isinstance(p, tuple) else p for p in pages]
        self.active = self.tabs[active] if self.tabs else None
        self.editing: str | None = None     # text in the address bar while it is being edited
        self.find: str | None = None        # text in the find bar once it's open
        self.zoom = 100
        self.selectable = True              # whether tab items take SelectionItem.Select
        self.text_pattern = True
        self.open = True
        self.blocks_close = False           # a page that asks "Leave site?"

    # -- what Windows shows
    @property
    def process(self):
        return {"chrome": "chrome.exe", "edge": "msedge.exe", "brave": "brave.exe", "firefox": "firefox.exe"}[self.kind]

    @property
    def title(self):
        page = self.active.title if self.active else ""
        return f"{page} — Mozilla Firefox" if self.kind == "firefox" else f"{page} - Google Chrome"

    def info(self):
        cls = "MozillaWindowClass" if self.kind == "firefox" else "Chrome_WidgetWin_1"
        return win.WindowInfo(self.hwnd, self.hwnd * 10, self.title, cls, self.process)

    # -- the tree
    def bar_value(self):
        if self.editing is not None:
            return self.editing
        url = self.active.url if self.active else ""
        return re.sub(r"^https://(www\.)?", "", url)

    def nodes(self):
        return firefox_tree(self) if self.kind == "firefox" else chrome_tree(self)

    # -- what keys do
    def press(self, keys):
        if keys in ("ctrl+=", "ctrl+-"):
            self.zoom += 10 if keys == "ctrl+=" else -10
        elif keys == "ctrl+t":
            page = Page("New Tab", "chrome://newtab/", "")
            self.tabs.append(page)
            self.active, self.editing = page, ""
        elif keys == "ctrl+w":
            if self.blocks_close:
                return
            index = self.tabs.index(self.active)
            self.tabs.remove(self.active)
            if not self.tabs:
                self.open, self.active = False, None
            else:
                self.active = self.tabs[min(index, len(self.tabs) - 1)]
        elif re.fullmatch(r"ctrl\+[1-8]", keys):
            index = int(keys[-1]) - 1
            if index < len(self.tabs):
                self.active = self.tabs[index]
        elif keys == "ctrl+f":
            self.find = ""
        elif keys == "enter" and self.editing:
            typed = self.editing
            self.editing = None
            if typed.startswith("? "):
                self.active.title, self.active.url = f"{typed[2:]} - Google Search", "https://www.google.com/search"
            else:
                self.active.title, self.active.url = typed, typed

    def type(self, text):
        if self.find is not None:
            self.find = text
        elif self.editing is not None:
            self.editing += text


def _node(nodes, ct, name, depth, rect=(0, 0, 10, 10), element=None, **kw):
    nodes.append(UiNode(control_type=ct, name=name, depth=depth, rect=rect, element=element, **kw))


def _page_content(b, nodes, depth):
    """A page with a heading, a paragraph in two text runs, a link and its own tab widget."""
    if not b.active or not b.active.text:
        return
    _node(nodes, GROUP, "", depth, (0, 140, 1900, 300))
    _node(nodes, TEXT, b.active.title, depth + 1, (0, 140, 900, 180))
    _node(nodes, GROUP, "", depth, (0, 200, 1900, 300))
    first, _, second = b.active.text.partition(" ")
    _node(nodes, TEXT, first, depth + 1)
    _node(nodes, TEXT, second, depth + 1)
    _node(nodes, TAB_LIST, "", depth, (0, 400, 600, 440))
    _node(nodes, TAB, "Overview", depth + 1, (0, 400, 100, 440), El())   # a page's own tabs: never the browser's
    _node(nodes, EDIT, "Search", depth, (0, 500, 300, 530), El(value=""))  # a page's own search box


def chrome_tree(b):
    nodes: list[UiNode] = []
    title = b.title
    _node(nodes, WINDOW, title, 0, (-11, -11, 1931, 1019))
    for page in b.tabs:   # every background tab's page hangs off the root, with a stale rectangle
        if page is not b.active:
            _node(nodes, DOC, page.title, 1, (0, 0, 1920, 878), El(value=page.url, text=page.text), focused=True)
    _node(nodes, PANE, "", 1, (0, 0, 1920, 1008))                       # Intermediate D3D Window
    _node(nodes, PANE, title, 1, (0, 0, 1920, 1008))                    # BrowserRootView
    _node(nodes, PANE, "", 2, (0, 0, 1920, 1008))                       # NonClientView
    _node(nodes, PANE, "", 3, (0, 0, 1920, 1008))                       # BrowserFrameViewWin
    _node(nodes, PANE, "", 4, (1715, 0, 1921, 60))
    for name in ("Minimize", "Restore", "Close"):
        _node(nodes, BUTTON, name, 5)
    _node(nodes, PANE, "", 4, (0, 0, 1920, 1008))                       # BrowserView
    _node(nodes, PANE, "", 5, (0, 60, 1920, 129))                       # TopContainerView
    _node(nodes, TOOLBAR, "", 6, (0, 60, 1920, 129))
    for name in ("Back", "Forward", "Reload"):
        _node(nodes, BUTTON, name, 7)
    _node(nodes, GROUP, "", 7, (182, 69, 1605, 120))                    # LocationBarView
    _node(nodes, DOC, "View site information", 8, (189, 77, 225, 114))  # Chrome really reports the icon as a document
    _node(nodes, EDIT, "Address and search bar", 8, (237, 77, 1490, 114), El(value=b.bar_value()),
          focused=b.editing is not None)
    _node(nodes, PANE, "", 8, (1502, 77, 1587, 114))
    if b.zoom != 100:
        _node(nodes, BUTTON, f"Zoom: {b.zoom}%", 9)
    _node(nodes, BUTTON, "Bookmark this tab", 9)
    _node(nodes, BUTTON, "Chrome", 7)
    _node(nodes, PANE, "", 5, (0, 129, 1920, 1008))                     # MultiContentsView
    _node(nodes, PANE, "", 6, (0, 131, 1920, 1009))
    _node(nodes, PANE, "", 7, (0, 0, 0, 0))
    if b.active is not None:
        text = b.active.text if b.text_pattern else None
        _node(nodes, DOC, b.active.title, 7, (0, 131, 1920, 1009), El(value=b.active.url, text=text), focused=True)
        _page_content(b, nodes, 8)
    if b.find is not None:
        _node(nodes, PANE, "", 5, (1200, 130, 1900, 190))
        _node(nodes, EDIT, "Find", 6, (1210, 140, 1600, 180), El(value=b.find))
        count = b.active.text.lower().count(b.find.lower()) if b.find and b.active else 0
        _node(nodes, TEXT, f"{min(count, 1)}/{count}", 6)
    _node(nodes, PANE, "", 5, (0, 0, 1715, 62))                         # HorizontalTabStripRegionView
    _node(nodes, BUTTON, "Tab search", 6)
    _node(nodes, PANE, "", 6, (42, 0, 1140, 62))                        # TabStrip
    _node(nodes, TAB_LIST, "", 7, (42, 0, 1140, 62))                    # TabContainer
    for page in b.tabs:
        name = page.title + (" - Audio playing" if page.audio else "")
        if page is not b.active:
            name += " - Memory usage - 84.9 MB"
        _node(nodes, TAB, name, 8, (42, 0, 400, 62), El(b, page))
        _node(nodes, BUTTON, "Close", 9)
    _node(nodes, BUTTON, "New Tab", 6)
    return nodes


def firefox_tree(b):
    nodes: list[UiNode] = []
    _node(nodes, WINDOW, b.title, 0, (-8, -8, 1928, 1040))
    _node(nodes, TOOLBAR, "", 1, (0, 0, 1920, 44))                      # TabsToolbar
    _node(nodes, TAB_LIST, "", 2, (0, 0, 1700, 44))
    for page in b.tabs:
        _node(nodes, TAB, page.title, 3, (0, 0, 240, 44), El(b, page))
    _node(nodes, BUTTON, "Open a new tab", 2)
    _node(nodes, BUTTON, "List all tabs", 2)
    _node(nodes, TOOLBAR, "Navigation", 1, (0, 44, 1920, 90))
    for name in ("Back", "Forward", "Reload"):
        _node(nodes, BUTTON, name, 2)
    _node(nodes, COMBO, "", 2, (200, 50, 1500, 84))
    _node(nodes, EDIT, "Search with Google or enter address", 3, (240, 50, 1400, 84), El(value=b.bar_value()))
    if b.zoom != 100:
        _node(nodes, BUTTON, f"{b.zoom}%", 3)
    _node(nodes, TOOLBAR, "Bookmarks Toolbar", 1, (0, 90, 1920, 120))
    _node(nodes, GROUP, "", 1, (0, 120, 1920, 1000))                    # the tab panels
    for page in b.tabs:
        if page is b.active:
            text = page.text if b.text_pattern else None
            _node(nodes, DOC, page.title, 2, (0, 120, 1920, 1000), El(value=page.url, text=text))
            _page_content(b, nodes, 3)
        else:
            _node(nodes, DOC, page.title, 2, (0, 120, 1920, 1000), El(value=page.url, text=page.text), offscreen=True)
    if b.find is not None:
        _node(nodes, TOOLBAR, "", 1, (0, 1000, 1920, 1030))
        _node(nodes, EDIT, "Find in page", 2, (0, 1000, 300, 1030), El(value=b.find))
        count = b.active.text.lower().count(b.find.lower()) if b.find and b.active else 0
        _node(nodes, TEXT, f"1 of {count} matches" if count else "Phrase not found", 2)
    return nodes


class FakeBackend:
    """UI Automation over the fake browsers. Applies `prune` and skips inside offscreen elements, like the real walk."""

    def __init__(self, browsers):
        self.browsers = {b.hwnd: b for b in browsers}
        self.walks: list[dict] = []
        self.selects: list[str] = []

    def walk(self, hwnd, **kwargs):
        self.walks.append({"hwnd": hwnd, **kwargs})
        prune = kwargs.get("prune")
        out, below = [], None
        for node in self.browsers[hwnd].nodes():
            if below is not None and node.depth > below:
                continue
            below = None
            out.append(node)
            if node.depth > 0 and (node.offscreen or (prune is not None and prune(node))):
                below = node.depth
        return Walk(out)

    def is_selected(self, node):
        el = node.element
        if el is None or el.browser is None:
            return None
        return el.browser.active is el.tab

    def value(self, node):
        return node.element.value if node.element is not None else None

    def select(self, node):
        el = node.element
        self.selects.append(el.tab.title)
        if not el.browser.selectable:
            return False
        el.browser.active = el.tab
        return True

    def document_text(self, node):
        return node.element.text if node.element is not None else None


class FakeDesktop(DesktopOps):
    def __init__(self, browsers, others=(), front=None):
        self.browsers, self.others = list(browsers), list(others)
        self.front = front if front is not None else (self.browsers[0].hwnd if self.browsers else 0)
        self.focus_works = True
        self.focused: list[int] = []

    def windows(self):
        return [b.info() for b in self.browsers if b.open] + list(self.others)

    def foreground(self):
        return next((w for w in self.windows() if w.hwnd == self.front), None)

    def focus(self, hwnd):
        self.focused.append(hwnd)
        if self.focus_works:
            self.front = hwnd
        return self.front == hwnd

    def exists(self, hwnd):
        return any(w.hwnd == hwnd for w in self.windows())


class FakeKeys:
    """Stands in for press_keys: records each press with the window it reached and applies it to that browser."""

    def __init__(self, desktop, fail=None):
        self.desktop, self.fail = desktop, fail
        self.pressed: list[tuple[str, str, int]] = []
        self.raw: list[tuple[int, list[int]]] = []

    def _browser(self):
        return next((b for b in self.desktop.browsers if b.hwnd == self.desktop.front), None)

    def execute(self, args, ctx):
        parse_keys(args.keys)                         # the real tool must accept every shortcut used
        self.pressed.append((args.application, args.keys, self.desktop.front))
        if self.fail:
            return ToolResult.failure(self.fail, ErrorType.APPLICATION)
        browser = self._browser()
        if browser is not None:
            browser.press(args.keys)
        return ToolResult.success(f"Pressed {args.keys} in {args.application}.")

    # the keyboard tool's own focus check and key sender, used for keys press_keys can't name
    def _focus(self, application, ctx):
        return self.desktop.foreground(), application, None

    def _send(self, events, window, ctx):
        downs = [e.ki.wVk for e in events if not e.ki.dwFlags & 0x0002]
        self.raw.append((window.hwnd, downs))
        browser = self._browser()
        if browser is not None:
            browser.zoom += 10 if 0xBB in downs else -10
        return None


class FakeTyper:
    def __init__(self, desktop, lands=True):
        self.desktop, self.lands = desktop, lands
        self.typed: list[tuple[str, str, int]] = []

    def execute(self, args, ctx):
        self.typed.append((args.application, args.text, self.desktop.front))
        browser = next((b for b in self.desktop.browsers if b.hwnd == self.desktop.front), None)
        if browser is not None and self.lands:
            browser.type(args.text)
        return ToolResult.success(f"Typed {len(args.text)} characters into {args.application}.")


class FakeFetcher:
    def __init__(self, title="", text="", error=None):
        self.title, self.text, self.error = title, text, error
        self.urls: list[str] = []

    def __call__(self, url, c):
        self.urls.append(url)
        if self.error:
            raise self.error
        return url, self.title, self.text


GMAIL = ("Inbox (3) - me@example.com - Gmail", "https://mail.google.com/mail/u/0/#inbox", "Your inbox has three letters.")
LOFI = ("lofi hip hop radio - beats to relax to - YouTube", "https://www.youtube.com/watch?v=jfKfPfyJRdk",
        "A live stream of calm music.")
DOCS = ("Python 3 documentation", "https://docs.python.org/3/", "Welcome to the Python documentation.")


def setup(*browsers, others=(), front=None, fetcher=None, keys_fail=None, lands=True):
    desktop = FakeDesktop(browsers, others, front)
    backend = FakeBackend(browsers)
    keys, typer = FakeKeys(desktop, keys_fail), FakeTyper(desktop, lands)
    tool = BrowserTool(keys, typer, backend=backend, desktop=desktop, fetcher=fetcher or FakeFetcher(),
                       settle_s=0)
    tool.count_wait_s = tool.select_wait_s = 0.2
    return tool, desktop, backend, keys, typer


def run(tool, **args):
    return tool.execute(tool.Args(**args), ctx())


def chrome(hwnd=100, active=0, pages=(GMAIL, LOFI, DOCS), kind="chrome"):
    return FakeBrowser(hwnd, kind, pages, active)


def firefox(hwnd=200, active=0, pages=(GMAIL, LOFI, DOCS)):
    return FakeBrowser(hwnd, "firefox", pages, active)


NOTEPAD = win.WindowInfo(900, 9000, "notes.txt - Notepad", "Notepad", "notepad.exe")


def speakable(message: str) -> bool:
    return "://" not in message and not re.search(r"[*_`#\[\]<>{}]", message)


# ---------------------------------------------------------------------------------------------------------
# Pure parts
# ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, title", [
    ("Inbox - Gmail - Memory usage - 84.9 MB", "Inbox - Gmail"),
    ("New Tab - Memory usage - 1,204 MB", "New Tab"),
    ("lofi - YouTube - Audio playing - Memory usage - 349 MB", "lofi - YouTube"),
    ("Meet - Camera recording", "Meet"),
    ("Docs - Pinned", "Docs"),
    ("Page 2: Results | Site - 404 | x", "Page 2: Results | Site - 404 | x"),   # ordinary dashes stay
    ("‎Chat‏ - Connected to a Bluetooth device", "Chat"),
])
def test_tab_titles_lose_what_chrome_adds_for_screen_readers(raw, title):
    assert clean_title(raw) == title


@pytest.mark.parametrize("said, key", [
    ("Google Chrome", "chrome"), ("chrome", "chrome"), ("Microsoft Edge", "edge"), ("msedge", "edge"),
    ("brave browser", "brave"), ("Mozilla Firefox", "firefox"), ("the browser", None), (None, None), ("", None),
])
def test_browser_names(said, key):
    kind = wanted_kind(said)
    assert (kind.key if kind else None) == key


def test_an_unknown_browser_is_refused():
    with pytest.raises(Exception) as caught:
        wanted_kind("Safari")
    assert "Chrome, Edge, Brave or Firefox" in str(caught.value)


def test_browser_windows_put_the_front_one_first_and_skip_devtools():
    a, b = chrome(1).info(), chrome(2).info()
    tools = win.WindowInfo(3, 30, "DevTools - example.com", "Chrome_WidgetWin_1", "chrome.exe")
    fox = firefox(4).info()
    windows = [a, tools, NOTEPAD, b, fox]
    assert [w.hwnd for w in br.browser_windows(windows, b)] == [2, 1, 4]
    assert [w.hwnd for w in br.browser_windows(windows, NOTEPAD)] == [1, 2, 4]
    assert [w.hwnd for w in br.browser_windows(windows, NOTEPAD, wanted_kind("firefox"))] == [4]


@pytest.mark.parametrize("title, page", [
    ("Inbox - Gmail - Google Chrome", "Inbox - Gmail"),
    ("Docs — Mozilla Firefox", "Docs"),
    ("News and 3 more pages - Personal - Microsoft​ Edge", "News"),
    ("Site - Brave", "Site"),
])
def test_window_titles_give_the_page_title(title, page):
    assert window_page_title(title) == page


def test_chrome_tree_gives_the_browser_tabs_address_bar_and_visible_page():
    b = chrome(active=1)
    view = parse_view(FakeBackend([b]).walk(b.hwnd).nodes)
    assert [t.title for t in view.tabs] == [GMAIL[0], LOFI[0], DOCS[0]]        # not the page's own "Overview" tab
    assert view.address is not None and view.address.name == "Address and search bar"
    page = view.page(LOFI[0])
    assert page is not None and page.depth == 7 and page.element.value == LOFI[1]   # not a background page, not the icon


def test_firefox_tree_gives_the_browser_tabs_address_bar_and_visible_page():
    b = firefox(active=2)
    view = parse_view(FakeBackend([b]).walk(b.hwnd).nodes)
    assert [t.title for t in view.tabs] == [GMAIL[0], LOFI[0], DOCS[0]]
    assert view.address.name == "Search with Google or enter address"
    assert view.page(DOCS[0]).element.value == DOCS[1]


def test_the_address_bar_is_found_by_role_when_its_name_is_unfamiliar():
    nodes = [UiNode(WINDOW, "w", 0), UiNode(TOOLBAR, "", 1), UiNode(EDIT, "Adress- und Suchleiste", 2),
             UiNode(PANE, "", 1), UiNode(EDIT, "Find", 2), UiNode(DOC, "Page", 1, rect=(0, 100, 900, 900)),
             UiNode(EDIT, "Search or enter address", 2)]                      # inside the page: never the bar
    assert parse_view(nodes).address.name == "Adress- und Suchleiste"
    assert parse_view([UiNode(WINDOW, "w", 0), UiNode(EDIT, "Find in page", 1)]).address is None


def test_background_pages_under_the_root_are_used_only_when_they_carry_the_active_title():
    nodes = [UiNode(WINDOW, "w", 0), UiNode(DOC, "Other page", 1, rect=(0, 0, 1920, 878)),
             UiNode(DOC, "Active page", 1, rect=(0, 0, 1920, 878))]
    view = parse_view(nodes)
    assert view.page("Active page").name == "Active page"
    assert view.page("Something else") is None


def tabs_named(*titles):
    return [Tab(t, i, UiNode(TAB, t, 3)) for i, t in enumerate(titles)]


TABS = tabs_named("Inbox (3) - Gmail", "lofi hip hop radio - YouTube", "Python 3 documentation",
                  "Cooking pasta - YouTube", "GitHub")


@pytest.mark.parametrize("said, title", [
    ("github", "GitHub"),                                  # whole title
    ("the GitHub tab", "GitHub"),
    ("gmail", "Inbox (3) - Gmail"),                        # part of it
    ("python docs", "Python 3 documentation"),             # words that start title words
    ("lofi", "lofi hip hop radio - YouTube"),
    ("git hub", "GitHub"),                                 # spaces ignored
    ("pyhton documentation", "Python 3 documentation"),    # a spelling slip
])
def test_a_tab_is_found_by_what_people_call_it(said, title):
    found = match_tab(said, TABS)
    assert found.tab is not None and found.tab.title == title


def test_several_tabs_fitting_equally_are_returned_as_choices_not_guessed():
    found = match_tab("YouTube", TABS)
    assert found.tab is None and [t.title for t in found.candidates] == [
        "lofi hip hop radio - YouTube", "Cooking pasta - YouTube"]


@pytest.mark.parametrize("said", ["Netflix", "", "!!!"])
def test_nothing_fits(said):
    assert match_tab(said, TABS) == br.TabMatch(None)


def test_the_page_value_is_the_url_and_the_address_bar_is_the_fallback():
    assert page_url("https://www.youtube.com/watch?v=x", "youtube.com/watch?v=x") == "https://www.youtube.com/watch?v=x"
    assert page_url(None, "youtube.com/watch?v=x") == "https://youtube.com/watch?v=x"
    assert page_url(None, "chrome://newtab/") == "chrome://newtab/"
    assert page_url(None, "how to cook rice") is None                         # someone typing a search
    assert page_url(None, None) is None


@pytest.mark.parametrize("text, typed, is_url", [
    ("youtube.com", "https://youtube.com", True),
    ("https://github.com/python/cpython", "https://github.com/python/cpython", True),
    ("lofi music", "? lofi music", False),
    ("weather: tomorrow", "? weather: tomorrow", False),
    ("javascript: alert(1)", "? javascript: alert(1)", False),               # words are only ever searched for
])
def test_what_goes_into_the_address_bar(text, typed, is_url):
    got, _, url = typed_address(text)
    assert (got, url) == (typed, is_url)


@pytest.mark.parametrize("text", ["javascript:alert(1)", "file:///C:/Windows/win.ini", "chrome://settings",
                                  "data:text/html,hi", "https://user:pw@example.com"])
def test_addresses_that_arent_web_pages_are_refused(text):
    with pytest.raises(Exception):
        typed_address(text)


@pytest.mark.parametrize("shown, fetched, same", [
    ("Python 3 documentation", "Python 3 documentation", True),
    ("(2) lofi hip hop radio - YouTube", "lofi hip hop radio - YouTube", True),     # unread counters ignored
    ("Inbox (3) - me@example.com - Gmail", "Gmail", False),                         # a sign-in page instead
    ("My repo", "Sign in to GitHub · GitHub", False),
    ("", "Anything", True),
    ("Something", "", False),
])
def test_a_fetched_copy_counts_only_if_it_is_the_page_shown(shown, fetched, same):
    assert same_page(shown, fetched) is same


def test_find_and_zoom_readouts():
    assert find_matches([UiNode(WINDOW, "w", 0), UiNode(TEXT, "3/12", 1)]) == 12
    assert find_matches([UiNode(WINDOW, "w", 0), UiNode(TEXT, "1 of 5 matches", 1)]) == 5
    assert find_matches([UiNode(WINDOW, "w", 0), UiNode(TEXT, "Phrase not found", 1)]) == 0
    assert find_matches([UiNode(WINDOW, "w", 0), UiNode(DOC, "p", 1, rect=(0, 0, 900, 900)), UiNode(TEXT, "2/3", 2)]) is None
    assert zoom_level([UiNode(WINDOW, "w", 0), UiNode(BUTTON, "Zoom: 110%", 1)]) == 110
    assert zoom_level([UiNode(WINDOW, "w", 0), UiNode(BUTTON, "90%", 1)]) == 90
    assert zoom_level([UiNode(WINDOW, "w", 0), UiNode(BUTTON, "Bookmark this tab", 1)]) is None


def test_page_text_reads_only_the_page_in_blocks():
    b = chrome(active=2)
    nodes = FakeBackend([b]).walk(b.hwnd).nodes
    page = parse_view(nodes).page(DOCS[0])
    assert page_text(nodes, page) == "Python 3 documentation\nWelcome to the Python documentation."


# ---------------------------------------------------------------------------------------------------------
# Reading: tabs, current, read_page
# ---------------------------------------------------------------------------------------------------------

def test_tabs_lists_count_and_first_titles_without_touching_anything():
    tool, desktop, backend, keys, typer = setup(chrome(active=1), others=[NOTEPAD], front=NOTEPAD.hwnd)
    result = run(tool, action="tabs")
    assert result.ok and result.untrusted
    assert result.message.startswith("Chrome has 3 tabs: Inbox (3)")
    assert result.data["active"] == LOFI[0] and result.data["count"] == 3
    assert keys.pressed == [] and typer.typed == [] and desktop.focused == [] and backend.selects == []
    assert speakable(result.message)


def test_tabs_says_more_when_there_are_many_and_which_window():
    pages = [(f"Page {n}", f"https://example.com/{n}") for n in range(7)]
    tool, *_ = setup(chrome(1, pages=pages), chrome(2))
    result = run(tool, action="tabs")
    assert result.message == "This Chrome window has 7 tabs: Page 0, Page 1, Page 2 and 4 more."


def test_current_gives_title_and_site_from_the_page_itself():
    tool, desktop, backend, keys, _ = setup(chrome(active=1))
    result = run(tool, action="current")
    assert result.ok and result.untrusted
    assert result.message == f"The current tab is {LOFI[0]}, on youtube.com."
    assert result.data["url"] == LOFI[1] and keys.pressed == []


def test_current_in_firefox():
    tool, *_ = setup(firefox(active=2))
    result = run(tool, action="current", browser="firefox")
    assert result.ok and result.data["title"] == DOCS[0] and result.data["url"] == DOCS[1]


def test_read_page_fetches_the_address_only_when_the_screen_gives_no_text():
    fetcher = FakeFetcher(title=DOCS[0], text="The full documentation text. " * 400)
    tool, *_ = setup(chrome(active=2, pages=(GMAIL, LOFI, (DOCS[0], DOCS[1], ""))), fetcher=fetcher)
    result = run(tool, action="read_page")
    assert result.ok and result.untrusted and fetcher.urls == [DOCS[1]]
    assert result.data["source"] == "web" and result.data["truncated"] is True
    assert len(result.data["text"]) <= 5000 and result.message.startswith("Read Python 3 documentation.")


def test_read_page_reads_the_screen_when_the_site_serves_a_sign_in_page():
    fetcher = FakeFetcher(title="Gmail", text="Sign in to continue to Gmail")
    tool, *_ = setup(chrome(active=0), fetcher=fetcher)
    result = run(tool, action="read_page")
    assert result.ok and result.data["source"] == "screen" and result.data["text"] == GMAIL[2]
    assert "Sign in" not in result.data["text"]


def test_read_page_reads_the_screen_when_fetching_fails():
    tool, *_ = setup(chrome(active=1), fetcher=FakeFetcher(error=FetchError("I couldn't reach the site.")))
    result = run(tool, action="read_page")
    assert result.ok and result.data["source"] == "screen" and result.data["text"] == LOFI[2]


def test_read_page_walks_the_page_when_it_has_no_text_pattern():
    b = chrome(active=2)
    b.text_pattern = False
    tool, _, backend, *_ = setup(b, fetcher=FakeFetcher(error=FetchError("no")))
    result = run(tool, action="read_page")
    assert result.ok and result.data["text"] == "Python 3 documentation\nWelcome to the Python documentation."
    assert backend.walks[-1]["prune"](UiNode(DOC, GMAIL[0], 1, rect=(0, 0, 1920, 878)))    # other pages are skipped


def test_browser_pages_are_never_fetched():
    b = chrome(pages=[("New Tab", "chrome://newtab/", "Search Google or type a URL")])
    fetcher = FakeFetcher(title="x", text="x")
    tool, *_ = setup(b, fetcher=fetcher)
    result = run(tool, action="read_page")
    assert result.ok and fetcher.urls == [] and result.data["source"] == "screen"


def test_the_real_fetcher_keeps_the_private_address_guard():
    opened = []

    def opener(request, timeout):
        opened.append(request.full_url)
        raise AssertionError("must not be reached")

    def resolver(host, port, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.10", 0))]

    fetcher = PageFetcher(opener=opener, resolver=resolver)
    with pytest.raises(FetchError) as caught:
        fetcher("https://router.example.com/", ctx())
    assert caught.value.error_type is ErrorType.PERMISSION_DENIED and opened == []
    with pytest.raises(FetchError):
        fetcher("file:///C:/secret.txt", ctx())

    tool, *_ = setup(chrome(active=2), fetcher=fetcher)            # the screen is read instead
    result = run(tool, action="read_page")
    assert result.ok and result.data["source"] == "screen" and opened == []


# ---------------------------------------------------------------------------------------------------------
# Switching and closing tabs
# ---------------------------------------------------------------------------------------------------------

def test_switch_selects_the_tab_through_ui_automation_and_presses_nothing():
    b = chrome(active=0)
    tool, desktop, backend, keys, _ = setup(b, others=[NOTEPAD], front=NOTEPAD.hwnd)
    result = run(tool, action="switch", target="python docs")
    assert result.ok and result.untrusted and result.message == f"Switched to {DOCS[0]}."
    assert b.active.title == DOCS[0] and backend.selects == [DOCS[0]] and keys.pressed == []
    assert desktop.front == b.hwnd                                            # and the window comes forward


def test_switch_to_the_tab_already_shown():
    tool, _, backend, keys, _ = setup(chrome(active=1))
    result = run(tool, action="switch", target="lofi")
    assert result.ok and result.message.startswith("You're already on") and backend.selects == []


def test_switch_falls_back_to_ctrl_and_the_tab_position():
    b = chrome(active=0)
    b.selectable = False
    tool, _, _, keys, _ = setup(b)
    result = run(tool, action="switch", target="python docs")
    assert result.ok and keys.pressed == [("Chrome", "ctrl+3", b.hwnd)] and b.active.title == DOCS[0]


def test_switch_with_several_matches_asks_and_changes_nothing():
    b = chrome(pages=(GMAIL, LOFI, ("Cooking pasta - YouTube", "https://www.youtube.com/watch?v=abc")))
    tool, _, backend, keys, _ = setup(b)
    result = run(tool, action="switch", target="youtube")
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND and result.untrusted
    assert result.message.startswith("Several tabs match:") and result.message.endswith("Which one?")
    assert backend.selects == [] and keys.pressed == [] and b.active.title == GMAIL[0]


def test_switch_to_an_unknown_tab_names_some_that_are_open():
    tool, _, backend, *_ = setup(chrome())
    result = run(tool, action="switch", target="netflix")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND and result.untrusted
    assert result.message.startswith('No tab matches "netflix". Open tabs include') and backend.selects == []


def test_switch_finds_a_tab_in_another_window_and_brings_that_window_forward():
    front, other = chrome(1, pages=(GMAIL,)), chrome(2, pages=(LOFI, DOCS))
    tool, desktop, *_ = setup(front, other)
    result = run(tool, action="switch", target="python")
    assert result.ok and other.active.title == DOCS[0] and desktop.front == other.hwnd


def test_two_tabs_with_the_same_page_switch_to_the_first():
    b = chrome(pages=(GMAIL, DOCS, DOCS))
    tool, _, backend, *_ = setup(b)
    assert run(tool, action="switch", target=DOCS[0]).ok and b.active is b.tabs[1]


def test_close_closes_the_current_tab_with_ctrl_w():
    b = chrome(active=1)
    tool, _, _, keys, _ = setup(b)
    result = run(tool, action="close_tab")
    assert result.ok and result.message == f"Closed {LOFI[0]}." and keys.pressed == [("Chrome", "ctrl+w", b.hwnd)]
    assert [p.title for p in b.tabs] == [GMAIL[0], DOCS[0]]


@pytest.mark.parametrize("target", ["the recent tab", "most recent", "the latest tab", "the one you just opened"])
def test_the_recent_tab_is_the_one_in_front(target):
    """"Close the recent tab" (said in real use) found no tab called "recent"; the one just opened is in front."""
    b = chrome(active=1)
    tool, _, _, keys, _ = setup(b)
    assert tool.describe(tool.Args(action="close_tab", target=target)) == "close the current tab"
    result = run(tool, action="close_tab", target=target)
    assert result.ok and result.message == f"Closed {LOFI[0]}." and keys.pressed == [("Chrome", "ctrl+w", b.hwnd)]


@pytest.mark.parametrize("target", [None, "this tab", "the current tab", "it"])
def test_the_last_tab_is_not_closed_unless_it_is_named(target):
    b = chrome(pages=(DOCS,))
    tool, _, _, keys, _ = setup(b)
    result = run(tool, action="close_tab", target=target)
    assert not result.ok and "only tab" in result.message and keys.pressed == [] and b.open


def test_a_named_last_tab_is_closed_with_its_window():
    b = chrome(pages=(DOCS,))
    tool, _, _, keys, _ = setup(b)
    result = run(tool, action="close_tab", target="python documentation")
    assert result.ok and "window closed too" in result.message and not b.open


def test_close_by_name_selects_that_tab_first_and_closes_only_it():
    b = chrome(active=0)
    tool, _, backend, keys, _ = setup(b, others=[NOTEPAD], front=NOTEPAD.hwnd)
    result = run(tool, action="close_tab", target="lofi")
    assert result.ok and backend.selects == [LOFI[0]]
    assert keys.pressed == [("Chrome", "ctrl+w", b.hwnd)]                     # sent to the browser, not Notepad
    assert [p.title for p in b.tabs] == [GMAIL[0], DOCS[0]]


def test_close_never_presses_ctrl_w_unless_the_named_tab_is_selected():
    b = chrome(active=0, pages=(GMAIL, LOFI, DOCS, *[(f"Tab {n}", f"https://e.com/{n}") for n in range(8)]))
    b.selectable = False
    tool, _, _, keys, _ = setup(b)
    result = run(tool, action="close_tab", target="tab 7")                    # position 11: no Ctrl+number for it
    assert not result.ok and keys.pressed == [] and len(b.tabs) == 11


def test_close_with_two_tabs_of_the_same_name_asks_instead():
    b = chrome(pages=(GMAIL, DOCS, DOCS))
    tool, _, backend, keys, _ = setup(b)
    result = run(tool, action="close_tab", target="python documentation")
    assert not result.ok and result.message.startswith("2 tabs are called") and keys.pressed == []
    assert len(b.tabs) == 3


def test_a_page_that_refuses_to_close_is_reported():
    b = chrome(active=1)
    b.blocks_close = True
    tool, *_ = setup(b)
    result = run(tool, action="close_tab")
    assert not result.ok and "still open" in result.message


# ---------------------------------------------------------------------------------------------------------
# New tabs, find, shortcuts
# ---------------------------------------------------------------------------------------------------------

def test_new_tab_with_an_address_opens_it():
    b = chrome()
    tool, _, _, keys, typer = setup(b)
    result = run(tool, action="new_tab", text="github.com")
    assert result.ok and result.message == "Opened github.com in a new tab."
    assert [k for _, k, _ in keys.pressed] == ["ctrl+t", "enter"]
    assert typer.typed == [("Chrome", "https://github.com", b.hwnd)]
    assert len(b.tabs) == 4 and b.active.url == "https://github.com"


def test_new_tab_with_words_searches_for_them():
    b = chrome()
    tool, _, _, keys, typer = setup(b)
    result = run(tool, action="new_tab", text="lofi music")
    assert result.ok and result.message == "Searched for lofi music in a new tab."
    assert typer.typed[0][1] == "? lofi music" and keys.pressed[-1][1] == "enter"


def test_new_tab_without_text_only_opens_it():
    b = chrome()
    tool, _, _, keys, typer = setup(b)
    result = run(tool, action="new_tab")
    assert result.ok and [k for _, k, _ in keys.pressed] == ["ctrl+t"] and typer.typed == [] and len(b.tabs) == 4


def test_new_tab_refuses_a_script_address_before_anything_happens():
    tool, desktop, _, keys, typer = setup(chrome())
    args = tool.Args(action="new_tab", text="javascript:alert(1)")
    assert not tool.preflight(args).ok
    result = tool.execute(args, ctx())
    assert not result.ok and keys.pressed == [] and typer.typed == []


def test_nothing_is_typed_if_no_new_tab_appeared():
    b = chrome()
    tool, _, _, keys, typer = setup(b)
    b.press = lambda keys: None                                              # Ctrl+T did nothing
    result = run(tool, action="new_tab", text="github.com")
    assert not result.ok and "didn't open a new tab" in result.message and typer.typed == []


def test_enter_is_not_pressed_if_the_words_missed_the_address_bar():
    b = chrome()
    tool, _, _, keys, _ = setup(b, lands=False)
    result = run(tool, action="new_tab", text="github.com")
    assert not result.ok and "didn't land" in result.message
    assert [k for _, k, _ in keys.pressed] == ["ctrl+t"]


def test_find_types_the_words_and_says_how_many_matches():
    b = chrome(active=2)
    tool, _, _, keys, typer = setup(b)
    result = run(tool, action="find", text="python")
    assert result.ok and result.message == "Found 1 match for python."
    assert [k for _, k, _ in keys.pressed] == ["ctrl+f"] and typer.typed[0][1] == "python"


def test_find_in_firefox_reads_its_own_wording():
    b = firefox(active=1)
    b.active.text = "calm music and more calm music"
    tool, *_ = setup(b)
    assert run(tool, action="find", text="music").message == "Found 2 matches for music."
    assert run(tool, action="find", text="jazz").message == "jazz isn't on this page."


@pytest.mark.parametrize("action, keys_spec", [
    ("back", "alt+left"), ("forward", "alt+right"), ("reload", "f5"), ("bookmark", "ctrl+d"),
    ("zoom_reset", "ctrl+0"), ("downloads", "ctrl+j"), ("history", "ctrl+h"), ("reopen_tab", "ctrl+shift+t"),
])
def test_shortcuts(action, keys_spec):
    b = chrome()
    tool, desktop, _, keys, _ = setup(b, others=[NOTEPAD], front=NOTEPAD.hwnd)
    result = run(tool, action=action)
    assert result.ok and speakable(result.message) and result.message.endswith("in Chrome.")
    assert keys.pressed == [("Chrome", keys_spec, b.hwnd)] and desktop.focused[0] == b.hwnd


@pytest.mark.parametrize("make, spec, said", [
    (chrome, "ctrl+shift+n", "Opened an Incognito window in Chrome."),
    (lambda: chrome(kind="edge"), "ctrl+shift+n", "Opened an InPrivate window in Edge."),
    (lambda: chrome(kind="brave"), "ctrl+shift+n", "Opened a private window in Brave."),
    (firefox, "ctrl+shift+p", "Opened a private window in Firefox."),
])
def test_private_window_uses_each_browsers_shortcut(make, spec, said):
    b = make()
    tool, _, _, keys, _ = setup(b)
    result = run(tool, action="private")
    assert result.ok and result.message == said and keys.pressed[0][1] == spec


def test_zoom_uses_the_plus_and_minus_keys_through_the_keyboard_tools_focus_checks():
    b = chrome()
    tool, _, _, keys, _ = setup(b)
    # "=" and "-" are keys press_keys knows (v0.6), so zoom goes through its public path and focus checks.
    result = run(tool, action="zoom_in")
    assert result.ok and result.message == "Zoomed in to 110 percent." and result.data["zoom"] == 110
    assert keys.pressed == [("Chrome", "ctrl+=", b.hwnd)] and keys.raw == []
    result = run(tool, action="zoom_out")
    assert result.message == "Made the page smaller in Chrome." and keys.pressed[-1] == ("Chrome", "ctrl+-", b.hwnd)  # 100: no badge


# ---------------------------------------------------------------------------------------------------------
# Which window, and when nothing can be done
# ---------------------------------------------------------------------------------------------------------

def test_keys_go_to_the_most_recent_browser_window_brought_forward_first():
    first, second = chrome(1), chrome(2)
    tool, desktop, _, keys, _ = setup(first, second, others=[NOTEPAD], front=NOTEPAD.hwnd)
    assert run(tool, action="reload").ok
    assert desktop.focused == [1] and keys.pressed == [("Chrome", "f5", 1)]


def test_nothing_is_pressed_if_the_window_wont_come_forward():
    tool, desktop, _, keys, _ = setup(chrome(), others=[NOTEPAD], front=NOTEPAD.hwnd)
    desktop.focus_works = False
    result = run(tool, action="back")
    assert not result.ok and "front" in result.message and keys.pressed == []


def test_a_named_browser_is_used_even_when_another_is_in_front():
    c, f = chrome(1), firefox(2)
    tool, desktop, _, keys, _ = setup(c, f, front=1)
    assert run(tool, action="back", browser="Firefox").ok and keys.pressed == [("Firefox", "alt+left", 2)]


@pytest.mark.parametrize("browser, said", [(None, "No web browser is open."), ("edge", "Edge isn't open.")])
def test_no_browser_open(browser, said):
    tool, *_ = setup(others=[NOTEPAD], front=NOTEPAD.hwnd)
    args = tool.Args(action="tabs", browser=browser)
    assert tool.preflight(args).message == said
    result = tool.execute(args, ctx())
    assert not result.ok and result.message == said and result.error_type is ErrorType.NOT_FOUND


def test_preflight_refuses_what_cannot_work_and_lets_the_rest_through():
    tool, *_ = setup(chrome())
    assert tool.preflight(tool.Args(action="switch")).message == "Say which tab to switch to."
    assert "Chrome, Edge, Brave or Firefox" in tool.preflight(tool.Args(action="tabs", browser="safari")).message
    assert tool.preflight(tool.Args(action="new_tab", text="youtube.com")) is None
    assert tool.preflight(tool.Args(action="tabs")) is None


def test_keyboard_failures_are_passed_on():
    tool, *_ = setup(chrome(), keys_fail="Windows blocked the input.")
    result = run(tool, action="reload")
    assert not result.ok and result.message == "Windows blocked the input."


# ---------------------------------------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------------------------------------

def test_risk_reading_is_read_only_and_the_rest_is_low():
    tool, *_ = setup(chrome())
    assert tool.risk_level is RiskLevel.READ_ONLY and tool.exclusive_gui
    for action in ("tabs", "current", "read_page"):
        assert tool.assess_risk(tool.Args(action=action)) is RiskLevel.READ_ONLY
    for action in ("switch", "new_tab", "close_tab", "back", "find", "zoom_in", "private", "reopen_tab"):
        assert tool.assess_risk(tool.Args(action=action)) is RiskLevel.LOW


def test_every_shortcut_is_one_press_keys_accepts_or_has_a_raw_fallback():
    specs = [spec for spec, _ in br._SHORTCUTS.values()] + ["ctrl+shift+n", "ctrl+shift+p", "ctrl+t", "ctrl+w",
                                                             "ctrl+f", "enter", "ctrl+1", "ctrl+8"]
    for spec in specs:
        if spec in br._RAW_COMBOS:
            continue
        parse_keys(spec)


def test_descriptions_for_confirmation():
    tool, *_ = setup(chrome())
    assert tool.describe(tool.Args(action="close_tab", target="YouTube")) == 'close the "YouTube" tab'
    assert tool.describe(tool.Args(action="close_tab")) == "close the current tab"
    assert tool.describe(tool.Args(action="new_tab", text="github.com", browser="edge")) == \
        "open a new tab for github.com in edge"


def test_the_spec_is_small():
    spec = BrowserTool.spec()
    size = len(spec.description) + len(json.dumps(spec.input_schema))
    assert len(spec.description) < 220 and size < 1200
    assert set(spec.input_schema["properties"]) == {"action", "browser", "target", "text"}


def test_spoken_messages_have_no_addresses_or_symbols():
    b = chrome(active=1)
    tool, *_ = setup(b, fetcher=FakeFetcher(title=LOFI[0], text="calm"))
    for action in ("tabs", "current", "read_page", "reload", "history"):
        assert speakable(run(tool, action=action).message), action
