"""Driving the WhatsApp desktop app through UI Automation, using WhatsApp's OWN chats and contacts.

WhatsApp has no API for personal accounts and does not let a program read its contact list, but the
app's search box answers the same question: type a name, and it lists your chats and contacts. This
module types the name, reads that list, picks the person, opens the chat, and then types, sends or
calls, the way you would with the mouse.

Two rules matter more than anything else here:

* WhatsApp's search is fuzzy (searching "Hansa" also lists "Pradeep" and "Jagan"), so the list
  is never trusted: a person is chosen only if the name you said IS their name (case, brackets and
  spacing ignored), or is a clear, unique part of one. Other names in the list are ignored, not
  compared against.
* Nothing is typed or sent until the chat that opened has been checked against the name chosen: its
  message box is called "Type a message to <name>".

The pure parts (reading the list, choosing a name) are plain functions so they can be tested without
the app; `UiaWhatsAppUi` is the thin layer that does the clicking.
"""

from __future__ import annotations

import contextlib
import gc
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from app.errors import ErrorType, TaskCancelled, ToolError
from app.tools import windows as win
from app.tools.base import ToolContext

SEARCH_BOX = "Search or start a new chat"
_DATA_ITEM = 50029          # UIA control type of a row in WhatsApp's lists
_GRID = 50028               # ... and of the list itself

# Search results come in sections. Only people count: a "Messages" hit is a message, and "Groups in
# common" are groups the person shares with you.
_SECTIONS: dict[str, str | None] = {
    "chats": "chats", "contacts": "contacts", "groups": "chats",
    "groups in common": None, "messages": None, "channels": None, "communities": None,
}
# A chat row reads "<name> <time or date> [<last message>]", and each row also has a short child that
# is only "<name> <time or date>". That short child is the one used, because only there does the name
# end where the time begins.
_WHEN = (r"\d{1,2}:\d{2}\s?[ap]m|yesterday|today|monday|tuesday|wednesday|thursday|friday|saturday|sunday"
         r"|\d{1,2}/\d{1,2}/\d{2,4}")
_ROW_END = re.compile(rf"\s(?:{_WHEN})$", re.IGNORECASE)
_HAS_TIME = re.compile(r"\d{1,2}:\d{2}\s?[ap]m", re.IGNORECASE)

_RESULTS_WAIT_S = 5.0
_DRAFT_WAIT_S = 4.0         # a chat opened by a phone-number link needs a moment to show its message box
_PHONE_LABEL = re.compile(r"^[+()\d\s.\-]{7,}$")   # a chat title that is a number, not a saved name
_POLL_S = 0.2               # a read of the window takes ~0.6 s by itself, so a long pause between reads only wastes time
# What WhatsApp shows in the list when a search finds nothing: no need to wait to be sure.
_NO_RESULTS = "no chats, contacts or messages found"


# ---------------------------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------------------------


def _plain(text: str) -> str:
    """NFKC (some people save names in fancy Unicode letters), no invisible format characters, case-folded."""
    text = unicodedata.normalize("NFKC", text or "")
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf").casefold()


def key(text: str) -> str:
    """A name reduced to its letters and digits: 'chandu(Clg)' == 'Chandu Clg' == 'CHANDU  CLG'."""
    return "".join(ch for ch in _plain(text) if ch.isalnum())


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", _plain(text))


@dataclass(frozen=True)
class Entry:
    """One person (or group) in WhatsApp's search results."""

    name: str      # as WhatsApp shows it
    section: str   # "chats" | "contacts"
    row: str       # the row's exact accessible name, to find it again


@dataclass(frozen=True)
class Pick:
    entry: Entry | None
    candidates: tuple[str, ...] = ()   # when several fit and none is exact
    exact: bool = False


def parse_entries(nodes: Sequence[Any]) -> list[Entry]:
    """The people in the visible search results (or chat list), in the order WhatsApp lists them."""
    section: str | None = "chats"
    seen: set[tuple[str, str]] = set()
    entries: list[Entry] = []
    for node in nodes:
        if node.control_type != _DATA_ITEM:
            continue
        text = " ".join("".join(ch for ch in node.name if unicodedata.category(ch) != "Cf").split())
        if not text:
            continue
        if text.casefold() in _SECTIONS:
            section = _SECTIONS[text.casefold()]
            continue
        if section is None:
            continue
        if section == "contacts":
            name = text
        else:
            match = _ROW_END.search(text)
            if not match:
                continue
            name = text[: match.start()]
        if not key(name) or _HAS_TIME.search(name):    # a long row whose last message ended in a day word
            continue
        marker = (section, key(name))
        if marker in seen:
            continue
        seen.add(marker)
        entries.append(Entry(name=name, section=section, row=node.name))
    return entries


def choose(spoken: str, entries: Sequence[Entry]) -> Pick:
    """The person the user meant.

    1. A name that IS what was said wins outright, whoever else is in the list.
    2. Otherwise, if what was said is the start of words in exactly one person's name ("Hansa" ->
       "Hansa (Abc Mech)"), that person.
    3. Otherwise nobody (or, if several fit, which ones)."""
    want = key(spoken)
    if not want:
        return Pick(None)
    people: dict[str, Entry] = {}
    for entry in entries:                       # chats come before contacts, so an existing chat is kept
        people.setdefault(key(entry.name), entry)
    if want in people:
        return Pick(people[want], exact=True)
    spoken_words = _words(spoken)
    fitting = [e for e in people.values()
               if spoken_words and all(any(w.startswith(s) for w in _words(e.name)) for s in spoken_words)]
    if len(fitting) == 1:
        return Pick(fitting[0])
    return Pick(None, tuple(e.name for e in fitting))


def first_word(text: str) -> str | None:
    words = text.split()
    return words[0] if len(words) > 1 and len(words[0]) >= 3 else None


# ---------------------------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------------------------


class UiaWhatsAppUi:
    """Operates WhatsApp's window. Every method either does its step and returns, or raises ToolError."""

    def __init__(self, screen: Any, typer: Any, presser: Any, launch: Callable[[], None] | None = None,
                 wait_s: float = 8.0):
        self.screen = screen          # ScreenTool: finds the window, reads it through UI Automation
        self.typer = typer            # TypeTextTool
        self.presser = presser        # PressKeysTool
        self._launch = launch
        self.wait_s = wait_s
        self._box_name = ""
        self._window: Any = None      # the WhatsApp window found by ready(); re-found only if it goes away
        # The layout, learned in ready(): reads can skip the middle of the chat pane (the message history),
        # which is most of the tree and never needed to type, send or call.
        self._frame: tuple[int, int, int, int] | None = None
        self._split: int | None = None
        self._last: tuple[float, Any, list[Any]] | None = None   # (when, window, nodes) of the latest read
        self._box_ref: tuple[float, Any, Any] | None = None      # (when, window, message box) of the open chat

    # -- plumbing ------------------------------------------------------------------------------

    @contextlib.contextmanager
    def _session(self):
        from app.tools.desktop import _dpi_aware

        with win.com_initialized(), _dpi_aware():
            try:
                yield
            finally:
                gc.collect()   # release COM pointers while COM is still initialised

    def _pause(self, ctx: ToolContext, seconds: float) -> None:
        if ctx.cancel.sleep(seconds):
            raise TaskCancelled(ctx.cancel.reason)

    def _pruner(self, region: str | None) -> Callable[[Any], bool] | None:
        """A rule for reads that only need part of the window: 'list' = the chat list pane, 'chat' = the top
        and bottom strips of the chat pane (header buttons, message box), 'both' = both. None = read it all."""
        if region is None or self._frame is None or self._split is None:
            return None
        left, top, right, bottom = self._frame
        pane = (left, top, self._split + 8, bottom)
        header = (self._split, top, right, top + 210)
        footer = (self._split, bottom - 260, right, bottom)
        wanted = {"list": [pane], "chat": [header, footer], "both": [pane, header, footer]}.get(region)
        if wanted is None:
            return None

        def prune(node: Any) -> bool:
            x1, y1, x2, y2 = node.rect
            if x2 <= x1 or y2 <= y1:
                return False     # Chromium gives many containers an empty rectangle: their size says nothing
            return not any(x1 < r[2] and x2 > r[0] and y1 < r[3] and y2 > r[1] for r in wanted)

        return prune

    def _learn_layout(self, nodes: Sequence[Any]) -> None:
        divider = self._find(nodes, "Resize the chat list panel", ("button",))
        root = nodes[0].rect if nodes else None
        if divider is not None and root is not None and root[2] > root[0] and root[3] > root[1]:
            self._frame, self._split = root, divider.rect[0]

    def _recent(self, max_age_s: float) -> tuple[Any, list[Any]] | None:
        """The latest read of the window, if it is that fresh and nothing has been done since."""
        last = self._last
        if last is not None and time.monotonic() - last[0] <= max_age_s:
            return last[1], last[2]
        return None

    def _snapshot(self, ctx: ToolContext, region: str | None = None) -> tuple[Any, list[Any]]:
        window = self._window
        if window is None or not win.window_exists(window.hwnd):
            window, failure = self.screen._window("WhatsApp")
            if failure is not None:
                raise ToolError(failure.message, failure.error_type or ErrorType.NOT_FOUND)
            self._window = window
            not_ready = self.screen._prepare(window, ctx, "do")
            if not_ready is not None:
                raise ToolError(not_ready.message, not_ready.error_type or ErrorType.APPLICATION)
        elif not self.screen._in_front(window):    # something else took the front: bring WhatsApp back
            not_ready = self.screen._prepare(window, ctx, "do")
            if not_ready is not None:
                raise ToolError(not_ready.message, not_ready.error_type or ErrorType.APPLICATION)
        prune = self._pruner(region)
        nodes = (self.screen._walk(window, ctx, prune=prune) if prune is not None
                 else self.screen._walk(window, ctx)).nodes
        self._last = (time.monotonic(), window, nodes)
        return window, nodes

    def _wait_for(self, ctx: ToolContext, find: Callable[[list[Any]], Any], timeout_s: float,
                  region: str | None = None) -> tuple[Any, Any, Any]:
        """Re-read the window until `find(nodes)` returns something. (window, nodes, found) or found=None."""
        deadline = time.monotonic() + timeout_s
        while True:
            window, nodes = self._snapshot(ctx, region)
            found = find(nodes)
            if found is not None or time.monotonic() >= deadline:
                return window, nodes, found
            self._pause(ctx, _POLL_S)

    @staticmethod
    def _find(nodes: Sequence[Any], name: str, labels: tuple[str, ...] = ("button", "edit", "data item")) -> Any:
        """The on-screen element called exactly `name` (invisible characters and case ignored)."""
        wanted = key(name)
        pool = [n for n in nodes if n.depth > 0 and n.label in labels and key(n.name) == wanted and wanted]
        pool.sort(key=lambda n: (n.offscreen, not n.enabled))
        return pool[0] if pool else None

    @classmethod
    def _search_box(cls, nodes: Sequence[Any]) -> Any:
        """WhatsApp's search box: the text field at the top of the left (chat list) pane.

        Its name follows the list filter ("Search or start a new chat", "Search unread chats", ...) and
        is empty once a query has been typed, so it is found by where it is, not by its name."""
        divider = cls._find(nodes, "Resize the chat list panel", ("button",))
        edits = [n for n in nodes if n.depth > 0 and n.label == "edit" and not n.offscreen
                 and (divider is None or n.rect[2] <= divider.rect[0] + 8)
                 and (not n.name.strip() or _plain(n.name).startswith("search"))]
        edits.sort(key=lambda n: (n.rect[1], n.rect[0]))
        return edits[0] if edits else None

    @staticmethod
    def _box_text(node: Any) -> str | None:
        """What is typed in a text field, or None if it can't be read."""
        try:
            from app.tools.desktop import _uia

            uia = _uia()
            raw = node.element.GetCurrentPattern(uia.UIA_ValuePatternId)
            return str(raw.QueryInterface(uia.IUIAutomationValuePattern).CurrentValue) if raw else None
        except Exception:
            return None

    def _focus(self, node: Any, window: Any) -> bool:
        """Put the keyboard focus on a text field by clicking it.

        A real click is needed: asking UI Automation to focus the field can report success while the
        keystrokes still go nowhere (seen right after closing a search), because the web page's focus
        and the window's focus are separate things."""
        if self.screen._physical_click(node, window) is None:     # None means the click was sent
            time.sleep(0.15)
            return True
        from comtypes import COMError

        try:
            node.element.SetFocus()
            time.sleep(0.15)
            return bool(node.element.CurrentHasKeyboardFocus)
        except (COMError, AttributeError, OSError):
            return False

    def _press(self, node: Any, window: Any) -> None:
        if not self.screen._in_front(window):
            raise ToolError("Another window took the front, so I stopped.", ErrorType.APPLICATION)
        method = self.screen.backend.activate(node) if not node.offscreen else None
        if method is None:
            problem = self.screen._physical_click(node, window)
            if problem:
                raise ToolError(problem, ErrorType.APPLICATION)

    def _with_focus_retry(self, attempt: Callable[[], Any], ctx: ToolContext) -> Any:
        """Right after some actions (closing a search, opening a chat) WhatsApp briefly won't take the
        focus. That refusal comes before a single key is sent, so trying again can't repeat anything."""
        result = attempt()
        for _ in range(2):
            if result.ok or "bring" not in result.message or "front" not in result.message:
                break
            self._pause(ctx, 0.6)
            self.screen._prepare(self.screen._window("WhatsApp")[0], ctx, "do")
            result = attempt()
        return result

    def _keys(self, keys: str, ctx: ToolContext) -> None:
        from app.tools.keyboard import PressKeysArgs

        result = self._with_focus_retry(
            lambda: self.presser.execute(PressKeysArgs(application="WhatsApp", keys=keys), ctx), ctx)
        if not result.ok:
            raise ToolError(result.message, result.error_type or ErrorType.APPLICATION)

    def _type(self, text: str, ctx: ToolContext) -> None:
        from app.tools.keyboard import TypeTextArgs

        result = self._with_focus_retry(
            lambda: self.typer.execute(TypeTextArgs(application="WhatsApp", text=text), ctx), ctx)
        if not result.ok:
            raise ToolError(result.message, result.error_type or ErrorType.APPLICATION)

    def _focused_box(self, ctx: ToolContext) -> tuple[Any, Any]:
        """The message box of the open chat, with the keyboard focus. Raises if it can't be had.

        The box found when the chat opened is used while that is recent (clicking it needs no new read of the
        window); if the click doesn't work, or time has passed, the window is read again."""
        ref = self._box_ref
        if ref is not None and time.monotonic() - ref[0] <= 8.0 and self.screen._in_front(ref[1]):
            if self._focus(ref[2], ref[1]):
                return ref[1], ref[2]
        window, nodes = self._snapshot(ctx, "chat")
        box = self._find(nodes, self._box_name, ("edit",)) if self._box_name else None
        if box is None and self._box_name:
            window, nodes = self._snapshot(ctx)
            box = self._find(nodes, self._box_name, ("edit",))
        if box is None:
            raise ToolError("The chat closed before I could type.", ErrorType.APPLICATION)
        if not self._focus(box, window):
            raise ToolError("I couldn't click into the message box, so I typed nothing.", ErrorType.APPLICATION)
        self._box_ref = (time.monotonic(), window, box)
        return window, box

    # -- steps -----------------------------------------------------------------------------------

    def ready(self, ctx: ToolContext) -> None:
        """WhatsApp is open, in front, and showing its chats."""
        with self._session():
            self._window = None
            window, _ = self.screen._window("WhatsApp")
            if window is None:                # not open (or hidden in the tray): start it, which also shows it
                if self._launch is not None:
                    try:
                        self._launch()
                    except OSError as exc:
                        raise ToolError("WhatsApp isn't installed on this computer.", ErrorType.NOT_FOUND) from exc
                deadline = time.monotonic() + self.wait_s
                while True:
                    window, failure = self.screen._window("WhatsApp")
                    if window is not None:
                        break
                    if time.monotonic() >= deadline:
                        raise ToolError("WhatsApp didn't open.", ErrorType.APPLICATION)
                    self._pause(ctx, _POLL_S * 2)
            # The app only builds its accessibility tree once something asks for it, so the first read
            # can show an empty window: keep reading until the search box is there.
            self._box_ref = None
            window, nodes, box = self._wait_for(ctx, self._search_box, self.wait_s)
            if box is None:
                raise ToolError("WhatsApp isn't showing your chats. Is it signed in?", ErrorType.APPLICATION)
            self._learn_layout(nodes)
            if box.name.strip() and key(box.name) != key(SEARCH_BOX):
                # A list filter (Unread, Favourites, ...) is on, and searching would only look inside it.
                all_tab = self._find(nodes, "All", ("tab",))
                if all_tab is not None:
                    self._press(all_tab, window)
                    self._pause(ctx, 0.5)

    def search(self, query: str, ctx: ToolContext,
               stop_when: Callable[[list[Entry]], bool] | None = None) -> list[Entry]:
        """Type `query` into WhatsApp's search and return the people it lists.

        Returns as soon as the list is complete for this query: it stopped changing, or `stop_when(entries)`
        says it already holds what is needed (the exact person), or WhatsApp says nothing was found."""
        with self._session():
            window, nodes = self._recent(2.5) or self._snapshot(ctx, "list")
            box = self._search_box(nodes)
            if box is None:
                window, nodes = self._snapshot(ctx, "list")
                box = self._search_box(nodes)
            if box is None:
                raise ToolError("I can't find WhatsApp's search box.", ErrorType.APPLICATION)
            if not self._focus(box, window):
                raise ToolError("I couldn't click into WhatsApp's search box.", ErrorType.APPLICATION)
            self._keys("ctrl+a", ctx)         # replace anything left in the box
            self._type(query, ctx)
            deadline = time.monotonic() + _RESULTS_WAIT_S
            last: list[tuple[str, str]] | None = None
            entries: list[Entry] = []
            polls = 0
            typed_ok = False
            while True:
                polls += 1
                _, nodes = self._snapshot(ctx, "list")
                current = self._search_box(nodes)
                shown = self._box_text(current) if current is not None else None
                # The list belongs to the query only once the box really holds it (a list left over from
                # the previous search must never be taken for this one's).
                typed_ok = shown is None or key(shown) == key(query)
                has_results = any(n.control_type == _GRID and n.name.casefold().startswith("search results")
                                  for n in nodes)
                entries = parse_entries(nodes) if (typed_ok and has_results) else []
                if typed_ok and not entries and any(_plain(n.name).startswith(_NO_RESULTS) for n in nodes):
                    return []                 # WhatsApp itself says there is nobody: stop waiting
                state = [(e.section, key(e.name)) for e in entries]
                if typed_ok and entries and stop_when is not None and stop_when(entries):
                    return entries            # the person is already in the list: the rest can't change the answer
                if typed_ok and ((entries and state == last) or (not entries and polls >= (3 if has_results else 5))):
                    return entries            # the list stopped changing, or nothing is going to appear
                last = state
                if time.monotonic() >= deadline:
                    if not typed_ok:
                        raise ToolError("I couldn't type into WhatsApp's search box.", ErrorType.APPLICATION)
                    return entries
                self._pause(ctx, _POLL_S)

    def clear_search(self, ctx: ToolContext) -> None:
        """Leave the search (Escape while the search box has focus). Best effort."""
        with contextlib.suppress(ToolError):
            with self._session():
                window, nodes = self._snapshot(ctx, "list")
                box = self._search_box(nodes)
                if box is not None and box.focused:
                    self._keys("escape", ctx)
                    self._pause(ctx, 0.35)        # let the list settle before anything else is typed

    def open_entry(self, entry: Entry, ctx: ToolContext) -> None:
        """Open the chat for `entry`, and check it is that person's chat before anything is typed."""
        with self._session():
            self._box_ref = None

            def find_row(nodes: Sequence[Any]) -> Any:
                row = next((n for n in sorted(nodes, key=lambda n: n.offscreen)
                            if n.control_type == _DATA_ITEM and n.name == entry.row), None)
                return row if row is not None and not row.offscreen else None

            recent = self._recent(3.0)             # the list the search just read: no need to read it again
            window, row = (recent[0], find_row(recent[1])) if recent else (None, None)
            for attempt in range(2):
                if row is None:
                    window, nodes = self._snapshot(ctx, "list")
                    row = find_row(nodes)
                if row is None:
                    raise ToolError(f"I lost {entry.name} in the search results.", ErrorType.APPLICATION)
                try:
                    self._press(row, window)
                    break
                except ToolError:
                    if attempt:                    # an element from the earlier read can have gone stale
                        raise
                    row = None
            names = [entry.name, re.sub(r"\s*\(you\)\s*$", "", entry.name, flags=re.IGNORECASE)]  # your own chat
            wanted = {key(f"Type a message to {n}") for n in names} | {key(f"Type a message to group {n}") for n in names}
            window, _, box = self._wait_for(
                ctx, lambda ns: next((n for n in ns if n.label == "edit" and key(n.name) in wanted), None), 6.0,
                region="both")
            if box is None:                        # the trimmed read may have missed it: look at everything once
                window, nodes = self._snapshot(ctx)
                box = next((n for n in nodes if n.label == "edit" and key(n.name) in wanted), None)
            if box is None:
                raise ToolError(f"I couldn't open the chat with {entry.name}.", ErrorType.APPLICATION)
            self._box_name = box.name
            self._box_ref = (time.monotonic(), window, box)

    def write(self, text: str, ctx: ToolContext) -> None:
        """Type `text` as the message, replacing any draft that was already in the box."""
        with self._session():
            _, box = self._focused_box(ctx)
            self._keys("ctrl+a", ctx)
            self._type(text, ctx)
            # Before anything can be sent, check the words really are in the box (when it can be read).
            shown = self._box_text(box)
            if shown is None:                      # the earlier handle can't be read: look at the window again
                _, nodes = self._snapshot(ctx, "chat")
                fresh = self._find(nodes, self._box_name, ("edit",))
                shown = self._box_text(fresh) if fresh is not None else None
            if shown is not None and key(shown) != key(text):
                raise ToolError("The message didn't land in the box, so I didn't send it.", ErrorType.APPLICATION)

    def verify_draft(self, text: str, ctx: ToolContext, number: str | None = None) -> None:
        """A chat opened by a phone-number link is showing, with `text` already typed in its message box. Raises
        ToolError (so nothing is sent) unless that can be seen: a draft left in some other chat, or a link that
        hasn't been handled yet, must never be sent by pressing Enter."""
        prefix = key("Type a message to")
        seen: dict[str, Any] = {}

        def find(nodes: Sequence[Any]) -> Any:
            box = next((n for n in nodes if n.label == "edit" and key(n.name).startswith(prefix)), None)
            if box is None:
                return None
            seen["box"], seen["shown"] = box, self._box_text(box)
            return box if seen["shown"] is not None and key(seen["shown"]) == key(text) else None

        with self._session():
            window, nodes, box = self._wait_for(ctx, find, _DRAFT_WAIT_S, region="chat")
            if box is None:                        # the trimmed read may have missed it: look at everything once
                window, nodes = self._snapshot(ctx)
                box = find(nodes)
            if box is None:
                if "box" not in seen:
                    raise ToolError("I couldn't see WhatsApp's message box for that chat.", ErrorType.APPLICATION)
                if seen["shown"] is None:
                    raise ToolError("I couldn't read what is in WhatsApp's message box.", ErrorType.APPLICATION)
                raise ToolError("The message box doesn't hold the message I was given.", ErrorType.APPLICATION)
            label = re.sub(r"^type a message to\s*", "", _plain(box.name)).strip()
            if number and _PHONE_LABEL.match(label) and re.sub(r"\D", "", label)[-7:] != number[-7:]:
                raise ToolError("The chat that opened isn't the one for that number.", ErrorType.APPLICATION)
            self._box_name = box.name
            self._box_ref = (time.monotonic(), window, box)

    def send(self, ctx: ToolContext) -> None:
        with self._session():
            self._focused_box(ctx)            # Enter goes to the message box or nowhere
            self._keys("enter", ctx)

    def call(self, video: bool, name: str, ctx: ToolContext) -> None:
        """Press the voice or video call button of the open chat."""
        label = "Video call" if video else "Voice call"
        with self._session():
            window, nodes, button = self._wait_for(
                ctx, lambda ns: self._find(ns, label, ("button",)), 6.0, region="chat")
            if button is None:                     # the trimmed read may have missed it: look at everything once
                window, nodes = self._snapshot(ctx)
                button = self._find(nodes, label, ("button",))
            if button is None:
                if self._find(nodes, "Group video call", ("button",)) is not None:
                    raise ToolError(f"{name} is a group, and I can only call people.", ErrorType.INVALID_COMMAND)
                raise ToolError(f"I can't find the {label.lower()} button for {name}.", ErrorType.APPLICATION)
            if not button.enabled:
                raise ToolError(f"The {label.lower()} button for {name} is greyed out.", ErrorType.APPLICATION)
            self._press(button, window)
