"""WhatsApp: message, call or open a chat, using the people in your own WhatsApp (README §23).

WhatsApp has no API for personal accounts, so Jarvis uses the desktop app the way you would:

* A NAME is looked up in WhatsApp's own search, so the people are exactly the ones in your WhatsApp.
  The name you say is matched against theirs exactly (see whatsapp_ui.py); nothing is guessed from a
  list of similar names. No number or contact file is involved.
* A PHONE NUMBER (if you say one) opens the chat with the official `whatsapp://send?phone=` link.

Messaging and calling always ask first, whatever the permission settings say, and the question names
only the person. Jarvis can't see whether a message was delivered or a call was answered.
"""

from __future__ import annotations

import difflib
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Callable, Literal
from urllib.parse import quote

from pydantic import Field

from app.config.settings import WhatsAppSettings
from app.errors import ErrorType, TaskCancelled, ToolError
from app.integrations.contacts import looks_like_phone, normalize_phone
from app.security.risk import RiskLevel
from app.tools import windows as win
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.whatsapp_names import NameBook, phonetic
from app.tools.whatsapp_ui import choose, first_word, key

log = logging.getLogger("jarvis.tools.whatsapp")

_SETTLE_S = 1.2        # after the window appears, the chat needs a moment to load and fill in the text
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
PENDING_TTL_S = 120    # how long "which one?" / "did you mean?" waits for its answer
ANSWER_TTL_S = 30      # how long the user's pick of a person stands for the call that follows it
_SPOKEN_MAX = 3        # people named in "Which one: ...?"; only these can be picked
_ORDINALS = {"first": 0, "1st": 0, "1": 0, "second": 1, "2nd": 1, "2": 1, "third": 2, "3rd": 2, "3": 2, "last": -1}
_ANSWER_FILLER = {"the", "a", "an", "one", "number", "please", "jarvis", "i", "mean", "meant", "its", "it", "s",
                  "that", "is", "this", "with", "of", "and", "send", "call", "to", "option"}
_NUMBER_WORDS = {"one": 0, "two": 1, "three": 2}
_YES = {"yes", "yeah", "yep", "yup", "sure", "correct", "right", "okay", "ok", "that", "him", "her"}
_NO = {"no", "nope", "nah", "cancel", "stop", "never", "nevermind", "forget"}


class WhatsAppArgs(ToolArgs):
    action: Literal["send", "call", "open"] = Field(..., description="send a message, call, or just open the chat.")
    to: str = Field(..., min_length=1, max_length=80,
                    description="The contact's name exactly as the user said it, or a phone number.")
    text: str | None = Field(None, max_length=1000, description="The message (send only).")
    video: bool = Field(False, description="call only: a video call instead of a voice call.")


def _clean(text: str) -> str:
    return _CONTROL.sub("", text).replace("\r\n", "\n").replace("\r", "\n").strip()


def _excerpt(text: str, limit: int = 40) -> str:
    one_line = " ".join(text.split())
    return (one_line[: limit - 1].rstrip() + "…") if len(one_line) > limit else one_line


def _word_fits(said: str, part: str) -> bool:
    """One word of an answer to "Which one?" against one word of an offered name: the start of it ("Off" for
    "Office"), or the same word as speech recognition spelled it ("Bharath" for "Barath", "Avanee" for "Avani").
    Spelling slips are only accepted for words of four letters or more; one short word could match anything."""
    if part.startswith(said):
        return True
    if len(said) < 3 or len(part) < 3:
        return False
    if phonetic(said) == phonetic(part):
        return True
    return len(said) >= 4 and len(part) >= 4 and difflib.SequenceMatcher(None, said, part).ratio() >= 0.8


def deep_link(digits: str, text: str | None = None) -> str:
    link = f"whatsapp://send?phone={digits}"
    return link + (f"&text={quote(text, safe='')}" if text else "")


def web_link(digits: str, text: str | None = None) -> str:
    link = f"https://wa.me/{digits}"
    return link + (f"?text={quote(text, safe='')}" if text else "")


@dataclass
class _Pending:
    """A question Jarvis just asked ("Which one: A or B?", "Did you mean A?") about one request."""

    action: str
    text: str
    video: bool
    spoken: str                       # the name as the user said it
    candidates: tuple[str, ...]       # the full names Jarvis said out loud, as WhatsApp shows them
    made: float
    origin: str = ""                  # where it was asked: "telegram" (the phone) or "" (said at the PC)


@dataclass
class _Answer:
    """The person the user picked in reply to a _Pending question: good for the one call that matches it."""

    pending: _Pending
    to: str
    made: float


class WhatsAppTool(Tool):
    name = "whatsapp"
    description = ("Message, call or open a chat with someone in the user's WhatsApp, by their name as said. "
                   "Messaging and calling ask the user first.")
    risk_level = RiskLevel.LOW
    Args = WhatsAppArgs
    exclusive_gui = True
    timeout_s = 150        # typing a long message takes a while: about 30 characters a second

    def __init__(self, settings: WhatsAppSettings | None = None, ui=None,
                 opener: Callable[[str], None] | None = None,
                 press_enter: Callable[[ToolContext], ToolResult] | None = None,
                 foreground: Callable[[], win.WindowInfo | None] | None = None,
                 browser: Callable[[str], None] | None = None,
                 names: NameBook | None = None):
        self.settings = settings or WhatsAppSettings()
        self.names = names if names is not None else NameBook()    # people seen so far, and the user's shortcuts
        self._pending: _Pending | None = None
        self._answer: _Answer | None = None
        self.ui = ui                      # whatsapp_ui.UiaWhatsAppUi (or a stand-in in tests)
        self._open = opener or os.startfile
        self._browser = browser or os.startfile
        self._press_enter = press_enter
        self._foreground = foreground or win.foreground_window

    # -- permission ------------------------------------------------------------------------------

    def preflight(self, args: WhatsAppArgs) -> ToolResult | None:
        """Don't ask about a message that has nothing in it, or a number that can't be one."""
        if args.action == "send" and not _clean(args.text or ""):
            return ToolResult.failure("What should the message say?", ErrorType.INVALID_COMMAND)
        said = " ".join(args.to.split())
        if looks_like_phone(said) and normalize_phone(said, self.settings.default_country_code) is None:
            return ToolResult.failure("That doesn't look like a phone number I can use. Give it with the "
                                      "country code.", ErrorType.INVALID_COMMAND)
        return None

    def assess_risk(self, args: WhatsAppArgs) -> RiskLevel:
        return RiskLevel.LOW if args.action == "open" or self._resolves_pending(args) else RiskLevel.SENSITIVE

    def always_confirm(self, args: WhatsAppArgs) -> bool:
        # Choosing among the people Jarvis just listed answers the question for this very request, which the
        # user already approved: asking again would make "Which one?" cost two confirmations.
        return args.action != "open" and not self._resolves_pending(args)

    def confirm_question(self, args: WhatsAppArgs) -> str | None:
        who = _excerpt(" ".join(args.to.split()))
        if args.action == "call":
            return f"{'Video call' if args.video else 'Call'} {who} on WhatsApp?"
        return f"Message {who} on WhatsApp?" if args.action == "send" else None

    # -- the question Jarvis just asked -------------------------------------------------------------

    def _fresh_pending(self) -> _Pending | None:
        pending = self._pending
        if pending is not None and time.monotonic() - pending.made > PENDING_TTL_S:
            self._pending = pending = None
        return pending

    def _answer_for(self, args: WhatsAppArgs) -> _Pending | None:
        """The question this call answers: only if it is exactly what answer_pending() made of the user's reply
        (same action, text and person), and that reply is still fresh."""
        answer = self._answer
        if answer is None or time.monotonic() - answer.made > ANSWER_TTL_S:
            return None
        pending = answer.pending
        if args.action != pending.action or bool(args.video) != pending.video or _clean(args.text or "") != pending.text:
            return None
        return pending if key(args.to) == key(answer.to) else None

    def _resolves_pending(self, args: WhatsAppArgs) -> bool:
        """True when this call is the user's own answer to Jarvis's "which one?". Nothing else gets to skip the
        confirmation: a call the model or a fresh request makes for one of the offered people still asks."""
        return self._answer_for(args) is not None

    def answer_pending(self, heard: str, origin: str = "") -> dict | None:
        """The call that follows from a short answer to "Which one?" / "Did you mean ...?": "the first one",
        "Office", "10th", "yes". Only the very next thing the user says can answer: whatever it is, the question
        is closed afterwards. None if there is no open question or the answer doesn't pick one person.

        `origin` is where the answer came from. A question asked on the phone is answered on the phone, and one
        asked out loud is answered out loud: on 2026-12-08 speech overheard at the PC closed a question just asked
        on the phone, and the phone's answer then reached nothing."""
        pending = self._fresh_pending()
        if pending is None:
            self._answer = None
            return None
        if pending.origin != (origin or ""):
            return None
        self._pending = self._answer = None
        pick = self._pick(pending, heard)
        if pick is None:
            return None
        self._answer = _Answer(pending, pick, time.monotonic())
        return {"action": pending.action, "to": pick, "text": pending.text or None, "video": pending.video}

    @staticmethod
    def _pick(pending: _Pending, heard: str) -> str | None:
        words = re.findall(r"[a-z0-9']+", heard.lower().replace("\u2019", "'"))
        if not words or len(words) > 8 or _NO & set(words):
            return None
        names = list(pending.candidates)
        if len(names) == 1 and all(w in _YES or w in _ANSWER_FILLER for w in words) and any(w in _YES for w in words):
            return names[0]
        # A position: "the second one", "number two", "2". Nothing else may be said with it, or "set volume to 2"
        # would pick the second person.
        spots = [(i, _ORDINALS[w]) for i, w in enumerate(words) if w in _ORDINALS]
        spots += [(i, _NUMBER_WORDS[w]) for i, w in enumerate(words) if w in _NUMBER_WORDS
                  and (len(words) == 1 or (i > 0 and words[i - 1] in {"number", "option"}))]
        if spots:
            if len(spots) != 1:
                return None
            index, position = spots[0]
            if any(w not in _ANSWER_FILLER for j, w in enumerate(words) if j != index):
                return None
            try:
                return names[position]
            except IndexError:
                return None
        fragment = [w for w in words if w not in _ANSWER_FILLER]
        if fragment:
            fits = [n for n in names if all(any(_word_fits(f, part) for part in re.findall(r"[a-z0-9]+", n.lower()))
                                            for f in fragment)]
            if len(fits) == 1:
                return fits[0]
        return None

    def describe(self, args: WhatsAppArgs) -> str:
        """Only the person: the user has just said what to send, and a number is not what they'd check."""
        who = _excerpt(" ".join(args.to.split()))
        if args.action == "call":
            return f"{'video ' if args.video else ''}call {who} on WhatsApp"
        if args.action == "open":
            return f"open your WhatsApp chat with {who}"
        return f"message {who} on WhatsApp"

    # -- doing it -----------------------------------------------------------------------------------

    def execute(self, args: WhatsAppArgs, ctx: ToolContext) -> ToolResult:
        text = _clean(args.text or "")
        answered = self._answer_for(args)         # the user's own pick, used up by this call
        self._answer = self._pending = None       # every request starts clean; a new question may be set below
        if args.action == "send" and not text:
            return ToolResult.failure("What should the message say?", ErrorType.INVALID_COMMAND)
        said = " ".join(args.to.split())
        try:
            if looks_like_phone(said):
                return self._by_number(args, said, text, ctx)
            return self._by_name(args, said, text, answered, ctx)
        except ToolError as exc:
            return ToolResult.failure(str(exc), exc.error_type, sent=False)

    def _by_name(self, args: WhatsAppArgs, said: str, text: str, answered: _Pending | None,
                 ctx: ToolContext) -> ToolResult:
        if self.ui is None:
            return ToolResult.failure("I can't control WhatsApp right now.", ErrorType.APPLICATION, sent=False)
        self.ui.ready(ctx)
        # What to look for: the exact name the user picked a moment ago, else a shortcut they made earlier by
        # answering "which one?", else what they said.
        target = said if answered else (self.names.alias(said) or said)
        pick = None
        queries = [target] + ([w] if (w := first_word(target)) else [])
        for query in queries:                 # the full name first; WhatsApp's search is word-based
            ctx.cancel.raise_if_cancelled()
            entries = self.ui.search(query, ctx, stop_when=lambda es: choose(target, es).exact)
            self.names.learn(e.name for e in entries)
            pick = choose(target, entries)
            if pick.entry is not None or pick.candidates:
                break
        assert pick is not None
        if pick.entry is None:
            self.ui.clear_search(ctx)
            if pick.candidates:
                names = tuple(pick.candidates[:_SPOKEN_MAX])       # exactly the people named below
                shown = ", ".join(_excerpt(n, 30) for n in names)
                result = ToolResult.failure(f"Which one: {shown}?", ErrorType.INVALID_COMMAND, sent=False)
            else:
                names = tuple(n for n in self.names.closest(said) if key(n) != key(said))[:3]
                message = f"There's nobody called {_excerpt(said)} in your WhatsApp."
                if names:
                    message += f" Did you mean {' or '.join(_excerpt(n, 30) for n in names)}?"
                result = ToolResult.failure(message, ErrorType.NOT_FOUND, sent=False)
            if names:
                self._pending = _Pending(args.action, text, bool(args.video), said, names, time.monotonic(),
                                         ctx.origin)
            result.untrusted = True           # names come from the app
            return result
        entry = pick.entry
        if args.action != "open" and answered is None and not pick.exact:
            # What was said is only part of a name ("Ram" -> "Ramesh Kumar"): the user approved a message to "Ram",
            # so name the person actually found and let them say yes to that one.
            self.ui.clear_search(ctx)
            self._pending = _Pending(args.action, text, bool(args.video), said, (entry.name,), time.monotonic(),
                                     ctx.origin)
            result = ToolResult.failure(f"Did you mean {_excerpt(entry.name, 40)}?", ErrorType.INVALID_COMMAND,
                                        sent=False)
            result.untrusted = True           # the name comes from the app
            return result
        shown = _excerpt(entry.name)
        ctx.cancel.raise_if_cancelled()
        self.ui.open_entry(entry, ctx)        # checks it is that person's chat before going on
        if args.action == "open":
            return self._done(f"Opened {shown}.", sent=False)
        if args.action == "call":
            self.ui.call(args.video, entry.name, ctx)
            self._remember(said, entry.name, answered)
            return self._done(f"Calling {shown}.", sent=False, called=True)
        self.ui.write(text, ctx)
        self.ui.send(ctx)
        self._remember(said, entry.name, answered)
        return self._done(f"Sent to {shown}.", sent=True)

    def _remember(self, said: str, name: str, answered: _Pending | None) -> None:
        """After it worked: the person is a known name, and if the user had to pick between several people,
        what they said now means that person (the same question is never asked twice)."""
        self.names.learn([name])
        if answered is not None:
            self.names.set_alias(answered.spoken, name)

    @staticmethod
    def _done(message: str, **data) -> ToolResult:
        result = ToolResult.success(message, **data)
        result.untrusted = True               # carries a name read from the app
        return result

    def _by_number(self, args: WhatsAppArgs, said: str, text: str, ctx: ToolContext) -> ToolResult:
        digits = normalize_phone(said, self.settings.default_country_code)
        if digits is None:
            return ToolResult.failure("That doesn't look like a phone number I can use. Give it with the "
                                      "country code.", ErrorType.INVALID_COMMAND, sent=False)
        who = f"+{digits}"
        ctx.cancel.raise_if_cancelled()
        link = deep_link(digits, text if args.action == "send" else None)
        try:
            self._open(link)
        except OSError:
            # No WhatsApp app registered for whatsapp:// links: use WhatsApp Web. Nothing is sent.
            try:
                self._browser(web_link(digits, text if args.action == "send" else None))
            except OSError as exc:
                return ToolResult.failure(f"I couldn't open WhatsApp: {exc.strerror or exc}.", ErrorType.APPLICATION,
                                          sent=False)
            return ToolResult.success(f"WhatsApp isn't installed, so I opened {who} in your browser"
                                      + (". Press send there." if args.action == "send" else "."),
                                      sent=False, via="browser")
        if args.action == "open":
            return ToolResult.success(f"Opened {who}.", sent=False, via="app")
        if not self._wait_for_whatsapp(ctx):
            return ToolResult.failure("WhatsApp didn't come to the front, so nothing was done.",
                                      ErrorType.APPLICATION, sent=False)
        if ctx.cancel.sleep(_SETTLE_S):
            raise TaskCancelled(ctx.cancel.reason)
        if args.action == "call":
            if self.ui is None:
                return ToolResult.failure("I can't press WhatsApp's call button right now.", ErrorType.APPLICATION,
                                          sent=False)
            self.ui.call(args.video, who, ctx)
            return ToolResult.success(f"Calling {who}.", sent=False, called=True)
        if self.ui is None:
            return ToolResult.failure(f"I opened {who} with your message typed in, but I can't check the chat, so I "
                                      "didn't press send.", ErrorType.APPLICATION, sent=False)
        try:
            self.ui.verify_draft(text, ctx, digits)     # Enter only goes to a chat that is seen to hold the message
        except ToolError as exc:
            return ToolResult.failure(f"I opened {who} but didn't press send: {exc}",
                                      exc.error_type or ErrorType.APPLICATION, sent=False)
        pressed = self._enter(ctx)
        if not pressed.ok:
            return ToolResult.failure(f"I opened {who} but couldn't press send: {pressed.message}",
                                      pressed.error_type or ErrorType.APPLICATION, sent=False)
        return ToolResult.success(f"Sent to {who}.", sent=True, via="app")

    def _wait_for_whatsapp(self, ctx: ToolContext) -> bool:
        deadline = time.monotonic() + self.settings.open_wait_s
        while True:
            window = self._foreground()
            if window and "whatsapp" in f"{window.title} {window.process_name}".lower():
                return True
            if time.monotonic() >= deadline:
                return False
            if ctx.cancel.sleep(0.25):
                raise TaskCancelled(ctx.cancel.reason)

    def _enter(self, ctx: ToolContext) -> ToolResult:
        if self._press_enter is not None:
            return self._press_enter(ctx)
        # The real keyboard tool: it finds the window, checks focus and refuses anything unsafe.
        from app.config.settings import KeyboardToolSettings
        from app.tools.applications import AppResolver
        from app.tools.keyboard import PressKeysArgs, PressKeysTool

        tool = PressKeysTool(AppResolver({}), KeyboardToolSettings())
        return tool.execute(PressKeysArgs(application="WhatsApp", keys="enter"), ctx)
