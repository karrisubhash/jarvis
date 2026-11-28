"""Social sites: open a page in your browser, or prepare a LinkedIn post for you to publish.

Why this is deliberately modest: LinkedIn and Instagram don't offer personal accounts an API for
reading feeds or messages or for posting, and automating their web pages breaks their rules and can
get an account restricted. So Jarvis uses your own browser, where you're already signed in:
- `open` takes you to the right page (feed, profile, messages, search...);
- `draft_post` opens LinkedIn's post box with your text in it (and copies the text to the clipboard,
  in case LinkedIn doesn't fill it in). Nothing is posted: you press Post.
Reading what's on a page is done with the `screen` tool, and replying with the keyboard tools, which
ask before anything is sent.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Callable, Literal
from urllib.parse import quote

from pydantic import Field

from app.config.settings import ProfileSettings
from app.errors import ErrorType
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.controls import normalize_url

log = logging.getLogger("jarvis.tools.social")

Service = Literal["linkedin", "instagram", "youtube", "gmail"]
Page = Literal["home", "profile", "messages", "notifications", "search"]
_USERNAME = re.compile(r"^@?[A-Za-z0-9._]{1,30}$")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NAMES = {"linkedin": "LinkedIn", "instagram": "Instagram", "youtube": "YouTube", "gmail": "Gmail"}


class SocialArgs(ToolArgs):
    action: Literal["open", "draft_post"] = Field(..., description="open a page, or draft a LinkedIn post.")
    service: Service = Field("linkedin", description="Which site.")
    page: Page = Field("home", description="Which page (open only).")
    query: str | None = Field(None, max_length=200, description="Search words, or a username for profile.")
    text: str | None = Field(None, max_length=1300, description="The post text (draft_post).")


def page_url(service: str, page: str, query: str | None, profiles: ProfileSettings) -> tuple[str | None, str]:
    """(address or None, spoken explanation when there is none)."""
    q = (query or "").strip()
    if service == "linkedin":
        if page == "profile":
            mine = profiles.linkedin.strip()
            return (normalize_url(mine) if mine else "https://www.linkedin.com/in/me/"), ""
        urls = {"home": "https://www.linkedin.com/feed/", "messages": "https://www.linkedin.com/messaging/",
                "notifications": "https://www.linkedin.com/notifications/",
                "search": "https://www.linkedin.com/search/results/all/?keywords=" + quote(q)}
        if page == "search" and not q:
            return None, "What should I search LinkedIn for?"
        return urls[page], ""
    if service == "instagram":
        if page == "profile":
            user = (q or profiles.instagram).strip().lstrip("@")
            if not user:
                return None, "I don't know the Instagram username. Tell me which one, or add yours in the settings."
            if not _USERNAME.match(user):
                return None, "That doesn't look like an Instagram username."
            return f"https://www.instagram.com/{user}/", ""
        if page == "search":
            return None, "Instagram search can't be opened directly. Tell me the username and I'll open that profile."
        return {"home": "https://www.instagram.com/", "messages": "https://www.instagram.com/direct/inbox/",
                "notifications": "https://www.instagram.com/accounts/activity/"}[page], ""
    if service == "youtube":
        if page == "profile":
            handle = profiles.youtube.strip()
            if handle and _USERNAME.match(handle):
                return f"https://www.youtube.com/{'' if handle.startswith('@') else '@'}{handle}", ""
            return "https://www.youtube.com/feed/you", ""
        if page == "search":
            if not q:
                return None, "What should I search YouTube for?"
            return "https://www.youtube.com/results?search_query=" + quote(q), ""
        if page in ("messages", "notifications"):
            return None, f"YouTube has no {page} page I can open."
        return "https://www.youtube.com/", ""
    if service == "gmail":
        if page == "search":
            if not q:
                return None, "What should I search your email for?"
            return "https://mail.google.com/mail/u/0/#search/" + quote(q), ""
        return "https://mail.google.com/mail/u/0/#inbox", ""
    return None, "I don't know that site."


class SocialTool(Tool):
    name = "social"
    description = ("Open LinkedIn, Instagram, YouTube or Gmail pages in the browser, or open LinkedIn's post box "
                   "with a drafted post. It never posts: the user presses Post.")
    risk_level = RiskLevel.LOW
    Args = SocialArgs
    exclusive_gui = True  # it brings a browser window to the front

    def __init__(self, profiles: ProfileSettings | None = None, opener: Callable[[str], None] | None = None,
                 copy_text: Callable[[str], None] | None = None):
        self.profiles = profiles or ProfileSettings()
        self._open = opener or os.startfile
        self._copy = copy_text

    def describe(self, args: SocialArgs) -> str:
        site = _NAMES.get(args.service, args.service)
        return f"open LinkedIn's post box with your drafted text" if args.action == "draft_post" else f"open {site}"

    def _clipboard(self, text: str) -> bool:
        try:
            if self._copy is not None:
                self._copy(text)
            else:
                from app.tools.desktop import Win32Clipboard

                Win32Clipboard().set_text(text)
            return True
        except Exception:
            log.info("Couldn't copy the draft to the clipboard")
            return False

    def execute(self, args: SocialArgs, ctx: ToolContext) -> ToolResult:
        if args.action == "draft_post":
            text = _CONTROL.sub("", args.text or "").strip()
            if not text:
                return ToolResult.failure("What should the post say?", ErrorType.INVALID_COMMAND)
            url = "https://www.linkedin.com/feed/?shareActive=true&text=" + quote(text, safe="")
            copied = self._clipboard(text)
            try:
                self._open(url)
            except OSError as exc:
                return ToolResult.failure(f"Windows couldn't open LinkedIn: {exc.strerror or exc}.", ErrorType.APPLICATION)
            tail = " The text is also on your clipboard if it doesn't appear." if copied else ""
            return ToolResult.success("I opened LinkedIn's post box with your draft. Read it over and press Post "
                                      "yourself; I haven't posted anything." + tail, posted=False, copied=copied)
        url, problem = page_url(args.service, args.page, args.query, self.profiles)
        if url is None:
            return ToolResult.failure(problem, ErrorType.INVALID_COMMAND)
        try:
            self._open(url)
        except OSError as exc:
            return ToolResult.failure(f"Windows couldn't open that page: {exc.strerror or exc}.", ErrorType.APPLICATION)
        what = _NAMES[args.service] + ("" if args.page == "home" else f" {args.page}")
        return ToolResult.success(f"Asked the browser to open {what}.", url=url)
