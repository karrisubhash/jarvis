"""`news` (headlines from Google News' public RSS feed) and `briefing` (the morning rundown: date, weather,
what's scheduled today, the to-do list, headlines). Free, no key. Headlines are text written by strangers, so
they are cleaned and the results are marked untrusted."""

from __future__ import annotations

import logging
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, time as dtime
from typing import Any, Callable, Literal

from pydantic import Field

from app.errors import ErrorType
from app.organizer import Organizer, describe_moment
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult

log = logging.getLogger("jarvis.briefing")

FEED = "https://news.google.com/rss"
EDITION = "hl=en-IN&gl=IN&ceid=IN:en"
MAX_BYTES = 600_000
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_SOURCE_SUFFIX = re.compile(r"\s+[-–—|]\s+[^-–—|]{2,40}$")


_PLAIN_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


class NewsError(Exception):
    pass


def parse_headlines(xml_bytes: bytes, count: int) -> list[str]:
    """Titles from an RSS document, without the ' - Source' suffix. Refuses documents that declare
    entities (the 'billion laughs' trick) instead of parsing them."""
    lowered = xml_bytes.lower()
    if b"<!entity" in lowered or b"<!doctype" in lowered:
        raise NewsError("The news feed looked wrong.")
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        raise NewsError("The news feed looked wrong.") from None
    titles: list[str] = []
    for node in root.iter("item"):
        title = node.findtext("title") or ""
        title = title.translate(_PLAIN_QUOTES)  # curly quotes read badly aloud
        title = _SOURCE_SUFFIX.sub("", _CONTROL.sub(" ", title)).strip()
        title = " ".join(title.split())[:140]
        if title and title not in titles:
            titles.append(title)
        if len(titles) >= count:
            break
    return titles


def fetch_headlines(topic: str | None, count: int, opener: Callable[..., Any], timeout: float = 6.0) -> list[str]:
    if topic:
        url = f"{FEED}/search?q={urllib.parse.quote(topic[:80])}&{EDITION}"
    else:
        url = f"{FEED}?{EDITION}"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; assistant)"})
    try:
        with opener(request, timeout=timeout) as response:
            body = response.read(MAX_BYTES)
    except (urllib.error.URLError, TimeoutError, OSError):
        raise NewsError("I couldn't reach the news right now.") from None
    return parse_headlines(body, count)


class NewsArgs(ToolArgs):
    topic: str | None = Field(None, max_length=80, description="Subject, e.g. cricket or AI; omit for top stories.")
    count: int = Field(3, ge=1, le=6)


class NewsTool(Tool):
    name = "news"
    description = "Top news headlines, or headlines about a topic."
    risk_level = RiskLevel.READ_ONLY
    parallel_safe = True
    Args = NewsArgs
    timeout_s = 12.0

    def __init__(self, opener: Callable[..., Any] | None = None):
        self._open = opener or urllib.request.build_opener().open

    def describe(self, args: NewsArgs) -> str:
        return f"get the news{' about ' + args.topic if args.topic else ''}"

    def execute(self, args: NewsArgs, ctx: ToolContext) -> ToolResult:
        ctx.cancel.raise_if_cancelled()
        try:
            titles = fetch_headlines(args.topic, args.count, self._open)
        except NewsError as exc:
            return ToolResult.failure(str(exc), ErrorType.NETWORK)
        if not titles:
            return ToolResult.failure("I found no news on that.", ErrorType.NOT_FOUND)
        spoken = "; ".join(f"{i}. {t}" for i, t in enumerate(titles, 1))
        result = ToolResult.success(f"Top stories: {spoken}.", headlines=titles)
        result.untrusted = True
        return result


def _greeting(now: datetime) -> str:
    return "Good morning" if now.hour < 12 else "Good afternoon" if now.hour < 17 else "Good evening"


class BriefingArgs(ToolArgs):
    include: list[Literal["weather", "schedule", "todo", "news"]] = Field(
        default_factory=lambda: ["weather", "schedule", "todo", "news"], description="Parts to include; default all.")


class BriefingTool(Tool):
    name = "briefing"
    description = "The daily briefing: date, weather, today's reminders and alarms, to-do list and top headlines."
    risk_level = RiskLevel.READ_ONLY
    Args = BriefingArgs
    timeout_s = 30.0

    def __init__(self, store: Organizer, weather: Tool | None = None, opener: Callable[..., Any] | None = None,
                 now: Callable[[], datetime] = datetime.now):
        self.store = store
        self.weather = weather
        self.calendar: Any = None  # the calendar tool, attached by the registry when it loads
        self._open = opener or urllib.request.build_opener().open
        self._now = now

    def describe(self, args: BriefingArgs) -> str:
        return "give you your briefing"

    def _calendar_today(self, ctx: ToolContext) -> list[str]:
        """The rest of today's calendar events, or [] when Calendar isn't connected or Google fails."""
        calendar = self.calendar
        if calendar is None or not calendar.available():
            return []
        ctx.cancel.raise_if_cancelled()
        try:
            return list(calendar.today_lines())
        except Exception:
            log.warning("Calendar unavailable for the briefing", exc_info=True)
            return []

    def execute(self, args: BriefingArgs, ctx: ToolContext) -> ToolResult:
        now = self._now()
        parts = [f"{_greeting(now)}. It's {now.strftime('%A')} {now.day} {now.strftime('%B')}, "
                 f"{now.strftime('%I:%M %p').lstrip('0')}."]
        untrusted = False
        if "weather" in args.include and self.weather is not None:
            ctx.cancel.raise_if_cancelled()
            try:
                weather = self.weather.execute(self.weather.Args(when="today"), ctx)
                if weather.ok:
                    parts.append(weather.message.rstrip(".") + ".")
            except Exception:
                log.exception("Weather failed inside the briefing")
        if "schedule" in args.include:
            events = self._calendar_today(ctx)
            if events:
                parts.append("On your calendar: " + "; ".join(events[:5]) + ".")
                untrusted = True  # event titles can come from other people's invitations
            end = datetime.combine(now.date(), dtime.max).timestamp()
            today = [r for r in self.store.upcoming() if r.due <= end]
            if today:
                said = [("a timer" if r.kind == "timer" else f"an alarm at {describe_moment(datetime.fromtimestamp(r.due), now)}"
                         if r.kind == "alarm" else f"{r.text} at {describe_moment(datetime.fromtimestamp(r.due), now)}")
                        for r in today[:4]]
                parts.append(("Reminders: " if events else "Today you have ") + ", ".join(said) + ".")
            elif not events:
                parts.append("Nothing scheduled for the rest of today.")
        if "todo" in args.include:
            count = self.store.open_count("todo")
            if count:
                parts.append(f"{count} item{'' if count == 1 else 's'} on your to-do list.")
        if "news" in args.include:
            ctx.cancel.raise_if_cancelled()
            try:
                titles = fetch_headlines(None, 3, self._open)
            except NewsError:
                titles = []
            if titles:
                parts.append("In the news: " + "; ".join(titles) + ".")
                untrusted = True
        result = ToolResult.success(" ".join(parts))
        result.untrusted = untrusted
        return result
