"""YouTube lookups through the YouTube Data API v3 (read-only).

One tool, `youtube`: search videos, describe one video, and read the signed-in account's own
channel, subscriptions and liked videos. It only ever reads; the OAuth scope Jarvis holds for it is
`youtube.readonly`, so nothing here can like, comment, subscribe or upload.

Quota: the API allows 10,000 units a day. `search` costs 100 units, everything else about 1, so a
lookup by id is always preferred over a search (a link given as the search text is turned into an id
lookup, and the second call that adds view counts and durations costs 1).

Titles and channel names are written by strangers, so every result is marked untrusted, control and
invisible characters are removed, and spoken messages carry them only as short quoted data.

All network access goes through an injectable `GoogleClient`, so tests use a fake and importing
this module never touches the disk or the network.
"""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from datetime import datetime
from typing import Any, Literal
from urllib.parse import parse_qs, urlsplit

from pydantic import Field

from app.errors import ErrorType
from app.integrations.google import YOUTUBE_READONLY, GoogleClient, GoogleError
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult

log = logging.getLogger("jarvis.tools.youtube")

API = "https://www.googleapis.com/youtube/v3"
_REQUEST_TIMEOUT_S = 10.0
_MAX_RESULTS_CAP = 25
_TITLE_MAX, _CHANNEL_MAX = 100, 60
_SPOKEN_TITLE_MAX, _SPOKEN_CHANNEL_MAX = 70, 40


# ---------------------------------------------------------------------------
# Text hygiene
# ---------------------------------------------------------------------------

_LINE_BREAKS = "\t\n\r\x0b\x0c\x85\u2028\u2029"
_SPACES = re.compile(r"\s+")


def _tidy(value: Any, limit: int) -> str:
    """Text from outside, made safe to speak or store: control, format (zero-width, bidi) and
    surrogate characters are dropped, line breaks and runs of spaces become one space, and the
    result is cut at `limit` characters."""
    text = value if isinstance(value, str) else ("" if value is None else str(value))
    text = "".join(
        " " if ch in _LINE_BREAKS else "" if unicodedata.category(ch) in ("Cc", "Cf", "Cs") else ch
        for ch in text
    )
    text = _SPACES.sub(" ", text).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _quote(value: Any, limit: int) -> str:
    """Outside text as quoted data in a spoken sentence. Inner double quotes become single quotes,
    so the text cannot close the quotation and pose as part of the sentence."""
    return '"' + _tidy(value, limit).replace('"', "'") + '"'


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


def _count(value: Any) -> int | None:
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def _approx(number: int) -> str:
    """A count as it is said aloud: 532 thousand, 1.2 million."""
    if number < 1000:
        return str(number)
    for unit, size in (("thousand", 10**3), ("million", 10**6), ("billion", 10**9)):
        amount = number / size
        if amount < 999.5 or unit == "billion":  # 999,600 is "1 million", not "1000 thousand"
            text = f"{amount:.1f}" if amount < 10 else f"{amount:.0f}"
            return f"{text.removesuffix('.0')} {unit}"
    return str(number)  # unreachable


def _counted(number: int | None, noun: str) -> str:
    """'1.2 million views', '1 like'; an empty string when the number is unknown."""
    if number is None:
        return ""
    return f"{_approx(number)} {noun}" + ("" if number == 1 else "s")


def _join(parts: list[str]) -> str:
    parts = [p for p in parts if p]
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


# ---------------------------------------------------------------------------
# Durations and dates
# ---------------------------------------------------------------------------

_ISO_DURATION = re.compile(
    r"^P(?:(?P<w>\d+)W)?(?:(?P<d>\d+)D)?(?:T(?:(?P<h>\d+)H)?(?:(?P<m>\d+)M)?(?:(?P<s>\d+(?:\.\d+)?)S)?)?$"
)


def parse_iso_duration(text: Any) -> int | None:
    """Seconds in an ISO-8601 duration such as 'PT1H2M3S' or 'P1DT2H'. None when it isn't one or
    when it is empty ('PT', 'P')."""
    if not isinstance(text, str):
        return None
    match = _ISO_DURATION.match(text.strip().upper())
    if not match or not any(match.group(g) for g in ("w", "d", "h", "m", "s")):
        return None
    parts = {k: float(v) if v else 0.0 for k, v in match.groupdict().items()}
    return int(round(parts["w"] * 604800 + parts["d"] * 86400 + parts["h"] * 3600 + parts["m"] * 60 + parts["s"]))


def spoken_duration(text: Any) -> str:
    """'PT1H2M3S' -> '1 hour 2 minutes': the two largest units, zero units left out. A live stream
    ('P0D') or an unreadable value gives ''."""
    total = parse_iso_duration(text)
    if not total:
        return ""
    days, rest = divmod(total, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, seconds = divmod(rest, 60)
    units = [(days, "day"), (hours, "hour"), (minutes, "minute"), (seconds, "second")]
    for index, (amount, _) in enumerate(units):
        if amount:
            chosen = [(a, n) for a, n in units[index:index + 2] if a]
            return " ".join(f"{a} {n}" + ("" if a == 1 else "s") for a, n in chosen)
    return ""


def _parse_date(value: Any):
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _iso_date(value: Any) -> str:
    day = _parse_date(value)
    return day.isoformat() if day else ""


def _spoken_date(value: Any) -> str:
    day = _parse_date(value)
    return f"{day.day} {day.strftime('%B %Y')}" if day else ""


# ---------------------------------------------------------------------------
# Video links
# ---------------------------------------------------------------------------

_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_PATH_PREFIXES = ("shorts", "embed", "live", "v", "e")


def _is_youtube_host(host: str) -> bool:
    return (host in ("youtube.com", "youtube-nocookie.com", "youtu.be")
            or host.endswith((".youtube.com", ".youtube-nocookie.com", ".youtu.be")))


def parse_video_id(text: str | None, *, allow_bare: bool = True) -> str | None:
    """The 11-character video id in `text`, or None. Accepts a bare id (when `allow_bare`) and
    watch?v=, youtu.be/, shorts/, embed/, live/ and v/ links on youtube.com, its m., www. and
    music. hosts and youtube-nocookie.com, with or without the scheme. Other hosts are refused,
    including look-alikes such as youtube.com.evil.example or youtube.com@evil.example."""
    candidate = (text or "").strip()
    if not candidate or len(candidate) > 500 or any(ord(ch) < 32 for ch in candidate):
        return None
    if _VIDEO_ID.match(candidate):
        return candidate if allow_bare else None
    if candidate.startswith("//"):
        candidate = "https:" + candidate
    elif "://" not in candidate:
        candidate = "https://" + candidate
    try:
        parts = urlsplit(candidate)
        host = (parts.hostname or "").lower().rstrip(".")
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not _is_youtube_host(host):
        return None
    segments = [s for s in parts.path.split("/") if s]
    if host == "youtu.be" or host.endswith(".youtu.be"):
        found = segments[0] if segments else ""
        return found if _VIDEO_ID.match(found) else None
    if segments[:1] == ["watch"] and len(segments) == 1:
        for value in parse_qs(parts.query).get("v", []):
            if _VIDEO_ID.match(value):
                return value
        return None
    if len(segments) == 2 and segments[0] in _PATH_PREFIXES and _VIDEO_ID.match(segments[1]):
        return segments[1]
    return None


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------

# Spoken aloud, so short and plain. None of them says "try again": a model once "fixed" such
# wording by retrying and opening extra windows.
_FAILURES: dict[str, tuple[str, ErrorType]] = {
    "not_connected": ("Google isn't connected yet. Run the Google setup once on this laptop.",
                      ErrorType.PERMISSION_DENIED),
    "scope": ("Google hasn't given me permission for that. Run the Google setup again to grant it.",
              ErrorType.PERMISSION_DENIED),
    "auth": ("Google no longer accepts the saved sign-in. Run the Google setup once on this laptop.",
             ErrorType.PERMISSION_DENIED),
    "quota": ("YouTube's daily limit is used up.", ErrorType.NETWORK),
    "rate_limit": ("Google's limit was reached for now.", ErrorType.NETWORK),
    "network": ("I couldn't reach Google.", ErrorType.NETWORK),
    "timeout": ("I couldn't reach Google.", ErrorType.TIMEOUT),
    "server": ("I couldn't reach Google.", ErrorType.NETWORK),
    "bad_request": ("Google didn't accept that request.", ErrorType.INVALID_COMMAND),
    "not_found": ("I couldn't find that on YouTube.", ErrorType.NOT_FOUND),
}
_UNKNOWN_FAILURE = ("Something went wrong with Google.", ErrorType.TOOL_FAILURE)


def google_failure(exc: GoogleError) -> ToolResult:
    """The spoken failure for a GoogleError. The exception's own text is never spoken."""
    message, error_type = _FAILURES.get(getattr(exc, "kind", ""), _UNKNOWN_FAILURE)
    return ToolResult.failure(message, error_type)


class _Budget:
    """Wall-clock allowance for one call: no request gets more than 10 s, the whole call never
    outlasts the executor's timeout, and every request is a cancellation checkpoint."""

    def __init__(self, ctx: ToolContext, reserve_s: float = 2.0):
        self.ctx = ctx
        self.deadline = time.monotonic() + max(3.0, ctx.timeout_s - reserve_s)

    def next_timeout(self) -> float:
        self.ctx.cancel.raise_if_cancelled()
        left = self.deadline - time.monotonic()
        if left < 1.0:
            raise GoogleError("The call ran out of time.", "timeout")
        return min(_REQUEST_TIMEOUT_S, left)


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------

class YouTubeArgs(ToolArgs):
    action: Literal["search", "video", "channel", "subscriptions", "liked"] = Field(
        ..., description="'channel' is the user's own channel.")
    query: str | None = Field(None, max_length=200, description="Search words, for search.")
    video: str | None = Field(None, max_length=300, description="Video link or 11-character id.")


def _ok(message: str, **data: Any) -> ToolResult:
    result = ToolResult.success(message, **data)
    result.untrusted = True  # titles and channel names are written by strangers
    return result


def _watch_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def _items(response: Any) -> list[dict[str, Any]]:
    items = response.get("items") if isinstance(response, dict) else None
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def _sub(node: Any, key: str) -> dict[str, Any]:
    value = node.get(key) if isinstance(node, dict) else None
    return value if isinstance(value, dict) else {}


class YouTubeTool(Tool):
    name = "youtube"
    description = ("YouTube: search videos, look up one video by link or id, or read the user's own channel, "
                   "subscriptions and liked videos. Prefer a link or id over search (it uses quota).")
    risk_level = RiskLevel.READ_ONLY
    parallel_safe = True  # lookups only
    Args = YouTubeArgs
    timeout_s = 30.0

    def __init__(self, client: GoogleClient | None = None, max_results: int = 5):
        self._client = client
        self.max_results = max(1, min(int(max_results), _MAX_RESULTS_CAP))

    @property
    def client(self) -> GoogleClient:
        if self._client is None:  # created on first use, so importing this module touches nothing
            self._client = GoogleClient()
        return self._client

    def describe(self, args: YouTubeArgs) -> str:
        return f"look up {args.action} on YouTube"

    # -- entry point ------------------------------------------------------------------------

    def execute(self, args: YouTubeArgs, ctx: ToolContext) -> ToolResult:
        budget = _Budget(ctx)
        query = _tidy(args.query, 200)
        video_id: str | None = None
        if args.action == "search":
            if not query:
                return ToolResult.failure("Tell me what to search YouTube for.", ErrorType.INVALID_COMMAND)
            # A link used as search text is a lookup by id, which costs 1 unit instead of 100.
            video_id = parse_video_id(query, allow_bare=False)
        elif args.action == "video":
            reference = (args.video or args.query or "").strip()
            video_id = parse_video_id(reference)
            if video_id is None:
                return ToolResult.failure(
                    "That isn't a YouTube video link or id. Use search to find a video by its title.",
                    ErrorType.INVALID_COMMAND)

        if not self.client.connected():
            return google_failure(GoogleError("Not connected.", "not_connected"))
        if not self.client.has_scope(YOUTUBE_READONLY):
            return google_failure(GoogleError("Missing scope.", "scope"))
        try:
            if video_id is not None:
                return self._video(video_id, budget)
            if args.action == "search":
                return self._search(query, budget)
            if args.action == "channel":
                return self._channel(budget)
            if args.action == "subscriptions":
                return self._subscriptions(budget)
            return self._liked(budget)
        except GoogleError as exc:
            log.info("YouTube request failed: %s: %s", exc.kind, _tidy(str(exc), 200))
            return google_failure(exc)

    def _get(self, budget: _Budget, path: str, params: dict[str, Any]) -> dict[str, Any]:
        return self.client.request("GET", f"{API}/{path}", params=params, timeout=budget.next_timeout())

    # -- rows -------------------------------------------------------------------------------

    @staticmethod
    def _row(item: dict[str, Any], video_id: str) -> dict[str, Any]:
        snippet, stats, details = _sub(item, "snippet"), _sub(item, "statistics"), _sub(item, "contentDetails")
        duration = details.get("duration")
        return {
            "id": video_id,
            "title": _tidy(snippet.get("title"), _TITLE_MAX),
            "channel": _tidy(snippet.get("channelTitle"), _CHANNEL_MAX),
            "views": _count(stats.get("viewCount")),
            "duration": spoken_duration(duration),
            "published": _iso_date(snippet.get("publishedAt")),
            "url": _watch_url(video_id),
        }

    # -- search -----------------------------------------------------------------------------

    def _search(self, query: str, budget: _Budget) -> ToolResult:
        response = self._get(budget, "search", {
            "part": "snippet", "type": "video", "q": query, "maxResults": self.max_results})
        found: dict[str, dict[str, Any]] = {}
        for item in _items(response):
            video_id = _sub(item, "id").get("videoId")
            if isinstance(video_id, str) and _VIDEO_ID.match(video_id) and video_id not in found:
                found[video_id] = item
        if not found:
            return _ok("I found no videos for that search.", results=[])

        extra: dict[str, dict[str, Any]] = {}
        try:  # views and durations: one more unit of quota, and optional
            details = self._get(budget, "videos", {
                "part": "snippet,statistics,contentDetails", "id": ",".join(found)})
            for item in _items(details):
                if isinstance(item.get("id"), str):
                    extra[item["id"]] = item
        except GoogleError as exc:
            if exc.kind in ("not_connected", "scope", "auth"):
                raise
            log.info("YouTube details unavailable: %s", exc.kind)

        rows = [self._row({**item, **extra.get(video_id, {}),
                           "snippet": {**_sub(item, "snippet"), **_sub(extra.get(video_id, {}), "snippet")}},
                          video_id)
                for video_id, item in found.items()]
        top = rows[0]
        sentence = f"Top result: {_quote(top['title'], _SPOKEN_TITLE_MAX)} by {_quote(top['channel'], _SPOKEN_CHANNEL_MAX)}"
        views = _counted(top["views"], "view")
        return _ok(sentence + (f", {views}." if views else "."), query=query, results=rows)

    # -- one video --------------------------------------------------------------------------

    def _video(self, video_id: str, budget: _Budget) -> ToolResult:
        response = self._get(budget, "videos", {"part": "snippet,statistics,contentDetails", "id": video_id})
        items = _items(response)
        if not items:
            return ToolResult.failure("I couldn't find that video.", ErrorType.NOT_FOUND)
        item = items[0]
        stats = _sub(item, "statistics")
        row = self._row(item, video_id)
        row["likes"] = _count(stats.get("likeCount"))        # hidden when the owner turned them off
        row["comments"] = _count(stats.get("commentCount"))  # missing when comments are off
        title, channel = _quote(row["title"], _SPOKEN_TITLE_MAX), _quote(row["channel"], _SPOKEN_CHANNEL_MAX)
        numbers = _join([_counted(row["views"], "view"), _counted(row["likes"], "like"),
                         _counted(row["comments"], "comment")])
        sentences = [f"{title} by {channel}."]
        if numbers:
            sentences.append(f"It has {numbers}.")
        if row["duration"]:
            sentences.append(f"It runs {row['duration']}.")
        published = _spoken_date(_sub(item, "snippet").get("publishedAt"))
        if published:
            sentences.append(f"Published {published}.")
        return _ok(" ".join(sentences), **row)

    # -- the signed-in account --------------------------------------------------------------

    def _channel(self, budget: _Budget) -> ToolResult:
        response = self._get(budget, "channels", {"part": "snippet,statistics", "mine": "true"})
        items = _items(response)
        if not items:
            return _ok("This Google account has no YouTube channel.", channel=None)
        item = items[0]
        snippet, stats = _sub(item, "snippet"), _sub(item, "statistics")
        hidden = bool(stats.get("hiddenSubscriberCount"))
        channel = {
            "id": _tidy(item.get("id"), 40),
            "title": _tidy(snippet.get("title"), _CHANNEL_MAX),
            "handle": _tidy(snippet.get("customUrl"), 60),
            "subscribers": None if hidden else _count(stats.get("subscriberCount")),
            "subscribers_hidden": hidden,
            "videos": _count(stats.get("videoCount")),
            "views": _count(stats.get("viewCount")),
        }
        numbers = _join([
            "" if hidden else _counted(channel["subscribers"], "subscriber"),
            _counted(channel["videos"], "video"),
            _counted(channel["views"], "view"),
        ])
        sentences = [f"Your channel is {_quote(channel['title'], _SPOKEN_CHANNEL_MAX)}."]
        if numbers:
            sentences.append(f"It has {numbers}.")
        if hidden:
            sentences.append("Its subscriber count is hidden.")
        return _ok(" ".join(sentences), **channel)

    def _subscriptions(self, budget: _Budget) -> ToolResult:
        response = self._get(budget, "subscriptions", {
            "part": "snippet", "mine": "true", "maxResults": self.max_results, "order": "relevance"})
        rows = []
        for item in _items(response):
            snippet = _sub(item, "snippet")
            title = _tidy(snippet.get("title"), _CHANNEL_MAX)
            if title:
                rows.append({"channel_id": _tidy(_sub(snippet, "resourceId").get("channelId"), 40), "title": title})
        total = _count(_sub(response, "pageInfo").get("totalResults"))
        total = max(total, len(rows)) if total is not None else len(rows)
        if not rows:
            return _ok("You aren't subscribed to any channels.", total=0, subscriptions=[])
        names = _join([_quote(r["title"], _SPOKEN_CHANNEL_MAX) for r in rows[:3]])
        return _ok(f"You follow {_plural(total, 'channel')}. The first few are {names}.",
                   total=total, subscriptions=rows)

    def _liked(self, budget: _Budget) -> ToolResult:
        response = self._get(budget, "videos", {
            "part": "snippet", "myRating": "like", "maxResults": self.max_results})
        rows = []
        for item in _items(response):
            video_id = item.get("id")
            if isinstance(video_id, str) and _VIDEO_ID.match(video_id):
                snippet = _sub(item, "snippet")
                rows.append({"id": video_id, "title": _tidy(snippet.get("title"), _TITLE_MAX),
                             "channel": _tidy(snippet.get("channelTitle"), _CHANNEL_MAX),
                             "url": _watch_url(video_id)})
        if not rows:
            return _ok("You have no liked videos.", videos=[])
        first = rows[0]
        return _ok(f"I found {_plural(len(rows), 'liked video')}. The first is "
                   f"{_quote(first['title'], _SPOKEN_TITLE_MAX)} by {_quote(first['channel'], _SPOKEN_CHANNEL_MAX)}.",
                   videos=rows)
