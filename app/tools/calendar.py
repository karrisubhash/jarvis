"""`calendar`: the user's Google Calendar - what's on (today, tomorrow, a day, the week), the next event,
and adding an event.

Uses the same Google sign-in as Gmail (`python -m app.main --connect google`), with the calendar.events
scope. A sign-in made before calendar support existed lacks that scope, so the tool says to run the setup
once more. Only the primary calendar is used. Events are added with no guests, so nothing is sent to
anyone; there is no delete. Event titles can come from other people's invitations, so results are
marked untrusted.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, time as dtime, timedelta
from typing import Any, Callable, Literal

from pydantic import Field

from app.errors import ErrorType
from app.integrations.google import CALENDAR_EVENTS, CALENDAR_READONLY, GoogleClient, GoogleError
from app.organizer import parse_when
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.email import google_failure
from app.tools.web import _tidy

log = logging.getLogger("jarvis.tools.calendar")

EVENTS_URL = "https://www.googleapis.com/calendar/v3/calendars/primary/events"
MAX_EVENTS = 50
SPOKEN_EVENTS = 6

_DAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6}


class CalendarArgs(ToolArgs):
    action: Literal["agenda", "next", "add"]
    day: str | None = Field(None, max_length=40,
                            description="agenda: today, tomorrow, a weekday, this/next week or YYYY-MM-DD.")
    days: int = Field(1, ge=1, le=14, description="agenda: how many days from day.")
    title: str | None = Field(None, max_length=200, description="add: event title.")
    start: str | None = Field(None, max_length=60, description="add: 'friday 4 pm' or YYYY-MM-DDTHH:MM.")
    minutes: int = Field(60, ge=5, le=1440, description="add: length.")
    all_day: bool = Field(False, description="add: all-day event on start's date.")
    location: str | None = Field(None, max_length=200)


class CalendarTool(Tool):
    name = "calendar"
    description = "The user's Google Calendar: agenda for a day or week, the next event, or add an event."
    risk_level = RiskLevel.READ_ONLY  # adding is LOW, see assess_risk
    Args = CalendarArgs
    timeout_s = 20.0

    def __init__(self, client: GoogleClient, now: Callable[[], datetime] | None = None):
        self.client = client
        self._now = now or (lambda: datetime.now().astimezone())

    def assess_risk(self, args: CalendarArgs) -> RiskLevel:
        # Adding writes to the user's own calendar only: no guests, no invitations sent.
        return RiskLevel.LOW if args.action == "add" else RiskLevel.READ_ONLY

    def describe(self, args: CalendarArgs) -> str:
        if args.action == "add":
            return f"add \"{_tidy(args.title or 'an event', 60)}\" to your calendar ({_tidy(args.start or '', 40)})"
        return "check your calendar"

    def available(self) -> bool:
        """Connected with a calendar scope. A local check: no network."""
        try:
            return self.client.connected() and (self.client.has_scope(CALENDAR_EVENTS)
                                                or self.client.has_scope(CALENDAR_READONLY))
        except Exception:
            return False

    # -- running ----------------------------------------------------------------------------

    def execute(self, args: CalendarArgs, ctx: ToolContext) -> ToolResult:
        if not self.client.connected():
            return google_failure(GoogleError("Not connected.", "not_connected"))
        writing = args.action == "add"
        if not (self.client.has_scope(CALENDAR_EVENTS) or (not writing and self.client.has_scope(CALENDAR_READONLY))):
            return ToolResult.failure("Google hasn't given me access to your calendar yet. Run the Google setup "
                                      "once more (python -m app.main --connect google) to add it.",
                                      ErrorType.PERMISSION_DENIED)
        now = self._now()
        try:
            if args.action == "add":
                return self._add(args, now)
            if args.action == "next":
                return self._next(now)
            return self._agenda(args, now, ctx)
        except GoogleError as exc:
            if exc.kind == "not_found":
                return ToolResult.failure("I couldn't find your calendar.", ErrorType.NOT_FOUND)
            if writing and exc.kind in ("timeout", "network", "server"):
                # It may have been added before the connection dropped: adding again could make two.
                return ToolResult.failure("I couldn't reach Google, so I'm not sure the event was added. "
                                          "Check your calendar.", ErrorType.NETWORK)
            return google_failure(exc)

    # -- reading ------------------------------------------------------------------------------

    def events_between(self, start: datetime, end: datetime, limit: int = MAX_EVENTS) -> list[dict[str, Any]]:
        data = self.client.request("GET", EVENTS_URL, params={
            "timeMin": _rfc3339(start), "timeMax": _rfc3339(end), "singleEvents": "true",
            "orderBy": "startTime", "maxResults": limit})
        events = []
        for item in data.get("items") or []:
            event = _event(item, start.tzinfo)
            if event is not None:
                events.append(event)
        return events

    def today_lines(self, now: datetime | None = None) -> list[str]:
        """What's left of today, as short spoken pieces ("10 AM Standup"), for the briefing."""
        now = now or self._now()
        end = datetime.combine(now.date(), dtime.max).replace(tzinfo=now.tzinfo)
        return [_say(e, now, with_day=False) for e in self.events_between(now, end, 10) if e["end"] > now]

    def _agenda(self, args: CalendarArgs, now: datetime, ctx: ToolContext) -> ToolResult:
        first, days, label = _day_range(args.day, args.days, now)
        if first is None:
            return ToolResult.failure("Which day? Say today, tomorrow, a weekday or a date.",
                                      ErrorType.INVALID_COMMAND)
        start = datetime.combine(first, dtime.min).replace(tzinfo=now.tzinfo)
        if first == now.date():
            start = now  # what's left of today, including anything happening now
        end = datetime.combine(first + timedelta(days=days), dtime.min).replace(tzinfo=now.tzinfo)
        ctx.cancel.raise_if_cancelled()
        events = [e for e in self.events_between(start, end) if e["end"] > start]
        data = {"events": [_public(e) for e in events], "from": first.isoformat(), "days": days}
        if not events:
            rest = " for the rest of today" if label == "today" else f" {label}"
            result = ToolResult.success(f"Nothing on your calendar{rest}.", **data)
        else:
            spoken = [_say(e, now, with_day=days > 1) for e in events[:SPOKEN_EVENTS]]
            more = len(events) - len(spoken)
            count = f"{len(events)} event{'s' if len(events) != 1 else ''}"
            text = f"{label[0].upper() + label[1:]} you have {count}: " + "; ".join(spoken)
            text += f"; and {more} more." if more > 0 else "."
            result = ToolResult.success(text, **data)
        result.untrusted = True
        return result

    def _next(self, now: datetime) -> ToolResult:
        events = [e for e in self.events_between(now, now + timedelta(days=30), 15) if e["start"] >= now or e["all_day"]]
        events = [e for e in events if not e["all_day"]] or events
        if not events:
            result = ToolResult.success("Nothing on your calendar in the next 30 days.", events=[])
        else:
            event = events[0]
            result = ToolResult.success(f"Next: {_say(event, now, with_day=True)}.", events=[_public(event)])
        result.untrusted = True
        return result

    # -- adding -------------------------------------------------------------------------------

    def _add(self, args: CalendarArgs, now: datetime) -> ToolResult:
        title = " ".join((args.title or "").split())
        if not title:
            return ToolResult.failure("What should I call the event?", ErrorType.INVALID_COMMAND)
        if not (args.start or "").strip():
            return ToolResult.failure("When is it?", ErrorType.INVALID_COMMAND)
        body: dict[str, Any] = {"summary": title}
        if args.location:
            body["location"] = " ".join(args.location.split())
        if args.all_day:
            first, _, _ = _day_range(args.start, 1, now)
            if first is None:
                return ToolResult.failure("Which day is it on?", ErrorType.INVALID_COMMAND)
            body["start"] = {"date": first.isoformat()}
            body["end"] = {"date": (first + timedelta(days=1)).isoformat()}
            when = _say_day(first, now.date())
        else:
            moment = parse_when(args.start or "", now.replace(tzinfo=None))
            if moment is None:
                return ToolResult.failure("I didn't understand when it is. Say a day and a time, like Friday at 4 pm.",
                                          ErrorType.INVALID_COMMAND)
            start = moment.replace(tzinfo=now.tzinfo)
            if start < now - timedelta(minutes=5):
                return ToolResult.failure("That time has already passed.", ErrorType.INVALID_COMMAND)
            end = start + timedelta(minutes=args.minutes)
            body["start"] = {"dateTime": _rfc3339(start)}
            body["end"] = {"dateTime": _rfc3339(end)}
            when = f"{_say_day(start.date(), now.date())} at {_clock(start)}"
        created = self.client.request("POST", EVENTS_URL, body=body, params={"sendUpdates": "none"})
        return ToolResult.success(f"Added \"{_tidy(title, 80)}\" to your calendar, {when}.",
                                  id=str(created.get("id") or ""), title=title, start=body["start"], end=body["end"])


# -- helpers ----------------------------------------------------------------------------------

def _rfc3339(moment: datetime) -> str:
    if moment.tzinfo is None:
        moment = moment.astimezone()
    return moment.isoformat(timespec="seconds")


def _event(item: Any, zone: Any = None) -> dict[str, Any] | None:
    """A Google event as {title, start, end, all_day, location}, or None for cancelled or odd ones.
    Times become aware datetimes in `zone` (default: this computer's); all-day events start at midnight."""
    zone = zone or datetime.now().astimezone().tzinfo
    if not isinstance(item, dict) or item.get("status") == "cancelled":
        return None
    start, end = item.get("start") or {}, item.get("end") or {}
    try:
        if start.get("dateTime"):
            begin = datetime.fromisoformat(str(start["dateTime"]).replace("Z", "+00:00")).astimezone(zone)
            finish = datetime.fromisoformat(str(end.get("dateTime") or start["dateTime"]).replace("Z", "+00:00")).astimezone(zone)
            all_day = False
        elif start.get("date"):
            begin = datetime.combine(date.fromisoformat(str(start["date"])), dtime.min).replace(tzinfo=zone)
            finish = datetime.combine(date.fromisoformat(str(end.get("date") or start["date"])), dtime.min).replace(tzinfo=zone)
            all_day = True
        else:
            return None
    except (TypeError, ValueError):
        return None
    return {"title": _tidy(str(item.get("summary") or "(no title)"), 100), "start": begin, "end": finish,
            "all_day": all_day, "location": _tidy(str(item.get("location") or ""), 80)}


def _public(event: dict[str, Any]) -> dict[str, Any]:
    out = {"title": event["title"], "all_day": event["all_day"], "location": event["location"]}
    if event["all_day"]:
        out["date"] = event["start"].date().isoformat()
    else:
        out["start"] = event["start"].isoformat(timespec="minutes")
        out["end"] = event["end"].isoformat(timespec="minutes")
    return out


def _clock(moment: datetime) -> str:
    return moment.strftime("%I:%M %p").lstrip("0").replace(":00 ", " ")


def _say_day(day: date, today: date) -> str:
    delta = (day - today).days
    if delta == 0:
        return "today"
    if delta == 1:
        return "tomorrow"
    if 1 < delta < 7:
        return day.strftime("%A")
    return f"{day.strftime('%A')} {day.day} {day.strftime('%B')}"


def _say(event: dict[str, Any], now: datetime, with_day: bool) -> str:
    title = event["title"]
    day = _say_day(event["start"].date(), now.date()) if with_day else ""
    if event["all_day"]:
        when = f"{day} all day" if day else "all day"
    elif event["start"] <= now < event["end"]:
        when = f"now until {_clock(event['end'])}"
    else:
        when = f"{day} at {_clock(event['start'])}" if day else _clock(event["start"])
    return f"{when} {title}" if not with_day else f"{title}, {when}"


def _day_range(text: str | None, days: int, now: datetime) -> tuple[date | None, int, str]:
    """(first day, number of days, spoken label) for 'today', 'tomorrow', 'friday', 'next week',
    'this week', 'YYYY-MM-DD' or a date-time; (None, ...) when not understood."""
    today = now.date()
    raw = " ".join((text or "today").lower().replace(",", " ").split())
    if raw in ("", "today", "now", "tonight", "this evening", "this morning"):
        return today, days, "today" if days == 1 else f"in the next {days} days"
    if raw == "tomorrow":
        return today + timedelta(days=1), days, "tomorrow" if days == 1 else f"in the {days} days from tomorrow"
    if raw == "day after tomorrow":
        first = today + timedelta(days=2)
        return first, days, first.strftime("on %A")
    if raw in ("this week", "the week", "week"):
        return today, 7 - today.weekday(), "this week"
    if raw == "next week":
        first = today + timedelta(days=7 - today.weekday())
        return first, 7, "next week"
    match = re.fullmatch(r"(?:on |this |next )?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", raw)
    if match:
        ahead = (_DAYS[match.group(1)] - today.weekday()) % 7
        if ahead == 0 and raw.startswith("next "):
            ahead = 7
        first = today + timedelta(days=ahead)
        return first, days, "today" if ahead == 0 else f"on {first.strftime('%A')}"
    iso = re.match(r"(\d{4}-\d{2}-\d{2})", raw)
    if iso:
        try:
            first = date.fromisoformat(iso.group(1))
        except ValueError:
            return None, days, ""
        return first, days, "today" if first == today else f"on {_say_day(first, today)}"
    moment = parse_when(raw, now.replace(tzinfo=None))  # "friday 4 pm" for an all-day add
    if moment is not None:
        return moment.date(), days, f"on {_say_day(moment.date(), today)}"
    return None, days, ""
