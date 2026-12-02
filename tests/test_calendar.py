"""calendar tool, its briefing hook and its wiring. Google is faked: nothing leaves the machine."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs

import pytest
from pydantic import ValidationError

from app.agent.cancellation import CancelToken
from app.errors import ErrorType
from app.integrations.google import CALENDAR_EVENTS, CALENDAR_READONLY, GMAIL_READONLY, GoogleError
from app.security.risk import RiskLevel
from app.tools.base import ToolContext
from app.tools.calendar import EVENTS_URL, CalendarArgs, CalendarTool

IST = timezone(timedelta(hours=5, minutes=30))
NOW = datetime(2026, 12, 2, 9, 30, tzinfo=IST)  # a Wednesday morning


def at(day: int, hour: int, minute: int = 0) -> str:
    return datetime(2026, 12, day, hour, minute, tzinfo=IST).isoformat()


TODAY = [
    {"summary": "Office holiday party", "start": {"date": "2026-12-02"}, "end": {"date": "2026-12-03"}},
    {"summary": "Design review", "start": {"dateTime": at(2, 9)}, "end": {"dateTime": at(2, 10)}},
    {"summary": "Cancelled sync", "status": "cancelled", "start": {"dateTime": at(2, 11)}, "end": {"dateTime": at(2, 12)}},
    # Google may answer in UTC: 09:00Z is 2:30 PM in India
    {"summary": "Lunch with Asha", "start": {"dateTime": "2026-12-02T09:00:00Z"}, "end": {"dateTime": "2026-12-02T10:00:00Z"},
     "location": "Cafe Blue"},
    {"start": {"dateTime": at(2, 17)}, "end": {"dateTime": at(2, 17, 30)}},
]


class FakeGoogle:
    def __init__(self, scopes=(CALENDAR_EVENTS,), items=None, connected=True, error=None):
        self.scopes = set(scopes)
        self.items = TODAY if items is None else items
        self._connected = connected
        self.error = error
        self.calls: list[tuple[str, str, dict, dict | None]] = []

    def connected(self):
        return self._connected

    def has_scope(self, scope):
        return scope in self.scopes

    def request(self, method, url, *, params=None, body=None, timeout=10.0):
        self.calls.append((method, url, dict(params or {}), body))
        if self.error is not None:
            raise self.error
        if method == "POST":
            return {"id": "evt123", **(body or {})}
        return {"items": self.items}


@pytest.fixture
def ctx():
    return ToolContext(cancel=CancelToken(), timeout_s=20)


def tool_with(google=None):
    google = google or FakeGoogle()
    return CalendarTool(google, now=lambda: NOW), google


def run(tool, ctx, **kwargs):
    return tool.execute(CalendarArgs(**kwargs), ctx)


# --- access -------------------------------------------------------------------------------------

def test_not_connected(ctx):
    tool, google = tool_with(FakeGoogle(connected=False))
    result = run(tool, ctx, action="agenda")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED and "isn't connected" in result.message
    assert google.calls == []


def test_an_older_sign_in_without_calendar_asks_for_the_setup_again(ctx):
    tool, google = tool_with(FakeGoogle(scopes=(GMAIL_READONLY,)))
    result = run(tool, ctx, action="agenda")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED
    assert "--connect google" in result.message and google.calls == []
    assert not tool.available()


def test_read_only_access_reads_but_cannot_add(ctx):
    tool, google = tool_with(FakeGoogle(scopes=(CALENDAR_READONLY,)))
    assert run(tool, ctx, action="agenda").ok
    refused = run(tool, ctx, action="add", title="Gym", start="tomorrow 7 am")
    assert not refused.ok and all(method == "GET" for method, *_ in google.calls)


def test_risk_levels():
    tool, _ = tool_with()
    assert tool.assess_risk(CalendarArgs(action="agenda")) is RiskLevel.READ_ONLY
    assert tool.assess_risk(CalendarArgs(action="next")) is RiskLevel.READ_ONLY
    assert tool.assess_risk(CalendarArgs(action="add", title="x", start="5 pm")) is RiskLevel.LOW


# --- agenda -------------------------------------------------------------------------------------

def test_today(ctx):
    tool, google = tool_with()
    result = run(tool, ctx, action="agenda")
    assert result.ok and result.untrusted
    assert result.message == ("Today you have 4 events: all day Office holiday party; now until 10 AM Design review; "
                              "2:30 PM Lunch with Asha; 5 PM (no title).")
    method, url, params, _ = google.calls[0]
    assert (method, url) == ("GET", EVENTS_URL)
    assert params["timeMin"] == NOW.isoformat() and params["timeMax"] == "2026-12-03T00:00:00+05:30"
    assert params["singleEvents"] == "true" and params["orderBy"] == "startTime"
    lunch = result.data["events"][2]
    assert lunch == {"title": "Lunch with Asha", "all_day": False, "location": "Cafe Blue",
                     "start": "2026-12-02T14:30+05:30", "end": "2026-12-02T15:30+05:30"}


def test_finished_events_are_left_out(ctx):
    items = [{"summary": "Early call", "start": {"dateTime": at(2, 7)}, "end": {"dateTime": at(2, 8)}}]
    tool, _ = tool_with(FakeGoogle(items=items))
    result = run(tool, ctx, action="agenda")
    assert result.ok and result.message == "Nothing on your calendar for the rest of today." and result.data["events"] == []


def test_tomorrow_with_nothing_on(ctx):
    tool, google = tool_with(FakeGoogle(items=[]))
    result = run(tool, ctx, action="agenda", day="tomorrow")
    assert result.message == "Nothing on your calendar tomorrow."
    params = google.calls[0][2]
    assert params["timeMin"] == "2026-12-03T00:00:00+05:30" and params["timeMax"] == "2026-12-04T00:00:00+05:30"


@pytest.mark.parametrize("day, first, days", [
    ("friday", "2026-12-04", 1),
    ("next wednesday", "2026-12-09", 1),
    ("2026-12-25", "2026-12-25", 1),
    ("this week", "2026-12-02", 5),
    ("next week", "2026-12-07", 7),
])
def test_day_words(ctx, day, first, days):
    tool, google = tool_with(FakeGoogle(items=[]))
    result = run(tool, ctx, action="agenda", day=day)
    assert result.ok and result.data["from"] == first and result.data["days"] == days


def test_several_days_name_the_day_and_cap_what_is_spoken(ctx):
    items = [{"summary": f"Class {i}", "start": {"dateTime": at(3 + i // 3, 9 + i % 3)},
              "end": {"dateTime": at(3 + i // 3, 10 + i % 3)}} for i in range(9)]
    tool, _ = tool_with(FakeGoogle(items=items))
    result = run(tool, ctx, action="agenda", day="tomorrow", days=3)
    assert result.message.startswith("In the 3 days from tomorrow you have 9 events: Class 0, tomorrow at 9 AM;")
    assert "Class 3, Friday at 9 AM" in result.message and result.message.endswith("; and 3 more.")
    assert len(result.data["events"]) == 9


def test_a_day_it_does_not_understand(ctx):
    tool, google = tool_with()
    result = run(tool, ctx, action="agenda", day="sometime soonish")
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND and google.calls == []


def test_next_skips_all_day_events_and_ones_under_way(ctx):
    tool, _ = tool_with()
    result = run(tool, ctx, action="next")
    assert result.ok and result.message == "Next: Lunch with Asha, today at 2:30 PM."


# --- add ----------------------------------------------------------------------------------------

def test_add_an_event(ctx):
    tool, google = tool_with()
    result = run(tool, ctx, action="add", title="  Dentist  ", start="friday 4 pm", minutes=45, location="Smile Clinic")
    assert result.ok and result.message == 'Added "Dentist" to your calendar, Friday at 4 PM.'
    method, url, params, body = google.calls[0]
    assert (method, url, params) == ("POST", EVENTS_URL, {"sendUpdates": "none"})
    assert body == {"summary": "Dentist", "location": "Smile Clinic",
                    "start": {"dateTime": "2026-12-04T16:00:00+05:30"}, "end": {"dateTime": "2026-12-04T16:45:00+05:30"}}
    assert "attendees" not in body


def test_add_an_all_day_event(ctx):
    tool, google = tool_with()
    result = run(tool, ctx, action="add", title="Diwali shopping", start="2026-12-12", all_day=True)
    assert result.ok and "Saturday 12 December" in result.message
    assert google.calls[0][3]["start"] == {"date": "2026-12-12"} and google.calls[0][3]["end"] == {"date": "2026-12-13"}


@pytest.mark.parametrize("kwargs, words", [
    (dict(start="5 pm"), "call the event"),
    (dict(title="Gym"), "When is it"),
    (dict(title="Gym", start="whenever"), "didn't understand"),
    (dict(title="Gym", start="2026-12-01T10:00"), "already passed"),
])
def test_add_needs_a_title_and_a_future_time(ctx, kwargs, words):
    tool, google = tool_with()
    result = run(tool, ctx, action="add", **kwargs)
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND and words in result.message
    assert google.calls == []


def test_a_lost_connection_while_adding_does_not_invite_a_second_add(ctx):
    tool, _ = tool_with(FakeGoogle(error=GoogleError("slow", "timeout")))
    result = run(tool, ctx, action="add", title="Gym", start="tomorrow 7 am")
    assert not result.ok and "not sure the event was added" in result.message
    assert "try again" not in result.message.lower()


@pytest.mark.parametrize("kind, words", [("scope", "permission"), ("rate_limit", "limit"), ("network", "couldn't reach")])
def test_google_failures_reading(ctx, kind, words):
    tool, _ = tool_with(FakeGoogle(error=GoogleError("x", kind)))
    result = run(tool, ctx, action="agenda")
    assert not result.ok and words in result.message


def test_contract():
    spec = CalendarTool.spec()
    assert len(spec.description) < 120 and len(json.dumps(spec.input_schema)) + len(spec.description) < 1100
    with pytest.raises(ValidationError):
        CalendarArgs(action="delete")
    with pytest.raises(ValidationError):
        CalendarArgs(action="agenda", days=30)


# --- the briefing ---------------------------------------------------------------------------------

def test_briefing_reads_todays_calendar(ctx, tmp_path):
    from app.organizer import Organizer
    from app.tools.briefing import BriefingArgs, BriefingTool

    briefing = BriefingTool(Organizer(tmp_path / "organizer.json"), now=lambda: NOW.replace(tzinfo=None))
    briefing.calendar, _ = tool_with()
    result = briefing.execute(BriefingArgs(include=["schedule"]), ctx)
    assert "On your calendar: all day Office holiday party; now until 10 AM Design review;" in result.message
    assert "Nothing scheduled" not in result.message and result.untrusted


def test_briefing_without_calendar_or_when_google_fails(ctx, tmp_path):
    from app.organizer import Organizer
    from app.tools.briefing import BriefingArgs, BriefingTool

    briefing = BriefingTool(Organizer(tmp_path / "organizer.json"), now=lambda: NOW.replace(tzinfo=None))
    plain = briefing.execute(BriefingArgs(include=["schedule"]), ctx)
    briefing.calendar, google = tool_with(FakeGoogle(scopes=()))
    no_scope = briefing.execute(BriefingArgs(include=["schedule"]), ctx)
    assert google.calls == []  # not connected for calendar: no network at all
    briefing.calendar, _ = tool_with(FakeGoogle(error=GoogleError("down", "network")))
    failing = briefing.execute(BriefingArgs(include=["schedule"]), ctx)
    for result in (plain, no_scope, failing):
        assert result.ok and "Nothing scheduled for the rest of today." in result.message


# --- wiring ---------------------------------------------------------------------------------------

def test_registered_routed_and_linked_to_the_briefing(tmp_path, monkeypatch):
    from app.agent.routing import ToolRouter
    from app.config.settings import Settings
    from app.tools.registry import build_default_registry

    monkeypatch.setattr(Settings, "data_dir", property(lambda self: tmp_path))  # never touch the real data
    registry = build_default_registry(Settings())
    assert "calendar" in registry
    assert registry.get("briefing").calendar is registry.get("calendar")
    router = ToolRouter(registry)
    for text in ("what's on my calendar tomorrow", "when is my next meeting", "add a dentist appointment on friday",
                 "am I free at 4", "what's my agenda this week"):
        assert "accounts" in router.initial_groups(text), text
