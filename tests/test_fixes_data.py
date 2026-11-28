"""Regression tests for the data-tool audit fixes: organizer storage and time parsing, calculator limits, world
clock, web fetching (gzip bomb, DNS rebinding), CSV output and exchange rates. Fixed times, temp folders, fake
resolvers and connections: no network, never the real data folder."""

from __future__ import annotations

import csv
import gzip
import http.client
import io
import json
import os
import socket
import time
import tracemalloc
import urllib.request
from datetime import datetime
from types import SimpleNamespace

import pytest

from app import calc, currency, memory, worldclock
from app.agent.cancellation import CancelToken
from app.organizer import Organizer, parse_duration, parse_when
from app.routines import RoutineStore
from app.tools import web
from app.tools.base import ToolContext
from app.tools.document import DocumentArgs, DocumentTool
from app.tools.organizer import CalculateArgs, CalculateTool, ReminderArgs, ReminderTool
from tests.test_web import PUBLIC_IP, FakeResponse, resolver_for

FRIDAY_NIGHT = datetime(2026, 11, 20, 21, 0, 0)


class Clock:
    def __init__(self, moment: datetime):
        self.t = moment.timestamp()

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


@pytest.fixture
def ctx():
    return ToolContext(cancel=CancelToken(), timeout_s=30)


def _locked(monkeypatch):
    def replace(src, dst):
        raise PermissionError(13, "The process cannot access the file because it is being used by another process")

    monkeypatch.setattr(memory.os, "replace", replace)
    monkeypatch.setattr(memory.time, "sleep", lambda seconds: None)


# -- saving: a locked file must not lose a timer or crash the voice loop ---------------------------------------

def test_a_locked_file_neither_loses_a_due_timer_nor_raises(tmp_path, monkeypatch):
    clock = Clock(FRIDAY_NIGHT)
    organizer = Organizer(tmp_path / "organizer.json", clock=clock)
    organizer.add("timer", "", clock() + 60, seconds=60)
    clock.advance(120)
    real_replace = os.replace
    _locked(monkeypatch)
    assert organizer.has_due()
    due = organizer.pop_due()
    assert [item.kind for item, _ in due] == ["timer"] and organizer.upcoming() == []
    monkeypatch.setattr(memory.os, "replace", real_replace)
    organizer._next_try = 0.0
    assert organizer.pop_due() == []
    assert json.loads((tmp_path / "organizer.json").read_text(encoding="utf-8"))["reminders"] == []


def test_a_failed_save_is_not_retried_on_every_look(tmp_path, monkeypatch):
    clock = Clock(FRIDAY_NIGHT)
    organizer = Organizer(tmp_path / "organizer.json", clock=clock)
    organizer.add("reminder", "a", clock() + 60)
    clock.advance(120)
    saves = []
    monkeypatch.setattr(organizer, "_save", lambda: saves.append(1) or (_ for _ in ()).throw(OSError("locked")))
    organizer.pop_due()
    for _ in range(5):
        organizer.pop_due()
    assert len(saves) == 1


def test_the_replace_is_retried_when_the_file_is_briefly_locked(tmp_path, monkeypatch):
    real_replace, calls = os.replace, []

    def flaky(src, dst):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(13, "locked")
        real_replace(src, dst)

    monkeypatch.setattr(memory.os, "replace", flaky)
    monkeypatch.setattr(memory.time, "sleep", lambda seconds: None)
    memory.write_json_atomic(tmp_path / "data.json", '{"a": 1}')
    assert len(calls) == 3 and json.loads((tmp_path / "data.json").read_text()) == {"a": 1}


def test_a_failed_write_leaves_the_old_file_and_no_temp_files(tmp_path, monkeypatch):
    path = tmp_path / "data.json"
    memory.write_json_atomic(path, '{"a": 1}')
    _locked(monkeypatch)
    with pytest.raises(PermissionError):
        memory.write_json_atomic(path, '{"a": 2}')
    assert json.loads(path.read_text()) == {"a": 1}
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []


def _organizer_with_two_saves(tmp_path, clock):
    organizer = Organizer(tmp_path / "organizer.json", clock=clock)
    organizer.add("reminder", "first", clock() + 600)
    organizer.add("reminder", "second", clock() + 900)
    return organizer


def test_a_corrupt_organizer_file_is_recovered_from_the_backup(tmp_path):
    clock = Clock(FRIDAY_NIGHT)
    _organizer_with_two_saves(tmp_path, clock)
    path = tmp_path / "organizer.json"
    path.write_text("{ this is not json", encoding="utf-8")
    assert [r.text for r in Organizer(path, clock=clock).upcoming()] == ["first"]   # the copy from before the last save


def test_a_corrupt_file_never_replaces_the_good_backup(tmp_path):
    clock = Clock(FRIDAY_NIGHT)
    _organizer_with_two_saves(tmp_path, clock)
    path = tmp_path / "organizer.json"
    path.write_text("garbage", encoding="utf-8")
    again = Organizer(path, clock=clock)
    again.add("reminder", "third", clock() + 1200)        # saved while the main file is corrupt
    backup = json.loads((tmp_path / "organizer.json.bak").read_text(encoding="utf-8"))
    assert [r["text"] for r in backup["reminders"]] == ["first"]
    assert [r.text for r in Organizer(path, clock=clock).upcoming()] == ["first", "third"]


def test_a_missing_file_is_not_resurrected_from_a_backup(tmp_path):
    clock = Clock(FRIDAY_NIGHT)
    _organizer_with_two_saves(tmp_path, clock)
    (tmp_path / "organizer.json").unlink()
    assert Organizer(tmp_path / "organizer.json", clock=clock).upcoming() == []


def test_a_corrupt_routine_file_is_recovered_from_the_backup(tmp_path):
    path = tmp_path / "routines.json"
    store = RoutineStore(path)
    store.create("work mode", ["open VS Code"])
    store.create("study", ["open notes"])
    path.write_text("[[[", encoding="utf-8")
    assert [r.name for r in RoutineStore(path).all()] == ["work mode"]


# -- calculator ----------------------------------------------------------------------------------------------

def test_nested_powers_are_refused_instead_of_hanging():
    for expression in ("((9**999)**50)**50", "(((9**999)**50)**50)**50"):
        started = time.monotonic()
        with pytest.raises(calc.CalcError, match="too large"):
            calc.evaluate(expression)
        assert time.monotonic() - started < 0.5, expression


def test_ordinary_big_powers_still_work():
    assert calc.evaluate("2**10") == "1024"
    assert calc.evaluate("10**100").startswith("1e+100")
    assert calc.evaluate("2**1000").startswith("1.072e+301")


# -- alarms and times ----------------------------------------------------------------------------------------

def test_a_weekdays_alarm_set_on_friday_night_first_rings_on_monday(tmp_path):
    store = Organizer(tmp_path / "organizer.json", clock=Clock(FRIDAY_NIGHT))
    tool = ReminderTool(store, now=lambda: FRIDAY_NIGHT)
    result = tool.execute(ReminderArgs(action="set", kind="alarm", when="7 am", repeat="weekdays"),
                          ToolContext(CancelToken(), 10))
    assert result.ok and "Monday at 7 AM" in result.message and "on weekdays" in result.message
    assert datetime.fromtimestamp(store.upcoming("alarm")[0].due) == datetime(2026, 11, 23, 7, 0)


@pytest.mark.parametrize("due, expected", [
    (datetime(2026, 11, 21, 7, 0), datetime(2026, 11, 23, 7, 0)),    # Saturday -> Monday
    (datetime(2026, 11, 22, 7, 0), datetime(2026, 11, 23, 7, 0)),    # Sunday -> Monday
    (datetime(2026, 11, 24, 7, 0), datetime(2026, 11, 24, 7, 0)),    # a weekday stays
])
def test_the_first_ring_of_a_weekdays_alarm_is_on_a_weekday(tmp_path, due, expected):
    store = Organizer(tmp_path / "organizer.json", clock=Clock(FRIDAY_NIGHT))
    item = store.add("alarm", "", due.timestamp(), "weekdays")
    assert datetime.fromtimestamp(item.due) == expected


def test_other_repeats_keep_their_first_time(tmp_path):
    store = Organizer(tmp_path / "organizer.json", clock=Clock(FRIDAY_NIGHT))
    saturday = datetime(2026, 11, 21, 7, 0)
    assert datetime.fromtimestamp(store.add("alarm", "", saturday.timestamp(), "daily").due) == saturday


@pytest.mark.parametrize("text, seconds", [
    ("2 and a half hours", 9000), ("1 and a half hours", 5400), ("two and a half minutes", 150),
    ("an hour and a half", 5400), ("half an hour", 1800), ("1 hour 30 minutes", 5400), ("half hour", 1800),
    ("a quarter of an hour", 900), ("90 seconds", 90), ("1 and a half days", 129600),
])
def test_and_a_half_durations(text, seconds):
    assert parse_duration(text) == seconds


@pytest.mark.parametrize("text, now, expected", [
    ("friday at 9 am", datetime(2026, 11, 20, 8, 0), datetime(2026, 11, 20, 9, 0)),    # still ahead today
    ("friday at 9 am", datetime(2026, 11, 20, 10, 0), datetime(2026, 11, 27, 9, 0)),   # gone: next week
    ("next friday at 9 am", datetime(2026, 11, 20, 8, 0), datetime(2026, 11, 27, 9, 0)),
    ("friday at 9 am", datetime(2026, 11, 18, 10, 0), datetime(2026, 11, 20, 9, 0)),
    ("tonight at 12", datetime(2026, 11, 18, 20, 0), datetime(2026, 11, 19, 0, 0)),    # midnight, not noon
    ("12 at night", datetime(2026, 11, 18, 21, 0), datetime(2026, 11, 19, 0, 0)),
    ("tonight at 9", datetime(2026, 11, 18, 17, 0), datetime(2026, 11, 18, 21, 0)),
])
def test_parse_when_days_and_midnight(text, now, expected):
    assert parse_when(text, now) == expected


# -- world clock -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("place", ["Austria", "Virginia", "Narnia"])
def test_a_near_miss_is_not_another_place(place):
    assert worldclock.zone_for(place) is None
    with pytest.raises(LookupError):
        worldclock.time_in(place)


@pytest.mark.parametrize("place, zone", [
    ("Australia", "Australia/Sydney"), ("California", "America/Los_Angeles"), ("Londn", "Europe/London"),
    ("Bangalor", "Asia/Kolkata"), ("Tokyo", "Asia/Tokyo"), ("texas", "America/Chicago"),
])
def test_real_places_and_small_typos_still_resolve(place, zone):
    assert worldclock.zone_for(place) == zone


# -- web: gzip bombs and DNS rebinding ---------------------------------------------------------------------

def test_a_gzip_bomb_is_cut_while_inflating_not_after(ctx):
    bomb = FakeResponse(gzip.compress(b"\0" * 64_000_000, 1), Content_Encoding="gzip")
    tracemalloc.start()
    try:
        page = web.fetch("https://bomb.example/", web.Budget(ctx), lambda request, timeout=None: bomb,
                         guard=False, max_bytes=2_000_000)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(page.body) == 2_000_000 and peak < 20_000_000


def test_gzip_with_several_members_and_broken_gzip(ctx):
    two = gzip.compress(b"<p>one </p>") + gzip.compress(b"<p>two</p>")
    page = web.fetch("https://a.example/", web.Budget(ctx), lambda r, timeout=None: FakeResponse(two, Content_Encoding="gzip"),
                     guard=False, max_bytes=1000)
    assert page.body == b"<p>one </p><p>two</p>"
    junk = web.fetch("https://b.example/", web.Budget(ctx),
                     lambda r, timeout=None: FakeResponse(b"<p>not gzip</p>", Content_Encoding="gzip"),
                     guard=False, max_bytes=1000)
    assert junk.body == b"<p>not gzip</p>"


class FakeHTTP:
    made: list["FakeHTTP"] = []
    refuse: set[str] = set()
    debuglevel = 0   # urllib reads it when it builds an opener

    def __init__(self, host, port=None, timeout=None):
        self.host, self.port, self.timeout, self.sent = host, port, timeout, None
        FakeHTTP.made.append(self)

    def request(self, method, path, headers=None):
        if self.host in FakeHTTP.refuse:
            raise ConnectionRefusedError("no route to that address")
        self.sent = (method, path, headers or {})

    def getresponse(self):
        return FakeResponse("<title>Hi</title><p>hello there</p>")

    def close(self):
        pass


@pytest.fixture
def fake_connections(monkeypatch):
    FakeHTTP.made, FakeHTTP.refuse = [], set()
    monkeypatch.setattr(web.http.client, "HTTPConnection", FakeHTTP)
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})
    return FakeHTTP


def _fetch(ctx, url, resolver):
    return web.fetch(url, web.Budget(ctx), web._default_opener(), guard=True, max_bytes=100_000, resolver=resolver)


def test_a_guarded_fetch_connects_to_the_address_it_checked(ctx, fake_connections):
    lookups = []

    def rebinding(name, port=None, type=0):
        lookups.append(name)
        ip = PUBLIC_IP if len(lookups) == 1 else "127.0.0.1"    # a name that answers differently the second time
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))]

    _fetch(ctx, "http://rebind.example/page?q=1", rebinding)
    [conn] = fake_connections.made
    assert conn.host == PUBLIC_IP and conn.port == 80 and lookups == ["rebind.example"]
    assert conn.sent[1] == "/page?q=1" and conn.sent[2]["Host"] == "rebind.example"
    assert conn.sent[2]["Connection"] == "close"


def test_https_is_pinned_too_and_checked_against_the_real_name(ctx, fake_connections, monkeypatch):
    class FakeTls(FakeHTTP):
        def __init__(self, host, ip, timeout=None):
            super().__init__(ip, 443, timeout)
            self.name = host

    monkeypatch.setattr(web, "_PinnedConnection", FakeTls)
    _fetch(ctx, "https://secure.example:8443/", resolver_for({"secure.example": [PUBLIC_IP]}))
    [conn] = fake_connections.made
    assert conn.host == PUBLIC_IP and conn.name == "secure.example:8443"


def test_the_next_checked_address_is_tried_when_the_first_is_unreachable(ctx, fake_connections):
    ipv6 = "2606:2800:220:1:248:1893:25c8:1946"
    fake_connections.refuse = {ipv6}
    page = _fetch(ctx, "http://dual.example/", resolver_for({"dual.example": [ipv6, PUBLIC_IP]}))
    assert [c.host for c in fake_connections.made] == [ipv6, PUBLIC_IP] and "hello there" in page.text()


def test_every_address_failing_is_a_clean_fetch_error(ctx, fake_connections):
    fake_connections.refuse = {PUBLIC_IP}
    with pytest.raises(web.FetchError):
        _fetch(ctx, "http://down.example/", resolver_for())


def test_a_hostname_with_one_private_address_is_still_refused(ctx, fake_connections):
    with pytest.raises(web.FetchError) as info:
        _fetch(ctx, "http://mixed.example/", resolver_for({"mixed.example": [PUBLIC_IP, "10.0.0.7"]}))
    assert fake_connections.made == [] and info.value.error_type.name == "PERMISSION_DENIED"


def test_unguarded_fetches_are_left_to_the_plain_opener(monkeypatch):
    calls = []
    monkeypatch.setattr(urllib.request, "build_opener",
                        lambda *handlers: SimpleNamespace(open=lambda r, timeout=None: calls.append(r) or "reply"))
    request = urllib.request.Request("https://www.bing.com/search?q=x")
    request.pinned_addresses = None
    assert web._default_opener()(request, timeout=3) == "reply" and calls == [request]


def test_with_a_proxy_the_plain_opener_is_used(monkeypatch):
    calls = []
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"http": "http://proxy.example:3128"})
    monkeypatch.setattr(urllib.request, "build_opener",
                        lambda *handlers: SimpleNamespace(open=lambda r, timeout=None: calls.append(r) or "reply"))
    request = urllib.request.Request("http://a.example/")
    request.pinned_addresses = [PUBLIC_IP]
    assert web._default_opener()(request, timeout=3) == "reply" and calls == [request]


# -- documents -----------------------------------------------------------------------------------------------------

def test_csv_made_from_content_defuses_formulas():
    content = ('name,total\nA,=HYPERLINK("http://evil.example","x")\nB,@SUM(1+1)\n'
               "C,+cmd|' /C calc'!A0\nD,-5")
    args = DocumentArgs(action="create", kind="csv", name="x.csv", content=content)
    text = DocumentTool._render("csv", args, "x").decode("utf-8-sig")
    cells = [cell for row in csv.reader(io.StringIO(text)) for cell in row]
    assert [cell for cell in cells if cell[:1] in ("=", "+", "@")] == []
    assert {"name", "total", "A", "-5"} <= set(cells)
    assert "'+cmd|' /C calc'!A0" in cells and "'@SUM(1+1)" in cells


def test_csv_rows_are_still_written_as_before():
    args = DocumentArgs(action="create", kind="csv", name="x.csv", rows=[["a", "b"], ["1", "2"]])
    assert DocumentTool._render("csv", args, "x").decode("utf-8-sig") == "a,b\r\n1,2\r\n"


# -- exchange rates ------------------------------------------------------------------------------------------------

def _old_rates(tmp_path, fetch, clock):
    cache = tmp_path / "rates.json"
    cache.write_text(json.dumps({"rates": {"USD": 1.0, "INR": 80.0}, "updated": 1000.0, "loaded": 1000.0}))
    return currency.Rates(cache, fetch=fetch, clock=lambda: clock.t)


def test_a_failed_refresh_is_not_retried_for_five_minutes(tmp_path):
    clock, tries = SimpleNamespace(t=10_000_000.0), []

    def offline():
        tries.append(1)
        raise OSError("offline")

    rates = _old_rates(tmp_path, offline, clock)
    for _ in range(3):
        assert rates.convert(10, "usd", "inr")[0] == 800.0     # the old rate is still used
    assert len(tries) == 1 and rates.stale
    clock.t += 301
    rates.convert(10, "usd", "inr")
    assert len(tries) == 2


def test_with_no_rates_at_all_the_failure_is_not_retried_on_every_call():
    clock, tries = SimpleNamespace(t=10_000_000.0), []

    def offline():
        tries.append(1)
        raise OSError("offline")

    rates = currency.Rates(None, fetch=offline, clock=lambda: clock.t)
    for _ in range(3):
        with pytest.raises(currency.CurrencyError, match="internet"):
            rates.convert(1, "usd", "inr")
    assert len(tries) == 1


def test_the_conversion_says_when_the_rates_may_be_old(tmp_path, ctx):
    clock = SimpleNamespace(t=10_000_000.0)

    def offline():
        raise OSError("offline")

    args = CalculateArgs(value=10, from_unit="USD", to_unit="INR")
    old = CalculateTool(_old_rates(tmp_path, offline, clock)).execute(args, ctx)
    assert old.ok and "may be out of date" in old.message

    fresh_clock = SimpleNamespace(t=2_000.0)
    fresh = currency.Rates(None, fetch=lambda: {"result": "success", "rates": {"USD": 1, "INR": 80},
                                                 "time_last_update_unix": 2_000}, clock=lambda: fresh_clock.t)
    assert "out of date" not in CalculateTool(fresh).execute(args, ctx).message
