"""Small everyday features: currency conversion, the world clock, the chance tool and pasting long text
with type_text. No network (rates come from a fake), no real keyboard or clipboard."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from app.agent.cancellation import CancelToken
from app.config.settings import KeyboardToolSettings
from app.currency import CurrencyError, Rates, currency_code, format_money
from app.errors import ErrorType
from app.tools import keyboard
from app.tools.base import ToolContext
from app.tools.chance import ChanceArgs, ChanceTool
from app.tools.keyboard import TypeTextArgs, TypeTextTool
from app.tools.organizer import CalculateArgs, CalculateTool
from app.tools.system import SystemInfoArgs, SystemInfoTool
from app.worldclock import time_in, zone_for
from tests.test_desktop_tools import FakeClipboard
from tests.test_keyboard import FakeDesktop, make_resolver

CTX = ToolContext(cancel=CancelToken(), timeout_s=10)
PUBLISHED = datetime(2026, 11, 27, 0, 2, tzinfo=timezone.utc).timestamp()
FEED = {"result": "success", "time_last_update_unix": PUBLISHED,
        "rates": {"USD": 1, "INR": 84.5, "EUR": 0.92, "GBP": 0.79, "AED": 3.6725, "JPY": 151.2}}


class Feed:
    def __init__(self, *replies):
        self.replies = list(replies) or [FEED]
        self.calls = 0

    def __call__(self):
        self.calls += 1
        reply = self.replies[min(self.calls - 1, len(self.replies) - 1)]
        if isinstance(reply, Exception):
            raise reply
        return reply


class Clock:
    def __init__(self, t=PUBLISHED + 3600):
        self.t = t

    def __call__(self):
        return self.t


# -- currency ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name,code", [("rupees", "INR"), ("US Dollars", "USD"), ("usd", "USD"), ("euros", "EUR"),
                                       ("the pounds", "GBP"), ("dirhams", "AED"), ("kilograms", None), ("", None)])
def test_currency_names(name, code):
    assert currency_code(name) == code


def test_rates_convert_cache_and_refresh(tmp_path):
    feed, clock = Feed(), Clock()
    rates = Rates(tmp_path / "rates.json", fetch=feed, clock=clock)
    amount, a, b, _ = rates.convert(100, "dollars", "rupees")
    assert (round(amount, 2), a, b) == (8450.0, "USD", "INR")
    assert round(rates.convert(10, "euros", "pounds")[0], 4) == round(10 / 0.92 * 0.79, 4)
    assert feed.calls == 1                               # cached in memory
    again = Rates(tmp_path / "rates.json", fetch=Feed(OSError("offline")), clock=clock)
    assert round(again.convert(1, "usd", "inr")[0], 1) == 84.5   # from the disk copy, offline
    clock.t += 7 * 3600
    rates.convert(1, "usd", "inr")
    assert feed.calls == 2                               # six hours old: refreshed


def test_rates_offline_with_nothing_saved(tmp_path):
    rates = Rates(tmp_path / "rates.json", fetch=Feed(OSError("dns")), clock=Clock())
    with pytest.raises(CurrencyError, match="internet"):
        rates.convert(1, "usd", "inr")


def test_calculate_converts_currency_but_keeps_pounds_as_weight(tmp_path):
    tool = CalculateTool(Rates(tmp_path / "r.json", fetch=Feed(), clock=Clock()))
    money = tool.execute(CalculateArgs(value=100, from_unit="dollars", to_unit="rupees"), CTX)
    assert money.ok and money.message.startswith("100 US dollars is about 8,450 Indian rupees")
    weight = tool.execute(CalculateArgs(value=10, from_unit="pounds", to_unit="kg"), CTX)
    assert weight.ok and "4.53592" in weight.message
    sterling = tool.execute(CalculateArgs(value=10, from_unit="pounds", to_unit="rupees"), CTX)
    assert sterling.ok and "British pounds" in sterling.message
    unknown = tool.execute(CalculateArgs(value=1, from_unit="dollars", to_unit="bitcoin"), CTX)
    assert not unknown.ok


def test_format_money():
    assert format_money(8450.0) == "8,450"
    assert format_money(12.5) == "12.5"
    assert format_money(250000.4) == "250,000"
    assert format_money(0.0123) == "0.01"


# -- world clock ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("place,zone", [("London", "Europe/London"), ("new york", "America/New_York"),
                                        ("California", "America/Los_Angeles"), ("India", "Asia/Kolkata"),
                                        ("the UAE", "Asia/Dubai"), ("tokyo", "Asia/Tokyo"), ("Narnia", None)])
def test_zone_for(place, zone):
    assert zone_for(place) == zone


def test_time_in_says_the_difference():
    now = datetime(2026, 11, 27, 15, 30, tzinfo=timezone.utc).astimezone()
    message, data = time_in("London", now)
    assert "in London" in message and data["zone"] == "Europe/London"
    assert ("behind you" in message or "ahead of you" in message or "same time" in message)


def test_system_info_place():
    result = SystemInfoTool().execute(SystemInfoArgs(category="time", place="Tokyo"), CTX)
    assert result.ok and "in Tokyo" in result.message
    missing = SystemInfoTool().execute(SystemInfoArgs(category="time", place="Atlantis"), CTX)
    assert not missing.ok and missing.error_type is ErrorType.NOT_FOUND


# -- chance ----------------------------------------------------------------------------------------------

def test_chance_uses_the_random_source():
    values = iter([1, 3, 5, 0, 41, 2])
    tool = ChanceTool(below=lambda n: next(values))
    assert tool.execute(ChanceArgs(action="coin"), CTX).message == "It's tails."
    dice = tool.execute(ChanceArgs(action="dice", count=2), CTX)
    assert dice.data == {"rolls": [4, 6], "total": 10}
    assert tool.execute(ChanceArgs(action="coin"), CTX).data["result"] == "heads"
    assert tool.execute(ChanceArgs(action="number", low=1, high=100), CTX).data["result"] == 42
    pick = tool.execute(ChanceArgs(action="pick", options=["pizza", "biryani", "dosa"]), CTX)
    assert pick.message == "I pick dosa."
    assert not tool.execute(ChanceArgs(action="pick", options=["only one"]), CTX).ok


def test_chance_is_really_random_enough():
    tool = ChanceTool()
    rolls = {tool.execute(ChanceArgs(action="dice"), CTX).data["rolls"][0] for _ in range(200)}
    assert rolls == {1, 2, 3, 4, 5, 6}


# -- type_text pastes long text --------------------------------------------------------------------------

@pytest.fixture
def desk(monkeypatch):
    for name in ("_FOCUS_SETTLE_S", "_CHAR_DELAY_S", "_STARTUP_SETTLE_S"):
        monkeypatch.setattr(keyboard, name, 0)
    return FakeDesktop(monkeypatch)


def test_long_text_is_pasted_and_the_clipboard_restored(desk):
    desk.add(5, "notepad.exe", "Untitled - Notepad")
    tool = TypeTextTool(make_resolver(), KeyboardToolSettings(max_text_length=3000))
    tool.clipboard = FakeClipboard("the user's own clipboard")
    essay = "Dear team,\n" + "word " * 60
    result = tool.execute(TypeTextArgs(application="notepad", text=essay), CTX)
    assert result.ok and result.data["typed"] == len(essay.rstrip()) or result.data["typed"] == len(essay)
    assert len(desk.sent) == 1                      # one Ctrl+V, not hundreds of characters
    assert tool.clipboard.sets[0].startswith("Dear team,\r\n")
    assert tool.clipboard.text == "the user's own clipboard"


def test_paste_stops_if_focus_moved(desk):
    desk.add(5, "notepad.exe", "Untitled - Notepad")
    tool = TypeTextTool(make_resolver(), KeyboardToolSettings(max_text_length=3000))
    tool.clipboard = FakeClipboard("keep")
    desk.lose_focus_after = 0
    desk.foreground = desk.windows[0]

    def stolen(hwnd):  # the user clicks away right after Jarvis brings Notepad forward
        return False

    original = keyboard.TypeTextTool._still_focused
    keyboard.TypeTextTool._still_focused = lambda self, window: False
    try:
        result = tool.execute(TypeTextArgs(application="notepad", text="y" * 200), CTX)
    finally:
        keyboard.TypeTextTool._still_focused = original
    assert not result.ok and desk.sent == [] and tool.clipboard.text == "keep"


def test_short_text_is_still_typed(desk):
    desk.add(5, "notepad.exe", "Untitled - Notepad")
    tool = TypeTextTool(make_resolver(), KeyboardToolSettings(max_text_length=3000))
    tool.clipboard = FakeClipboard()
    assert tool.execute(TypeTextArgs(application="notepad", text="hello"), CTX).ok
    assert desk.typed == "hello" and tool.clipboard.sets == []


def test_type_text_types_instead_of_pasting_over_a_copied_picture(desk):
    from tests.test_screen_actions import PictureClipboard

    desk.add(5, "notepad.exe", "Untitled - Notepad")
    tool = TypeTextTool(make_resolver(), KeyboardToolSettings(max_text_length=3000))
    tool.clipboard = PictureClipboard(None)
    text = "z" * 160
    assert tool.execute(TypeTextArgs(application="notepad", text=text), CTX).ok
    assert desk.typed == text and tool.clipboard.sets == []
