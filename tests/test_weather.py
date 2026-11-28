"""weather tool. No network: the opener is faked and the answers are real Open-Meteo responses."""

from __future__ import annotations

import copy
import json
import re
import socket
import urllib.error
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from pydantic import ValidationError

from app.agent.cancellation import CancelToken
from app.errors import ErrorType, TaskCancelled
from app.security.risk import RiskLevel
from app.tools.base import ToolContext
from app.tools.weather import WMO_WORDS, WeatherArgs, WeatherTool, describe_code

FIXTURES = Path(__file__).parent / "fixtures" / "weather"
GEO = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST = "https://api.open-meteo.com/v1/forecast"


def load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class FakeResponse:
    def __init__(self, body, status: int = 200):
        self._body = (body if isinstance(body, str) else json.dumps(body)).encode("utf-8")
        self.status = status
        self.headers = {"Content-Type": "application/json"}

    def read(self, n: int = -1) -> bytes:
        return self._body if n < 0 else self._body[:n]

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeNet:
    def __init__(self, geocode=None, forecast=None):
        self.geocode = geocode if geocode is not None else load("geocode_pune.json")
        self.forecast = forecast if forecast is not None else load("forecast_pune.json")
        self.requests: list[tuple[str, dict[str, str], float]] = []

    def __call__(self, request, timeout=None):
        self.requests.append((request.full_url, {k.lower(): v for k, v in request.header_items()}, timeout))
        reply = self.geocode if request.full_url.startswith(GEO) else self.forecast
        if isinstance(reply, BaseException):
            raise reply
        return reply if isinstance(reply, FakeResponse) else FakeResponse(reply)

    def calls(self, prefix: str) -> list[str]:
        return [url for url, _, _ in self.requests if url.startswith(prefix)]


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def ctx():
    return ToolContext(cancel=CancelToken(), timeout_s=15)


def tool_for(net=None, **kwargs) -> tuple[WeatherTool, FakeNet]:
    net = net or FakeNet()
    return WeatherTool(opener=net, **kwargs), net


def ask(tool, ctx, city="Pune", when="now"):
    return tool.execute(WeatherArgs(city=city, when=when), ctx)


def daytime_forecast(code: int = 1, temp: float = 31.4) -> dict:
    data = load("forecast_pune.json")
    data["current"].update(time="2026-11-17T13:15", weather_code=code, temperature_2m=temp,
                           apparent_temperature=temp, relative_humidity_2m=55)
    data["daily"].update(temperature_2m_max=[33.2, 30.5, 29.8], temperature_2m_min=[24.1, 19.0, 18.5],
                         precipitation_probability_max=[20, 5, 0])
    return data


# -- success ---------------------------------------------------------------------------------

def test_now_is_one_short_speakable_message_with_structured_data(ctx):
    tool, net = tool_for(FakeNet(forecast=daytime_forecast()))
    result = ask(tool, ctx)
    assert result.ok and not result.untrusted
    assert result.message == ("Pune: 31 degrees and mostly sunny, humidity 55 percent. "
                              "Today's high is 33, low 24, with a 20 percent chance of rain.")
    assert not re.search(r"[*#_`|<>{}\[\]°%]", result.message)
    assert result.data["city"] == "Pune" and result.data["country"] == "India" and result.data["when"] == "now"
    assert result.data["temperature_c"] == 31.4 and result.data["humidity_pct"] == 55
    assert result.data["high_c"] == 33.2 and result.data["low_c"] == 24.1 and result.data["rain_chance_pct"] == 20
    assert result.data["condition"] == "mostly sunny" and result.data["weather_code"] == 1


def test_requests_match_the_open_meteo_api(ctx):
    tool, net = tool_for()
    ask(tool, ctx, "New Delhi")
    geo, forecast = net.requests[0][0], net.requests[1][0]
    assert urlsplit(geo).path == "/v1/search"
    assert parse_qs(urlsplit(geo).query) == {"name": ["New Delhi"], "count": ["1"], "language": ["en"]}
    query = parse_qs(urlsplit(forecast).query)
    assert urlsplit(forecast).path == "/v1/forecast"
    assert query["latitude"] == ["18.51957"] and query["longitude"] == ["73.85535"]
    assert query["current"] == ["temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m"]
    assert query["daily"] == ["temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code"]
    assert query["timezone"] == ["auto"] and query["forecast_days"] == ["3"]
    assert all(timeout == 6.0 for _, _, timeout in net.requests)
    assert all(headers["user-agent"].startswith("Mozilla/5.0") for _, headers, _ in net.requests)


def test_the_real_response_fixture_at_night_says_clear_not_sunny(ctx):
    result = ask(*tool_for()[:1], ctx)  # recorded at 22:30 local time with WMO code 0
    assert result.ok and "and clear," in result.message and result.data["condition"] == "clear"


def test_today_and_tomorrow_use_the_right_day(ctx):
    tool, net = tool_for(FakeNet(forecast=daytime_forecast(code=1)))
    today = ask(tool, ctx, when="today")
    tomorrow = ask(tool, ctx, when="tomorrow")
    assert today.message == "Pune today: mostly sunny, high 33, low 24, with a 20 percent chance of rain."
    assert tomorrow.message == "Pune tomorrow: overcast, high 30, low 19, with a 5 percent chance of rain."
    assert tomorrow.data["high_c"] == 30.5 and tomorrow.data["when"] == "tomorrow"


def test_zero_or_missing_rain_chance_is_left_out(ctx):
    forecast = daytime_forecast()
    forecast["daily"]["precipitation_probability_max"] = [0, None, 0]
    tool, _ = tool_for(FakeNet(forecast=forecast))
    assert "rain" not in ask(tool, ctx).message
    assert "rain" not in ask(tool, ctx, when="tomorrow").message


def test_feels_like_is_mentioned_only_when_it_differs_a_lot(ctx):
    forecast = daytime_forecast()
    forecast["current"]["apparent_temperature"] = 37.0
    assert "It feels like 37." in ask(*tool_for(FakeNet(forecast=forecast))[:1], ctx).message
    assert "feels like" not in ask(*tool_for(FakeNet(forecast=daytime_forecast()))[:1], ctx).message


def test_below_freezing_is_spoken_as_minus(ctx):
    forecast = daytime_forecast(code=73, temp=-3.4)
    forecast["current"]["apparent_temperature"] = -3.4
    forecast["daily"]["temperature_2m_max"][0] = -1.0
    forecast["daily"]["temperature_2m_min"][0] = -8.2
    message = ask(*tool_for(FakeNet(forecast=forecast))[:1], ctx).message
    assert message.startswith("Pune: minus 3 degrees and snowy") and "low minus 8" in message and "-" not in message


# -- WMO codes -------------------------------------------------------------------------------

@pytest.mark.parametrize("code, words", [
    (0, "sunny"), (1, "mostly sunny"), (2, "partly cloudy"), (3, "overcast"), (45, "foggy"), (53, "drizzle"),
    (61, "light rain"), (63, "rainy"), (65, "heavy rain"), (66, "freezing rain"), (73, "snowy"),
    (81, "showers"), (95, "thunderstorms"), (99, "thunderstorms with hail"),
])
def test_wmo_codes_by_day(code, words):
    assert describe_code(code) == words


def test_wmo_clear_codes_read_differently_at_night():
    assert describe_code(0, daytime=False) == "clear" and describe_code(1, daytime=False) == "mostly clear"


def test_every_documented_wmo_code_has_plain_words_and_unknown_codes_are_safe():
    documented = {0, 1, 2, 3, 45, 48, 51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 71, 73, 75, 77,
                  80, 81, 82, 85, 86, 95, 96, 99}
    assert documented <= set(WMO_WORDS)
    assert all(re.fullmatch(r"[a-z ]+", words) for words in WMO_WORDS.values())  # nothing but speakable words
    assert describe_code(123) == "mixed weather" and describe_code(None) == "mixed weather"
    assert describe_code("63") == "rainy"


# -- city handling ---------------------------------------------------------------------------

def test_unknown_city_is_not_found_and_names_what_was_tried(ctx):
    tool, net = tool_for(FakeNet(geocode=load("geocode_empty.json")))
    result = ask(tool, ctx, "Zzzzqqxx")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND and "Zzzzqqxx" in result.message
    assert net.calls(FORECAST) == []  # never asks for a forecast of nowhere


def test_failures_are_not_cached(ctx):
    net = FakeNet(geocode=load("geocode_empty.json"))
    tool, _ = tool_for(net)
    ask(tool, ctx, "Nowhere")
    net.geocode = load("geocode_pune.json")
    assert ask(tool, ctx, "Nowhere").ok


def test_city_with_a_country_hint_is_matched_on_the_hint(ctx):
    results = [
        {"name": "Springfield", "latitude": 39.8, "longitude": -89.6, "country": "United States",
         "country_code": "US", "admin1": "Illinois"},
        {"name": "Springfield", "latitude": 37.2, "longitude": -93.3, "country": "United States",
         "country_code": "US", "admin1": "Missouri"},
    ]
    tool, net = tool_for(FakeNet(geocode={"results": results}))
    result = ask(tool, ctx, "Springfield, Missouri")
    assert result.ok
    assert parse_qs(urlsplit(net.requests[0][0]).query)["name"] == ["Springfield"]
    assert parse_qs(urlsplit(net.requests[1][0]).query)["latitude"] == ["37.2"]
    assert not ask(tool, ctx, "Springfield, Texas").ok  # a hint nothing matches is not guessed past


def test_default_city_is_used_when_none_is_given(ctx):
    tool, net = tool_for(default_city=lambda: "Pune")
    result = tool.execute(WeatherArgs(), ctx)
    assert result.ok and result.data["city"] == "Pune"
    assert parse_qs(urlsplit(net.requests[0][0]).query)["name"] == ["Pune"]


def test_an_explicit_city_beats_the_default(ctx):
    tool, net = tool_for(default_city=lambda: "Mumbai")
    ask(tool, ctx, "Pune")
    assert parse_qs(urlsplit(net.requests[0][0]).query)["name"] == ["Pune"]


@pytest.mark.parametrize("make", [
    lambda: WeatherTool(opener=FakeNet()),
    lambda: WeatherTool(default_city=lambda: "", opener=FakeNet()),
    lambda: WeatherTool(default_city=lambda: "   ", opener=FakeNet()),
])
def test_no_city_at_all_asks_the_user(ctx, make):
    tool = make()
    result = tool.execute(WeatherArgs(city="  "), ctx)
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND
    assert "city" in result.message.lower() and tool._open.requests == []


def test_a_failing_default_city_lookup_is_survived(ctx):
    def broken() -> str:
        raise RuntimeError("settings unavailable")

    result = WeatherTool(default_city=broken, opener=FakeNet()).execute(WeatherArgs(), ctx)
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND


# -- cache -----------------------------------------------------------------------------------

def test_repeat_questions_come_from_the_cache_for_ten_minutes(ctx):
    clock = Clock()
    tool, net = tool_for(clock=clock)
    first = ask(tool, ctx, "Pune")
    clock.now += 599
    second = ask(tool, ctx, "  pune ")           # same city, however it is typed
    third = ask(tool, ctx, "Pune", "tomorrow")   # same city, another day: no new request either
    assert first.ok and second.message == first.message and third.ok
    assert len(net.requests) == 2
    clock.now += 2                               # now over ten minutes old
    ask(tool, ctx, "Pune")
    assert len(net.requests) == 4


def test_different_cities_are_cached_separately(ctx):
    tool, net = tool_for()
    ask(tool, ctx, "Pune")
    ask(tool, ctx, "Mumbai")
    assert len(net.calls(GEO)) == 2


# -- network problems ------------------------------------------------------------------------

@pytest.mark.parametrize("failure, error_type", [
    (urllib.error.URLError("no route"), ErrorType.NETWORK),
    (urllib.error.HTTPError(GEO, 500, "err", None, None), ErrorType.NETWORK),
    (urllib.error.HTTPError(GEO, 429, "slow", None, None), ErrorType.NETWORK),
    (ConnectionResetError("reset"), ErrorType.NETWORK),
    (FakeResponse("<html>not json</html>"), ErrorType.NETWORK),
    (FakeResponse({"error": True, "reason": "bad"}), ErrorType.NETWORK),
    (FakeResponse("[]"), ErrorType.NETWORK),
    (socket.timeout("timed out"), ErrorType.TIMEOUT),
    (urllib.error.URLError(socket.timeout("t")), ErrorType.TIMEOUT),
], ids=["offline", "500", "429", "reset", "bad-json", "error-body", "wrong-shape", "timeout", "url-timeout"])
@pytest.mark.parametrize("step", ["geocoding", "forecast"])
def test_network_problems_are_a_clear_failure(ctx, failure, error_type, step):
    net = FakeNet(geocode=failure) if step == "geocoding" else FakeNet(forecast=failure)
    result = ask(*tool_for(net)[:1], ctx)
    assert not result.ok and result.error_type is error_type and len(result.message) < 80
    assert not re.search(r"try again|retry|later", result.message, re.IGNORECASE)


def test_a_forecast_without_current_conditions_is_a_failure_not_a_crash(ctx):
    forecast = copy.deepcopy(load("forecast_pune.json"))
    del forecast["current"]
    result = ask(*tool_for(FakeNet(forecast=forecast))[:1], ctx)
    assert not result.ok and result.error_type is ErrorType.NETWORK


def test_cancelled_before_any_request(ctx):
    ctx.cancel.cancel("stop")
    tool, net = tool_for()
    with pytest.raises(TaskCancelled):
        ask(tool, ctx)
    assert net.requests == []


# -- contract --------------------------------------------------------------------------------

def test_args():
    assert WeatherArgs().city is None and WeatherArgs().when == "now"
    assert WeatherArgs(city="  Pune ").city == "Pune"
    assert WeatherArgs(city="a" * 80)
    for bad in ({"city": "a" * 81}, {"when": "next week"}, {"place": "Pune"}):
        with pytest.raises(ValidationError):
            WeatherArgs(**bad)


def test_contract_and_describe():
    tool = WeatherTool(opener=FakeNet())
    assert tool.name == "weather" and tool.risk_level is RiskLevel.READ_ONLY and tool.parallel_safe is True
    assert tool.assess_risk(WeatherArgs(city="Pune")) is RiskLevel.READ_ONLY
    assert tool.describe(WeatherArgs(city="Pune")) == "check the weather in Pune"
    assert "your city" in tool.describe(WeatherArgs())


def test_description_and_arguments_cost_almost_no_tokens():
    spec = WeatherTool.spec()
    schema = spec.input_schema
    assert re.match(r"^[a-zA-Z0-9_-]{1,64}$", spec.name)
    assert schema["properties"]["when"]["enum"] == ["now", "today", "tomorrow"]
    words = spec.description + " " + " ".join(p.get("description", "") for p in schema["properties"].values())
    assert len(words) < 130  # about 45 tokens in all
    assert len(json.dumps(schema)) + len(spec.description) < 500
