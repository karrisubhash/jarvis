"""Weather lookup (Open-Meteo: free, no API key).

Two GETs: geocoding (city name -> coordinates) and forecast (current conditions plus three days).
Standard library only; the network goes through an injectable opener, like the web tool, so tests
never touch the internet. Results are cached for ten minutes per city so repeated questions are free.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Literal
from urllib.parse import urlencode

from pydantic import Field

from app.errors import ErrorType
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.web import USER_AGENT, _tidy

log = logging.getLogger("jarvis.tools.weather")

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_TIMEOUT_S = 6.0
_CACHE_TTL_S = 600.0
_MAX_BYTES = 200_000

# WMO weather interpretation codes, as plain words.
WMO_WORDS: dict[int, str] = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "foggy",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rainy", 65: "heavy rain",
    66: "freezing rain", 67: "freezing rain",
    71: "light snow", 73: "snowy", 75: "heavy snow", 77: "snow grains",
    80: "light showers", 81: "showers", 82: "heavy showers",
    85: "light snow showers", 86: "heavy snow showers",
    95: "thunderstorms", 96: "thunderstorms with hail", 99: "thunderstorms with hail",
}


def describe_code(code: Any, daytime: bool = True) -> str:
    """Plain-English words for a WMO weather code. Clear skies read 'sunny' by day."""
    try:
        number = int(code)
    except (TypeError, ValueError):
        return "mixed weather"
    if number == 0 and daytime:
        return "sunny"
    if number == 1 and daytime:
        return "mostly sunny"
    return WMO_WORDS.get(number, "mixed weather")


class _WeatherError(Exception):
    def __init__(self, message: str, error_type: ErrorType):
        super().__init__(message)
        self.message = message
        self.error_type = error_type


class WeatherArgs(ToolArgs):
    city: str | None = Field(None, max_length=80, description="City; omit for default.")
    when: Literal["now", "today", "tomorrow"] = "now"


def _speak_number(value: Any) -> str:
    """'31', or 'minus 3' for below zero, so a speech engine reads it properly."""
    number = int(round(float(value)))
    return f"minus {-number}" if number < 0 else str(number)


def _number_at(values: Any, index: int) -> float | None:
    try:
        value = values[index]
    except (TypeError, IndexError, KeyError):
        return None
    return float(value) if isinstance(value, (int, float)) else None


class WeatherTool(Tool):
    name = "weather"
    description = "Weather for a city: now, today or tomorrow."
    risk_level = RiskLevel.READ_ONLY
    parallel_safe = True
    Args = WeatherArgs
    timeout_s = 15.0  # two requests, six seconds each

    def __init__(self, default_city: Callable[[], str] | None = None,
                 opener: Callable[..., Any] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self._default_city = default_city
        self._open = opener or urllib.request.build_opener().open
        self._clock = clock
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def describe(self, args: WeatherArgs) -> str:
        return f"check the weather in {_tidy(args.city or 'your city', 60)}"

    # -- execution ----------------------------------------------------------------

    def execute(self, args: WeatherArgs, ctx: ToolContext) -> ToolResult:
        city = _tidy(args.city or "", 80)
        if not city and self._default_city is not None:
            try:
                city = _tidy(self._default_city() or "", 80)
            except Exception:  # a broken settings lookup must not crash the call
                log.exception("default city lookup failed")
        if not city:
            return ToolResult.failure("I don't know which city. Ask the user which city they mean.",
                                      ErrorType.INVALID_COMMAND)
        ctx.cancel.raise_if_cancelled()
        try:
            report = self._report(city, ctx)
        except _WeatherError as exc:
            return ToolResult.failure(exc.message, exc.error_type)
        return self._answer(report, args.when)

    def _report(self, city: str, ctx: ToolContext) -> dict[str, Any]:
        """Place plus forecast for `city`, from the cache while it is under ten minutes old."""
        key = city.casefold()
        now = self._clock()
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None and now - hit[0] < _CACHE_TTL_S:
            return hit[1]
        place = self._geocode(city)
        ctx.cancel.raise_if_cancelled()
        forecast = self._get_json(f"{FORECAST_URL}?" + urlencode({
            "latitude": place["latitude"], "longitude": place["longitude"],
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
            "timezone": "auto", "forecast_days": 3,
        }, safe=","), city)
        report = {"place": place, "forecast": forecast}
        with self._lock:
            self._cache[key] = (now, report)
        return report

    def _geocode(self, city: str) -> dict[str, Any]:
        # Open-Meteo matches the name only, so "Pune, India" is split into a name and a hint.
        name, _, hint = (part.strip() for part in city.partition(","))
        query = urlencode({"name": name or city, "count": 10 if hint else 1, "language": "en"})
        data = self._get_json(f"{GEOCODE_URL}?{query}", city)
        results = [r for r in (data.get("results") or []) if isinstance(r, dict)
                   and isinstance(r.get("latitude"), (int, float)) and isinstance(r.get("longitude"), (int, float))]
        if hint:
            wanted = hint.casefold()
            results = [r for r in results if wanted in {str(r.get(k, "")).casefold()
                                                        for k in ("country", "country_code", "admin1")}]
        if not results:
            raise _WeatherError(f"I couldn't find a place called {_tidy(city, 60)}.", ErrorType.NOT_FOUND)
        return results[0]

    def _get_json(self, url: str, city: str) -> dict[str, Any]:
        request = urllib.request.Request(url, headers={
            "User-Agent": USER_AGENT, "Accept": "application/json", "Accept-Encoding": "identity"})
        try:
            with self._open(request, timeout=_TIMEOUT_S) as response:
                status = getattr(response, "status", None) or response.getcode() or 200
                if status >= 400:
                    raise _WeatherError("The weather service had a problem.", ErrorType.NETWORK)
                data = json.loads(response.read(_MAX_BYTES).decode("utf-8", "replace"))
        except _WeatherError:
            raise
        except (socket.timeout, TimeoutError) as exc:
            raise _WeatherError("The weather service took too long to answer.", ErrorType.TIMEOUT) from exc
        except urllib.error.HTTPError as exc:
            raise _WeatherError(f"The weather service answered with an error ({exc.code}).",
                                ErrorType.NETWORK) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise _WeatherError("The weather service took too long to answer.", ErrorType.TIMEOUT) from exc
            raise _WeatherError("I couldn't reach the weather service.", ErrorType.NETWORK) from exc
        except (OSError, ValueError) as exc:  # includes bad JSON
            raise _WeatherError("I couldn't reach the weather service.", ErrorType.NETWORK) from exc
        if not isinstance(data, dict) or data.get("error"):
            raise _WeatherError("The weather service sent something I couldn't use.", ErrorType.NETWORK)
        return data

    # -- wording ------------------------------------------------------------------

    def _answer(self, report: dict[str, Any], when: str) -> ToolResult:
        place, forecast = report["place"], report["forecast"]
        name = _tidy(str(place.get("name") or "That place"), 60)
        daily = forecast.get("daily") or {}
        current = forecast.get("current") or {}
        index = 1 if when == "tomorrow" else 0
        high = _number_at(daily.get("temperature_2m_max"), index)
        low = _number_at(daily.get("temperature_2m_min"), index)
        rain = _number_at(daily.get("precipitation_probability_max"), index)
        day_code = _number_at(daily.get("weather_code"), index)
        data: dict[str, Any] = {
            "city": name, "country": place.get("country"), "when": when,
            "high_c": high, "low_c": low, "rain_chance_pct": rain,
        }
        rain_text = f", with a {_speak_number(rain)} percent chance of rain" if rain is not None and rain > 0 else ""

        if when == "now":
            temp = _number_at([current.get("temperature_2m")], 0)
            if temp is None:
                return ToolResult.failure("The weather service sent something I couldn't use.",
                                          ErrorType.NETWORK)
            feels = _number_at([current.get("apparent_temperature")], 0)
            humidity = _number_at([current.get("relative_humidity_2m")], 0)
            wind = _number_at([current.get("wind_speed_10m")], 0)
            code = current.get("weather_code")
            hour = _hour(current.get("time"))
            condition = describe_code(code, daytime=hour is None or 6 <= hour < 18)
            data.update(temperature_c=temp, feels_like_c=feels, humidity_pct=humidity, wind_kmh=wind,
                        condition=condition, weather_code=code)
            text = f"{name}: {_speak_number(temp)} degrees and {condition}"
            if humidity is not None:
                text += f", humidity {_speak_number(humidity)} percent"
            text += "."
            if feels is not None and abs(feels - temp) >= 3:
                text += f" It feels like {_speak_number(feels)}."
            if high is not None and low is not None:
                text += f" Today's high is {_speak_number(high)}, low {_speak_number(low)}{rain_text}."
            return ToolResult.success(text, **data)

        condition = describe_code(day_code)
        data.update(condition=condition, weather_code=day_code)
        if high is None or low is None:
            return ToolResult.failure("The weather service sent something I couldn't use.", ErrorType.NETWORK)
        label = "today" if when == "today" else "tomorrow"
        text = (f"{name} {label}: {condition}, high {_speak_number(high)}, "
                f"low {_speak_number(low)}{rain_text}.")
        return ToolResult.success(text, **data)


def _hour(stamp: Any) -> int | None:
    """Local hour from an Open-Meteo time such as '2026-11-17T22:30'."""
    try:
        return int(str(stamp).split("T", 1)[1][:2])
    except (IndexError, ValueError):
        return None
