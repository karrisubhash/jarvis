"""The time somewhere else: "what time is it in London / Dubai / California?".

Places resolve to IANA time zones: first a table of countries, states and big cities that aren't zone
names themselves, then the city part of every zone name ("New_York", "Kolkata", "Tokyo"). Needs the
`tzdata` package on Windows (zoneinfo has no system database there).
"""

from __future__ import annotations

import difflib
import functools
import re
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError, available_timezones

_REGIONS = {
    # countries
    "india": "Asia/Kolkata", "usa": "America/New_York", "us": "America/New_York", "america": "America/New_York",
    "united states": "America/New_York", "uk": "Europe/London", "england": "Europe/London",
    "britain": "Europe/London", "united kingdom": "Europe/London", "scotland": "Europe/London",
    "ireland": "Europe/Dublin", "germany": "Europe/Berlin", "france": "Europe/Paris", "spain": "Europe/Madrid",
    "italy": "Europe/Rome", "netherlands": "Europe/Amsterdam", "switzerland": "Europe/Zurich",
    "russia": "Europe/Moscow", "china": "Asia/Shanghai", "japan": "Asia/Tokyo", "korea": "Asia/Seoul",
    "south korea": "Asia/Seoul", "australia": "Australia/Sydney", "new zealand": "Pacific/Auckland",
    "canada": "America/Toronto", "brazil": "America/Sao_Paulo", "mexico": "America/Mexico_City",
    "uae": "Asia/Dubai", "emirates": "Asia/Dubai", "saudi arabia": "Asia/Riyadh", "saudi": "Asia/Riyadh",
    "qatar": "Asia/Qatar", "kuwait": "Asia/Kuwait", "oman": "Asia/Muscat", "pakistan": "Asia/Karachi",
    "bangladesh": "Asia/Dhaka", "nepal": "Asia/Kathmandu", "sri lanka": "Asia/Colombo",
    "singapore": "Asia/Singapore", "malaysia": "Asia/Kuala_Lumpur", "thailand": "Asia/Bangkok",
    "indonesia": "Asia/Jakarta", "philippines": "Asia/Manila", "vietnam": "Asia/Ho_Chi_Minh",
    "egypt": "Africa/Cairo", "south africa": "Africa/Johannesburg", "nigeria": "Africa/Lagos",
    "kenya": "Africa/Nairobi", "turkey": "Europe/Istanbul", "israel": "Asia/Jerusalem", "iran": "Asia/Tehran",
    # US states
    "florida": "America/New_York", "texas": "America/Chicago", "california": "America/Los_Angeles",
    "arizona": "America/Phoenix", "colorado": "America/Denver", "hawaii": "Pacific/Honolulu",
    "alaska": "America/Anchorage",
}

# Countries and states only match exactly: a near-miss ("Austria", "Virginia") must not become another place.

_CITIES = {
    # Indian cities (all one zone)
    "delhi": "Asia/Kolkata", "new delhi": "Asia/Kolkata", "mumbai": "Asia/Kolkata", "bombay": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata", "bengaluru": "Asia/Kolkata", "hyderabad": "Asia/Kolkata",
    "chennai": "Asia/Kolkata", "pune": "Asia/Kolkata", "calcutta": "Asia/Kolkata", "vizag": "Asia/Kolkata",
    "visakhapatnam": "Asia/Kolkata", "vijayawada": "Asia/Kolkata", "ahmedabad": "Asia/Kolkata",
    # US cities
    "new york city": "America/New_York", "nyc": "America/New_York", "washington": "America/New_York",
    "washington dc": "America/New_York", "boston": "America/New_York", "miami": "America/New_York",
    "atlanta": "America/New_York", "dallas": "America/Chicago", "houston": "America/Chicago",
    "austin": "America/Chicago", "san francisco": "America/Los_Angeles",
    "silicon valley": "America/Los_Angeles", "seattle": "America/Los_Angeles", "las vegas": "America/Los_Angeles",
    "san jose": "America/Los_Angeles", "san diego": "America/Los_Angeles",
    # other cities that aren't zone names
    "beijing": "Asia/Shanghai", "abu dhabi": "Asia/Dubai", "sharjah": "Asia/Dubai", "doha": "Asia/Qatar",
    "mecca": "Asia/Riyadh", "jeddah": "Asia/Riyadh", "kyoto": "Asia/Tokyo", "osaka": "Asia/Tokyo",
    "melbourne": "Australia/Melbourne", "perth": "Australia/Perth", "manchester": "Europe/London",
    "edinburgh": "Europe/London", "munich": "Europe/Berlin", "frankfurt": "Europe/Berlin",
    "barcelona": "Europe/Madrid", "milan": "Europe/Rome", "vancouver": "America/Vancouver",
    "montreal": "America/Toronto", "ottawa": "America/Toronto", "utc": "UTC", "gmt": "UTC",
}

_ALIASES = {**_REGIONS, **_CITIES}


_AREAS = {"Africa", "America", "Antarctica", "Asia", "Atlantic", "Australia", "Europe", "Indian", "Pacific"}


def _key(text: str) -> str:
    text = re.sub(r"[^a-z ]", " ", text.lower().replace("_", " "))
    return " ".join(w for w in text.split() if w not in ("the", "in", "at", "city"))


@functools.lru_cache(maxsize=1)
def _zone_index() -> dict[str, str]:
    index: dict[str, str] = {}
    try:
        zones = available_timezones()
    except Exception:  # pragma: no cover - no tz database at all
        zones = set()
    for zone in sorted(zones):
        # Canonical areas only: the old aliases ("Canada/Atlantic", "US/Pacific") name regions, not cities.
        if zone.split("/", 1)[0] not in _AREAS or "/" not in zone:
            continue
        index.setdefault(_key(zone.rsplit("/", 1)[-1]), zone)
    return index


def zone_for(place: str) -> str | None:
    """'London' -> 'Europe/London', 'California' -> 'America/Los_Angeles'; None if unknown."""
    key = _key(place)
    if not key:
        return None
    if key in _ALIASES:
        return _ALIASES[key]
    index = _zone_index()
    if key in index:
        return index[key]
    close = difflib.get_close_matches(key, list(_CITIES) + list(index), n=1, cutoff=0.9)
    if close and close[0][0] == key[0]:
        return _CITIES.get(close[0]) or index.get(close[0])
    return None


def _offset_words(minutes: int) -> str:
    if minutes == 0:
        return "the same time as here"
    hours, mins = divmod(abs(minutes), 60)
    amount = f"{hours} hour{'s' if hours != 1 else ''}" if hours else ""
    if mins:
        amount = (amount + " and " if amount else "") + f"{mins} minutes"
    return f"{amount} {'ahead of' if minutes > 0 else 'behind'} you"


def time_in(place: str, now: datetime | None = None) -> tuple[str, dict]:
    """("It's 6:01 AM on Friday in London, 5 hours and 30 minutes behind you.", data). Raises LookupError."""
    zone = zone_for(place)
    if zone is None:
        raise LookupError(place)
    try:
        tz = ZoneInfo(zone)
    except ZoneInfoNotFoundError as exc:  # pragma: no cover - tzdata missing
        raise LookupError(place) from exc
    local = (now or datetime.now()).astimezone()
    there = local.astimezone(tz)
    diff = int(((there.utcoffset() or local.utcoffset()) - local.utcoffset()).total_seconds() // 60)  # type: ignore[operator]
    clock = there.strftime("%I:%M %p").lstrip("0")
    day = "" if there.date() == local.date() else f" on {there.strftime('%A')}"
    name = " ".join(w.capitalize() for w in _key(place).split()) or zone
    if name.lower() in ("usa", "us", "uk", "uae", "utc", "gmt", "nyc"):
        name = name.upper()
    message = f"It's {clock}{day} in {name}, {_offset_words(diff)}."
    return message, {"place": name, "zone": zone, "time": there.strftime("%Y-%m-%d %H:%M"), "offset_minutes": diff}
