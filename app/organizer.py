"""The personal organizer: timers, alarms, reminders and lists (to-do, shopping, notes).

Everything lives in one small JSON file (`data/organizer.json`) so it survives restarts. Items that fall
due are handed to the voice loop by `pop_due()`; it speaks them. Text here comes from the user's speech
and is shown to the model later ("what's on my list"), so it is sanitised like memory text.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from app.memory import read_json, sanitize, write_json_atomic

log = logging.getLogger(__name__)

MAX_REMINDERS = 50
MAX_LISTS = 20
MAX_ITEMS = 200
MAX_TEXT = 200
# Something that fell due while Jarvis was off is still worth saying, but not as if it were on time.
LATE_AFTER_S = 90
MAX_AHEAD_DAYS = 366

# ---------------------------------------------------------------------------
# Words -> numbers, durations and clock times
# ---------------------------------------------------------------------------

_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "a": 1, "an": 1}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
         "ninety": 90}
_NUMBER_WORD = "|".join(sorted([*_UNITS, *_TENS], key=len, reverse=True))
_NUM = rf"(?:\d+(?:\.\d+)?|(?:{_NUMBER_WORD})(?:[ -](?:one|two|three|four|five|six|seven|eight|nine))?)"
_UNIT_WORDS = r"seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?"
_DURATION_PART = re.compile(
    rf"(?P<n2>{_NUM})\s+and\s+(?:a\s+)?half\s+(?P<u2>{_UNIT_WORDS})\b"
    rf"|(?P<n>{_NUM})\s*(?P<u>{_UNIT_WORDS})\b"
    rf"|(?P<half>half an? hour|half hour)\b|(?P<qh>quarter of an hour|quarter hour)\b", re.I)
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


def _number(text: str) -> float | None:
    text = text.lower().strip()
    try:
        return float(text)
    except ValueError:
        pass
    words = re.split(r"[ -]", text)
    total = 0
    for word in words:
        if word in _TENS:
            total += _TENS[word]
        elif word in _UNITS:
            total += _UNITS[word]
        else:
            return None
    return float(total)


def parse_duration(text: str) -> int | None:
    """'5 minutes', 'an hour and a half', '1 hour 30 minutes', 'ninety seconds' -> seconds, or None."""
    text = text.lower().replace("-", " ").strip()
    total = 0.0
    found = False
    spelled_out = False  # "2 and a half hours" already counted its half
    for m in _DURATION_PART.finditer(text):
        found = True
        if m["n2"]:
            n = _number(m["n2"])
            if n is None:
                return None
            total += (n + 0.5) * _UNIT_SECONDS[m["u2"][0]]
            spelled_out = True
        elif m["half"]:
            total += 1800
        elif m["qh"]:
            total += 900
        else:
            n = _number(m["n"])
            if n is None:
                return None
            total += n * _UNIT_SECONDS[m["u"][0]]
    if not spelled_out and re.search(r"\b(?:and a half|and half)\b", text) and found:
        # "an hour and a half": half of the last unit
        last = list(_DURATION_PART.finditer(text))[-1]
        if last["u"]:
            total += _UNIT_SECONDS[last["u"][0]] * 0.5
    if not found or total <= 0:
        return None
    return int(round(total))


_CLOCK = re.compile(
    r"(?:\bat\s+)?\b(?P<h>\d{1,2})(?:\s*[:.]\s*|\s+)?(?P<m>\d{2})?\s*(?P<ap>a\.?\s?m\.?|p\.?\s?m\.?)?(?![\d:])", re.I)
_DAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6}
_PARTS_OF_DAY = {"morning": 8, "noon": 12, "afternoon": 15, "evening": 18, "tonight": 20, "night": 21}


def parse_when(text: str, now: datetime | None = None) -> datetime | None:
    """A future moment from 'in 10 minutes', 'at 7:30 pm', 'tomorrow at 6', 'friday 9 am', 'tonight',
    or an ISO date-time. Naive local time in, naive local time out. None if it can't be understood."""
    now = (now or datetime.now()).replace(microsecond=0, tzinfo=None)
    raw = " ".join(text.strip().lower().split())
    if not raw:
        return None
    iso = re.fullmatch(r"\d{4}-\d{2}-\d{2}[t ]\d{1,2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:?\d{2}|z)?", raw)
    if iso:
        try:
            moment = datetime.fromisoformat(raw.upper().replace("Z", "+00:00"))
        except ValueError:
            return None
        if moment.tzinfo is not None:
            moment = moment.astimezone().replace(tzinfo=None)
        return moment
    relative = re.match(r"^(?:in|after|for|within)\s+(.*)$", raw)
    span = parse_duration(relative.group(1)) if relative else None
    if (span is None and not relative and not re.search(r"\b(?:at|tomorrow|today|tonight)\b", raw)
            and not re.search(r"\d\s*(?:am|pm|a m|p m)\b", raw)):
        span = parse_duration(raw)
    if span:
        return now + timedelta(seconds=span)

    day: datetime | None = None
    today_named = False
    part: str | None = None
    hour_default: int | None = None
    body = raw
    if re.search(r"\btomorrow\b", body):
        day = now + timedelta(days=1)
        body = re.sub(r"\btomorrow\b", " ", body)
    elif re.search(r"\bday after tomorrow\b", body):
        day = now + timedelta(days=2)
        body = re.sub(r"\bday after tomorrow\b", " ", body)
    else:
        for name, number in _DAYS.items():
            named = re.search(rf"\b(on |next |this )?{name}\b", body)
            if named:
                ahead = (number - now.weekday()) % 7
                if ahead == 0 and named.group(1) == "next ":
                    ahead = 7
                today_named = ahead == 0   # "friday 9 am" on a Friday morning is today
                day = now + timedelta(days=ahead)
                body = re.sub(rf"\b(?:on |next |this )?{name}\b", " ", body)
                break
    if re.search(r"\btoday\b", body):
        day = day or now
        body = re.sub(r"\btoday\b", " ", body)
    for word, hour in _PARTS_OF_DAY.items():
        if re.search(rf"\b(?:this |in the |at )?{word}\b", body):
            hour_default = hour
            part = word
            body = re.sub(rf"\b(?:this |in the |at )?{word}\b", " ", body)
            if word in ("tonight", "night") and day is None:
                day = now
            break
    if re.search(r"\bnoon\b|\bmidday\b", raw) and hour_default is None:
        hour_default = 12
    if re.search(r"\bmidnight\b", raw):
        hour_default = 0
        day = day or now + timedelta(days=1)

    m = _CLOCK.search(body)
    hour: int | None = None
    minute = 0
    if m:
        h = int(m["h"])
        minute = int(m["m"] or 0)
        ap = (m["ap"] or "").replace(".", "").replace(" ", "")
        if h > 24 or minute > 59 or (not ap and not m["m"] and "at" not in body and h > 12):
            return None
        if ap == "pm" and h < 12:
            h += 12
        elif ap == "am" and h == 12:
            h = 0
        elif not ap and hour_default is not None and h < 12 and hour_default >= 12:
            h += 12  # "6 in the evening"
        elif not ap and h == 12 and part in ("tonight", "night"):
            h = 0    # "tonight at 12" is midnight, the start of tomorrow
            day = (day or now) + timedelta(days=1)
        hour = h if h < 24 else None
        if hour is None:
            return None
        bare = not ap and hour_default is None and h <= 12 and h != 0
    elif hour_default is not None:
        hour, bare = hour_default, False
    else:
        return None

    if day is None:
        candidate = now.replace(hour=hour, minute=minute, second=0)
        if bare:
            # "at 7": the soonest 7 o'clock, morning or evening
            options = [now.replace(hour=hour % 12, minute=minute, second=0) + timedelta(days=d, hours=h)
                       for d in (0, 1) for h in (0, 12)]
            future = sorted(o for o in options if o > now)
            return future[0] if future else None
        return candidate if candidate > now else candidate + timedelta(days=1)
    moment = day.replace(hour=hour, minute=minute, second=0)
    if moment > now:
        return moment
    return moment + timedelta(days=7) if today_named else None


def describe_moment(moment: datetime, now: datetime | None = None) -> str:
    """'7:30 PM', 'tomorrow at 7:30 PM', 'Friday at 9:00 AM' - how it is said back."""
    now = (now or datetime.now()).replace(tzinfo=None)
    clock = moment.strftime("%I:%M %p").lstrip("0")
    clock = clock.replace(":00 ", " ")  # "7 PM" reads better than "7:00 PM"
    days = (moment.date() - now.date()).days
    if days == 0:
        return clock
    if days == 1:
        return f"tomorrow at {clock}"
    if days < 7:
        return f"{moment.strftime('%A')} at {clock}"
    return f"{moment.strftime('%d %B').lstrip('0')} at {clock}"


def describe_duration(seconds: int) -> str:
    seconds = int(seconds)
    parts = []
    for size, name in ((86400, "day"), (3600, "hour"), (60, "minute"), (1, "second")):
        n, seconds = divmod(seconds, size)
        if n:
            parts.append(f"{n} {name}{'s' if n != 1 else ''}")
    return " ".join(parts[:2]) or "0 seconds"


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------

@dataclass
class Reminder:
    id: int
    kind: str          # timer | alarm | reminder
    text: str
    due: float         # epoch seconds
    repeat: str = ""   # "" | daily | weekdays | weekly
    seconds: int = 0   # a timer's length, to say "your 10 minute timer"

    def spoken(self, late: bool = False) -> str:
        if self.kind == "timer":
            label = f"Your {describe_duration(self.seconds)} timer" if self.seconds else "Your timer"
            return f"{label} is done." + (f" {self.text}." if self.text else "")
        if self.kind == "alarm":
            when = datetime.fromtimestamp(self.due).strftime("%I:%M %p").lstrip("0").replace(":00 ", " ")
            return f"It's {when}." + (f" {self.text}." if self.text else " Your alarm is going off.")
        prefix = "A missed reminder: " if late else "Reminder: "
        return prefix + (self.text or "you asked me to remind you")


_ALIASES = {"to do": "todo", "to-do": "todo", "todos": "todo", "to dos": "todo", "to do list": "todo",
            "tasks": "todo", "task": "todo", "chores": "todo", "groceries": "shopping", "grocery": "shopping",
            "shopping": "shopping", "note": "notes", "notes": "notes", "ideas": "notes"}


def list_key(name: str | None) -> str:
    cleaned = sanitize(name or "", 40).lower()
    cleaned = re.sub(r"^(?:my|the|our)\s+", "", cleaned)
    cleaned = re.sub(r"\s+list$", "", cleaned).strip()
    return _ALIASES.get(cleaned, cleaned) or "todo"


class Organizer:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time):
        self.path = Path(path)
        self._clock = clock
        self._lock = threading.RLock()
        self._next_id = 1
        self._unsaved = False   # the last save failed; pop_due tries again
        self._next_try = 0.0
        self.reminders: list[Reminder] = []
        self.lists: dict[str, list[dict]] = {}
        # Called with (item, late) for everything pop_due hands out: the Telegram bridge sends them on.
        self.listeners: list[Callable[[Reminder, bool], None]] = []
        self._load()

    # -- persistence ----------------------------------------------------------------

    def _load(self) -> None:
        data = read_json(self.path)
        if not isinstance(data, dict):
            if data is None and self.path.exists():
                log.warning("Could not read %s; starting with an empty organizer", self.path)
            return
        for raw in data.get("reminders", []):
            try:
                self.reminders.append(Reminder(int(raw["id"]), str(raw["kind"]), str(raw.get("text", "")),
                                               float(raw["due"]), str(raw.get("repeat", "")),
                                               int(raw.get("seconds", 0))))
            except (KeyError, TypeError, ValueError):
                continue
        for name, items in (data.get("lists") or {}).items():
            if isinstance(items, list):
                self.lists[str(name)] = [{"text": str(i.get("text", "")), "done": bool(i.get("done"))}
                                         for i in items if isinstance(i, dict) and i.get("text")]
        self._next_id = max([r.id for r in self.reminders], default=0) + 1

    def _save(self) -> None:
        payload = {"reminders": [r.__dict__ for r in self.reminders], "lists": self.lists}
        write_json_atomic(self.path, json.dumps(payload, ensure_ascii=False, indent=1))
        self._unsaved = False

    # -- reminders, timers and alarms -------------------------------------------------

    def add(self, kind: str, text: str, due: float, repeat: str = "", seconds: int = 0) -> Reminder:
        if kind not in ("timer", "alarm", "reminder"):
            raise ValueError("kind must be timer, alarm or reminder")
        now = self._clock()
        if due <= now:
            raise ValueError("That time has already passed.")
        if repeat == "weekdays":
            first = datetime.fromtimestamp(due)
            while first.weekday() >= 5:     # an alarm for weekdays doesn't first go off on a weekend
                first += timedelta(days=1)
            due = first.timestamp()
        if due > now + MAX_AHEAD_DAYS * 86400:
            raise ValueError("That's too far ahead; I can plan up to a year.")
        text = sanitize(text, MAX_TEXT)
        with self._lock:
            if len(self.reminders) >= MAX_REMINDERS:
                raise ValueError("There are too many reminders. Cancel some first.")
            item = Reminder(self._next_id, kind, text, due, repeat if repeat in ("daily", "weekdays", "weekly") else "",
                            seconds)
            self._next_id += 1
            self.reminders.append(item)
            self.reminders.sort(key=lambda r: r.due)
            self._save()
            return item

    def upcoming(self, kind: str | None = None) -> list[Reminder]:
        with self._lock:
            return [r for r in self.reminders if kind in (None, r.kind)]

    def cancel(self, kind: str | None = None, text: str | None = None, everything: bool = False) -> list[Reminder] | None:
        """Cancel matching items. Returns the removed ones, or None if the request matches several
        and wasn't `everything` (the caller must ask which)."""
        with self._lock:
            pool = [r for r in self.reminders if kind in (None, r.kind)]
            if text:
                words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in ("the", "my", "a", "to")]
                pool = [r for r in pool if all(w in r.text.lower() for w in words)] if words else pool
            if not pool:
                return []
            if len(pool) > 1 and not everything:
                return None
            ids = {r.id for r in pool}
            self.reminders = [r for r in self.reminders if r.id not in ids]
            self._save()
            return pool

    def has_due(self) -> bool:
        now = self._clock()
        with self._lock:
            return any(r.due <= now for r in self.reminders)

    def pop_due(self) -> list[tuple[Reminder, bool]]:
        """Items that are due, as (item, late). One-off items are removed; repeating ones move on."""
        now = self._clock()
        out: list[tuple[Reminder, bool]] = []
        with self._lock:
            if self._unsaved and time.monotonic() >= self._next_try:
                self._flush()
            keep: list[Reminder] = []
            for r in self.reminders:
                if r.due > now:
                    keep.append(r)
                    continue
                out.append((Reminder(**r.__dict__), now - r.due > LATE_AFTER_S))
                if r.repeat:
                    step = 7 if r.repeat == "weekly" else 1
                    moment = datetime.fromtimestamp(r.due)
                    while moment.timestamp() <= now or (r.repeat == "weekdays" and moment.weekday() >= 5):
                        moment += timedelta(days=step)
                    r.due = moment.timestamp()
                    keep.append(r)
            if out:
                self.reminders = sorted(keep, key=lambda r: r.due)
                self._flush()
        for item, late in out:
            for listener in list(self.listeners):
                try:
                    listener(item, late)
                except Exception:
                    log.exception("A reminder listener failed")
        return out

    def _flush(self) -> None:
        """Save without raising: what fell due is said now even if the disk is locked, and is saved on a later try
        (at worst a one-off item is said again after a restart, never lost)."""
        try:
            self._save()
        except OSError as exc:
            self._unsaved = True
            self._next_try = time.monotonic() + 30.0
            log.warning("Could not save %s (%s); will try again", self.path, exc)

    # -- lists ------------------------------------------------------------------------

    def add_items(self, name: str, items: list[str]) -> tuple[str, list[str]]:
        key = list_key(name)
        clean = [t for t in (sanitize(i, MAX_TEXT) for i in items) if t]
        if not clean:
            raise ValueError("Tell me what to add.")
        with self._lock:
            if key not in self.lists and len(self.lists) >= MAX_LISTS:
                raise ValueError("There are too many lists.")
            current = self.lists.setdefault(key, [])
            added = []
            for text in clean:
                if any(e["text"].lower() == text.lower() and not e["done"] for e in current):
                    continue
                if len(current) >= MAX_ITEMS:
                    raise ValueError(f"The {key} list is full.")
                current.append({"text": text, "done": False})
                added.append(text)
            self._save()
        return key, added

    def items(self, name: str, include_done: bool = False) -> tuple[str, list[str]]:
        key = list_key(name)
        with self._lock:
            return key, [e["text"] for e in self.lists.get(key, []) if include_done or not e["done"]]

    def _match(self, key: str, query: str) -> list[dict]:
        words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in ("the", "my", "a", "an")]
        entries = self.lists.get(key, [])
        if not words:
            return []
        exact = [e for e in entries if e["text"].lower() == query.strip().lower()]
        return exact or [e for e in entries if all(w in e["text"].lower() for w in words)]

    def mark_done(self, name: str, query: str) -> tuple[str, list[str] | None]:
        key = list_key(name)
        with self._lock:
            hits = [e for e in self._match(key, query) if not e["done"]]
            if len(hits) > 1:
                return key, None
            for e in hits:
                e["done"] = True
            self._save()
            return key, [e["text"] for e in hits]

    def remove(self, name: str, query: str) -> tuple[str, list[str] | None]:
        key = list_key(name)
        with self._lock:
            hits = self._match(key, query)
            if len(hits) > 1:
                return key, None
            if hits:
                self.lists[key] = [e for e in self.lists[key] if e is not hits[0]]
                if not self.lists[key]:
                    del self.lists[key]
                self._save()
            return key, [e["text"] for e in hits]

    def clear(self, name: str) -> tuple[str, int]:
        key = list_key(name)
        with self._lock:
            count = len(self.lists.pop(key, []))
            self._save()
        return key, count

    def open_count(self, name: str = "todo") -> int:
        return len(self.items(name)[1])
