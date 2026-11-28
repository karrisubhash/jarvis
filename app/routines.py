"""Routines: the user's own voice macros.

"Create a routine called work mode: open VS Code, open gmail.com and set the volume to 30." Later "work mode",
"run work mode" or "start my work mode routine" runs those steps in order, each as if the user had said it,
and "run work mode every weekday at 9 am" schedules it.

Everything lives in one small JSON file (`data/routines.json`). Names and steps come from the user's speech
and are read back to the model later, so they are sanitised like memory text. This module only stores,
matches and schedules routines; running one is the integrator's `Runner` (each step is a separate request
that goes through its own permission checks).
"""

from __future__ import annotations

import difflib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from dataclasses import replace as _dc_replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable

from app.memory import read_json, sanitize, write_json_atomic
from app.tools.base import ToolContext

log = logging.getLogger(__name__)

MAX_ROUTINES = 30
MAX_STEPS = 15
MAX_STEP_CHARS = 200
MAX_NAME_CHARS = 40
# A scheduled routine runs from its time until this long after; if Jarvis was off for the whole window it
# is skipped for that day rather than run late.
RUN_WINDOW = timedelta(minutes=10)
WEEK = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_DAY_FULL = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_DAY_SETS = {"daily": frozenset(range(7)), "weekdays": frozenset(range(5)), "weekends": frozenset({5, 6})}

# Words that are Jarvis's own controls; a routine with one of these names would hijack them.
_RESERVED = {"stop", "cancel", "yes", "no", "help", "exit", "quit", "pause", "resume", "never mind", "nevermind",
             "routine", "routines", "all", "list", "nothing", "jarvis", "hey jarvis", "ok", "okay", "thanks",
             "thank you", "hello", "hi", "hey", "wait", "shut up", "be quiet", "go to sleep", "sleep", "repeat"}


class RoutineError(ValueError):
    """A speakable reason a routine request can't be done."""


class RoutineNotFound(RoutineError):
    pass


class RoutineExists(RoutineError):
    pass


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class Routine:
    name: str                      # as the user said it, tidied ("work mode")
    key: str                       # normalised for matching ("work mode")
    steps: list[str]
    schedule: dict | None = None   # {"time": "HH:MM", "days": "daily" | "weekdays" | "weekends" | ["mon", ...]}
    last_run: str | None = None    # "YYYY-MM-DD" of the last scheduled run
    created: float = 0.0

    def copy(self) -> "Routine":
        schedule = None
        if self.schedule is not None:
            days = self.schedule.get("days")
            schedule = {"time": self.schedule.get("time"), "days": list(days) if isinstance(days, list) else days}
        return _dc_replace(self, steps=list(self.steps), schedule=schedule)

    def spoken_steps(self, limit: int | None = None) -> str:
        """'open VS Code, then open gmail.com, then set the volume to 30'."""
        shown = self.steps if limit is None else self.steps[:limit]
        text = ", then ".join(shown)
        hidden = len(self.steps) - len(shown)
        if hidden > 0:
            text += f", and {hidden} more step{'' if hidden == 1 else 's'}"
        return text


@dataclass
class RunReport:
    steps_total: int
    steps_run: int
    failed_step: int | None = None          # 1-based
    replies: list[str] = field(default_factory=list)   # replies[i] = what step i+1 said back
    stopped: bool = False                   # cancelled by the user


# Implemented by the integrator inside the agent: runs each step as a separate request, in order, and stops
# at the first failed step (or when ctx.cancel is cancelled).
Runner = Callable[[Routine, ToolContext], RunReport]


# ---------------------------------------------------------------------------
# Names and steps
# ---------------------------------------------------------------------------

def _plain(text: str | None) -> str:
    """Casefold, letters/digits/spaces only, single spaces."""
    text = sanitize(text or "").casefold().replace("'", "").replace("’", "")
    return " ".join(re.sub(r"[\W_]+", " ", text).split())


def routine_key(name: str | None) -> str:
    """'My Work-Mode routine' -> 'work mode'."""
    key = _plain(name)
    key = re.sub(r"^(?:my|the|our)\s+", "", key)
    key = re.sub(r"\s+routine$", "", key)
    return key


def tidy_name(name: str | None) -> str:
    """The name as said, tidied: no markup, no 'my ... routine', single spaces. Raises RoutineError."""
    text = sanitize(name or "", 120).strip(" \"'.,!?;:")
    text = re.sub(r"^(?:my|the|our)\s+", "", text, flags=re.I)
    text = re.sub(r"\s+routine$", "", text, flags=re.I)
    text = " ".join(text.split()).strip(" \"'.,!?;:")
    key = routine_key(text)
    if not key or not re.search(r"[^\W\d_]", key):
        raise RoutineError("What should I call the routine?")
    if len(text) > MAX_NAME_CHARS:
        raise RoutineError("That name is too long. Pick a short name, a few words at most.")
    if key in _RESERVED:
        raise RoutineError(f"{key.capitalize()} is one of my own commands, so pick another name.")
    return text


def clean_step(text: str | None) -> str:
    """One step as it will be run: sanitised, without a leading 'then' or 'and'."""
    step = sanitize(text or "")
    step = re.sub(r"^(?:(?:and\s+)?then|and|after that|finally|lastly)\b[\s,]*", "", step, flags=re.I)
    return step.strip(" .,;")


# ---------------------------------------------------------------------------
# Schedules: times and days
# ---------------------------------------------------------------------------

_ONES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
         "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}


def _digits(text: str) -> str:
    """'nine thirty' -> '9 30', 'twenty one' -> '21', 'seven oh five' -> '7 05'."""
    words = text.split()
    out: list[str] = []
    i = 0
    while i < len(words):
        word = words[i]
        nxt = words[i + 1] if i + 1 < len(words) else ""
        if word in _TENS:
            n = _TENS[word]
            if 0 < _ONES.get(nxt, 0) < 10:
                n += _ONES[nxt]
                i += 1
            out.append(str(n))
        elif word in _ONES:
            out.append(str(_ONES[word]))
        elif word in ("oh", "o") and out and out[-1].isdigit() and 0 < _ONES.get(nxt, 0) < 10:
            out.append(f"0{_ONES[nxt]}")
            i += 1
        else:
            out.append(word)
        i += 1
    return " ".join(out)


def _to_24(hour: int, meridiem: str | None, night: bool, zero_padded: bool) -> int | None:
    if meridiem:
        if 12 < hour <= 23:
            return hour if meridiem == "pm" else None      # "21:30 in the evening"
        if not 1 <= hour <= 12:
            return None
        if night and (hour == 12 or hour < 5):
            return hour % 12                                # "12 at night", "2 at night"
        return hour % 12 + (12 if meridiem == "pm" else 0)
    if not 0 <= hour <= 23:
        return None
    if 1 <= hour <= 6 and not zero_padded:
        return hour + 12   # a bare "5" is more likely 5 PM than 5 AM; the reply says which
    return hour


def parse_time(text: str | None) -> str | None:
    """'9', '9 am', '9:30 pm', '21:30', 'nine thirty', 'half past nine', 'quarter to eight', 'noon' -> 'HH:MM'.
    A bare hour from 1 to 6 is taken as PM, 7 to 12 as AM/noon. None if it can't be understood."""
    if text is None:
        return None
    t = str(text).casefold().replace("’", "'").strip()
    if not t or len(t) > 60:
        return None
    t = re.sub(r"(\d)\s*\.\s*(\d\d)\b", r"\1:\2", t)        # 9.30 -> 9:30
    t = re.sub(r"(\d)([a-z])", r"\1 \2", t)                   # 9am -> 9 am
    t = re.sub(r"\b([ap])\s*\.?\s*m\b\.?", r" \1m ", t)       # a.m. / a m -> am
    t = re.sub(r"[^a-z0-9: ]", " ", t.replace("'", ""))
    t = re.sub(r"\bo\s?clock\b", " ", t)
    meridiem, night = None, False
    if re.search(r"\bmorning\b", t):
        meridiem = "am"
    elif re.search(r"\b(?:afternoon|evening|tonight)\b", t):
        meridiem = "pm"
    elif re.search(r"\bnight\b", t):
        meridiem, night = "pm", True
    t = re.sub(r"\b(?:in the|this|at|around|about|by|sharp|exactly|morning|afternoon|evening|tonight|night)\b",
               " ", t)
    t = _digits(" ".join(t.split()))
    if t in ("noon", "midday", "12 noon", "12 midday"):
        return "12:00"
    if t in ("midnight", "12 midnight"):
        return "00:00"

    m = re.fullmatch(r"(?:(?P<mins>\d{1,2})(?: minutes?)?|(?P<word>half|(?:a )?quarter))\s+"
                     r"(?P<dir>past|after|to|before|till|til)\s+(?P<h>\d{1,2})(?:\s+(?P<ap>am|pm))?", t)
    if m:
        offset = int(m["mins"]) if m["mins"] else (30 if m["word"] == "half" else 15)
        forward = m["dir"] in ("past", "after")
        if offset >= 60 or (m["word"] == "half" and not forward):
            return None
        hour = _to_24(int(m["h"]), m["ap"] or meridiem, night, zero_padded=False)
        if hour is None:
            return None
        total = (hour * 60 + (offset if forward else -offset)) % 1440
        return f"{total // 60:02d}:{total % 60:02d}"

    m = re.fullmatch(r"(?P<h>\d{1,2})(?:(?::|\s+)(?P<m>\d{2}))?(?:\s+(?P<ap>am|pm))?", t)
    if m:
        hour_text, minute = m["h"], int(m["m"] or 0)
    else:
        m = re.fullmatch(r"(?P<hm>\d{3,4})(?:\s+(?P<ap>am|pm))?", t)   # "930", "2130"
        if not m:
            return None
        hour_text, minute = m["hm"][:-2], int(m["hm"][-2:])
    if minute > 59:
        return None
    hour = _to_24(int(hour_text), m["ap"] or meridiem, night, zero_padded=len(hour_text) == 2 and hour_text[0] == "0")
    if hour is None:
        return None
    return f"{hour:02d}:{minute:02d}"


_DAY_WORDS: dict[str, int] = {}
for _i, _names in enumerate((("monday", "mon", "mondays"), ("tuesday", "tue", "tues", "tuesdays"),
                             ("wednesday", "wed", "weds", "wednesdays"),
                             ("thursday", "thu", "thur", "thurs", "thursdays"), ("friday", "fri", "fridays"),
                             ("saturday", "sat", "saturdays"), ("sunday", "sun", "sundays"))):
    for _n in _names:
        _DAY_WORDS[_n] = _i
_DAY_GROUPS = {"weekday": _DAY_SETS["weekdays"], "weekdays": _DAY_SETS["weekdays"],
               "weekend": _DAY_SETS["weekends"], "weekends": _DAY_SETS["weekends"],
               "day": _DAY_SETS["daily"], "days": _DAY_SETS["daily"], "daily": _DAY_SETS["daily"],
               "everyday": _DAY_SETS["daily"]}
_DAY_FILLER = {"every", "each", "on", "only", "and", "or", "plus", "also", "the", "of", "at", "in", "a", "per",
               "single", "week", "morning", "mornings", "afternoon", "afternoons", "evening", "evenings", "night",
               "nights"}
_DAY_RANGE = {"to", "through", "thru", "till", "til", "until"}


def _normal_days(days: Iterable[int]) -> str | list[str]:
    found = frozenset(days)
    for name, members in _DAY_SETS.items():
        if found == members:
            return name
    return [WEEK[d] for d in sorted(found)]


def parse_days(text: str | list[str] | None) -> str | list[str] | None:
    """'every day', 'daily', 'weekdays', 'every weekday', 'weekends', 'monday and wednesday', 'mon,wed,fri',
    'monday to friday' -> 'daily' | 'weekdays' | 'weekends' | ['mon', 'wed']. Nothing given means daily.
    None if it can't be understood."""
    if text is None:
        return "daily"
    if isinstance(text, (list, tuple)):
        text = " ".join(str(t) for t in text)
    t = str(text).casefold().replace("-", " to ")
    t = " ".join(re.sub(r"[^a-z0-9 ]", " ", t).split())
    if not t:
        return "daily"
    if len(t) > 100:
        return None
    t = re.sub(r"\b(?:work|working|business|school|week)\s+days?\b", "weekdays", t)
    t = re.sub(r"\bweek\s+ends?\b", "weekends", t)
    t = re.sub(r"\b(?:7|seven)\s+days(?:\s+a\s+week)?\b", "daily", t)
    if re.fullmatch(r"(?:all|the whole|whole|all the|every day of the|each day of the)\s+week|always", t):
        return "daily"
    days: set[int] = set()
    previous: int | None = None
    pending_range = False
    for word in t.split():
        if word in _DAY_WORDS:
            day = _DAY_WORDS[word]
            if pending_range and previous is not None:
                d = previous
                while True:
                    days.add(d)
                    if d == day:
                        break
                    d = (d + 1) % 7
                pending_range = False
            else:
                days.add(day)
            previous = day
        elif word in _DAY_RANGE:
            if previous is None or pending_range:
                return None
            pending_range = True
        elif word in _DAY_GROUPS:
            days |= _DAY_GROUPS[word]
            previous = None
        elif word in _DAY_FILLER:
            continue
        else:
            return None
    if pending_range or not days:
        return None
    return _normal_days(days)


def _valid_time(value: object) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"\d{2}:\d{2}", value):
        h, m = int(value[:2]), int(value[3:])
        if h <= 23 and m <= 59:
            return value
    return None


def _valid_days(value: object) -> str | list[str] | None:
    if isinstance(value, str) and value in _DAY_SETS:
        return value
    if isinstance(value, list) and value and all(isinstance(d, str) and d in WEEK for d in value):
        return _normal_days(WEEK.index(d) for d in value)
    return None


def _day_numbers(days: str | list[str]) -> frozenset[int]:
    if isinstance(days, str):
        return _DAY_SETS.get(days, frozenset())
    return frozenset(WEEK.index(d) for d in days if d in WEEK)


def describe_time(hhmm: str) -> str:
    """'09:00' -> '9 AM', '21:30' -> '9:30 PM', '12:00' -> 'noon'."""
    hour, minute = int(hhmm[:2]), int(hhmm[3:5])
    if (hour, minute) == (12, 0):
        return "noon"
    if (hour, minute) == (0, 0):
        return "midnight"
    clock = f"{hour % 12 or 12}" + (f":{minute:02d}" if minute else "")
    return f"{clock} {'AM' if hour < 12 else 'PM'}"


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def describe_days(days: str | list[str]) -> str:
    """'every day', 'every weekday', 'on weekends', 'every Monday and Wednesday'."""
    if days == "daily":
        return "every day"
    if days == "weekdays":
        return "every weekday"
    if days == "weekends":
        return "on weekends"
    return "every " + _join([_DAY_FULL[WEEK.index(d)] for d in days if d in WEEK])


def describe_schedule(schedule: dict) -> str:
    """'every weekday at 9 AM'."""
    return f"{describe_days(schedule['days'])} at {describe_time(schedule['time'])}"


# ---------------------------------------------------------------------------
# Matching spoken phrases to routines
# ---------------------------------------------------------------------------

_LEAD = re.compile(
    r"^(?:(?:hey|hi|ok|okay)\s+)?(?:jarvis\s+)?"
    r"(?:(?:please|kindly|just|now|go ahead and|can you|could you|would you|will you|lets|let us|i want to|"
    r"i want you to|id like to|i would like to|its time for|it is time for|time for|time to)\s+)*")
_TRAIL = re.compile(r"(?:\s+(?:please|now|for me|jarvis|right now|again|sir|thanks|thank you))+$")
_RUN_VERBS = r"(?:run|start|do|activate|begin|launch|execute|trigger|kick off|fire up)"
_WITH_ROUTINE = re.compile(rf"(?:{_RUN_VERBS}\s+)?(?:(?:my|the|our|a)\s+)?(?P<x>.+?)\s+routine")
_RUN = re.compile(rf"{_RUN_VERBS}\s+(?:(?:my|the|our)\s+)?(?P<x>.+)")
_MODE = re.compile(r"(?:switch to|switch into|switch on|turn on|enable|enter|go into|get into|put me in|"
                   r"put me into|go to)\s+(?:(?:my|the)\s+)?(?P<x>.+?\s+mode)(?:\s+on)?")
_MODE_ON = re.compile(r"(?:(?:my|the)\s+)?(?P<x>.+?\s+mode)\s+on")
# A phrase starting with one of these is about routines (or something else), never a request to run one.
_NOT_A_RUN = {"delete", "remove", "erase", "forget", "show", "list", "create", "make", "add", "edit", "change",
              "rename", "update", "schedule", "unschedule", "cancel", "stop", "end", "quit", "pause", "what",
              "whats", "which", "how", "when", "where", "why", "who", "is", "are", "was", "does", "did", "can",
              "could", "should", "tell", "describe", "read", "set", "new", "save", "record", "build", "define",
              "teach", "dont", "never", "explain", "about", "help", "open", "close", "play", "search", "send"}


def _lookup(text: str, routines: dict[str, Routine], *, mode_both: bool = False, prefix: bool = False,
            fuzzy: bool = False) -> Routine | None:
    key = routine_key(text)
    if not key or not routines:
        return None
    if key in routines:
        return routines[key]
    if key.endswith(" mode") and key[:-5] in routines:          # "focus mode" -> a routine named "focus"
        return routines[key[:-5]]
    if mode_both and f"{key} mode" in routines:                  # "start focus" -> "focus mode"
        return routines[f"{key} mode"]
    if prefix and len(key) >= 3:
        for hits in ([r for k, r in routines.items() if k.startswith(key + " ")],
                     [r for k, r in routines.items() if k.startswith(key)]):
            if len(hits) == 1:
                return hits[0]
            if hits:
                break
    if fuzzy:
        close = difflib.get_close_matches(key, list(routines), n=1, cutoff=0.85)
        if close:
            return routines[close[0]]
    return None


def _strip_filler(text: str) -> str:
    return _TRAIL.sub("", _LEAD.sub("", text)).strip()


def _match_phrase(phrase: str | None, routines: dict[str, Routine]) -> Routine | None:
    if not phrase or not routines:
        return None
    text = _plain(phrase)
    if not text or len(text) > 120:
        return None
    if text in routines:                                         # literally a routine's name: always wins
        return routines[text]
    text = _strip_filler(text)
    if not text:
        return None
    bare = re.sub(r"^(?:my|the|our)\s+", "", text)
    if text in routines or bare in routines:
        return routines.get(text) or routines[bare]
    if text.split()[0] in _NOT_A_RUN:
        return None
    m = _WITH_ROUTINE.fullmatch(text)
    if m:                                                        # "run my X routine", "X routine"
        return _lookup(m["x"], routines, mode_both=True, prefix=True, fuzzy=True)
    m = _RUN.fullmatch(text)
    if m:                                                        # "run X", "start X"
        return _lookup(m["x"], routines, mode_both=True, fuzzy=True)
    m = _MODE.fullmatch(text) or _MODE_ON.fullmatch(text)
    if m:                                                        # "switch to X mode", "X mode on"
        return _lookup(m["x"], routines)
    if bare.endswith(" mode"):                                   # "focus mode" -> a routine named "focus"
        return _lookup(bare, routines)
    return None


def _starts_a_routine(step: str, routines: dict[str, Routine]) -> bool:
    """True if running this step would start a routine (a loop risk), including one that doesn't exist yet."""
    if _match_phrase(step, routines) is not None:
        return True
    text = _strip_filler(_plain(step))
    if not text or text.split()[0] in _NOT_A_RUN:
        return False
    return bool(re.search(r"\broutines?$", text) or re.match(rf"{_RUN_VERBS}\s+(?:.+\s+)?routines?\b", text))


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------

class RoutineStore:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time):
        self.path = Path(path)
        self._clock = clock
        self._lock = threading.RLock()
        self._routines: dict[str, Routine] = {}
        self._load()

    # -- persistence ----------------------------------------------------------------

    def _load(self) -> None:
        data = read_json(self.path)
        if data is None:
            if self.path.exists():
                log.warning("Could not read %s; starting with no routines", self.path)
            return
        items = data.get("routines", []) if isinstance(data, dict) else data if isinstance(data, list) else []
        for raw in items:
            if len(self._routines) >= MAX_ROUTINES:
                break
            try:
                routine = self._from_json(raw)
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
            if routine is not None and routine.key not in self._routines:
                self._routines[routine.key] = routine

    @staticmethod
    def _from_json(raw: dict) -> Routine | None:
        name = tidy_name(str(raw["name"]))
        steps = [s for s in (clean_step(str(x)) for x in raw["steps"] if isinstance(x, str))
                 if s and len(s) <= MAX_STEP_CHARS][:MAX_STEPS]
        if not steps:
            return None
        schedule = None
        sched = raw.get("schedule")
        if isinstance(sched, dict):
            hhmm, days = _valid_time(sched.get("time")), _valid_days(sched.get("days"))
            if hhmm and days:
                schedule = {"time": hhmm, "days": days}
        last_run = raw.get("last_run")
        if not (isinstance(last_run, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", last_run)):
            last_run = None
        return Routine(name, routine_key(name), steps, schedule, last_run, float(raw.get("created") or 0.0))

    def _save(self) -> None:
        payload = {"routines": [r.copy().__dict__ for r in self._routines.values()]}
        write_json_atomic(self.path, json.dumps(payload, ensure_ascii=False, indent=1))

    def _commit(self, backup: dict[str, Routine]) -> None:
        """Save, or put the routines back as they were if the file can't be written."""
        try:
            self._save()
        except BaseException:
            self._routines = backup
            raise

    def _backup(self) -> dict[str, Routine]:
        return {k: r.copy() for k, r in self._routines.items()}

    # -- helpers --------------------------------------------------------------------

    def _require(self, name: str | None) -> Routine:
        routine = _lookup(name or "", self._routines, prefix=True, fuzzy=True)
        if routine is None:
            shown = sanitize(name or "", MAX_NAME_CHARS) or "that"
            raise RoutineNotFound(f"I don't have a routine called {shown}.")
        return routine

    @staticmethod
    def _clean_steps(steps: Iterable[str] | str | None, empty_message: str) -> list[str]:
        if isinstance(steps, str):
            steps = [steps]
        out = []
        for i, raw in enumerate(steps or [], 1):
            step = clean_step(raw)
            if not step:
                continue
            if len(step) > MAX_STEP_CHARS:
                raise RoutineError(f"Step {i} is too long. Keep each step under {MAX_STEP_CHARS} characters.")
            out.append(step)
        if not out:
            raise RoutineError(empty_message)
        if len(out) > MAX_STEPS:
            raise RoutineError(f"A routine can have up to {MAX_STEPS} steps.")
        return out

    @staticmethod
    def _check_loops(steps: list[str], routines: dict[str, Routine], first_number: int = 1) -> None:
        for i, step in enumerate(steps, first_number):
            if _starts_a_routine(step, routines):
                raise RoutineError(f"Step {i} would start a routine, and a routine can't run other routines.")

    # -- editing --------------------------------------------------------------------

    def create(self, name: str, steps: list[str], replace: bool = False) -> Routine:
        tidy = tidy_name(name)
        key = routine_key(tidy)
        clean = self._clean_steps(steps, "What should the routine do? Tell me its steps.")
        with self._lock:
            existing = self._routines.get(key)
            if existing is not None and not replace:
                raise RoutineExists(f"You already have a routine called {existing.name}.")
            if existing is None and len(self._routines) >= MAX_ROUTINES:
                raise RoutineError(f"You have {MAX_ROUTINES} routines, the most I keep. Delete one first.")
            candidate = Routine(tidy, key, clean, created=self._clock())
            if existing is not None:   # new steps; the schedule stays
                candidate.schedule, candidate.last_run, candidate.created = (
                    existing.copy().schedule, existing.last_run, existing.created)
            others = {k: r for k, r in self._routines.items() if k != key}
            self._check_loops(clean, {**others, key: candidate})
            for other in others.values():
                if any(_match_phrase(step, {key: candidate}) for step in other.steps):
                    raise RoutineError(f"Your {other.name} routine has a step that would start this one, "
                                       "so pick another name.")
            backup = self._backup()
            self._routines[key] = candidate
            self._commit(backup)
            return candidate.copy()

    def add_steps(self, name: str, steps: list[str]) -> Routine:
        clean = self._clean_steps(steps, "Which steps should I add?")
        with self._lock:
            routine = self._require(name)
            total = len(routine.steps) + len(clean)
            if total > MAX_STEPS:
                raise RoutineError(f"That would make {total} steps, and a routine can have up to {MAX_STEPS}.")
            self._check_loops(clean, self._routines, len(routine.steps) + 1)
            backup = self._backup()
            routine.steps.extend(clean)
            self._commit(backup)
            return routine.copy()

    def remove_step(self, name: str, index: int) -> tuple[Routine, str]:
        """Remove step `index` (1-based). Returns the routine as it is now and the removed step."""
        with self._lock:
            routine = self._require(name)
            count = len(routine.steps)
            if not isinstance(index, int) or not 1 <= index <= count:
                raise RoutineError(f"{routine.name[:1].upper() + routine.name[1:]} has "
                                   f"{count} step{'' if count == 1 else 's'}, so there's no step {index}.")
            if count == 1:
                raise RoutineError("That's its only step. Delete the routine instead.")
            backup = self._backup()
            removed = routine.steps.pop(index - 1)
            self._commit(backup)
            return routine.copy(), removed

    def delete(self, name: str) -> Routine | None:
        with self._lock:
            routine = _lookup(name or "", self._routines, prefix=True, fuzzy=True)
            if routine is None:
                return None
            backup = self._backup()
            del self._routines[routine.key]
            self._commit(backup)
            return routine.copy()

    # -- reading --------------------------------------------------------------------

    def get(self, name: str | None) -> Routine | None:
        """Exact name, then a unique prefix, then a close match (difflib >= 0.85), else None."""
        with self._lock:
            routine = _lookup(name or "", self._routines, prefix=True, fuzzy=True)
            return routine.copy() if routine else None

    def all(self) -> list[Routine]:
        with self._lock:
            return [r.copy() for r in self._routines.values()]

    def trigger(self, phrase: str) -> str | None:
        """The name of the routine a spoken phrase asks to run ('run work mode', 'start my work mode
        routine', 'work mode', 'focus mode' for a routine named 'focus'), or None. Ordinary commands never
        match unless a routine is literally named that."""
        with self._lock:
            routine = _match_phrase(phrase, self._routines)
            return routine.name if routine else None

    # -- schedules ------------------------------------------------------------------

    def set_schedule(self, name: str, time_text: str | None, days: str | list[str] | None = None) -> Routine:
        if not (time_text or "").strip():
            raise RoutineError("What time should it run?")
        hhmm = parse_time(time_text)
        if hhmm is None:
            raise RoutineError("I didn't understand that time. Say something like 9 AM or 6:30 PM.")
        day_spec = parse_days(days)
        if day_spec is None:
            raise RoutineError("I didn't understand those days. Say every day, weekdays, weekends or day names.")
        with self._lock:
            routine = self._require(name)
            backup = self._backup()
            routine.schedule = {"time": hhmm, "days": day_spec}
            # Scheduling doesn't run it: if today's slot has already started, the first run is the next one.
            now = datetime.fromtimestamp(self._clock())
            routine.last_run = None
            for day in (now.date() - timedelta(days=1), now.date()):
                start = self._start(day, hhmm)
                if day.weekday() in _day_numbers(day_spec) and start <= now and (
                        day == now.date() or now < start + RUN_WINDOW):
                    routine.last_run = day.isoformat()
            self._commit(backup)
            return routine.copy()

    def clear_schedule(self, name: str) -> tuple[Routine, dict | None]:
        """Returns the routine and the schedule it had (None if it had none)."""
        with self._lock:
            routine = self._require(name)
            old = routine.copy().schedule
            if old is not None:
                backup = self._backup()
                routine.schedule = None
                routine.last_run = None
                self._commit(backup)
            return routine.copy(), old

    @staticmethod
    def _start(day: date, hhmm: str) -> datetime:
        return datetime(day.year, day.month, day.day, int(hhmm[:2]), int(hhmm[3:5]))

    def due(self, now: datetime) -> list[Routine]:
        """Scheduled routines to run now: once a day, on a matching weekday, from their time until
        RUN_WINDOW after. A slot missed entirely (Jarvis was off) is skipped, never run late. Each returned
        routine is marked as run for that day."""
        if now.tzinfo is not None:
            now = now.astimezone().replace(tzinfo=None)
        out: list[Routine] = []
        with self._lock:
            backup = self._backup()
            for routine in self._routines.values():
                schedule = routine.schedule
                if not schedule:
                    continue
                for day in (now.date() - timedelta(days=1), now.date()):   # a window may cross midnight
                    start = self._start(day, schedule["time"])
                    if (day.weekday() in _day_numbers(schedule["days"]) and start <= now < start + RUN_WINDOW
                            and (routine.last_run or "") < day.isoformat()):
                        routine.last_run = day.isoformat()
                        out.append(routine.copy())
                        break
            if out:
                try:
                    self._commit(backup)
                except OSError:
                    # Run them anyway; at worst one runs again if Jarvis restarts inside the window.
                    log.warning("Could not save %s after marking routines as run", self.path)
                    for r in out:
                        self._routines[r.key].last_run = r.last_run
        return out
