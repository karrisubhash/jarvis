"""Personal-assistant tools: `reminder` (timers, alarms, reminders), `lists` (to-do, shopping, notes) and
`calculate` (maths and unit conversion). They work on `app.organizer` and `app.calc`; no network."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Callable, List, Literal

from pydantic import Field

from app.calc import CalcError, convert, evaluate
from app.errors import ErrorType
from app.organizer import (
    Organizer,
    describe_duration,
    describe_moment,
    list_key,
    parse_duration,
    parse_when,
)
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult

SPEAK_LIMIT = 6  # items read aloud before "and N more"


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


# ---------------------------------------------------------------------------
# reminder
# ---------------------------------------------------------------------------

class ReminderArgs(ToolArgs):
    action: Literal["set", "list", "cancel"]
    kind: Literal["timer", "alarm", "reminder"] | None = Field(
        None, description="timer: counts down; alarm: a clock time; reminder: with text.")
    when: str | None = Field(
        None, max_length=80,
        description='For set: "10 minutes", "in 2 hours", "7:30 pm", "tomorrow 6 am", "friday 9 am" or ISO date-time.')
    text: str | None = Field(None, max_length=200, description="What to remind about, or a label. For cancel: words to match.")
    repeat: Literal["none", "daily", "weekdays", "weekly"] = "none"
    all: bool = Field(False, description="For cancel: cancel every match.")


class ReminderTool(Tool):
    name = "reminder"
    description = ("Timers, alarms and reminders that Jarvis says out loud when they are due. "
                   "set (kind + when [+ text]), list, cancel (kind and/or text; all=true for every match).")
    risk_level = RiskLevel.LOW  # writes one small local file
    Args = ReminderArgs
    timeout_s = 10.0

    def __init__(self, store: Organizer, now: Callable[[], datetime] = datetime.now):
        self.store = store
        self._now = now

    def describe(self, args: ReminderArgs) -> str:
        return {"set": f"set a {args.kind or 'reminder'}", "list": "list your reminders",
                "cancel": "cancel a reminder"}[args.action]

    def execute(self, args: ReminderArgs, ctx: ToolContext) -> ToolResult:
        if args.action == "list":
            return self._list(args)
        if args.action == "cancel":
            return self._cancel(args)
        return self._set(args)

    def _set(self, args: ReminderArgs) -> ToolResult:
        now = self._now()
        text = (args.text or "").strip()
        when = (args.when or "").strip()
        kind = args.kind or ("reminder" if text else "timer")
        if not when:
            return ToolResult.failure("When? Say a time like 7 PM or a length like 10 minutes.", ErrorType.INVALID_COMMAND)
        seconds = 0
        if kind == "timer":
            seconds = parse_duration(when) or 0
            if seconds:
                moment = now.replace(microsecond=0) + timedelta(seconds=seconds)
            else:  # "timer until 7 pm"
                moment = parse_when(when, now)
                seconds = int((moment - now).total_seconds()) if moment is not None else 0
        else:
            moment = parse_when(when, now)
        if moment is None:
            return ToolResult.failure(f"I didn't understand the time '{when[:40]}'.", ErrorType.INVALID_COMMAND)
        if kind == "reminder" and not text:
            return ToolResult.failure("What should I remind you about?", ErrorType.INVALID_COMMAND)
        try:
            item = self.store.add(kind, text, moment.timestamp(), "" if args.repeat == "none" else args.repeat, seconds)
        except ValueError as exc:
            return ToolResult.failure(str(exc), ErrorType.INVALID_COMMAND)
        except OSError:
            return ToolResult.failure("I couldn't save that.", ErrorType.TOOL_FAILURE)
        moment = datetime.fromtimestamp(item.due)   # a weekdays alarm set on a Friday night starts on Monday
        every = {"daily": " every day", "weekdays": " on weekdays", "weekly": " every week"}.get(item.repeat, "")
        if kind == "timer":
            message = f"Timer set for {describe_duration(seconds)}."
        elif kind == "alarm":
            message = f"Alarm set for {describe_moment(moment, now)}{every}."
        else:
            message = f"I'll remind you to {item.text} at {describe_moment(moment, now)}{every}."
        return ToolResult.success(message, id=item.id)

    def _list(self, args: ReminderArgs) -> ToolResult:
        items = self.store.upcoming(args.kind)
        label = args.kind or "reminder"
        if not items:
            return ToolResult.success(f"You have no {label}s set." if args.kind else "You have nothing scheduled.")
        now = self._now()
        parts = []
        for r in items[:SPEAK_LIMIT]:
            when = describe_moment(datetime.fromtimestamp(r.due), now)
            if r.kind == "timer":
                left = max(0, int(r.due - now.timestamp()))
                parts.append(f"a timer with {describe_duration(left)} left")
            elif r.kind == "alarm":
                parts.append(f"an alarm at {when}")
            else:
                parts.append(f"{r.text} at {when}")
        more = f", and {len(items) - SPEAK_LIMIT} more" if len(items) > SPEAK_LIMIT else ""
        return ToolResult.success(f"You have {_count(len(items), 'thing')} scheduled: {_join(parts)}{more}.")

    def _cancel(self, args: ReminderArgs) -> ToolResult:
        try:
            removed = self.store.cancel(args.kind, args.text, args.all)
        except OSError:
            return ToolResult.failure("I couldn't save that.", ErrorType.TOOL_FAILURE)
        if removed is None:
            options = [r.text or r.kind for r in self.store.upcoming(args.kind)][:4]
            return ToolResult.failure(f"Which one? You have {_join(options)}.", ErrorType.INVALID_COMMAND)
        if not removed:
            return ToolResult.failure("I couldn't find one like that.", ErrorType.NOT_FOUND)
        return ToolResult.success(f"Cancelled {_count(len(removed), 'item')}." if len(removed) > 1
                                  else f"Cancelled the {removed[0].kind}.")


# ---------------------------------------------------------------------------
# lists
# ---------------------------------------------------------------------------

class ListsArgs(ToolArgs):
    action: Literal["add", "show", "done", "remove", "clear"]
    list: str = Field("todo", max_length=40, description="todo, shopping, notes or any name.")
    items: List[str] = Field(default_factory=lambda: [], max_length=20, description="For add: the items. For done/remove: the one item.")


class ListsTool(Tool):
    name = "lists"
    description = ("To-do list, shopping list, notes and any other list. add items, show, done (tick off), "
                   "remove, clear. 'Take a note' = add to the notes list.")
    risk_level = RiskLevel.LOW
    Args = ListsArgs
    timeout_s = 10.0

    def __init__(self, store: Organizer):
        self.store = store

    def assess_risk(self, args: ListsArgs) -> RiskLevel:
        return RiskLevel.SENSITIVE if args.action == "clear" else self.risk_level

    def describe(self, args: ListsArgs) -> str:
        key = list_key(args.list)
        return {"clear": f"clear your whole {key} list", "add": f"add to your {key} list",
                "remove": f"remove from your {key} list", "done": f"tick off your {key} list",
                "show": f"read your {key} list"}[args.action]

    def execute(self, args: ListsArgs, ctx: ToolContext) -> ToolResult:
        try:
            return self._run(args)
        except ValueError as exc:
            return ToolResult.failure(str(exc), ErrorType.INVALID_COMMAND)
        except OSError:
            return ToolResult.failure("I couldn't save that.", ErrorType.TOOL_FAILURE)

    def _run(self, args: ListsArgs) -> ToolResult:
        if args.action == "show":
            key, items = self.store.items(args.list)
            if not items:
                return ToolResult.success(f"Your {key} list is empty.")
            shown = _join(items[:SPEAK_LIMIT])
            more = f", and {len(items) - SPEAK_LIMIT} more" if len(items) > SPEAK_LIMIT else ""
            return ToolResult.success(f"Your {key} list has {_count(len(items), 'item')}: {shown}{more}.")
        if args.action == "clear":
            key, count = self.store.clear(args.list)
            return ToolResult.success(f"Cleared your {key} list." if count else f"Your {key} list was already empty.")
        if args.action == "add":
            key, added = self.store.add_items(args.list, args.items)
            if not added:
                return ToolResult.success(f"That's already on your {key} list.")
            return ToolResult.success(f"Added {_join(added)} to your {key} list." if key != "notes"
                                      else "Noted.")
        query = " ".join(args.items).strip()
        if not query:
            return ToolResult.failure("Which item?", ErrorType.INVALID_COMMAND)
        if args.action == "done":
            key, hit = self.store.mark_done(args.list, query)
            verb = "Ticked off"
        else:
            key, hit = self.store.remove(args.list, query)
            verb = "Removed"
        if hit is None:
            options = [i for i in self.store.items(key)[1] if all(w in i.lower() for w in query.lower().split())][:4]
            return ToolResult.failure(f"Which one: {_join(options)}?", ErrorType.INVALID_COMMAND)
        if not hit:
            return ToolResult.failure(f"I couldn't find that on your {key} list.", ErrorType.NOT_FOUND)
        return ToolResult.success(f"{verb} {hit[0]}.")


# ---------------------------------------------------------------------------
# calculate
# ---------------------------------------------------------------------------

class CalculateArgs(ToolArgs):
    expression: str | None = Field(
        None, max_length=200, description='Maths such as "15% of 240", "(3+4)*2", "square root of 144", "2^10".')
    value: float | None = Field(None, description="For a unit conversion: the amount.")
    from_unit: str | None = Field(None, max_length=40, description="Unit or currency converted from (miles, kg, USD...).")
    to_unit: str | None = Field(None, max_length=40, description="Unit converted to.")


class CalculateTool(Tool):
    name = "calculate"
    description = ("Exact arithmetic, percentages, unit conversion (length, weight, volume, temperature, speed, "
                   "time, data) and currency at today's rates. Use it instead of mental maths.")
    risk_level = RiskLevel.READ_ONLY
    parallel_safe = True
    Args = CalculateArgs
    timeout_s = 15.0  # a currency conversion may fetch the day's rates

    def __init__(self, rates=None):
        self.rates = rates  # app.currency.Rates; None = no currency conversion

    def describe(self, args: CalculateArgs) -> str:
        return "calculate " + (args.expression or "a conversion")

    def _currency(self, args: CalculateArgs) -> ToolResult | None:
        """A currency conversion, or None when these aren't two currencies ("pounds to kg" is weight)."""
        from app.calc import known_unit
        from app.currency import CurrencyError, currency_code, describe_date, format_money, spoken

        if not (currency_code(args.from_unit) and currency_code(args.to_unit)):
            return None
        if known_unit(args.from_unit or "") and known_unit(args.to_unit or ""):
            return None
        if self.rates is None:
            return ToolResult.failure("Currency conversion isn't available.", ErrorType.APPLICATION)
        try:
            amount, a, b, updated = self.rates.convert(args.value or 0, args.from_unit or "", args.to_unit or "")
        except CurrencyError as exc:
            return ToolResult.failure(str(exc), ErrorType.NETWORK if "internet" in str(exc) else ErrorType.INVALID_COMMAND)
        when = describe_date(updated)
        rate = "today's rate" if when == "today" else f"the rate from {when}"
        old = " These rates may be out of date." if getattr(self.rates, "stale", False) else ""
        return ToolResult.success(
            f"{format_money(args.value or 0)} {spoken(a)} is about {format_money(amount)} {spoken(b)}, at {rate}.{old}",
            amount=round(amount, 4), source=a, target=b, rates_from=when)

    def execute(self, args: CalculateArgs, ctx: ToolContext) -> ToolResult:
        try:
            if args.value is not None and args.from_unit and args.to_unit:
                from app.calc import format_number

                money = self._currency(args)
                if money is not None:
                    return money
                result = convert(args.value, args.from_unit, args.to_unit)
                return ToolResult.success(f"{format_number(args.value)} {args.from_unit} is {result} {args.to_unit}.")
            if args.expression:
                return ToolResult.success(f"{evaluate(args.expression)}")
        except CalcError as exc:
            return ToolResult.failure(str(exc), ErrorType.INVALID_COMMAND)
        return ToolResult.failure("Give me an expression, or a value with two units.", ErrorType.INVALID_COMMAND)
