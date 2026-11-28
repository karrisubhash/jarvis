"""`routine`: the user's own voice macros (create, edit, show, run and schedule them). Storage, matching and
schedules live in `app.routines`; running a routine is the integrator's `runner`, which executes each step as
a separate request with its own permission checks. This tool never holds the GUI lock: the steps' own tools
take it, and holding it here would deadlock."""

from __future__ import annotations

import logging
import re
import threading
from typing import List, Literal

from pydantic import Field

from app.errors import ErrorType, TaskCancelled
from app.memory import sanitize
from app.routines import (
    MAX_NAME_CHARS,
    Routine,
    RoutineError,
    RoutineExists,
    RoutineNotFound,
    RoutineStore,
    RunReport,
    Runner,
    describe_schedule,
    parse_days,
    parse_time,
)
from app.routines import routine_key as _key
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult

log = logging.getLogger(__name__)

SPEAK_STEPS = 8       # steps read aloud by "show" before "and N more"
SPEAK_ROUTINES = 8    # names read aloud by "list"
SHORT_REPLY = 120     # step replies longer than this aren't repeated after "Work mode done."
_ACK = re.compile(r"(?:done|ok|okay|sure|all set|got it|alright)[.!]?", re.I)
_NEEDS_EXISTING = ("add", "remove_step", "delete", "run", "schedule", "unschedule")


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _steps(n: int) -> str:
    return f"{n} step{'' if n == 1 else 's'}"


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-") or text[:limit]


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "!", "?")) else text + "."


def _tidy_reply(reply: str | None, limit: int = SHORT_REPLY, clip: bool = False) -> str:
    """A step's reply, fit to be repeated: one plain line, at most `limit` characters (whole first sentences).
    If even the first sentence is too long: cut at a word when `clip`, else nothing."""
    text = sanitize(reply or "")
    if len(text) <= limit:
        return _sentence(text) if text else ""
    kept = ""
    for part in re.split(r"(?<=[.!?])\s+", text):
        if len(kept) + len(part) + 1 > limit:
            break
        kept = f"{kept} {part}".strip()
    if not kept and clip:
        kept = _sentence(_clip(text, limit))
    return kept


class RoutineArgs(ToolArgs):
    action: Literal["create", "add", "remove_step", "delete", "show", "list", "run", "schedule", "unschedule"]
    name: str | None = Field(None, max_length=80, description="Routine name.")
    steps: List[str] | None = Field(None, max_length=30, description="create/add: one spoken command per step.")
    index: int | None = Field(None, description="remove_step: step number from 1.")
    time: str | None = Field(None, max_length=40, description='schedule: e.g. "9 am".')
    days: str | None = Field(None, max_length=80, description="schedule: daily, weekdays, weekends or day names.")
    replace: bool = Field(False, description="create: overwrite an existing routine.")


class RoutineTool(Tool):
    name = "routine"
    description = ("The user's own routines: named lists of commands run in order, on request or on a "
                   "schedule (time + days).")
    risk_level = RiskLevel.READ_ONLY   # raised per action by assess_risk
    Args = RoutineArgs
    timeout_s = 600.0                  # a run executes several steps
    exclusive_gui = False              # MUST stay False: the steps' own tools take the GUI lock
    parallel_safe = False

    def __init__(self, store: RoutineStore, runner: Runner | None = None):
        self.store = store
        self.runner = runner           # set by the integrator once the agent exists
        self._run_lock = threading.Lock()
        self._running: str | None = None

    @property
    def running(self) -> str | None:
        """The name of the routine being run right now, if any."""
        return self._running

    # -- permission -----------------------------------------------------------------

    def assess_risk(self, args: RoutineArgs) -> RiskLevel:
        # Each step of a run goes through its own permission checks inside the runner.
        return RiskLevel.READ_ONLY if args.action in ("show", "list") else RiskLevel.LOW

    def preflight(self, args: RoutineArgs) -> ToolResult | None:
        """Answer at once, without asking, when the action can't work."""
        if args.action == "run" and self.runner is None:
            return ToolResult.failure("Routines can't run here.", ErrorType.TOOL_FAILURE)
        if args.action in _NEEDS_EXISTING:
            if not (args.name or "").strip():
                return self._which()
            if self.store.get(args.name) is None:
                return self._not_found(args.name)
        if args.action == "create" and args.name and not args.replace:
            existing = self.store.get(args.name)
            if existing is not None and existing.key == _key(args.name):
                return self._exists(existing.name)
        return None

    def describe(self, args: RoutineArgs) -> str:
        found = self.store.get(args.name) if args.name else None
        name = found.name if found else sanitize(args.name or "", MAX_NAME_CHARS) or "a"
        count = len([s for s in (args.steps or []) if s and s.strip()])
        if args.action == "create":
            return f"save a routine called {name} with {_steps(count)}"
        if args.action == "add":
            return f"add {_steps(count)} to your {name} routine"
        if args.action == "remove_step":
            which = f"step {args.index}" if args.index is not None else "a step"
            return f"remove {which} from your {name} routine"
        if args.action == "delete":
            extra = f", which has {_steps(len(found.steps))}" if found else ""
            return f"delete your {name} routine{extra}"
        if args.action == "run":
            return f"run your {name} routine: {found.spoken_steps(3)}" if found else f"run your {name} routine"
        if args.action == "schedule":
            hhmm, days = parse_time(args.time), parse_days(args.days)
            if hhmm and days:
                return f"run your {name} routine {describe_schedule({'time': hhmm, 'days': days})}"
            return f"schedule your {name} routine"
        if args.action == "unschedule":
            return f"stop running your {name} routine on a schedule"
        return "read your routines"

    # -- execution ------------------------------------------------------------------

    def execute(self, args: RoutineArgs, ctx: ToolContext) -> ToolResult:
        handlers = {"create": self._create, "add": self._add, "remove_step": self._remove_step,
                    "delete": self._delete, "show": self._show, "list": self._list, "run": self._run,
                    "schedule": self._schedule, "unschedule": self._unschedule}
        try:
            return handlers[args.action](args, ctx)
        except RoutineNotFound:
            return self._not_found(args.name)
        except RoutineExists as exc:
            return ToolResult.failure(f"{exc} Should I replace it?", ErrorType.INVALID_COMMAND)
        except RoutineError as exc:
            return ToolResult.failure(str(exc), ErrorType.INVALID_COMMAND)
        except OSError:
            return ToolResult.failure("I couldn't save that.", ErrorType.TOOL_FAILURE)

    def _create(self, args: RoutineArgs, ctx: ToolContext) -> ToolResult:
        if not (args.name or "").strip():
            return ToolResult.failure("What should I call the routine?", ErrorType.INVALID_COMMAND)
        existed = self.store.get(args.name)
        replacing = args.replace and existed is not None and existed.key == _key(args.name)
        routine = self.store.create(args.name, args.steps or [], replace=args.replace)
        verb = "Replaced" if replacing else "Saved"
        return ToolResult.success(f"{verb} the {routine.name} routine with {_steps(len(routine.steps))}.")

    def _add(self, args: RoutineArgs, ctx: ToolContext) -> ToolResult:
        if not (args.name or "").strip():
            return self._which()
        before = self.store.get(args.name)
        routine = self.store.add_steps(args.name, args.steps or [])
        added = len(routine.steps) - (len(before.steps) if before else 0)
        if added == 1:
            return ToolResult.success(f"Added {routine.steps[-1]} to {routine.name}, as step {len(routine.steps)}.")
        return ToolResult.success(f"Added {added} steps to {routine.name}. It now has {_steps(len(routine.steps))}.")

    def _remove_step(self, args: RoutineArgs, ctx: ToolContext) -> ToolResult:
        if not (args.name or "").strip():
            return self._which()
        index = args.index
        if index is None and args.steps:   # "remove the gmail step": match the words
            routine = self.store.get(args.name)
            if routine is None:
                return self._not_found(args.name)
            words = [w for w in re.findall(r"\w+", " ".join(args.steps).casefold()) if w not in ("the", "step")]
            hits = [i for i, s in enumerate(routine.steps, 1) if words and all(w in s.casefold() for w in words)]
            if len(hits) == 1:
                index = hits[0]
            elif hits:
                return ToolResult.failure(f"Which step number? Steps {_join([str(i) for i in hits])} match.",
                                          ErrorType.INVALID_COMMAND)
            else:
                return ToolResult.failure(f"{_cap(routine.name)} has no step like that.", ErrorType.NOT_FOUND)
        if index is None:
            return ToolResult.failure("Which step number should I remove?", ErrorType.INVALID_COMMAND)
        routine, removed = self.store.remove_step(args.name, index)
        return ToolResult.success(f"Removed step {index}, {removed}, from {routine.name}.")

    def _delete(self, args: RoutineArgs, ctx: ToolContext) -> ToolResult:
        if not (args.name or "").strip():
            return self._which()
        routine = self.store.delete(args.name)
        if routine is None:
            return self._not_found(args.name)
        return ToolResult.success(f"Deleted the {routine.name} routine.")

    def _show(self, args: RoutineArgs, ctx: ToolContext) -> ToolResult:
        if not (args.name or "").strip():
            return self._list(args, ctx)
        routine = self.store.get(args.name)
        if routine is None:
            return self._not_found(args.name)
        message = f"{_cap(routine.name)}: {routine.spoken_steps(SPEAK_STEPS)}."
        if routine.schedule:
            message += f" It runs {describe_schedule(routine.schedule)}."
        return ToolResult.success(message)

    def _list(self, args: RoutineArgs, ctx: ToolContext) -> ToolResult:
        routines = self.store.all()
        if not routines:
            return ToolResult.success("You don't have any routines yet.")
        names = [r.name for r in routines]
        more = f", and {len(names) - SPEAK_ROUTINES} more" if len(names) > SPEAK_ROUTINES else ""
        count = len(names)
        message = f"You have {count} routine{'' if count == 1 else 's'}: {_join(names[:SPEAK_ROUTINES])}{more}."
        scheduled = [f"{_cap(r.name)} runs {describe_schedule(r.schedule)}." for r in routines if r.schedule]
        if scheduled:
            message += " " + " ".join(scheduled[:4])
        return ToolResult.success(message)

    def _run(self, args: RoutineArgs, ctx: ToolContext) -> ToolResult:
        if self.runner is None:
            return ToolResult.failure("Routines can't run here.", ErrorType.TOOL_FAILURE)
        if not (args.name or "").strip():
            return self._which()
        routine = self.store.get(args.name)
        if routine is None:
            return self._not_found(args.name)
        return self.run_routine(routine, ctx)

    def _schedule(self, args: RoutineArgs, ctx: ToolContext) -> ToolResult:
        if not (args.name or "").strip():
            return self._which()
        routine = self.store.set_schedule(args.name, args.time, args.days)
        return ToolResult.success(f"I'll run {routine.name} {describe_schedule(routine.schedule)}.")

    def _unschedule(self, args: RoutineArgs, ctx: ToolContext) -> ToolResult:
        if not (args.name or "").strip():
            return self._which()
        routine, old = self.store.clear_schedule(args.name)
        if old is None:
            return ToolResult.success(f"{_cap(routine.name)} wasn't scheduled.")
        return ToolResult.success(f"{_cap(routine.name)} is no longer scheduled.")

    # -- running --------------------------------------------------------------------

    def run_routine(self, routine: Routine, ctx: ToolContext) -> ToolResult:
        """Run one routine through the runner and say how it went. The integrator can call this directly
        (quick commands, scheduled runs) so every path shares the one-at-a-time guard and the wording."""
        if self.runner is None:
            return ToolResult.failure("Routines can't run here.", ErrorType.TOOL_FAILURE)
        with self._run_lock:
            if self._running is not None:
                return ToolResult.failure(f"The {self._running} routine is already running.",
                                          ErrorType.INVALID_COMMAND)
            self._running = routine.name
        try:
            report = self.runner(routine, ctx)
        except TaskCancelled:
            raise
        except Exception:
            log.exception("Routine %s crashed", routine.name)
            return ToolResult.failure(f"{_cap(routine.name)} couldn't run.", ErrorType.TOOL_FAILURE)
        finally:
            with self._run_lock:
                self._running = None
        return self.report_result(routine, report)

    @staticmethod
    def report_result(routine: Routine, report: RunReport) -> ToolResult:
        """A RunReport as a short spoken result."""
        title = _cap(routine.name)
        total = report.steps_total or len(routine.steps)
        data = {"steps_run": report.steps_run, "steps_total": total}
        if report.stopped:
            return ToolResult.failure(f"Stopped {routine.name} after {report.steps_run} of {_steps(total)}.",
                                      ErrorType.CANCELLED, **data)
        if report.failed_step:
            i = report.failed_step
            step = routine.steps[i - 1] if 0 < i <= len(routine.steps) else ""
            raw = report.replies[i - 1] if 0 < i <= len(report.replies) else (report.replies[-1] if report.replies else "")
            reply = _tidy_reply(raw, 160, clip=True)
            where = f"step {i} ({_clip(step, 60)})" if step else f"step {i}"
            message = f"{title} stopped at {where}: {reply}" if reply else f"{title} stopped at {where}."
            return ToolResult.failure(message, ErrorType.TOOL_FAILURE, failed_step=i, **data)
        if report.steps_run < total:
            return ToolResult.failure(f"{title} stopped after {report.steps_run} of {_steps(total)}.",
                                      ErrorType.TOOL_FAILURE, **data)
        extras: list[str] = []
        for raw in report.replies[-2:]:
            reply = _tidy_reply(raw)
            if reply and not _ACK.fullmatch(reply) and reply not in extras:
                extras.append(reply)
        message = f"{title} done." + (" " + " ".join(extras) if extras else "")
        return ToolResult.success(message, **data)

    # -- spoken answers -------------------------------------------------------------

    def _names(self) -> str:
        names = [r.name for r in self.store.all()]
        if not names:
            return " You don't have any routines yet."
        if len(names) == 1:
            return f" Your only routine is {names[0]}."
        return f" Your routines are {_join(names[:SPEAK_ROUTINES])}."

    def _not_found(self, name: str | None) -> ToolResult:
        shown = sanitize(name or "", MAX_NAME_CHARS) or "that"
        return ToolResult.failure(f"I don't have a routine called {shown}.{self._names()}", ErrorType.NOT_FOUND)

    def _which(self) -> ToolResult:
        return ToolResult.failure(f"Which routine?{self._names()}", ErrorType.INVALID_COMMAND)

    @staticmethod
    def _exists(name: str) -> ToolResult:
        return ToolResult.failure(f"You already have a routine called {name}. Should I replace it?",
                                  ErrorType.INVALID_COMMAND)
