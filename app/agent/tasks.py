"""Running several requests at once.

Each request runs on its own thread with its own cancel token. The voice loop waits for it for
a few seconds; a request that is still busy then *detaches* into the background, so Jarvis
can take the next one, and its result is announced when it finishes.

Only the voice loop's thread ever uses the microphone and speaker. Worker threads that need
the user ("should I delete this?") post a question to the `ConfirmationBroker` and wait; the
voice loop asks it out loud and passes the answer back.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from app.agent.cancellation import CancelToken
from app.security.confirmation import ConfirmationRequest

log = logging.getLogger("jarvis.tasks")


# -- confirmations from worker threads -------------------------------------------------

@dataclass
class PendingConfirmation:
    request: ConfirmationRequest
    answer: Any = False     # a bool, or an `Answer` carrying a correction / "don't ask again"
    done: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def resolve(self, answer: Any) -> bool:
        """The first answer wins (the user's, a stop, or the timeout); later ones are ignored.
        True if this call was the one that decided it."""
        with self._lock:
            if self.done.is_set():
                return False
            self.answer = answer
            self.done.set()
            return True


class ConfirmationBroker:
    """A `Confirmer` for worker threads: the question is handed to whoever owns the speaker."""

    def __init__(self, timeout_s: float = 90.0):
        self.timeout_s = timeout_s
        self._queue: queue.Queue[PendingConfirmation] = queue.Queue()
        self._lock = threading.Lock()
        self._open: list[PendingConfirmation] = []

    def confirm(self, request: ConfirmationRequest) -> Any:
        pending = PendingConfirmation(request)
        with self._lock:
            self._open.append(pending)
        self._queue.put(pending)
        try:
            if not pending.done.wait(self.timeout_s) and pending.resolve(False):
                log.info("Confirmation for %s timed out; treating it as a no", request.tool)
                return False
            return pending.answer
        finally:
            with self._lock:
                if pending in self._open:
                    self._open.remove(pending)

    def next(self, timeout: float = 0.0) -> PendingConfirmation | None:
        """The next unanswered question (called by the voice loop)."""
        while True:
            try:
                pending = self._queue.get(timeout=timeout) if timeout else self._queue.get_nowait()
            except queue.Empty:
                return None
            if not pending.done.is_set():  # skip ones already cancelled
                return pending

    def waiting(self) -> bool:
        with self._queue.mutex:
            return any(not pending.done.is_set() for pending in self._queue.queue)

    def cancel_all(self) -> None:
        """Answer every open question with 'no' (the user said stop)."""
        with self._lock:
            for pending in self._open:
                pending.resolve(False)


# -- running requests ------------------------------------------------------------------

@dataclass
class Run:
    number: int
    text: str
    cancel: CancelToken
    started: float = field(default_factory=time.monotonic)
    detached: bool = False
    announced: bool = False
    ambient: bool = False        # overheard while awake, not addressed to Jarvis
    reply: Any = None            # AgentReply once finished
    task: Any = None             # the agent's Task, once it exists
    finished: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return not self.finished.is_set()

    @property
    def age_s(self) -> float:
        return time.monotonic() - self.started

    def summary(self) -> str:
        text = self.text if len(self.text) <= 60 else self.text[:57].rstrip() + "..."
        return f"{text} ({_duration(self.age_s)})"


def _duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 90:
        return f"{seconds} seconds"
    return f"{seconds // 60} minutes"


class TaskRunner:
    def __init__(self, agent, max_background: int = 3, clock: Callable[[], float] = time.monotonic):
        self.agent = agent
        self.max_background = max_background
        self._lock = threading.Lock()
        self._runs: list[Run] = []
        self._counter = 0

    # -- starting ------------------------------------------------------------------

    def start(self, text: str, ambient: bool = False) -> Run:
        self._clear_stop()
        with self._lock:
            self._counter += 1
            run = Run(number=self._counter, text=text, cancel=self.agent.cancel.child(), ambient=ambient)
            self._runs.append(run)
        run.thread = threading.Thread(target=self._work, args=(run,), name=f"task-{run.number}", daemon=True)
        run.thread.start()
        return run

    def _clear_stop(self) -> None:
        """After 'stop' or the kill switch the root token is cancelled. Give every run still going its own
        cancellation first (clearing the root alone would revive a task stuck in a slow model call), then
        clear the root so the next request isn't cancelled before it starts."""
        root = self.agent.cancel
        if not root.cancelled:
            return
        reason = root.reason or "cancelled by the user"
        for run in self._snapshot():
            if run.running:
                run.cancel.cancel(reason)
        root.reset()

    def _work(self, run: Run) -> None:
        try:
            run.reply = self.agent.handle(run.text, cancel=run.cancel, ambient=run.ambient)
        except Exception:  # Agent.handle shouldn't raise, but a crash must not hang the voice loop
            log.exception("Task %d crashed", run.number)
            run.reply = None
        finally:
            run.finished.set()

    def on_event(self, event: str, data: dict[str, Any]) -> None:
        """Agent events: link each run to the agent's Task object (for status questions)."""
        if event == "task_started":
            cancel = data.get("cancel")
            for run in self._snapshot():
                if run.cancel is cancel:
                    run.task = data.get("task")

    # -- queries ---------------------------------------------------------------------

    def _snapshot(self) -> list[Run]:
        with self._lock:
            return list(self._runs)

    def active(self) -> list[Run]:
        return [r for r in self._snapshot() if r.running]

    def background(self) -> list[Run]:
        return [r for r in self.active() if r.detached]

    def at_capacity(self) -> bool:
        return len(self.background()) >= self.max_background

    def has_unannounced(self) -> bool:
        return any(r.detached and r.finished.is_set() and not r.announced for r in self._snapshot())

    def pop_finished(self) -> list[Run]:
        """Detached runs that have finished and not yet been announced."""
        with self._lock:
            done = [r for r in self._runs if r.detached and r.finished.is_set() and not r.announced]
            for run in done:
                run.announced = True
            self._runs = [r for r in self._runs if r.running or (r.detached and not r.announced)]
        return done

    def forget(self, run: Run) -> None:
        with self._lock:
            if run in self._runs and run.finished.is_set():
                self._runs.remove(run)

    # -- stopping ----------------------------------------------------------------------

    def cancel_all(self, reason: str = "cancelled by the user") -> int:
        runs = self.active()
        for run in runs:
            run.cancel.cancel(reason)
        return len(runs)

    def cancel_one(self, index: int | None, reason: str = "cancelled by the user") -> Run | None:
        """`index` is 1-based among the running tasks, oldest first; -1 or None = the newest."""
        runs = self.active()
        if not runs:
            return None
        if index is None or index == -1:
            run = runs[-1]
        elif 1 <= index <= len(runs):
            run = runs[index - 1]
        else:
            return None
        run.cancel.cancel(reason)
        return run

    def status(self) -> str:
        runs = self.active()
        if not runs:
            return "Nothing is running right now."
        if len(runs) == 1:
            return f"I'm working on one thing: {runs[0].summary()}."
        listed = "; ".join(f"{i}, {r.summary()}" for i, r in enumerate(runs, 1))
        return f"I'm working on {len(runs)} things: {listed}."


# -- spoken task commands --------------------------------------------------------------

_ORDINALS = {"first": 1, "1st": 1, "one": 1, "1": 1, "second": 2, "2nd": 2, "two": 2, "2": 2,
             "third": 3, "3rd": 3, "three": 3, "3": 3, "fourth": 4, "four": 4, "4": 4,
             "last": -1, "latest": -1, "newest": -1, "recent": -1, "other": -1}
_STATUS = re.compile(
    r"^(?:what(?:'s| is| are)? (?:you |jarvis )?(?:doing|running|working on)(?: right now| now)?|"
    r"what(?:'s| is) running|(?:any|which) (?:tasks?|jobs?)(?: running)?|"
    r"(?:task|job|background) (?:status|list)|status|are you busy|what are you up to|"
    r"are you still working|how(?:'s| is) it going|any (?:progress|updates?))$")
_STOP_ALL = re.compile(
    r"^(?:(?:stop|cancel|abort|kill|end|forget) (?:everything|all|all of them|all tasks|every ?thing|them all|"
    r"all of it|the tasks)|that's enough|enough|stop all(?: of them)?)$")
_STOP_ONE = re.compile(
    r"^(?:stop|cancel|abort|kill|end|forget) (?:the |that |this )?"
    r"(?:(?P<ord>first|1st|second|2nd|third|3rd|fourth|last|latest|newest|recent|other|one|two|three|four|1|2|3|4)"
    r"(?: one| task| job| request)?|(?:task|job|request) (?P<num>one|two|three|four|1|2|3|4)|"
    r"(?:last|latest|new|newest|recent|other) (?:one|task|job|request))$")


def parse_task_command(text: str) -> tuple[str, int | None] | None:
    """('status', None) | ('stop_all', None) | ('stop_one', index) | None."""
    phrase = " ".join(re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("’", "'")).split())
    phrase = re.sub(r"^(?:(?:hey|hi|ok|okay)\s+)?(?:jarvis\s+)?(?:please\s+)?", "", phrase)
    phrase = re.sub(r"(?:\s+(?:jarvis|please|now))+$", "", phrase).strip()
    if _STATUS.match(phrase):
        return "status", None
    if _STOP_ALL.match(phrase):
        return "stop_all", None
    m = _STOP_ONE.match(phrase)
    if m:
        key = m.group("ord") or m.group("num")
        return "stop_one", _ORDINALS.get(key, -1) if key else -1
    return None
