"""Task object and lifecycle (README §38-39)."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class TaskStatus(str, Enum):
    CREATED = "created"
    UNDERSTANDING = "understanding"
    PLANNING = "planning"
    WAITING_CONFIRMATION = "waiting_confirmation"
    EXECUTING = "executing"
    OBSERVING = "observing"
    REPLANNING = "replanning"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATES = {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}


@dataclass
class TaskStep:
    index: int
    tool: str
    arguments: dict[str, Any]
    risk: str | None = None
    decision: str | None = None
    ok: bool | None = None
    message: str = ""
    error_type: str | None = None
    duration_ms: int = 0


@dataclass
class Task:
    goal: str
    id: str = field(default_factory=lambda: f"task-{uuid.uuid4().hex[:8]}")
    status: TaskStatus = TaskStatus.CREATED
    created_at: datetime = field(default_factory=datetime.now)
    steps: list[TaskStep] = field(default_factory=list)
    requires_confirmation: bool = False
    # Tool calls (name + arguments) that already failed in this request, so an identical retry
    # is refused instead of run again.
    failed_calls: set[str] = field(default_factory=set, repr=False, compare=False)
    result: str | None = None
    error: str | None = None
    history: list[tuple[datetime, TaskStatus]] = field(default_factory=list)
    origin: str = ""  # "" = spoken or typed at the PC; "telegram" = sent from the user's phone
    # Tool calls of one task may run in parallel, and a task can be cancelled from another thread.
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.history.append((self.created_at, self.status))

    @property
    def current_step(self) -> int:
        return len(self.steps)

    @property
    def done(self) -> bool:
        return self.status in TERMINAL_STATES

    def set_status(self, status: TaskStatus) -> None:
        with self._lock:
            if self.done:
                raise RuntimeError(f"{self.id} is already {self.status.value}")
            self.status = status
            self.history.append((datetime.now(), status))

    def add_step(self, tool: str, arguments: dict[str, Any]) -> TaskStep:
        with self._lock:
            step = TaskStep(index=len(self.steps) + 1, tool=tool, arguments=arguments)
            self.steps.append(step)
            return step

    def complete(self, result: str) -> None:
        self.result = result
        self.set_status(TaskStatus.COMPLETED)

    def fail(self, error: str) -> None:
        self.error = error
        self.set_status(TaskStatus.FAILED)

    def cancel(self, reason: str) -> None:
        self.error = reason
        self.set_status(TaskStatus.CANCELLED)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "goal": self.goal,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(timespec="seconds"),
            "steps": [vars(s) for s in self.steps],
            "current_step": self.current_step,
            "requires_confirmation": self.requires_confirmation,
            "result": self.result,
            "error": self.error,
        }
