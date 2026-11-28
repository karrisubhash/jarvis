"""Cancellation signals (README §43).

The root token is the global one: Ctrl+C and the kill switch cancel it, which stops
everything. Each task gets a child token, so one background task can be cancelled on its
own; a child also reports cancelled whenever any ancestor is.
"""

from __future__ import annotations

import threading
import time

from app.errors import TaskCancelled


class CancelToken:
    def __init__(self, parent: "CancelToken | None" = None) -> None:
        self._event = threading.Event()
        self._reason = ""
        self.parent = parent

    def child(self) -> "CancelToken":
        return CancelToken(parent=self)

    @property
    def reason(self) -> str:
        if self._event.is_set() or self.parent is None:
            return self._reason
        return self.parent.reason

    @reason.setter
    def reason(self, value: str) -> None:
        self._reason = value

    def cancel(self, reason: str = "cancelled by the user") -> None:
        self._reason = reason
        self._event.set()

    def reset(self) -> None:
        """Clear this token's own cancellation (not its parent's)."""
        self._reason = ""
        self._event.clear()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set() or (self.parent is not None and self.parent.cancelled)

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise TaskCancelled(self.reason or "cancelled")

    def sleep(self, seconds: float) -> bool:
        """Interruptible sleep. Returns True if cancelled while waiting."""
        if self.parent is None:
            return self._event.wait(seconds)
        deadline = time.monotonic() + seconds
        while True:
            if self.cancelled:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._event.wait(min(0.05, remaining))
