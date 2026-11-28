"""Risk levels (README §30)."""

from __future__ import annotations

from enum import IntEnum


class RiskLevel(IntEnum):
    READ_ONLY = 0     # list files, check CPU, is an app running
    LOW = 1           # open an application, create a folder
    SENSITIVE = 2     # close/kill a process, install software, move many files
    DESTRUCTIVE = 3   # delete files, remove a project - always needs explicit confirmation
    RESTRICTED = 4    # credential extraction, security bypass - always blocked

    @property
    def label(self) -> str:
        return self.name.lower().replace("_", "-")
