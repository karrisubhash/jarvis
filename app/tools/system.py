"""System information tool (README §67) - read-only."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Literal

import psutil
from pydantic import Field

from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult

_GB = 1024**3


class SystemInfoArgs(ToolArgs):
    category: Literal["all", "time", "cpu", "memory", "disk", "battery"] = Field(
        "all", description="Which information to return. Use 'all' when unsure."
    )
    place: str | None = Field(None, max_length=60,
                              description="time only, when asked what time it is somewhere (not for weather).")


class SystemInfoTool(Tool):
    name = "system_info"
    description = "Date and time (here, or the time in another place), CPU load, memory use, free disk space, battery."
    risk_level = RiskLevel.READ_ONLY
    Args = SystemInfoArgs
    parallel_safe = True

    def execute(self, args: SystemInfoArgs, ctx: ToolContext) -> ToolResult:
        if args.place:
            from app.errors import ErrorType
            from app.worldclock import time_in

            try:
                message, data = time_in(args.place)
            except LookupError:
                return ToolResult.failure(f"I don't know the time zone for {args.place}.", ErrorType.NOT_FOUND)
            return ToolResult.success(message, **data)
        wanted = args.category
        data: dict[str, Any] = {}
        parts: list[str] = []

        def want(name: str) -> bool:
            return wanted in ("all", name)

        if want("time"):
            now = datetime.now()
            data["local_time"] = now.strftime("%A %d %B %Y, %H:%M")
            parts.append(f"It is {now.strftime('%H:%M on %A %d %B %Y')}.")
        if want("cpu"):
            load = psutil.cpu_percent(interval=0.3)
            data["cpu"] = {"percent": load, "logical_cores": psutil.cpu_count()}
            parts.append(f"CPU load {load:.0f}%.")
        if want("memory"):
            mem = psutil.virtual_memory()
            data["memory"] = {"used_gb": round(mem.used / _GB, 1), "total_gb": round(mem.total / _GB, 1),
                              "percent": mem.percent}
            parts.append(f"Memory {mem.percent:.0f}% used of {mem.total / _GB:.0f} GB.")
        if want("disk"):
            drive = os.environ.get("SystemDrive", "C:") + "\\"
            disk = psutil.disk_usage(drive)
            data["disk"] = {"drive": drive, "free_gb": round(disk.free / _GB, 1),
                            "total_gb": round(disk.total / _GB, 1), "percent_used": disk.percent}
            parts.append(f"{disk.free / _GB:.0f} GB free on {drive[:2]}.")
        if want("battery"):
            battery = psutil.sensors_battery()
            if battery is None:
                data["battery"] = None
                parts.append("No battery detected.")
            else:
                minutes = None
                if not battery.power_plugged and battery.secsleft not in (psutil.POWER_TIME_UNLIMITED,
                                                                          psutil.POWER_TIME_UNKNOWN):
                    minutes = int(battery.secsleft // 60)
                data["battery"] = {"percent": battery.percent, "plugged_in": battery.power_plugged,
                                   "minutes_left": minutes}
                state = "charging" if battery.power_plugged else "on battery"
                parts.append(f"Battery {battery.percent:.0f}% ({state}).")

        return ToolResult.success(" ".join(parts), **data)
