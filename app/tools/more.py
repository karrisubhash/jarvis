"""`more_tools`: lets the model load a tool group that tool routing left out (see app.agent.routing)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult

GroupName = Literal["web", "files", "terminal", "vscode", "ui", "accounts", "organizer", "browser", "pc", "docs",
                    "routines", "phone"]


class MoreToolsArgs(ToolArgs):
    groups: list[GroupName] = Field(..., min_length=1, description="Which tool groups to load.")


class MoreToolsTool(Tool):
    name = "more_tools"
    description = ("Load tools you lack: web (search, lookup, media), files, terminal (commands, coding), ui (app "
                   "screens, windows, clipboard), accounts (email, calendar, WhatsApp, YouTube, contacts), organizer "
                   "(timers, lists, maths, news, voice), browser (tabs), pc (power, theme, screenshots, Wi-Fi), "
                   "docs (Office files), routines, phone (send to their phone), vscode (VS Code, its Claude panel).")
    risk_level = RiskLevel.READ_ONLY
    Args = MoreToolsArgs
    parallel_safe = True

    def execute(self, args: MoreToolsArgs, ctx: ToolContext) -> ToolResult:
        groups = sorted(set(args.groups))
        # The agent loop reads `groups` and adds those tools to the next model call.
        return ToolResult.success(f"Loaded: {', '.join(groups)}. They are available now.", groups=groups)
