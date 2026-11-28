"""`chance`: flip a coin, roll dice, pick a random number or choose between options.

Language models are bad at being random (they favour the same "random" answers), so the choice is
made here with the system's secure random generator.
"""

from __future__ import annotations

import secrets
from typing import Literal

from pydantic import Field

from app.errors import ErrorType
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult


class ChanceArgs(ToolArgs):
    action: Literal["coin", "dice", "number", "pick"]
    count: int = Field(1, ge=1, le=10, description="dice: how many.")
    sides: int = Field(6, ge=2, le=1000, description="dice: sides each.")
    low: int = Field(1, ge=-1_000_000_000, le=1_000_000_000, description="number: smallest.")
    high: int = Field(100, ge=-1_000_000_000, le=1_000_000_000, description="number: largest.")
    options: list[str] | None = Field(None, max_length=30, description="pick: the choices.")


class ChanceTool(Tool):
    name = "chance"
    description = "Truly random results: flip a coin, roll dice, a random number in a range, or pick one of options."
    risk_level = RiskLevel.READ_ONLY
    parallel_safe = True
    Args = ChanceArgs
    timeout_s = 5.0

    def __init__(self, below=None):
        self._below = below or secrets.randbelow  # below(n) -> 0..n-1

    def describe(self, args: ChanceArgs) -> str:
        return {"coin": "flip a coin", "dice": "roll dice", "number": "pick a random number",
                "pick": "pick one at random"}[args.action]

    def execute(self, args: ChanceArgs, ctx: ToolContext) -> ToolResult:
        below = self._below
        if args.action == "coin":
            side = "heads" if below(2) == 0 else "tails"
            return ToolResult.success(f"It's {side}.", result=side)
        if args.action == "dice":
            rolls = [below(args.sides) + 1 for _ in range(args.count)]
            die = "dice" if args.sides == 6 else f"{args.sides}-sided dice"
            if len(rolls) == 1:
                return ToolResult.success(f"You rolled a {rolls[0]}.", rolls=rolls)
            listed = ", ".join(map(str, rolls[:-1])) + f" and {rolls[-1]}"
            return ToolResult.success(f"{len(rolls)} {die}: {listed}, total {sum(rolls)}.", rolls=rolls,
                                      total=sum(rolls))
        if args.action == "number":
            low, high = sorted((args.low, args.high))
            value = low + below(high - low + 1)
            return ToolResult.success(f"{value}.", result=value, low=low, high=high)
        options = [" ".join(o.split()) for o in args.options or [] if o.strip()]
        options = list(dict.fromkeys(options))
        if len(options) < 2:
            return ToolResult.failure("Give me at least two things to choose between.", ErrorType.INVALID_COMMAND)
        choice = options[below(len(options))]
        return ToolResult.success(f"I pick {choice}.", result=choice)
