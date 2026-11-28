"""`voice`: change how Jarvis sounds ("change your voice to Siri", "talk faster") without editing a file."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from app.errors import ErrorType
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.voice.edge_voice import PERSONAS, VoiceChoice


class VoiceArgs(ToolArgs):
    action: Literal["set", "faster", "slower", "list", "status", "reset"]
    name: str | None = Field(None, max_length=40,
                             description="For set: jarvis, friday, siri, siri_male, siri_uk, indian, indian_female...")


class VoiceTool(Tool):
    name = "voice"
    description = ("Change Jarvis's speaking voice or pace: set (jarvis = the film's British butler, friday, siri, "
                   "siri_male, siri_uk, indian...), faster, slower, list, status, reset.")
    risk_level = RiskLevel.LOW      # writes one small local file
    Args = VoiceArgs
    timeout_s = 5.0

    def __init__(self, choice: VoiceChoice, engine: str = "edge"):
        self.choice = choice
        self.engine = engine

    def describe(self, args: VoiceArgs) -> str:
        return {"set": "change my voice", "faster": "speak faster", "slower": "speak slower",
                "list": "list my voices", "status": "say which voice I use", "reset": "reset my voice"}[args.action]

    def _note(self) -> str:
        return "" if self.engine == "edge" else " That only changes when the online voice is on: set voice.tts_engine to edge."

    def execute(self, args: VoiceArgs, ctx: ToolContext) -> ToolResult:
        if args.action == "list":
            names = [p.label for k, p in PERSONAS.items() if k in ("jarvis", "friday", "siri", "siri_uk", "indian")]
            return ToolResult.success("I can sound like " + ", ".join(names[:-1]) + " or " + names[-1] + ". "
                                      "Say, change your voice to Friday.")
        if args.action == "status":
            return ToolResult.success(f"I'm using the {self.choice.label()} voice.")
        if args.action == "reset":
            self.choice.reset()
            return ToolResult.success("Back to my usual voice." + self._note())
        if args.action in ("faster", "slower"):
            before = self.choice.rate
            rate = self.choice.faster(10 if args.action == "faster" else -10)
            if rate == before:
                return ToolResult.success(f"That's as {'fast' if args.action == 'faster' else 'slow'} as I go.")
            return ToolResult.success(f"Speaking {'faster' if args.action == 'faster' else 'slower'}." + self._note())
        if not (args.name or "").strip():
            return ToolResult.failure("Which voice? Jarvis, Friday, or Siri.", ErrorType.INVALID_COMMAND)
        try:
            return ToolResult.success(self.choice.set(args.name or "") + self._note())
        except ValueError as exc:
            return ToolResult.failure(str(exc) + " Try Jarvis, Friday, or Siri.", ErrorType.NOT_FOUND)
