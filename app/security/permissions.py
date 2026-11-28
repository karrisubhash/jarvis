"""Deterministic permission policy (README §4, §29-30, §74 Principle 5).

The LLM can only *request* an action. This module decides - in plain code, never by
asking a model - whether the action runs, needs the user's confirmation, or is blocked.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from app.security.risk import RiskLevel


class Decision(str, Enum):
    ALLOW = "allow"
    CONFIRM = "confirm"
    BLOCK = "block"


@dataclass(frozen=True)
class PermissionResult:
    decision: Decision
    risk: RiskLevel
    reason: str


class PermissionPolicy:
    def __init__(
        self,
        auto_approve_max_risk: int = RiskLevel.LOW,
        tool_overrides: Mapping[str, str] | None = None,
    ):
        if not 0 <= auto_approve_max_risk <= RiskLevel.SENSITIVE:
            raise ValueError("auto_approve_max_risk must be between 0 and 2")
        self.auto_approve_max_risk = RiskLevel(auto_approve_max_risk)
        self.tool_overrides = {name: Decision(value) for name, value in (tool_overrides or {}).items()}

    def evaluate(self, tool_name: str, risk: RiskLevel) -> PermissionResult:
        # Hard rules first: nothing in configuration can relax these.
        if risk >= RiskLevel.RESTRICTED:
            return PermissionResult(Decision.BLOCK, risk, "Restricted actions are never allowed.")

        override = self.tool_overrides.get(tool_name)
        if override is Decision.BLOCK:
            return PermissionResult(Decision.BLOCK, risk, f"'{tool_name}' is disabled in the security settings.")
        if risk >= RiskLevel.DESTRUCTIVE:
            return PermissionResult(Decision.CONFIRM, risk, "Destructive actions always need explicit confirmation.")
        if override is Decision.CONFIRM:
            return PermissionResult(Decision.CONFIRM, risk, f"'{tool_name}' is set to always ask.")
        if override is Decision.ALLOW:
            return PermissionResult(Decision.ALLOW, risk, f"'{tool_name}' is allowed by the security settings.")
        if risk <= self.auto_approve_max_risk:
            return PermissionResult(Decision.ALLOW, risk, f"Risk level {risk.label} is auto-approved.")
        return PermissionResult(Decision.CONFIRM, risk, f"Risk level {risk.label} needs confirmation.")
