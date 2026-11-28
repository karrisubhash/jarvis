"""Error taxonomy shared by the agent, tools and LLM providers (README §41)."""

from __future__ import annotations

from enum import Enum


class ErrorType(str, Enum):
    TOOL_FAILURE = "tool_failure"
    NETWORK = "network_failure"
    APPLICATION = "application_failure"
    INVALID_COMMAND = "invalid_command"
    PERMISSION_DENIED = "permission_denied"
    MODEL_FAILURE = "model_failure"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    UNKNOWN_STATE = "unknown_state"
    NOT_FOUND = "not_found"


class JarvisError(Exception):
    """Base class for errors that carry an ErrorType."""

    error_type: ErrorType = ErrorType.TOOL_FAILURE

    def __init__(self, message: str, error_type: ErrorType | None = None):
        super().__init__(message)
        if error_type is not None:
            self.error_type = error_type


class ToolError(JarvisError):
    """Raised by a tool when it cannot do what was asked."""


class TaskCancelled(JarvisError):
    error_type = ErrorType.CANCELLED
