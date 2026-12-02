"""Secret redaction for logs and audit records (README §32, §40)."""

from __future__ import annotations

import re
from typing import Any

REDACTED = "[REDACTED]"

_SENSITIVE_KEY = re.compile(
    r"^(.*[_-])?(password|passwd|pwd|passphrase|secret|token|api[_-]?key|apikey|access[_-]?key|"
    r"private[_-]?key|credentials?|cookie|authorization|auth[_-]?token|session[_-]?id)$",
    re.IGNORECASE,
)

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL), REDACTED),
    (re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{8,}"), REDACTED),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"), REDACTED),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"), REDACTED),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"), REDACTED),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), REDACTED),
    (re.compile(r"\bgsk_[A-Za-z0-9]{20,}"), REDACTED),                 # Groq
    (re.compile(r"\bcsk-[A-Za-z0-9]{20,}"), REDACTED),                 # Cerebras
    (re.compile(r"(?<![0-9])\d{5,12}:AA[A-Za-z0-9_-]{30,}"), REDACTED),  # Telegram bot token, also inside a URL
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"), REDACTED),              # Google
    (re.compile(r"\bAQ\.[0-9A-Za-z_\-]{20,}"), REDACTED),              # Google (newer key format)
    (re.compile(r"\bya29\.[0-9A-Za-z_\-]{20,}"), REDACTED),            # Google OAuth access token
    (re.compile(r"(?<![\w/])1//[0-9A-Za-z_\-]{20,}"), REDACTED),       # Google OAuth refresh token
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"), REDACTED),  # JWT
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._\-~+/]{16,}=*"), r"\1 " + REDACTED),
    # JSON text: "refresh_token": "abc"
    (re.compile(r'(?i)("(?:[\w\-]*[_\-])?(?:password|passwd|pwd|passphrase|secret|token|api[_-]?key|'
                r'authorization|credentials?)")(\s*:\s*)"[^"]*"'), r'\1\2"' + REDACTED + '"'),
    # key=value, also inside a longer name: refresh_token=..., client_secret=...
    (re.compile(r"(?i)(?<![A-Za-z0-9])((?:[A-Za-z0-9]+[_\-])*(?:password|passwd|pwd|secret|token|api[_-]?key))"
                r"(\s*[=:]\s*)\S+"), r"\1\2" + REDACTED),
    (re.compile(r"(?i)\b(authorization)(\s*[=:]\s*)(?:(?:bearer|basic|token)\s+)?\S+"), r"\1\2" + REDACTED),
]


def redact_text(text: str) -> str:
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact(value: Any) -> Any:
    """Recursively redact secrets in strings, dict values with sensitive keys, and containers."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {
            key: (REDACTED if isinstance(key, str) and _SENSITIVE_KEY.match(key) else redact(item))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return type(value)(redact(item) for item in value)
    return value
