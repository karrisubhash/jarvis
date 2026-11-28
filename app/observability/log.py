"""Logging setup: a rotating file log plus an optional console stream, both redacted."""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

from app.observability.redaction import redact_text


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_text(record.getMessage())
        record.args = None
        # A traceback is formatted later from exc_info and would skip the redaction above.
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact_text(record.exc_text)
        if record.stack_info:
            record.stack_info = redact_text(record.stack_info)
        return True


def setup_logging(level: str = "INFO", log_dir: Path | None = None, console_level: str | None = None) -> None:
    """Configure the 'jarvis' logger. Console output is off unless console_level is given."""
    logger = logging.getLogger("jarvis")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter("[%(asctime)s] %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    redactor = RedactingFilter()

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_dir / "jarvis.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setLevel(level.upper())
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redactor)
        logger.addHandler(file_handler)

    if console_level:
        console = logging.StreamHandler()
        console.setLevel(console_level.upper())
        console.setFormatter(formatter)
        console.addFilter(redactor)
        logger.addHandler(console)

    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
