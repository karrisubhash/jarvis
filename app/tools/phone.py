"""`phone`: send a file (a document, a photo, a screenshot) or a message to the user's phone, through the
Telegram bot they paired (`--connect telegram`). "Send me my resume" finds the file by name like
`files open` does. Credential files and folders are never sent."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import Field

from app.errors import ErrorType
from app.integrations.telegram import MAX_UPLOAD_BYTES, TelegramClient, TelegramError, TelegramLink
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.files import _bare_name, credential_reason

NOT_CONNECTED = ("The phone isn't connected yet. Run the Telegram setup once on the PC: "
                 "python -m app.main --connect telegram (in Jarvis.exe: 'Connect phone (Telegram).bat').")


class PhoneArgs(ToolArgs):
    action: Literal["send_file", "send_text"]
    path: str = Field("", max_length=500, description="send_file: a path, or a file name to look for.")
    text: str = Field("", max_length=3500, description="send_text: the message.")


class PhoneTool(Tool):
    name = "phone"
    description = "Send a file (document, photo, screenshot path) or a message to the user's phone via their Telegram."
    risk_level = RiskLevel.LOW
    Args = PhoneArgs
    timeout_s = 150.0  # a 50 MB upload on a slow line

    def __init__(self, link: Callable[[], TelegramLink | None], files: Any = None,
                 client_factory: Callable[[str], TelegramClient] = TelegramClient):
        self._link = link
        self._files = files            # the files tool: path resolution and finding a file by name
        self._client = client_factory

    def describe(self, args: PhoneArgs) -> str:
        if args.action == "send_text":
            return "send a message to your phone"
        return f"send {Path(args.path).name or args.path or 'a file'} to your phone"

    def execute(self, args: PhoneArgs, ctx: ToolContext) -> ToolResult:
        link = self._link()
        if link is None:
            return ToolResult.failure(NOT_CONNECTED, ErrorType.PERMISSION_DENIED)
        client = self._client(link.token)
        try:
            if args.action == "send_text":
                if not args.text.strip():
                    return ToolResult.failure("What should I send?", ErrorType.INVALID_COMMAND)
                client.send_message(link.chat_id, args.text)
                return ToolResult.success("Sent it to your phone.")
            path, problem = self._file(args.path)
            if problem is not None:
                return problem
            ctx.cancel.raise_if_cancelled()
            client.send_file(link.chat_id, path, caption=path.name)
        except TelegramError as exc:
            return _failure(exc)
        return ToolResult.success(f"Sent {path.name} to your phone.", path=str(path))

    def _file(self, raw: str) -> tuple[Path, ToolResult | None]:
        raw = raw.strip().strip("\"'")
        if not raw:
            return Path(), ToolResult.failure("Which file should I send?", ErrorType.INVALID_COMMAND)
        path = self._files.resolve(raw) if self._files is not None else Path(raw).expanduser()
        if not path.exists() and self._files is not None and _bare_name(raw):
            found, _ = self._files.find_by_name(raw)
            if found is not None:
                path = found
        if credential_reason(path):
            return path, ToolResult.failure("That's a file with passwords or keys in it, so I won't send it.",
                                            ErrorType.PERMISSION_DENIED)
        if not path.exists():
            return path, ToolResult.failure(f"I couldn't find {raw}.", ErrorType.NOT_FOUND)
        if path.is_dir():
            return path, ToolResult.failure(f"{path.name} is a folder; I can only send files.",
                                            ErrorType.INVALID_COMMAND)
        if path.stat().st_size > MAX_UPLOAD_BYTES:
            return path, ToolResult.failure(f"{path.name} is over Telegram's 50 MB limit.", ErrorType.INVALID_COMMAND)
        return path, None


def _failure(exc: TelegramError) -> ToolResult:
    if exc.kind == "auth":
        return ToolResult.failure("Telegram no longer accepts the bot. Run the Telegram setup again.",
                                  ErrorType.PERMISSION_DENIED)
    if exc.kind in ("too_big", "bad_request"):
        return ToolResult.failure(str(exc), ErrorType.INVALID_COMMAND)
    return ToolResult.failure("I couldn't reach Telegram.", ErrorType.TIMEOUT if exc.kind == "timeout"
                              else ErrorType.NETWORK)
