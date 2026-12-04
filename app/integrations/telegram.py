"""Telegram: use Jarvis from your phone through your own bot (free).

You make a bot with Telegram's @BotFather (it gives you a token), then `python -m app.main --connect telegram`
pairs it with your Telegram account: Jarvis shows a one-time code, you send that code to your bot, and from
then on only your account can give it requests. Nobody else's messages are ever acted on.

Jarvis fetches messages itself (Telegram's "long polling"), so nothing on the PC is reachable from the
internet: no port, no server. The token is stored encrypted for this Windows user (DPAPI), like the AI key.
Standard library only; the network goes through an injectable opener so tests never touch Telegram.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import platform
import re
import secrets
import socket
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("jarvis.telegram")

API = "https://api.telegram.org"
TOKEN = re.compile(r"^\d{5,12}:[A-Za-z0-9_-]{30,50}$")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024       # Telegram's limit for files a bot sends
MAX_PHOTO_BYTES = 10 * 1024 * 1024
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
MAX_TEXT = 4000                           # Telegram allows 4096 characters per message


class TelegramError(Exception):
    """kind: auth | conflict | rate_limit | too_big | bad_request | network | timeout | server.
    The message never contains the token (it is part of every request's address)."""

    def __init__(self, message: str, kind: str, retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after


class TelegramClient:
    def __init__(self, token: str, opener: Callable[..., Any] | None = None):
        self._token = token
        self._open = opener or urllib.request.build_opener().open

    # -- Bot API ------------------------------------------------------------------------------

    def call(self, method: str, params: dict[str, Any] | None = None, timeout: float = 15.0) -> Any:
        body = json.dumps(params or {}).encode("utf-8")
        request = urllib.request.Request(f"{API}/bot{self._token}/{method}", data=body, method="POST",
                                         headers={"Content-Type": "application/json"})
        return self._send(request, method, timeout)

    def get_me(self) -> dict[str, Any]:
        return self.call("getMe")

    def get_updates(self, offset: int | None, wait_s: int = 25) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"timeout": wait_s, "allowed_updates": ["message", "callback_query"]}
        if offset is not None:
            params["offset"] = offset
        result = self.call("getUpdates", params, timeout=wait_s + 10)
        return [u for u in result if isinstance(u, dict)] if isinstance(result, list) else []

    def send_message(self, chat_id: int, text: str, buttons: list[tuple[str, str]] | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"chat_id": chat_id, "text": _fit(text), "disable_web_page_preview": True}
        if buttons:
            params["reply_markup"] = {"inline_keyboard": [[{"text": label, "callback_data": data}
                                                           for label, data in buttons]]}
        return self.call("sendMessage", params)

    def edit_message(self, chat_id: int, message_id: int, text: str) -> None:
        self.call("editMessageText", {"chat_id": chat_id, "message_id": message_id, "text": _fit(text)})

    def answer_button(self, callback_id: str, text: str = "") -> None:
        self.call("answerCallbackQuery", {"callback_query_id": callback_id, "text": text[:190]})

    def typing(self, chat_id: int) -> None:
        self.call("sendChatAction", {"chat_id": chat_id, "action": "typing"})

    def send_file(self, chat_id: int, path: Path, caption: str = "") -> dict[str, Any]:
        """A photo (shown in the chat) for small pictures, otherwise a document (any file, as it is)."""
        path = Path(path)
        size = path.stat().st_size
        if size > MAX_UPLOAD_BYTES:
            raise TelegramError("That file is over Telegram's 50 MB limit for bots.", "too_big")
        as_photo = path.suffix.lower() in PHOTO_TYPES and size <= MAX_PHOTO_BYTES
        method, field = ("sendPhoto", "photo") if as_photo else ("sendDocument", "document")
        fields = {"chat_id": str(chat_id)}
        if caption:
            fields["caption"] = caption[:1000]
        body, content_type = _multipart(fields, field, path.name, path.read_bytes())
        request = urllib.request.Request(f"{API}/bot{self._token}/{method}", data=body, method="POST",
                                         headers={"Content-Type": content_type})
        return self._send(request, method, timeout=120.0)

    # -- transport ----------------------------------------------------------------------------

    def _send(self, request: urllib.request.Request, method: str, timeout: float) -> Any:
        try:
            with self._open(request, timeout=timeout) as response:
                data = json.loads(response.read(5_000_000).decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            raise _http_error(exc, method) from None
        except (socket.timeout, TimeoutError):
            raise TelegramError("Telegram took too long to answer.", "timeout") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise TelegramError("Telegram took too long to answer.", "timeout") from None
            raise TelegramError("I couldn't reach Telegram.", "network") from None
        except (OSError, ValueError):
            raise TelegramError("I couldn't reach Telegram.", "network") from None
        if not isinstance(data, dict) or not data.get("ok"):
            description = str((data or {}).get("description", "")) if isinstance(data, dict) else ""
            raise TelegramError(f"Telegram refused {method}: {description[:200]}", "bad_request")
        return data.get("result")


def _http_error(exc: urllib.error.HTTPError, method: str) -> TelegramError:
    try:
        data = json.loads(exc.read().decode("utf-8", "replace") or "{}")
    except (OSError, ValueError):
        data = {}
    description = str(data.get("description", ""))[:200] if isinstance(data, dict) else ""
    if exc.code in (401, 404):
        return TelegramError("Telegram doesn't accept this bot token.", "auth")
    if exc.code == 409:
        return TelegramError("Another copy of Jarvis is already using this bot.", "conflict")
    if exc.code == 429:
        retry = ((data.get("parameters") or {}).get("retry_after") if isinstance(data, dict) else None)
        return TelegramError("Telegram asked to slow down.", "rate_limit",
                             float(retry) if isinstance(retry, (int, float)) else 5.0)
    if exc.code == 413:
        return TelegramError("That file is too big for Telegram.", "too_big")
    if exc.code >= 500:
        return TelegramError(f"Telegram had a problem (HTTP {exc.code}).", "server")
    return TelegramError(f"Telegram refused {method}: {description}", "bad_request")


def _fit(text: str) -> str:
    text = text.strip() or "Done."
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 3].rstrip() + "..."


def _multipart(fields: dict[str, str], file_field: str, filename: str, content: bytes) -> tuple[bytes, str]:
    boundary = f"jarvis{uuid.uuid4().hex}"
    safe_name = re.sub(r'["\r\n]', "_", filename) or "file"
    kind = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{safe_name}"\r\n'
                 f"Content-Type: {kind}\r\n\r\n".encode() + content + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


# -- the saved link: which bot, and the one account allowed to use it -------------------------

@dataclass(frozen=True)
class TelegramLink:
    token: str
    owner_id: int          # the Telegram user allowed to give requests
    chat_id: int           # the private chat with that user (replies, reminders, files)
    owner_name: str = ""
    bot_username: str = ""


class TelegramStore:
    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> TelegramLink | None:
        from app.licensing import unprotect

        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            token = unprotect(str(data.get("token", "")))
            owner, chat = int(data["owner_id"]), int(data["chat_id"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if not token or not TOKEN.match(token):
            log.warning("The saved Telegram link can't be read by this Windows account; connect it again")
            return None
        return TelegramLink(token, owner, chat, str(data.get("owner_name", "")), str(data.get("bot_username", "")))

    def save(self, link: TelegramLink) -> None:
        """Raises app.licensing.ProtectionError (writing nothing) when Windows can't encrypt the token."""
        from app.licensing import protect

        payload = {"token": protect(link.token), "owner_id": link.owner_id, "chat_id": link.chat_id,
                   "owner_name": link.owner_name, "bot_username": link.bot_username}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def delete(self) -> bool:
        try:
            self.path.unlink()
            return True
        except FileNotFoundError:
            return False


def store_for(settings) -> TelegramStore:
    return TelegramStore(settings.data_dir / "jarvis_secrets" / "telegram.json")


# -- pairing: `--connect telegram` -------------------------------------------------------------

SETUP_STEPS = """\
Use Jarvis from your phone with your own Telegram bot (free, about two minutes):
 1. In Telegram, open @BotFather (the official one, with the blue tick) and send /newbot.
 2. Give it any name, then a username ending in "bot" (for example jarvis_yourname_bot).
 3. BotFather replies with a token like 123456789:AAH... - copy it.
 4. Paste the token here (right-click or Ctrl+V; it stays hidden) and press Enter.
Keep the token private: anyone with it could pretend to be your bot (they still can't control your PC:
only the Telegram account you pair below can).
"""


def run_connect_telegram(settings, ask: Callable[[str], str] | None = None,
                         client_factory: Callable[[str], TelegramClient] = TelegramClient,
                         wait_s: float = 180.0, clock: Callable[[], float] = time.monotonic,
                         out: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep) -> int:
    from app.licensing import ProtectionError, ask_secret, clean_secret

    ask = ask or ask_secret
    out(SETUP_STEPS)
    client = None
    me: dict[str, Any] = {}
    for _ in range(3):
        try:
            token = clean_secret(ask("Bot token: "))
        except (EOFError, KeyboardInterrupt):
            out("")
            return 1
        if not TOKEN.match(token):
            out("That doesn't look like a bot token (it is digits, a colon, then about 35 letters). Copy it again.")
            continue
        client = client_factory(token)
        try:
            me = client.get_me()
            break
        except TelegramError as exc:
            out("Telegram didn't accept that token. Copy it again from BotFather." if exc.kind == "auth"
                else f"{exc} Check the internet connection and try again.")
            client = None
    if client is None:
        out("Nothing was saved.")
        return 1
    bot = str(me.get("username") or "your bot")

    # Skip messages sent to the bot before now: only the code sent after this point counts.
    offset = None
    try:
        backlog = client.get_updates(-1, wait_s=0)
        if backlog:
            offset = int(backlog[-1]["update_id"]) + 1
    except (TelegramError, KeyError, ValueError, TypeError):
        pass

    code = f"{secrets.randbelow(1_000_000):06d}"
    out(f"\nNow, on your phone: open https://t.me/{bot} (or search @{bot} in Telegram), press Start,")
    out(f"and send this code:   {code}\n")
    out(f"Waiting up to {int(wait_s // 60)} minutes...")
    deadline = clock() + wait_s
    while clock() < deadline:
        try:
            updates = client.get_updates(offset, wait_s=min(25, max(1, int(deadline - clock()))))
        except TelegramError as exc:
            if exc.kind == "auth":
                out("Telegram stopped accepting the token. Run this again.")
                return 1
            sleep(2)
            continue
        for update in updates:
            offset = int(update.get("update_id", 0)) + 1
            message = update.get("message") or {}
            chat, sender = message.get("chat") or {}, message.get("from") or {}
            if chat.get("type") != "private" or not sender.get("id") or sender.get("is_bot"):
                continue
            if code not in str(message.get("text", "")):
                _try(client.send_message, chat["id"], "That isn't the code shown on the PC. Send the 6-digit code.")
                continue
            name = " ".join(str(sender.get(k, "")) for k in ("first_name", "last_name")).strip()
            link = TelegramLink(client._token, int(sender["id"]), int(chat["id"]), name, bot)
            try:
                store_for(settings).save(link)
            except ProtectionError:
                out("Windows can't encrypt the token on this PC, so it wasn't saved. Nothing was changed.")
                return 1
            # Tell Telegram the code message was read. Otherwise a Jarvis that is running (or the next one to
            # start) gets it again and takes "772808" for a request.
            _try(lambda: client.get_updates(offset, wait_s=0))
            _try(client.send_message, link.chat_id,
                 f"Connected to Jarvis on {platform.node() or 'your PC'}. Only you can use this chat. "
                 "Send a request like \"open my Projects folder\" or \"send me my resume\". "
                 "Send /help for more, /stop to stop everything.")
            out(f"Paired with {name or 'your account'}. Restart Jarvis; it now answers your Telegram messages.")
            return 0
    out("No code arrived in time. Nothing was saved; run this again.")
    return 1


def run_disconnect_telegram(settings, out: Callable[[str], None] = print) -> int:
    removed = store_for(settings).delete()
    out("Removed the Telegram link from this PC. To also disable the bot, send /deletebot to @BotFather."
        if removed else "Telegram wasn't connected.")
    return 0


def _try(fn: Callable[..., Any], *args: Any) -> None:
    try:
        fn(*args)
    except TelegramError as exc:
        log.info("Telegram call failed: %s", exc)
