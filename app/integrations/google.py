"""A small Google REST client: JSON in, JSON out, errors sorted into a few kinds the tools can speak about.

All Google tools (Gmail, YouTube, contacts) share one `GoogleClient`, so they share one sign-in
(`python -m app.main --connect google`). Standard library only.
"""

from __future__ import annotations

import json
import logging
import socket
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from app import __version__
from app.integrations.oauth import ClientConfig, OAuthError, OAuthSession, TokenStore

log = logging.getLogger("jarvis.google")

GMAIL_READONLY = "https://www.googleapis.com/auth/gmail.readonly"
GMAIL_SEND = "https://www.googleapis.com/auth/gmail.send"
GMAIL_COMPOSE = "https://www.googleapis.com/auth/gmail.compose"
YOUTUBE_READONLY = "https://www.googleapis.com/auth/youtube.readonly"
CONTACTS_READONLY = "https://www.googleapis.com/auth/contacts.readonly"
CALENDAR_EVENTS = "https://www.googleapis.com/auth/calendar.events"      # read and add events
CALENDAR_READONLY = "https://www.googleapis.com/auth/calendar.readonly"

# What `--connect google` asks for. Nothing here can delete mail or change anything but sending
# and drafting: there is no gmail.modify, no YouTube write scope. Calendar events can be read and
# added (Jarvis itself never deletes one and never invites anyone).
SCOPES_FULL = [GMAIL_READONLY, GMAIL_SEND, GMAIL_COMPOSE, YOUTUBE_READONLY, CONTACTS_READONLY, CALENDAR_EVENTS]
SCOPES_READONLY = [GMAIL_READONLY, YOUTUBE_READONLY, CONTACTS_READONLY, CALENDAR_READONLY]

_QUOTA_REASONS = {"dailylimitexceeded", "quotaexceeded", "dailylimitexceededunreg"}
_RATE_REASONS = {"ratelimitexceeded", "userratelimitexceeded", "backenderror", "concurrentlimitexceeded"}
_SCOPE_REASONS = {"insufficientpermissions", "access_token_scope_insufficient", "forbidden"}


class GoogleError(Exception):
    def __init__(self, message: str, kind: str):
        super().__init__(message)
        self.kind = kind  # not_connected | scope | auth | quota | rate_limit | network | timeout | server | bad_request | not_found


def _reasons(body: Any) -> tuple[str, set[str], str]:
    """(status, lower-case reasons, message) from a Google error body."""
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return "", set(), ""
    reasons = {str(e.get("reason", "")).lower() for e in error.get("errors", []) if isinstance(e, dict)}
    for detail in error.get("details", []):
        if isinstance(detail, dict) and detail.get("reason"):
            reasons.add(str(detail["reason"]).lower())
    return str(error.get("status", "")), reasons, str(error.get("message", ""))[:300]


class GoogleClient:
    def __init__(self, client_file: Path | str | None = None, token_file: Path | str | None = None,
                 session: OAuthSession | None = None, opener: Any = None):
        self._client_file = Path(client_file) if client_file else None
        self._token_file = Path(token_file) if token_file else None
        self._session = session
        self._open = opener or urllib.request.urlopen

    @classmethod
    def from_settings(cls, settings) -> "GoogleClient":
        google = settings.integrations.google
        return cls(settings.resolve_path(google.client_file), settings.resolve_path(google.token_file))

    # -- state ---------------------------------------------------------------------------

    @property
    def session(self) -> OAuthSession:
        if self._session is None:
            if self._token_file is None:
                from app.config.settings import load_settings

                self._token_file = load_settings().resolve_path("data/jarvis_secrets/google_token.json")
            config = None
            if self._client_file is not None:
                try:
                    config = ClientConfig.load(self._client_file)
                except OAuthError:
                    config = None  # only needed to renew a token; --connect reports a missing file clearly
            self._session = OAuthSession(config, TokenStore(self._token_file), self._open)
        return self._session

    def connected(self) -> bool:
        return self.session.connected()

    def has_scope(self, scope: str) -> bool:
        return self.session.has_scope(scope)

    # -- requests -----------------------------------------------------------------------------

    def request(self, method: str, url: str, *, params: dict[str, Any] | None = None,
                body: dict[str, Any] | None = None, timeout: float = 10.0) -> dict[str, Any]:
        if not self.connected():
            raise GoogleError("Google isn't connected.", "not_connected")
        refreshed = False
        while True:
            try:
                token = self.session.access_token(force_refresh=refreshed)
            except OAuthError as exc:
                kind = {"not_connected": "not_connected", "auth": "auth", "network": "network",
                        "timeout": "timeout"}.get(exc.kind, "server" if exc.kind == "server" else "auth")
                raise GoogleError(str(exc), kind) from exc
            try:
                return self._send(method, url, params, body, token, timeout)
            except GoogleError as exc:
                if exc.kind == "auth" and not refreshed:
                    refreshed = True  # the token may have been revoked or expired early: renew once
                    continue
                raise

    def _send(self, method: str, url: str, params: dict[str, Any] | None, body: dict[str, Any] | None,
              token: str, timeout: float) -> dict[str, Any]:
        if params:
            clean = {k: v for k, v in params.items() if v is not None}
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(clean, doseq=True)
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json",
                   "User-Agent": f"jarvis-agent/{__version__}"}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        request = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with self._open(request, timeout=timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc) from exc
        except (socket.timeout, TimeoutError) as exc:
            raise GoogleError("Google took too long to answer.", "timeout") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise GoogleError("Google took too long to answer.", "timeout") from exc
            raise GoogleError(f"Couldn't reach Google: {exc.reason}", "network") from exc
        except OSError as exc:
            raise GoogleError(f"Couldn't reach Google: {exc}", "network") from exc
        if not raw:
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise GoogleError("Google sent an unreadable answer.", "server") from exc
        return parsed if isinstance(parsed, dict) else {"items": parsed}

    @staticmethod
    def _http_error(exc: urllib.error.HTTPError) -> GoogleError:
        try:
            body = json.loads(exc.read().decode("utf-8", "replace") or "{}")
        except ValueError:
            body = {}
        status, reasons, message = _reasons(body)
        code = exc.code
        if code == 401:
            return GoogleError("Google didn't accept the sign-in.", "auth")
        if code == 404:
            return GoogleError("Google couldn't find that.", "not_found")
        if code == 429 or reasons & _RATE_REASONS:
            return GoogleError("Google is limiting requests for the moment.", "rate_limit")
        if reasons & _QUOTA_REASONS:
            return GoogleError("Google's daily limit has been reached.", "quota")
        if code == 403:
            if "accessnotconfigured" in reasons or status == "PERMISSION_DENIED" and "has not been used" in message:
                return GoogleError("That Google API isn't switched on for your Google Cloud project. Enable it in the "
                                   "API Library and run the setup again.", "scope")
            if reasons & _SCOPE_REASONS or "insufficient" in message.lower() or status == "PERMISSION_DENIED":
                return GoogleError("Google hasn't granted that permission.", "scope")
            return GoogleError("Google refused the request.", "scope")
        if code >= 500:
            return GoogleError(f"Google had a problem (HTTP {code}).", "server")
        return GoogleError(f"Google rejected the request (HTTP {code}): {message}", "bad_request")
