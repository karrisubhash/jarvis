"""OAuth 2.0 for an installed app: browser sign-in with PKCE, token storage and refresh.

Standard library only. The flow is the one Google documents for desktop apps:

1. Jarvis starts a tiny web server on 127.0.0.1 (this computer only, random port) and opens the
   consent page in the browser, with a PKCE challenge and a random `state`.
2. After you approve, the browser is redirected to that local address with a one-time code.
   `state` is checked, so a code from some other page is rejected.
3. The code (plus the PKCE verifier) is exchanged for an access token and a refresh token.

The tokens are saved to one JSON file (`integrations.google.token_file`, in `data/jarvis_secrets`,
which the file and terminal tools refuse to read). They are never logged. `OAuthSession` hands out
a valid access token, refreshing it shortly before it expires.
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import logging
import os
import secrets
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from app import __version__
from app.licensing import ProtectionError, protect, unprotect

log = logging.getLogger("jarvis.oauth")

_SKEW_S = 90  # refresh this long before the token expires


class OAuthError(Exception):
    def __init__(self, message: str, kind: str):
        super().__init__(message)
        self.kind = kind  # not_connected | auth | network | timeout | server | config | denied


@dataclass
class ClientConfig:
    """The OAuth client you create in Google Cloud Console (type 'Desktop app')."""

    client_id: str
    client_secret: str = ""
    auth_uri: str = "https://accounts.google.com/o/oauth2/v2/auth"
    token_uri: str = "https://oauth2.googleapis.com/token"

    @classmethod
    def load(cls, path: Path) -> "ClientConfig":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise OAuthError(f"The OAuth client file {path} doesn't exist.", "config") from exc
        except (OSError, ValueError) as exc:
            raise OAuthError(f"The OAuth client file {path} couldn't be read: {exc}", "config") from exc
        block = data.get("installed") or data.get("web") or data
        if not isinstance(block, dict) or not block.get("client_id"):
            raise OAuthError("That file doesn't look like a Google OAuth client (no client_id). "
                             "Download the 'Desktop app' client JSON.", "config")
        if "installed" not in data and "web" in data:
            log.warning("The OAuth client is of type 'web'; a 'Desktop app' client is recommended")
        return cls(client_id=block["client_id"], client_secret=block.get("client_secret", ""),
                   auth_uri=block.get("auth_uri", cls.auth_uri), token_uri=block.get("token_uri", cls.token_uri))


@dataclass
class Token:
    access_token: str = ""
    refresh_token: str = ""
    expires_at: float = 0.0          # epoch seconds
    scopes: list[str] = field(default_factory=list)

    def expired(self, now: float, skew: float = _SKEW_S) -> bool:
        return not self.access_token or now >= self.expires_at - skew

    def to_json(self) -> dict[str, Any]:
        return {"access_token": self.access_token, "refresh_token": self.refresh_token,
                "expires_at": self.expires_at, "scopes": self.scopes}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Token":
        return cls(access_token=str(data.get("access_token", "")), refresh_token=str(data.get("refresh_token", "")),
                   expires_at=float(data.get("expires_at", 0) or 0),
                   scopes=[str(s) for s in data.get("scopes", []) if isinstance(s, str)])


class TokenStore:
    """One JSON file holding the tokens encrypted with Windows DPAPI (this Windows user only), replaced
    atomically so a crash can't leave half a token. A file from an older version holds them in the clear:
    it is read once and rewritten encrypted."""

    def __init__(self, path: Path):
        self.path = path

    def load(self) -> Token | None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        legacy = "protected" not in data
        payload = data
        if not legacy:
            try:
                payload = json.loads(unprotect(str(data["protected"])) or "null")
            except ValueError:
                return None
            if not isinstance(payload, dict):
                return None     # e.g. saved by another Windows user
        token = Token.from_json(payload)
        if not (token.refresh_token or token.access_token):
            return None
        if legacy:
            try:
                self.save(token)
            except (OAuthError, OSError) as exc:
                log.warning("The Google sign-in is still stored unencrypted: %s", exc)
        return token

    def save(self, token: Token) -> None:
        try:
            protected = protect(json.dumps(token.to_json()))
        except ProtectionError as exc:
            raise OAuthError("Jarvis can't keep the Google sign-in safe on this PC (Windows data protection "
                             "isn't available), so it wasn't saved.", "config") from exc
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".token-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"v": 2, "protected": protected}, handle)
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def delete(self) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


# -- token endpoint ------------------------------------------------------------------------------

def _post_form(url: str, fields: dict[str, str], opener: Any, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url, data=urllib.parse.urlencode(fields).encode("ascii"),
        headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json",
                 "User-Agent": f"jarvis-agent/{__version__}"})
    try:
        with opener(request, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8", "replace") or "{}")
        except ValueError:
            body = {}
        error = str(body.get("error", "")) if isinstance(body, dict) else ""
        if error in ("invalid_grant", "invalid_client", "unauthorized_client", "access_denied") or exc.code in (400, 401):
            # invalid_grant: the refresh token was revoked, or expired (7 days for apps left in 'Testing').
            raise OAuthError(f"Google rejected the sign-in ({error or exc.code}).", "auth") from exc
        raise OAuthError(f"Google's sign-in service returned HTTP {exc.code}.", "server") from exc
    except (socket.timeout, TimeoutError) as exc:
        raise OAuthError("Google's sign-in service timed out.", "timeout") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (socket.timeout, TimeoutError)):
            raise OAuthError("Google's sign-in service timed out.", "timeout") from exc
        raise OAuthError(f"Couldn't reach Google's sign-in service: {exc.reason}", "network") from exc
    except (OSError, ValueError) as exc:
        raise OAuthError(f"Google's sign-in service gave an unreadable answer: {exc}", "server") from exc


def _token_from_response(data: dict[str, Any], previous: Token | None, now: float) -> Token:
    access = str(data.get("access_token", ""))
    if not access:
        raise OAuthError("Google's answer contained no access token.", "server")
    scope_text = str(data.get("scope", ""))
    scopes = scope_text.split() if scope_text else (previous.scopes if previous else [])
    # A refresh response normally omits the refresh token: keep the one we have.
    refresh = str(data.get("refresh_token", "")) or (previous.refresh_token if previous else "")
    return Token(access_token=access, refresh_token=refresh,
                 expires_at=now + float(data.get("expires_in", 3600) or 3600), scopes=scopes)


# -- the session used by API clients ---------------------------------------------------------------

class OAuthSession:
    def __init__(self, config: ClientConfig | None, store: TokenStore, opener: Any = None,
                 clock: Callable[[], float] = time.time, timeout_s: float = 10.0):
        self.config = config
        self.store = store
        self._open = opener or urllib.request.urlopen
        self._clock = clock
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._token: Token | None = None

    def _current(self) -> Token | None:
        if self._token is None:
            self._token = self.store.load()
        return self._token

    def connected(self) -> bool:
        token = self._current()
        return bool(token and token.refresh_token)

    def scopes(self) -> list[str]:
        token = self._current()
        return list(token.scopes) if token else []

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes()

    def access_token(self, force_refresh: bool = False) -> str:
        with self._lock:  # several tasks may ask at once; refresh only once
            token = self._current()
            if token is None or not token.refresh_token:
                raise OAuthError("Not signed in to Google.", "not_connected")
            if not force_refresh and not token.expired(self._clock()):
                return token.access_token
            if self.config is None:
                raise OAuthError("The OAuth client file is missing, so the sign-in can't be renewed.", "config")
            fields = {"client_id": self.config.client_id, "grant_type": "refresh_token",
                      "refresh_token": token.refresh_token}
            if self.config.client_secret:
                fields["client_secret"] = self.config.client_secret
            data = _post_form(self.config.token_uri, fields, self._open, self.timeout_s)
            self._token = _token_from_response(data, token, self._clock())
            try:
                self.store.save(self._token)
            except OAuthError as exc:     # the stored refresh token is still good; keep the new access token in memory
                log.warning("Couldn't save the refreshed Google token: %s", exc)
            log.info("Google access token refreshed")
            return self._token.access_token

    def sign_out(self) -> None:
        self._token = None
        self.store.delete()


# -- the browser sign-in -----------------------------------------------------------------------------------

def pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    return verifier, challenge


class _Catcher(http.server.BaseHTTPRequestHandler):
    server_version = "JarvisSignIn"

    def do_GET(self) -> None:  # noqa: N802
        query = urllib.parse.urlsplit(self.path)
        if query.path != "/":
            self.send_response(404)
            self.end_headers()
            return
        params = {k: v[0] for k, v in urllib.parse.parse_qs(query.query).items()}
        self.server.result = params  # type: ignore[attr-defined]
        ok = "code" in params and "error" not in params
        body = ("<html><body style='font-family:sans-serif;margin:3em'>"
                f"<h2>{'Jarvis is connected.' if ok else 'Sign-in was not completed.'}</h2>"
                "<p>You can close this tab and go back to Jarvis.</p></body></html>").encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.server.done.set()  # type: ignore[attr-defined]

    def log_message(self, *args: Any) -> None:  # the request line carries the one-time code: never print it
        pass


def sign_in(config: ClientConfig, scopes: list[str], store: TokenStore, *, opener: Any = None,
            browser: Callable[[str], Any] | None = None, timeout_s: float = 240.0,
            clock: Callable[[], float] = time.time, announce: Callable[[str], None] = print) -> Token:
    """Run the browser sign-in and save the resulting tokens. Blocks until you finish (or time out)."""
    opener = opener or urllib.request.urlopen
    open_browser = browser or webbrowser.open
    verifier, challenge = pkce_pair()
    state = secrets.token_urlsafe(24)

    server = http.server.HTTPServer(("127.0.0.1", 0), _Catcher)
    server.result = None  # type: ignore[attr-defined]
    server.done = threading.Event()  # type: ignore[attr-defined]
    redirect = f"http://127.0.0.1:{server.server_address[1]}/"
    thread = threading.Thread(target=server.serve_forever, name="oauth-catcher", daemon=True)
    thread.start()
    try:
        query = urllib.parse.urlencode({
            "client_id": config.client_id, "redirect_uri": redirect, "response_type": "code",
            "scope": " ".join(scopes), "state": state, "code_challenge": challenge, "code_challenge_method": "S256",
            "access_type": "offline", "prompt": "consent", "include_granted_scopes": "true"})
        url = f"{config.auth_uri}?{query}"
        announce("Opening your browser to sign in to Google. If it doesn't open, paste this address into it:\n" + url)
        try:
            open_browser(url)
        except Exception:  # the address was printed above
            pass
        if not server.done.wait(timeout_s):  # type: ignore[attr-defined]
            raise OAuthError("The sign-in wasn't completed in time.", "timeout")
        result = server.result or {}  # type: ignore[attr-defined]
    finally:
        server.shutdown()
        server.server_close()

    if result.get("error"):
        raise OAuthError("Google sign-in was cancelled or denied.", "denied")
    if not secrets.compare_digest(result.get("state", ""), state):
        raise OAuthError("The sign-in response didn't match this request, so it was ignored.", "auth")
    if not result.get("code"):
        raise OAuthError("Google's response contained no sign-in code.", "auth")

    fields = {"client_id": config.client_id, "code": result["code"], "code_verifier": verifier,
              "grant_type": "authorization_code", "redirect_uri": redirect}
    if config.client_secret:
        fields["client_secret"] = config.client_secret
    data = _post_form(config.token_uri, fields, opener, 15.0)
    token = _token_from_response(data, None, clock())
    if not token.refresh_token:
        raise OAuthError("Google gave no long-lived sign-in (refresh token). Remove Jarvis from "
                         "myaccount.google.com/permissions and run the setup again.", "auth")
    store.save(token)
    return token
