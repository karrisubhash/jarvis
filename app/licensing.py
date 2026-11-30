"""Signing in to the license server: who may use this copy of Jarvis.

When `license.enabled` is on, Jarvis signs in once per device (username and password from the
administrator), then checks in with the server at start and every few minutes. If the
administrator disables, deletes or signs out the account, Jarvis stops at the next check-in.
When the server can't be reached, Jarvis keeps working for `offline_grace_hours` after the
last successful check-in, then stops until it can check in again.

Only the username, a device id and name, and the app version are sent. Nothing said to Jarvis
and no API key is ever sent to the license server.

The sign-in is kept in data/jarvis_secrets/license.json. The token in it is encrypted with
Windows DPAPI, so it only works for this Windows user on this PC; a copied folder has to sign in again.
"""

from __future__ import annotations

import base64
import getpass
import json
import logging
import os
import platform
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from app.config.settings import LicenseSettings, Settings, how_to_run

log = logging.getLogger("jarvis.license")

APP_VERSION = "0.6.1"

MESSAGES = {
    "invalid_credentials": "Wrong username or password.",
    "account_disabled": "This account has been disabled by the administrator.",
    "account_expired": "This account has expired. Ask the administrator to extend it.",
    "device_limit": "This account is already signed in on as many devices as it is allowed.",
    "invalid_token": "This device is no longer signed in. Sign in again.",
    "session_revoked": "The administrator signed this device out. Sign in again.",
    "too_many_attempts": "Too many failed sign-in attempts. Try again in 15 minutes.",
    "protection_unavailable": "Jarvis can't keep the sign-in safe on this PC (Windows data protection isn't "
                              "available), so it wasn't saved.",
}
# Codes after which signing in again can help (the account itself is fine).
SIGN_IN_AGAIN = {"invalid_token", "session_revoked"}
QUICK_CHECK_S = 8               # start-up check while still within the offline grace period
RETRY_AFTER_SLOW_START_S = 90   # a free server woken by that check is up again by then
CLOCK_SKEW_S = 300.0            # a clock this far off is a wrong clock, not a rolled-back one


class LicenseError(Exception):
    """The server answered and said no."""

    def __init__(self, code: str, message: str = ""):
        super().__init__(message or MESSAGES.get(code, code))
        self.code = code


class Unreachable(Exception):
    """The server couldn't be reached or failed (network, DNS, 5xx, timeout)."""


class AccessDenied(Exception):
    """Jarvis may not run: the message says why and what to do."""


class ProtectionError(Exception):
    """Windows couldn't encrypt a secret for this user, so it was not stored."""


def ask_secret(prompt: str) -> str:
    """Hidden typing at a console; a plain read when the answer comes from a pipe (scripted sign-in),
    where getpass would wait on the keyboard instead."""
    if sys.stdin is not None and sys.stdin.isatty():
        return getpass.getpass(prompt)
    return input(prompt)


def clean_secret(text: str) -> str:
    """What was typed or pasted, minus what a paste drags along: surrounding spaces, a stray Ctrl+V
    (the hidden prompt records every key it receives), and invisible characters such as the zero-width
    spaces that come with text copied from a web page. Real usernames, passwords and API keys contain
    none of these."""
    return "".join(ch for ch in text if unicodedata.category(ch)[0] != "C").strip()


# The server makes passwords as three groups of four (xxxx-xxxx-xxxx). Only used to word a hint.
GENERATED_PASSWORD_LEN = 14


def wrong_credentials_hint(password: str) -> str:
    """Said after "Wrong username or password", so a bad paste can be told from a wrong name."""
    if not password:
        return "Jarvis received no password at all. Paste it with a right-click, or type it."
    if len(password) != GENERATED_PASSWORD_LEN:
        return (f"Jarvis read {len(password)} characters for the password, but the ones the administrator "
                f"gives out have {GENERATED_PASSWORD_LEN} (like abcd-efgh-jkmn). Copy the whole password "
                "and paste it again with a right-click, or type it.")
    return ("The password has the right length, so check the username, and that this is the newest password "
            "(a new password makes the old one stop working). Capital letters matter.")


# -- token protection ------------------------------------------------------------------

def protect(secret: str) -> str:
    """Encrypt for this Windows user. Never falls back to plain text: raises ProtectionError instead."""
    try:
        import win32crypt

        blob = win32crypt.CryptProtectData(secret.encode(), "Jarvis", None, None, None, 0)
    except Exception as exc:  # not Windows, or pywin32 missing
        log.warning("Windows data protection is unavailable (%s); the secret was not stored", type(exc).__name__)
        raise ProtectionError("Windows data protection isn't available") from exc
    return "dpapi:" + base64.b64encode(blob).decode()


def unprotect(stored: str) -> str:
    kind, _, data = stored.partition(":")
    if kind == "plain":
        return data
    if kind == "dpapi":
        try:
            import win32crypt

            return win32crypt.CryptUnprotectData(base64.b64decode(data), None, None, None, 0)[1].decode()
        except Exception:  # copied from another PC or another Windows user
            return ""
    return ""


# -- client ----------------------------------------------------------------------------

class LicenseClient:
    def __init__(self, server_url: str, state_file: Path, timeout_s: float = 20):
        self.server_url = server_url.rstrip("/")
        self.state_file = state_file
        self.timeout_s = timeout_s
        self.state: dict[str, Any] = self._load()
        if not self.state.get("device_id"):
            self.state["device_id"] = uuid.uuid4().hex
            self._save()

    # state ---------------------------------------------------------------------------

    def _load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save(self) -> bool:
        """False (with a warning) when the file stays locked, so a check-in never fails over a save."""
        for attempt in range(3):
            tmp = ""
            try:
                self.state_file.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=self.state_file.parent, prefix=".license-", suffix=".tmp")
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(self.state, handle, indent=2)
                os.replace(tmp, self.state_file)
                return True
            except OSError as exc:
                if tmp:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                if attempt == 2:
                    log.warning("Couldn't save the license state: %s", exc)
                else:
                    time.sleep(0.1 * (attempt + 1))   # a virus scanner or a second Jarvis holds the file for a moment
        return False

    @property
    def token(self) -> str:
        # A sign-in made against another server doesn't count.
        if self.state.get("server") != self.server_url:
            return ""
        return unprotect(self.state.get("token", ""))

    @property
    def username(self) -> str:
        return self.state.get("username", "")

    def _checkin(self) -> tuple[float, float] | None:
        """(last successful check-in, latest time seen), from the DPAPI blob only. A hand-edited file has no
        valid blob, so it earns no offline grace."""
        blob = self.state.get("checkin")
        if not isinstance(blob, str) or not blob.startswith("dpapi:"):
            return None
        try:
            data = json.loads(unprotect(blob) or "null")
        except ValueError:
            return None
        if (not isinstance(data, dict) or data.get("dev") != self.state.get("device_id")
                or data.get("srv") != self.server_url):
            return None
        when, seen = data.get("t"), data.get("seen")
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (when, seen)):
            return None
        return float(when), float(seen)

    def _stamp(self, when: float) -> None:
        """Record a successful check-in at `when`, and that time has reached at least now."""
        previous = self._checkin()
        seen = max(when, time.time(), previous[1] if previous else 0.0)
        try:
            self.state["checkin"] = protect(json.dumps(
                {"t": when, "seen": seen, "dev": self.state.get("device_id"), "srv": self.server_url}))
        except ProtectionError:
            self.state.pop("checkin", None)
        self.state.pop("last_ok", None)     # the old unprotected field is never trusted
        self._save()

    @property
    def last_ok(self) -> float:
        checkin = self._checkin()
        return checkin[0] if checkin else 0.0

    def within_grace(self, hours: float) -> bool:
        checkin = self._checkin()
        if checkin is None:
            return False
        when, seen = checkin
        now = time.time()
        if when > now + CLOCK_SKEW_S or seen > now + CLOCK_SKEW_S:
            return False                    # the clock was set back
        if now - when > hours * 3600:
            return False
        if now - seen >= CLOCK_SKEW_S:
            self._stamp(when)               # remember that time has moved on, so a later rollback shows
        return True

    def _forget_token(self) -> None:
        for key in ("token", "last_ok", "checkin"):
            self.state.pop(key, None)
        self._save()

    # requests ------------------------------------------------------------------------

    def _post(self, path: str, body: dict[str, Any], token: str = "",
              timeout_s: float | None = None) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "User-Agent": f"Jarvis/{APP_VERSION}"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(self.server_url + path, data=json.dumps(body).encode(),
                                         headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout_s or self.timeout_s) as response:
                data = json.loads(response.read() or b"{}")
            if not isinstance(data, dict):
                raise ValueError("the reply isn't a JSON object")
            return data
        except urllib.error.HTTPError as exc:
            if exc.code >= 500:
                raise Unreachable(f"the license server failed (HTTP {exc.code})") from exc
            try:
                data = json.loads(exc.read() or b"{}")
            except ValueError:
                data = None
            error = data.get("error") if isinstance(data, dict) else None
            if not isinstance(error, str) or not error:
                # A proxy, CDN or sign-in page in the way, not the license server saying no.
                raise Unreachable(f"something other than the license server answered (HTTP {exc.code})") from exc
            raise LicenseError(error, str(data.get("message", ""))) from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise Unreachable(f"can't reach the license server ({getattr(exc, 'reason', exc)})") from exc

    def login(self, username: str, password: str) -> dict[str, Any]:
        data = self._post("/api/v1/login", {
            "username": username, "password": password, "device_id": self.state["device_id"],
            "device_name": platform.node()[:100], "app_version": APP_VERSION})
        try:
            stored = protect(data["token"])
        except ProtectionError as exc:
            try:
                self._post("/api/v1/logout", {}, data["token"], timeout_s=5)   # don't leave a session nobody holds
            except (Unreachable, LicenseError):
                pass
            raise LicenseError("protection_unavailable") from exc
        self.state.update({"server": self.server_url, "username": data.get("username", username),
                           "token": stored, "check_interval_s": data.get("check_interval_s")})
        self._stamp(time.time())
        return data

    def check(self, timeout_s: float | None = None) -> dict[str, Any]:
        token = self.token
        if not token:
            raise LicenseError("invalid_token", "This device isn't signed in.")
        try:
            data = self._post("/api/v1/check", {"app_version": APP_VERSION}, token, timeout_s)
        except LicenseError as exc:
            if exc.code in SIGN_IN_AGAIN:
                self._forget_token()
            raise
        if data.get("check_interval_s"):
            self.state["check_interval_s"] = data["check_interval_s"]
        self._stamp(time.time())
        return data

    def logout(self) -> None:
        token = self.token
        try:
            if token:
                self._post("/api/v1/logout", {}, token)
        finally:
            self._forget_token()


def client_for(settings: Settings) -> LicenseClient:
    lic = settings.license
    return LicenseClient(lic.server_url, settings.data_dir / "jarvis_secrets" / "license.json", lic.timeout_s)


# -- watching while Jarvis runs --------------------------------------------------------

class LicenseGuard:
    """Checks in every few minutes; calls `on_lost(message)` once if access is withdrawn
    or the server has been unreachable for longer than the grace period."""

    def __init__(self, client: LicenseClient, lic: LicenseSettings):
        self.client = client
        self.lic = lic
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # Set when the check at start-up couldn't reach the server (a free server may have been
        # asleep; that request wakes it): check again after this long instead of a full interval.
        self.first_wait_s: float | None = None

    def interval_s(self) -> float:
        server = self.client.state.get("check_interval_s")
        value = float(server) if isinstance(server, (int, float)) else self.lic.check_interval_s
        return min(max(value, 60.0), 3600.0)

    def check_once(self) -> str | None:
        """None while access is fine, else the message to stop with."""
        try:
            self.client.check()
            return None
        except LicenseError as exc:
            if exc.code == "too_many_attempts":
                return None
            return str(exc)
        except Unreachable as exc:
            log.warning("License check failed: %s", exc)
            if self.client.within_grace(self.lic.offline_grace_hours):
                return None
            return (f"Jarvis couldn't reach the license server for over {self.lic.offline_grace_hours:g} hours "
                    "and has stopped. Check the internet connection and start it again.")

    def start(self, on_lost: Callable[[str], None]) -> None:
        def loop() -> None:
            wait = self.first_wait_s or self.interval_s()
            while not self._stop.wait(wait):
                wait = self.interval_s()
                try:
                    message = self.check_once()
                except Exception:
                    log.exception("License re-check failed; trying again at the next interval")
                    continue
                if message:
                    log.warning("License withdrawn: %s", message)
                    on_lost(message)
                    return

        self._thread = threading.Thread(target=loop, name="license", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


def start_license(settings: Settings, interactive: bool = True,
                  ask: Callable[[str], str] = input,
                  ask_secret: Callable[[str], str] = ask_secret) -> LicenseGuard | None:
    """Make sure this device may run Jarvis. Returns a guard to keep watching (None when
    licensing is off); raises AccessDenied with what to tell the user otherwise."""
    lic = settings.license
    if not lic.enabled:
        return None
    if not lic.server_url:
        raise AccessDenied("license.enabled is on but license.server_url is empty in settings.yaml.")
    client = client_for(settings)
    guard = LicenseGuard(client, lic)
    if client.token:
        # Within the offline grace period a slow (asleep) server shouldn't hold up start-up:
        # ask briefly, and let the guard check again shortly if it didn't answer.
        quick = client.within_grace(lic.offline_grace_hours)
        try:
            client.check(timeout_s=min(lic.timeout_s, QUICK_CHECK_S) if quick else None)
            print(f"Signed in as {client.username}.")
            return guard
        except Unreachable as exc:
            if client.within_grace(lic.offline_grace_hours):
                print(f"Signed in as {client.username} (license server unreachable; working offline for now).")
                guard.first_wait_s = RETRY_AFTER_SLOW_START_S
                return guard
            raise AccessDenied(f"Jarvis {exc} and hasn't checked in for over {lic.offline_grace_hours:g} hours. "
                               "Connect to the internet and try again.") from exc
        except LicenseError as exc:
            if exc.code not in SIGN_IN_AGAIN:
                raise AccessDenied(str(exc)) from exc
            print(str(exc))
    if not interactive or not sys.stdin or not sys.stdin.isatty():
        raise AccessDenied(f"This copy of Jarvis needs you to sign in. Run: {how_to_run('--login')}")
    sign_in(client, ask, ask_secret)
    return guard


def sign_in(client: LicenseClient, ask: Callable[[str], str] = input,
            ask_secret: Callable[[str], str] = ask_secret) -> None:
    print("Sign in with the username and password your administrator gave you.")
    for attempt in range(3):
        try:
            username = clean_secret(ask("Username: "))
            password = clean_secret(ask_secret("Password: "))
        except (EOFError, KeyboardInterrupt):
            raise AccessDenied("Sign-in cancelled.") from None
        if not username or not password:
            print("Jarvis received " + ("no username." if not username else "no password. Paste it with a "
                                        "right-click, or type it."))
            continue
        print("Contacting the license server (up to a minute if it was asleep)...")
        try:
            client.login(username, password)
            print(f"Signed in as {client.username}. This device stays signed in.")
            return
        except Unreachable as exc:
            raise AccessDenied(f"Jarvis {exc}. Connect to the internet and try again.") from exc
        except LicenseError as exc:
            if exc.code != "invalid_credentials":
                raise AccessDenied(str(exc)) from exc
            print(str(exc))
            print(wrong_credentials_hint(password))
    raise AccessDenied("Sign-in failed.")


# -- command-line entry points ---------------------------------------------------------

def run_login(settings: Settings) -> int:
    if not settings.license.server_url:
        print("No license server is set (license.server_url in settings.yaml).")
        return 1
    client = client_for(settings)
    if client.token:
        try:
            client.logout()
        except (Unreachable, LicenseError):
            pass
    try:
        sign_in(client)
    except AccessDenied as exc:
        print(exc)
        return 1
    return 0


def run_logout(settings: Settings) -> int:
    client = client_for(settings)
    try:
        client.logout()
        print("Signed out on this device.")
    except (Unreachable, LicenseError) as exc:
        print(f"Signed out on this device (the server wasn't told: {exc}).")
    return 0


def describe(settings: Settings) -> tuple[bool | None, str]:
    """For --check: (ok, detail)."""
    lic = settings.license
    if not lic.enabled:
        return None, "off (license.enabled: false)"
    client = client_for(settings)
    if not client.token:
        return False, f"not signed in - run `{how_to_run('--login')}` ({lic.server_url})"
    try:
        data = client.check()
        expiry = f", expires {data['expires_at'][:10]}" if data.get("expires_at") else ""
        return True, f"signed in as {client.username}{expiry} ({lic.server_url})"
    except Unreachable as exc:
        return client.within_grace(lic.offline_grace_hours), f"{exc}; signed in as {client.username}"
    except LicenseError as exc:
        return False, str(exc)
