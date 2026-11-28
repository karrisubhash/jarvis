"""Regression tests for the secrets/licensing audit findings. Fakes only: no network, no real keys, no data dir."""

from __future__ import annotations

import io
import json
import logging
import os
import sys
import threading
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import apikeys, licensing, vision
from app.agent.cancellation import CancelToken
from app.config.settings import LicenseSettings, Settings
from app.integrations.oauth import ClientConfig, OAuthError, OAuthSession, Token, TokenStore
from app.observability.log import RedactingFilter
from app.observability.redaction import REDACTED, redact_text
from app.security.risk import RiskLevel as R
from app.tools import terminal
from app.tools.base import ToolContext
from app.tools.terminal import RunCommandArgs, RunCommandTool, classify_command, scrubbed_environment

SERVER = "https://license.example"


@pytest.fixture
def no_dpapi(monkeypatch):
    monkeypatch.setitem(sys.modules, "win32crypt", None)     # `import win32crypt` now raises ImportError


def http_error(code: int, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(SERVER + "/api/v1/check", code, "x", {}, io.BytesIO(body))   # type: ignore[arg-type]


def serve(monkeypatch, handler):
    """Route the license client's requests to handler(path, body) -> bytes (or raise an HTTPError)."""
    seen: list[str] = []

    def urlopen(request, timeout=None):
        path = request.full_url.removeprefix(SERVER)
        seen.append(path)
        return io.BytesIO(handler(path, json.loads(request.data or b"{}")))

    monkeypatch.setattr(licensing.urllib.request, "urlopen", urlopen)
    return seen


@pytest.fixture
def client(tmp_path):
    made = licensing.LicenseClient(SERVER, tmp_path / "license.json")
    made.state.update({"server": SERVER, "username": "anita", "token": licensing.protect("tok-1")})
    made._stamp(time.time())
    return made


# -- 1. the offline grace can't be forged ----------------------------------------------------------------

def test_a_check_in_is_remembered_and_grants_grace(client):
    assert client.within_grace(1) and client.last_ok > 0


def test_a_hand_edited_license_file_earns_no_grace(client):
    far_future = time.time() + 10 ** 9
    client.state.pop("checkin")
    client.state["last_ok"] = far_future                       # the old, unprotected field
    assert not client.within_grace(1) and client.last_ok == 0.0
    forged = json.dumps({"t": time.time(), "seen": time.time(), "dev": client.state["device_id"], "srv": SERVER})
    client.state["checkin"] = "plain:" + forged                # only a DPAPI blob counts
    assert not client.within_grace(1)
    client.state["checkin"] = "dpapi:bm90LWEtYmxvYg=="         # not made by this Windows user
    assert not client.within_grace(1)


def test_a_check_in_for_another_device_or_server_does_not_count(client):
    blob = client.state["checkin"]
    other = licensing.LicenseClient(SERVER, client.state_file.with_name("other.json"))
    other.state["checkin"] = blob
    assert not other.within_grace(1)                           # different device id
    client.server_url = "https://elsewhere.example"
    assert not client.within_grace(1)


def test_a_check_in_from_the_future_is_rejected(client):
    client._stamp(time.time() + 7200)
    assert not client.within_grace(1)


def test_setting_the_clock_back_loses_the_grace(client, monkeypatch):
    now = time.time()
    assert client.within_grace(1)
    later = now + 1800
    monkeypatch.setattr(licensing, "time", SimpleNamespace(time=lambda: later, sleep=lambda s: None))
    assert client.within_grace(1)                              # time moved on: remembered
    rolled_back = now + 1000
    monkeypatch.setattr(licensing, "time", SimpleNamespace(time=lambda: rolled_back, sleep=lambda s: None))
    assert not client.within_grace(1)


def test_the_old_format_is_not_trusted_but_a_reachable_server_restores_it(client, monkeypatch):
    client.state.pop("checkin")
    client.state["last_ok"] = time.time()
    assert not client.within_grace(1)
    serve(monkeypatch, lambda path, body: b'{"status": "active"}')
    client.check()
    assert client.within_grace(1) and "last_ok" not in client.state


def test_logging_out_forgets_the_check_in(client, monkeypatch):
    serve(monkeypatch, lambda path, body: b"{}")
    client.logout()
    assert "checkin" not in client.state and not client.within_grace(1)


# -- 2. the re-check thread and the state file survive trouble -------------------------------------------

def test_the_recheck_thread_survives_an_unexpected_error():
    class Flaky:
        state: dict = {}
        calls = 0

        def check(self, timeout_s=None):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise PermissionError("license.json is locked")
            raise licensing.LicenseError("account_disabled", "Disabled.")

        def within_grace(self, hours):
            return True

    guard = licensing.LicenseGuard(Flaky(), LicenseSettings(enabled=True, server_url=SERVER))
    guard.first_wait_s = 0.01
    guard.interval_s = lambda: 0.01
    lost, done = [], threading.Event()
    guard.start(lambda message: (lost.append(message), done.set()))
    assert done.wait(5), "the thread died on the first error"
    guard.stop()
    assert lost == ["Disabled."] and Flaky.calls == 2


def test_a_locked_state_file_never_fails_a_check_in(client, tmp_path, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)
    attempts = []

    def locked(src, dst):
        attempts.append(src)
        raise PermissionError("held by a virus scanner")

    monkeypatch.setattr(os, "replace", locked)
    assert client._save() is False and len(attempts) == 3
    serve(monkeypatch, lambda path, body: b'{"status": "active"}')
    assert client.check() == {"status": "active"}              # no exception out of the check
    assert sorted(p.name for p in tmp_path.iterdir()) == ["license.json"]       # no temp files left behind


def test_a_save_that_fails_once_is_retried(client, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)
    real, calls = os.replace, []

    def flaky(src, dst):
        calls.append(1)
        if len(calls) == 1:
            raise PermissionError("busy")
        real(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    assert client._save() is True and len(calls) == 2


# -- 4. a proxy's error page is not the server withdrawing access -----------------------------------------

@pytest.mark.parametrize("code, body", [
    (403, b"<html><body>Forbidden by proxy</body></html>"), (429, b"Too Many Requests"),
    (407, b""), (404, b"{}"), (403, b'{"message": "no error field"}'), (403, b"[1, 2]"),
])
def test_an_error_that_is_not_the_servers_own_counts_as_unreachable(client, monkeypatch, code, body):
    def refuse(path, payload):
        raise http_error(code, body)

    serve(monkeypatch, refuse)
    with pytest.raises(licensing.Unreachable):
        client.check()
    guard = licensing.LicenseGuard(client, LicenseSettings(enabled=True, server_url=SERVER, offline_grace_hours=1))
    assert guard.check_once() is None                          # offline grace, not a stop


def test_the_servers_own_json_error_still_withdraws_access(client, monkeypatch):
    def refuse(path, payload):
        raise http_error(403, b'{"error": "account_disabled", "message": "Disabled."}')

    serve(monkeypatch, refuse)
    with pytest.raises(licensing.LicenseError) as info:
        client.check()
    assert info.value.code == "account_disabled"


def test_a_reply_that_is_not_a_json_object_is_unreachable_not_a_crash(client, monkeypatch):
    serve(monkeypatch, lambda path, body: b"[1, 2, 3]")
    with pytest.raises(licensing.Unreachable):
        client.check()


# -- 6. nothing secret is ever stored as plain text ---------------------------------------------------------

def test_protect_never_falls_back_to_plain_text(no_dpapi, caplog):
    with caplog.at_level(logging.WARNING, logger="jarvis.license"), pytest.raises(licensing.ProtectionError):
        licensing.protect("super-secret-value")
    assert "super-secret-value" not in caplog.text and "unavailable" in caplog.text
    assert licensing.unprotect("plain:legacy-value") == "legacy-value"      # old files stay readable


def test_a_sign_in_that_cannot_be_encrypted_is_refused_and_the_session_closed(tmp_path, monkeypatch, no_dpapi):
    made = licensing.LicenseClient(SERVER, tmp_path / "license.json")
    seen = serve(monkeypatch, lambda path, body: b'{"token": "tok-9", "username": "anita"}' if path.endswith("login")
                 else b"{}")
    with pytest.raises(licensing.LicenseError) as info:
        made.login("anita", "pw")
    assert info.value.code == "protection_unavailable" and "tok-9" not in json.dumps(made.state)
    assert not made.token and seen == ["/api/v1/login", "/api/v1/logout"]


def test_the_api_key_is_not_stored_when_windows_cannot_encrypt_it(tmp_path, monkeypatch, no_dpapi, capsys):
    monkeypatch.setattr(Settings, "data_dir", property(lambda self: tmp_path))
    monkeypatch.setenv("GROQ_API_KEY", "placeholder")
    settings = Settings()
    key = "gsk_" + "k" * 48
    assert apikeys.ask_for_key(settings, lambda prompt="": key, lambda s, n, k: True)
    assert not (tmp_path / "jarvis_secrets" / "api_keys.json").exists()
    assert os.environ["GROQ_API_KEY"] == key                   # still usable for this run
    assert "NOT saved" in capsys.readouterr().out
    with pytest.raises(licensing.ProtectionError):
        apikeys.save(settings, "groq", key)


GOOGLE_TOKEN = Token("ya29.access-SECRET-value", "1//refresh-SECRET-value", 5000.0, ["gmail.readonly"])


def test_the_google_token_file_is_encrypted_and_round_trips(tmp_path):
    store = TokenStore(tmp_path / "google_token.json")
    store.save(GOOGLE_TOKEN)
    raw = (tmp_path / "google_token.json").read_text()
    assert "SECRET" not in raw and "refresh_token" not in raw and "dpapi:" in raw
    loaded = store.load()
    assert (loaded.access_token, loaded.refresh_token, loaded.scopes) == (
        GOOGLE_TOKEN.access_token, GOOGLE_TOKEN.refresh_token, ["gmail.readonly"])


def test_an_old_plain_google_token_file_is_encrypted_on_first_read(tmp_path):
    path = tmp_path / "google_token.json"
    path.write_text(json.dumps(GOOGLE_TOKEN.to_json()))
    store = TokenStore(path)
    assert store.load().refresh_token == GOOGLE_TOKEN.refresh_token
    assert "SECRET" not in path.read_text()                    # rewritten encrypted
    assert store.load().refresh_token == GOOGLE_TOKEN.refresh_token
    assert [p.name for p in tmp_path.iterdir()] == ["google_token.json"]


def test_a_google_token_file_from_another_windows_user_is_ignored(tmp_path):
    path = tmp_path / "google_token.json"
    path.write_text(json.dumps({"v": 2, "protected": "dpapi:bm90LWEtYmxvYg=="}))
    assert TokenStore(path).load() is None


def test_without_windows_protection_the_google_token_is_not_written(tmp_path, no_dpapi):
    path = tmp_path / "google_token.json"
    with pytest.raises(OAuthError) as info:
        TokenStore(path).save(GOOGLE_TOKEN)
    assert info.value.kind == "config" and not path.exists()


def test_a_plain_google_token_file_is_still_read_when_it_cannot_be_encrypted(tmp_path, no_dpapi):
    path = tmp_path / "google_token.json"
    path.write_text(json.dumps(GOOGLE_TOKEN.to_json()))
    assert TokenStore(path).load().refresh_token == GOOGLE_TOKEN.refresh_token


def test_a_refresh_that_cannot_be_saved_still_works_for_this_run(tmp_path, monkeypatch):
    store = TokenStore(tmp_path / "google_token.json")
    store.save(Token("old", "refresh-SECRET", 1030.0, ["s"]))
    before = (tmp_path / "google_token.json").read_text()
    reply = json.dumps({"access_token": "fresh", "expires_in": 3600}).encode()
    session = OAuthSession(ClientConfig("cid"), store, lambda request, timeout=None: io.BytesIO(reply),
                           clock=lambda: 1000.0)
    assert session.connected()
    monkeypatch.setitem(sys.modules, "win32crypt", None)
    assert session.access_token() == "fresh"
    assert (tmp_path / "google_token.json").read_text() == before       # nothing plain was written


# -- 7. redaction -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("secret", [
    "csk-" + "a1b2c3d4e5" * 4, "ya29." + "A1b2C3d4" * 5, "1//0" + "gAbCdEfGhI" * 3,
])
def test_more_token_formats_are_redacted(secret):
    assert redact_text(f"failed with {secret} in the request") == f"failed with {REDACTED} in the request"


@pytest.mark.parametrize("text, kept", [
    ("refresh_token=abc123def456", "refresh_token="), ("access_token: abc123def456", "access_token: "),
    ("id_token=abc.def.ghi", "id_token="), ("client_secret=abc123", "client_secret="),
    ("OPENAI_API_KEY=abc123", "OPENAI_API_KEY="), ("password=hunter2", "password="),
])
def test_secret_values_in_longer_names_are_redacted(text, kept):
    assert redact_text(text) == kept + REDACTED


def test_json_text_is_redacted():
    out = redact_text('{"password": "hunter2", "user": "bob", "refresh_token":"1//abc", "api_key" : "k-1"}')
    assert "hunter2" not in out and "1//abc" not in out and "k-1" not in out and '"user": "bob"' in out


@pytest.mark.parametrize("header", [
    "Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123", "Authorization: Basic dXNlcjpwYXNzd29yZA==",
    "authorization=Bearer abcdefghijklmnopqrstuvwxyz0123",
])
def test_authorization_headers_are_redacted(header):
    out = redact_text(header)
    assert "abcdefghijkl" not in out and "dXNlcjpw" not in out and out.lower().startswith("authorization")


@pytest.mark.parametrize("prose", [
    "Opening VS Code and the author's notes", "max_tokens=500 and tokens used: 5", "the secret santa list is long",
    "set the volume to 40", "I need authorization from my manager", "the password manager is open",
])
def test_normal_prose_is_not_changed(prose):
    assert redact_text(prose) == prose


def test_tracebacks_in_the_log_are_redacted():
    streams, handlers = [io.StringIO(), io.StringIO()], []
    for stream in streams:
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler.addFilter(RedactingFilter())
        handlers.append(handler)
    logger = logging.getLogger("jarvis.test_fixes_secrets")
    logger.handlers, logger.propagate, logger.level = handlers, False, logging.DEBUG
    try:
        raise RuntimeError("call failed: key gsk_" + "a1" * 13 + " and Authorization: Bearer " + "x" * 30)
    except RuntimeError:
        logger.exception("the request failed")
    logger.handlers = []
    for stream in streams:
        text = stream.getvalue()
        assert "the request failed" in text and "RuntimeError" in text
        assert "gsk_a1a1" not in text and "xxxxxxxxxx" not in text


# -- 8. commands don't inherit Jarvis's keys, and can't list them ------------------------------------------------

def test_secret_looking_variables_are_dropped_from_a_commands_environment():
    env = {"GROQ_API_KEY": "s", "Path": "C:\\x", "MY_TOKEN": "t", "DB_PASSWORD": "x", "CREDENTIALS_FILE": "c",
           "RAPIDAPI_HOST": "h", "USERNAME": "anita", "ANTHROPIC_API_KEY": "k", "SystemRoot": "C:\\Windows",
           "client_secret": "z"}
    assert scrubbed_environment(env) == {"Path": "C:\\x", "USERNAME": "anita", "SystemRoot": "C:\\Windows"}


def test_run_command_starts_powershell_with_a_scrubbed_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_do_not_leak")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_do_not_leak")
    monkeypatch.setenv("JARVIS_TEST_VISIBLE", "yes")
    launched = {}

    class FakeProc:
        pid, returncode = 1, 0

        def __init__(self, argv, **kwargs):
            launched["env"] = kwargs.get("env")
            self.stdout = io.BytesIO(b"done\n")

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(terminal.subprocess, "Popen", FakeProc)
    tool = RunCommandTool(home=tmp_path, powershell="powershell.exe")
    result = tool._run_hidden(RunCommandArgs(command="whoami"), tmp_path, ToolContext(CancelToken(), 5))
    assert result.ok
    env = launched["env"]
    assert env is not None and "GROQ_API_KEY" not in env and "GEMINI_API_KEY" not in env
    assert env["JARVIS_TEST_VISIBLE"] == "yes"                 # ordinary variables still reach the command


@pytest.mark.parametrize("command", [
    "cmd /c set", "cmd.exe /k set | findstr API", 'cmd /c "set"', "cmd /c set GR", "set", "set | findstr KEY", "set GR",
    "printenv", "env", "Get-ChildItem Env:", "gci env:\\", "ls Env:", "dir env:", "Get-Item env:Path",
    "[Environment]::GetEnvironmentVariable('GROQ_API_KEY')", "[System.Environment]::GetEnvironmentVariables()",
    "[Environment]::GetEnvironmentVariables('User')", "Get-CimInstance Win32_Environment",
    "wmic environment list", "Get-WmiObject Win32_Environment | Select Name, VariableValue",
])
def test_listing_the_environment_is_blocked(command):
    assert classify_command(command) is R.RESTRICTED


@pytest.mark.parametrize("command, risk", [
    ("echo $env:USERNAME", R.READ_ONLY), ("Get-ChildItem environment.txt", R.READ_ONLY),
    ("Set-Location ..", R.SENSITIVE), ("cmd /c echo hi", R.SENSITIVE), ("pip show python-dotenv", R.READ_ONLY),
    ("[Environment]::SetEnvironmentVariable('X', 'y', 'User')", R.SENSITIVE), ("ls .venv", R.READ_ONLY),
])
def test_ordinary_commands_keep_their_risk(command, risk):
    assert classify_command(command) is risk


# -- vision goes through the shared client (keep-alive and the DNS fallback) ---------------------------------------

class _Reply(io.BytesIO):
    status = 200


def test_vision_posts_through_the_shared_opener(monkeypatch):
    calls = []

    def opener(request, timeout=None):
        calls.append((request.full_url, timeout))
        if "bad" in request.full_url:
            raise urllib.error.HTTPError(request.full_url, 429, "slow", {}, io.BytesIO(b"slow down"))   # type: ignore[arg-type]
        return _Reply(b"answer")

    monkeypatch.setattr(vision, "shared_opener", lambda: opener)
    assert vision._post("https://vision.invalid/v1/chat", {"Authorization": "Bearer k"}, b"{}", 7.0) == (200, b"answer")
    assert vision._post("https://vision.invalid/bad", {}, b"{}", 7.0) == (429, b"slow down")
    assert calls == [("https://vision.invalid/v1/chat", 7.0), ("https://vision.invalid/bad", 7.0)]
