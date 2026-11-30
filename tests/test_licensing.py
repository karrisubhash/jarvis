"""The license client against a small in-process fake of the license server."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app import licensing
from app.config.settings import LicenseSettings, Settings


class FakeServer:
    def __init__(self):
        self.users = {"anita": "pw-1234"}
        self.tokens: dict[str, str] = {}       # token -> username
        self.disabled: set[str] = set()
        self.calls: list[tuple[str, dict, str]] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                token = self.headers.get("Authorization", "")[7:]
                fake.calls.append((self.path, body, token))
                if self.path == "/api/v1/login":
                    if fake.users.get(body["username"]) != body["password"]:
                        return self.reply(401, {"error": "invalid_credentials", "message": "Wrong username or password."})
                    if body["username"] in fake.disabled:
                        return self.reply(403, {"error": "account_disabled", "message": "Disabled."})
                    new = f"tok-{len(fake.tokens)}"
                    fake.tokens[new] = body["username"]
                    return self.reply(200, {"token": new, "username": body["username"], "check_interval_s": 120})
                if self.path == "/api/v1/check":
                    user = fake.tokens.get(token)
                    if user is None:
                        return self.reply(401, {"error": "session_revoked", "message": "Signed out."})
                    if user in fake.disabled:
                        return self.reply(403, {"error": "account_disabled", "message": "Disabled."})
                    return self.reply(200, {"status": "active", "username": user, "expires_at": None})
                if self.path == "/api/v1/logout":
                    fake.tokens.pop(token, None)
                    return self.reply(200, {"ok": True})
                self.reply(404, {})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture()
def fake():
    server = FakeServer()
    yield server
    server.close()


@pytest.fixture()
def settings(fake, tmp_path, monkeypatch):
    s = Settings(license=LicenseSettings(enabled=True, server_url=fake.url, timeout_s=5, offline_grace_hours=1))
    monkeypatch.setattr(Settings, "data_dir", property(lambda self: tmp_path))
    return s


def answers(*values):
    it = iter(values)
    return lambda prompt="": next(it)


def test_off_by_default():
    assert licensing.start_license(Settings()) is None


def test_first_run_signs_in_and_remembers(settings, fake, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    guard = licensing.start_license(settings, ask=answers("anita"), ask_secret=answers("pw-1234"))
    assert guard is not None
    state = json.loads((settings.data_dir / "jarvis_secrets" / "license.json").read_text())
    assert "tok-0" not in json.dumps(state) or state["token"].startswith("plain:")   # encrypted on Windows
    assert fake.calls[0][1]["device_id"] == state["device_id"]
    # Second start: no prompt, just a check-in with the saved token.
    guard = licensing.start_license(settings, ask=answers(), ask_secret=answers())
    assert fake.calls[-1][0] == "/api/v1/check" and fake.calls[-1][2] == "tok-0"
    assert guard.interval_s() == 120


def test_wrong_password_three_times(settings, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    with pytest.raises(licensing.AccessDenied, match="Sign-in failed"):
        licensing.start_license(settings, ask=answers("anita", "anita", "anita"),
                                ask_secret=answers("x", "y", "z"))


@pytest.mark.parametrize("pasted", [
    "pw-1234 ",             # a trailing space from selecting the text
    "  pw-1234",            # a leading one
    "pw-1234\x16",          # a Ctrl+V the hidden prompt recorded as a key
    "\x16pw-1234",
    "pw-1234​",        # zero-width space, common when copying from a web page
    "pw-1234 ",        # non-breaking space
    "pw-1234\r\n",
])
def test_paste_leftovers_do_not_break_sign_in(settings, fake, monkeypatch, pasted):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    guard = licensing.start_license(settings, ask=answers(" anita​"), ask_secret=answers(pasted))
    assert guard is not None
    login = fake.calls[0][1]
    assert login["username"] == "anita" and login["password"] == "pw-1234"


def test_clean_secret_keeps_what_belongs():
    assert licensing.clean_secret("abcd-efgh-jkmn") == "abcd-efgh-jkmn"
    assert licensing.clean_secret("gsk_AbC.9-x_y") == "gsk_AbC.9-x_y"
    assert licensing.clean_secret("pässwörd") == "pässwörd"          # accents are not invisible characters
    assert licensing.clean_secret("\x16​ ") == ""


def test_wrong_password_hint_tells_a_bad_paste_from_a_wrong_name(settings, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    # Too short: probably half a paste, so say how many characters were read.
    with pytest.raises(licensing.AccessDenied):
        licensing.start_license(settings, ask=answers("anita", "anita", "anita"),
                                ask_secret=answers("abcd", "abcd", "abcd"))
    out = capsys.readouterr().out
    assert "Wrong username or password." in out and "read 4 characters" in out and "abcd-efgh-jkmn" in out
    # The right length: the password is probably fine, so point at the username and a newer password.
    with pytest.raises(licensing.AccessDenied):
        licensing.start_license(settings, ask=answers("anita", "anita", "anita"),
                                ask_secret=answers(*["abcd-efgh-jkmn"] * 3))
    out = capsys.readouterr().out
    assert "right length" in out and "newest password" in out and "read 14" not in out
    # The password is never echoed back.
    assert "abcd-efgh-jkmn" not in out.replace("like abcd-efgh-jkmn", "")


def test_empty_paste_is_said_not_swallowed(settings, fake, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    guard = licensing.start_license(settings, ask=answers("anita", "anita"),
                                    ask_secret=answers("\x16", "pw-1234"))
    assert guard is not None
    assert "no password" in capsys.readouterr().out


def test_non_interactive_needs_login(settings, monkeypatch):
    with pytest.raises(licensing.AccessDenied, match="--login"):
        licensing.start_license(settings, interactive=False)


def test_disabled_account_refused_at_start(settings, fake):
    client = licensing.client_for(settings)
    client.login("anita", "pw-1234")
    fake.disabled.add("anita")
    with pytest.raises(licensing.AccessDenied, match="Disabled"):
        licensing.start_license(settings, interactive=False)
    assert licensing.client_for(settings).token     # kept: re-enabling the account makes it work again


def test_signed_out_device_forgets_token(settings, fake):
    client = licensing.client_for(settings)
    client.login("anita", "pw-1234")
    fake.tokens.clear()
    with pytest.raises(licensing.AccessDenied, match="--login"):
        licensing.start_license(settings, interactive=False)
    assert licensing.client_for(settings).token == ""


def test_guard_stops_jarvis_when_disabled(settings, fake):
    client = licensing.client_for(settings)
    client.login("anita", "pw-1234")
    guard = licensing.LicenseGuard(client, settings.license)
    assert guard.check_once() is None
    fake.disabled.add("anita")
    assert "Disabled" in guard.check_once()


def test_offline_grace(settings, fake):
    client = licensing.client_for(settings)
    client.login("anita", "pw-1234")
    fake.close()
    guard = licensing.LicenseGuard(client, settings.license)
    assert guard.check_once() is None                       # checked in moments ago: keep working
    client._stamp(time.time() - 2 * 3600)                   # grace is 1 hour
    assert "couldn't reach" in guard.check_once()
    with pytest.raises(licensing.AccessDenied, match="hasn't checked in"):
        licensing.start_license(settings, interactive=False)


def test_slow_server_does_not_hold_up_start(settings, fake, monkeypatch):
    settings.license.timeout_s = 60
    client = licensing.client_for(settings)
    client.login("anita", "pw-1234")
    seen = []
    real_urlopen = licensing.urllib.request.urlopen

    def asleep(request, timeout=None):
        seen.append(timeout)
        if request.full_url.endswith("/api/v1/check"):
            raise TimeoutError("timed out")          # e.g. a free server still waking up
        return real_urlopen(request, timeout=timeout)

    monkeypatch.setattr(licensing.urllib.request, "urlopen", asleep)
    guard = licensing.start_license(settings, interactive=False)
    assert seen == [min(settings.license.timeout_s, licensing.QUICK_CHECK_S)]   # short wait, not timeout_s
    assert guard.first_wait_s == licensing.RETRY_AFTER_SLOW_START_S

    client._stamp(time.time() - 2 * 3600)                                       # past the grace period:
    seen.clear()
    with pytest.raises(licensing.AccessDenied, match="hasn't checked in"):
        licensing.start_license(settings, interactive=False)
    assert seen == [settings.license.timeout_s]                                 # waits the full time


def test_logout_tells_server(settings, fake):
    client = licensing.client_for(settings)
    client.login("anita", "pw-1234")
    assert licensing.run_logout(settings) == 0
    assert fake.tokens == {}
    assert licensing.client_for(settings).token == ""


def test_token_from_other_server_ignored(settings, fake):
    client = licensing.client_for(settings)
    client.login("anita", "pw-1234")
    other = licensing.LicenseClient("https://elsewhere.example", client.state_file)
    assert other.token == ""


def test_dpapi_roundtrip():
    stored = licensing.protect("secret-token")
    assert licensing.unprotect(stored) == "secret-token"
    assert licensing.unprotect("dpapi:bm90LWEtYmxvYg==") == ""
