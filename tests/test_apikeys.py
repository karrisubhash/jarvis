"""The user's own AI key: asked for on first start, checked, kept encrypted, loaded next time."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app import apikeys
from app.config.settings import Settings

ENV_NAMES = ["GROQ_API_KEY", "GEMINI_API_KEY", "CEREBRAS_API_KEY", "OPENROUTER_API_KEY"]
GROQ_KEY = "gsk_" + "a" * 48
GEMINI_KEY = "AIza" + "b" * 35


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.setenv(name, "")     # recorded, so whatever the test sets is undone afterwards
        monkeypatch.delenv(name)


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    s = Settings()
    s.llm.provider = "groq"
    monkeypatch.setattr(Settings, "data_dir", property(lambda self: tmp_path))
    return s


def answers(*values):
    it = iter(values)
    return lambda prompt="": next(it)


def accepts(*good):
    calls = []

    def check(settings, name, key):
        calls.append((name, key))
        return key in good
    check.calls = calls
    return check


def test_keys_recognised_by_prefix():
    assert apikeys.service_for(GROQ_KEY) == "groq"
    assert apikeys.service_for(GEMINI_KEY) == "gemini"
    assert apikeys.service_for("csk-123") == "cerebras"
    assert apikeys.service_for("sk-or-v1-abc") == "openrouter"
    assert apikeys.service_for("hello") is None


def test_first_key_is_checked_saved_encrypted_and_used(settings, capsys):
    check = accepts(GROQ_KEY)
    assert apikeys.ask_for_key(settings, answers("", "not a key", GROQ_KEY), check)
    assert check.calls == [("groq", GROQ_KEY)]                 # junk never reaches the service
    assert os.environ["GROQ_API_KEY"] == GROQ_KEY
    stored = (settings.data_dir / "jarvis_secrets" / "api_keys.json").read_text()
    assert GROQ_KEY not in stored or '"plain:' in stored       # DPAPI-encrypted on Windows
    assert "ending in ..." + GROQ_KEY[-4:] in capsys.readouterr().out
    assert apikeys.saved_provider(settings) == "groq"


def test_paste_leftovers_are_removed_before_the_key_is_checked(settings):
    check = accepts(GROQ_KEY)
    assert apikeys.ask_for_key(settings, answers("\x16" + GROQ_KEY + "​ "), check)
    assert check.calls == [("groq", GROQ_KEY)]


def test_rejected_key_asks_again(settings, capsys):
    other = "gsk_" + "z" * 48
    assert apikeys.ask_for_key(settings, answers(other, GROQ_KEY), accepts(GROQ_KEY))
    assert "didn't accept" in capsys.readouterr().out
    assert os.environ["GROQ_API_KEY"] == GROQ_KEY


def test_three_failures_save_nothing(settings):
    assert not apikeys.ask_for_key(settings, answers("x", "y", "z"), accepts())
    assert not (settings.data_dir / "jarvis_secrets" / "api_keys.json").exists()
    assert not apikeys.has_key(settings)


def test_cancelled_prompt(settings):
    def cancel(prompt=""):
        raise EOFError
    assert not apikeys.ask_for_key(settings, cancel, accepts())


def test_offline_key_is_kept_unchecked(settings, capsys):
    assert apikeys.ask_for_key(settings, answers(GROQ_KEY), lambda s, n, k: None)
    assert "couldn't reach Groq" in capsys.readouterr().out
    assert apikeys.has_key(settings)


def test_gemini_key_switches_service(settings):
    assert apikeys.ask_for_key(settings, answers(GEMINI_KEY), accepts(GEMINI_KEY))
    assert settings.llm.provider == "gemini" and os.environ["GEMINI_API_KEY"] == GEMINI_KEY


def test_saved_key_loads_next_start(settings, monkeypatch):
    apikeys.save(settings, "gemini", GEMINI_KEY)
    fresh = Settings()
    fresh.llm.provider = "groq"
    apikeys.load_saved(fresh)
    assert os.environ["GEMINI_API_KEY"] == GEMINI_KEY
    assert fresh.llm.provider == "gemini"                      # groq has no key, so use the saved one


def test_key_in_env_wins(settings, monkeypatch):
    apikeys.save(settings, "groq", GROQ_KEY)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_from_dotenv")
    apikeys.load_saved(settings)
    assert os.environ["GROQ_API_KEY"] == "gsk_from_dotenv"


def test_saved_key_of_other_service_does_not_override_working_setup(settings, monkeypatch):
    apikeys.save(settings, "gemini", GEMINI_KEY)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_from_dotenv")
    apikeys.load_saved(settings)
    assert settings.llm.provider == "groq"


def test_key_saved_by_another_windows_user_is_ignored(settings):
    path = settings.data_dir / "jarvis_secrets" / "api_keys.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"provider": "groq", "key": "dpapi:bm90LWEtYmxvYg=="}))
    apikeys.load_saved(settings)
    assert not apikeys.has_key(settings)


def test_claude_and_ollama_are_not_asked_about(settings):
    settings.llm.provider = "ollama"
    assert apikeys.has_key(settings)


class FakeService:
    def __init__(self, status):
        self.status = status
        self.auth = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                fake.auth.append((self.path, self.headers.get("Authorization")))
                body = b'{"data": []}'
                self.send_response(fake.status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.mark.parametrize("status, expected", [(200, True), (401, False), (400, False), (503, None)])
def test_verify_lists_models(settings, status, expected):
    service = FakeService(status)
    try:
        settings.llm.groq.base_url = service.url
        assert apikeys.verify(settings, "groq", GROQ_KEY, timeout_s=5) is expected
        assert service.auth == [("/v1/models", f"Bearer {GROQ_KEY}")]
    finally:
        service.close()


def test_verify_offline(settings):
    settings.llm.groq.base_url = "http://127.0.0.1:9"
    assert apikeys.verify(settings, "groq", GROQ_KEY, timeout_s=2) is None
