"""Several AI keys in Jarvis.exe (`--add-key`): the extra services become the fallback chain, so a busy
Groq passes requests on instead of waiting. Keys are fake; nothing is sent anywhere."""

from __future__ import annotations

import json
import os

from app import apikeys
from tests.test_apikeys import GEMINI_KEY, GROQ_KEY, accepts, answers, no_keys, settings  # noqa: F401

CEREBRAS_KEY = "csk-" + "c" * 48


def stored(settings):
    return json.loads((settings.data_dir / "jarvis_secrets" / "api_keys.json").read_text())


def test_an_added_key_sits_next_to_the_main_one(settings, capsys):
    assert apikeys.ask_for_key(settings, answers(GROQ_KEY), accepts(GROQ_KEY))
    capsys.readouterr()
    assert apikeys.ask_for_key(settings, answers(CEREBRAS_KEY), accepts(CEREBRAS_KEY), add=True)
    out = capsys.readouterr().out
    assert "https://cloud.cerebras.ai" in out and "Jarvis now uses: Groq -> Cerebras" in out
    assert settings.llm.provider == "groq"                       # the main service is unchanged
    assert apikeys.saved_services(settings) == ["groq", "cerebras"]
    data = stored(settings)
    assert data["provider"] == "groq" and set(data["more"]) == {"cerebras"}
    assert CEREBRAS_KEY not in json.dumps(data) or "plain:" in json.dumps(data)   # encrypted on Windows


def test_saved_extra_keys_are_loaded_at_start(settings):
    apikeys.save(settings, "groq", GROQ_KEY)
    apikeys.save_extra(settings, "cerebras", CEREBRAS_KEY)
    apikeys.save_extra(settings, "gemini", GEMINI_KEY)
    for name in ("GROQ_API_KEY", "CEREBRAS_API_KEY", "GEMINI_API_KEY"):
        os.environ.pop(name, None)
    apikeys.load_saved(settings)
    assert os.environ["GROQ_API_KEY"] == GROQ_KEY
    assert os.environ["CEREBRAS_API_KEY"] == CEREBRAS_KEY and os.environ["GEMINI_API_KEY"] == GEMINI_KEY
    assert settings.llm.provider == "groq"


def test_the_fallback_chain_picks_them_up(settings):
    from app.llm.chain import ChainProvider
    from app.llm.factory import create_provider

    apikeys.save(settings, "groq", GROQ_KEY)
    apikeys.save_extra(settings, "cerebras", CEREBRAS_KEY)
    apikeys.load_saved(settings)
    provider = create_provider(settings.llm)
    assert isinstance(provider, ChainProvider)
    assert [p.name for p in provider.providers][:2] == ["groq", "cerebras"]


def test_changing_the_main_key_keeps_the_extra_ones(settings):
    apikeys.save(settings, "groq", GROQ_KEY)
    apikeys.save_extra(settings, "cerebras", CEREBRAS_KEY)
    apikeys.save(settings, "groq", "gsk_" + "n" * 48)            # Change API key.bat
    assert apikeys.saved_services(settings) == ["groq", "cerebras"]


def test_adding_with_no_main_key_makes_it_the_main_one(settings):
    assert apikeys.ask_for_key(settings, answers(CEREBRAS_KEY), accepts(CEREBRAS_KEY), add=True)
    assert stored(settings)["provider"] == "cerebras" and "more" not in stored(settings)
    assert settings.llm.provider == "cerebras"


def test_adding_the_main_service_again_replaces_its_key(settings):
    apikeys.save(settings, "groq", GROQ_KEY)
    apikeys.save_extra(settings, "cerebras", CEREBRAS_KEY)
    apikeys.save_extra(settings, "groq", "gsk_" + "m" * 48)
    assert apikeys.saved_services(settings) == ["groq", "cerebras"]


def test_a_file_from_before_still_works(settings):
    """api_keys.json written by v0.6 (one key, no "more") loads exactly as before."""
    apikeys.save(settings, "groq", GROQ_KEY)
    assert set(stored(settings)) == {"provider", "key"}
    os.environ.pop("GROQ_API_KEY", None)
    apikeys.load_saved(settings)
    assert os.environ["GROQ_API_KEY"] == GROQ_KEY and apikeys.saved_services(settings) == ["groq"]


def test_junk_in_the_file_is_ignored(settings):
    path = settings.data_dir / "jarvis_secrets" / "api_keys.json"
    apikeys.save(settings, "groq", GROQ_KEY)
    data = stored(settings)
    data["more"] = {"nonsense": "x", "gemini": 5, "cerebras": ""}
    path.write_text(json.dumps(data))
    assert apikeys.saved_services(settings) == ["groq"]
    apikeys.load_saved(settings)  # no crash


def test_add_key_command(settings, monkeypatch):
    from app import main

    called = []
    monkeypatch.setattr(apikeys, "run_add_key", lambda s: called.append(s) or 0)
    monkeypatch.setattr(main, "load_settings", lambda path=None: settings)
    assert main.main(["--add-key"]) == 0 and called == [settings]
