"""data/settings.local.yaml: personal values layered over the shared settings.yaml."""
import app.config.settings as config


def _load(tmp_path, monkeypatch, local_text):
    base = tmp_path / "settings.yaml"
    base.write_text(config.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    local = tmp_path / "settings.local.yaml"
    if local_text is not None:
        local.write_text(local_text, encoding="utf-8")
    monkeypatch.setattr(config, "LOCAL_SETTINGS_PATH", local)
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: None)   # never read the real .env in tests
    monkeypatch.setenv("JARVIS_CONFIG", str(base))
    return config.load_settings()


def test_local_values_merge_over_the_shared_file(tmp_path, monkeypatch):
    s = _load(tmp_path, monkeypatch, "voice:\n  vocabulary: [Asha]\n  corrections: {ashaa: Asha}\n"
                                     "integrations:\n  profiles: {linkedin: https://example.com/me}\n")
    assert s.voice.vocabulary == ["Asha"]                                  # lists replace
    assert s.voice.corrections["cloud code"] == "Claude Code" and s.voice.corrections["ashaa"] == "Asha"  # merged
    assert s.integrations.profiles.linkedin == "https://example.com/me"
    assert s.agent.wake_word == "hey jarvis"                               # everything else untouched


def test_without_a_local_file_the_shared_settings_apply(tmp_path, monkeypatch):
    s = _load(tmp_path, monkeypatch, None)
    assert "Claude Code" in s.voice.vocabulary and s.integrations.profiles.linkedin == ""


def test_an_explicit_path_ignores_the_local_file(tmp_path, monkeypatch):
    _load(tmp_path, monkeypatch, "voice:\n  vocabulary: [Asha]\n")
    s = config.load_settings(config.DEFAULT_CONFIG_PATH)
    assert "Asha" not in s.voice.vocabulary
