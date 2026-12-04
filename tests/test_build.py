"""packaging/build.py: the settings that go into the Jarvis download."""
import importlib.util
import pathlib

import pytest
import yaml

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture
def build(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("jarvis_build", REPO / "packaging" / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "BUILD", tmp_path / "build")
    monkeypatch.setattr(module, "PRIVATE_TERMS", tmp_path / "private_terms.txt")   # never the real list
    return module


def test_the_download_keeps_the_shared_speech_fixes_but_no_profile_links(build):
    path, settings = build.dist_settings()
    assert "ChatGPT" in settings.voice.vocabulary and settings.voice.corrections["vf code"] == "VS Code"
    assert settings.license.enabled
    assert "profiles" not in yaml.safe_load(path.read_text(encoding="utf-8"))["integrations"]


def test_a_private_name_left_in_the_shared_settings_stops_the_build(build, tmp_path, monkeypatch):
    shared = yaml.safe_load((REPO / "app" / "config" / "settings.yaml").read_text(encoding="utf-8"))
    shared["voice"]["vocabulary"].append("Nogzai")
    config = tmp_path / "app" / "config" / "settings.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(yaml.safe_dump(shared), encoding="utf-8")
    monkeypatch.setattr(build, "ROOT", tmp_path)
    build.PRIVATE_TERMS.write_text("# contacts\nnogzai\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="nogzai"):
        build.dist_settings()
    assert not (tmp_path / "build").exists()                                       # nothing was written
