"""App names people actually say that differ from what Windows calls the app (from use, 2026-11).

Reads the repo's settings.yaml directly: load_settings() would also load .env keys and the user's local
settings into the test process."""

from pathlib import Path

import yaml

from app.config.settings import AppEntry
from app.tools.applications import AppResolver

SETTINGS_YAML = Path(__file__).resolve().parents[1] / "app" / "config" / "settings.yaml"


def resolver():
    raw = yaml.safe_load(SETTINGS_YAML.read_text(encoding="utf-8"))["tools"]["applications"]["catalog"]
    catalog = {name: AppEntry.model_validate(entry) for name, entry in raw.items()}
    return AppResolver(catalog, start_menu_dirs=[], use_system_lookup=False)


def test_voice_recorder_is_windows_11s_sound_recorder():
    r = resolver()
    for said in ("voice recorder", "Voice Recorder", "recorder", "audio recorder"):
        target = r.resolve(said)
        assert target is not None and target.name == "Sound Recorder", said
        assert target.processes == ("VoiceRecorder.exe",)   # its executable, from the app's manifest
