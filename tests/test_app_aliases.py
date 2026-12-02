"""App names people actually say that differ from what Windows calls the app (from use, 2026-11)."""

from app.config.settings import load_settings
from app.tools.applications import AppResolver


def resolver():
    catalog = load_settings().tools.applications.catalog
    return AppResolver(catalog, start_menu_dirs=[], use_system_lookup=False)


def test_voice_recorder_is_windows_11s_sound_recorder():
    r = resolver()
    for said in ("voice recorder", "Voice Recorder", "recorder", "audio recorder"):
        target = r.resolve(said)
        assert target is not None and target.name == "Sound Recorder", said
        assert target.processes == ("VoiceRecorder.exe",)   # its executable, from the app's manifest
