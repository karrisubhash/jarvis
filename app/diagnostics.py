"""`python -m app.main --check`: verify setup without spending tokens (README §75)."""

from __future__ import annotations

import os
import time

from app.config.settings import FROZEN, USER_ROOT, Settings, how_to_run
from app.llm.factory import create_provider
from app.security.killswitch import parse_hotkey
from app.tools.applications import AppResolver
from app.tools.registry import build_default_registry


def _row(ok: bool | None, label: str, detail: str) -> None:
    mark = {True: "ok ", False: "ERR", None: " - "}[ok]
    print(f"  [{mark}] {label:<22} {detail}")


def run_diagnostics(settings: Settings) -> int:
    problems = 0
    print("JARVIS diagnostics\n")

    print("Agent")
    provider = create_provider(settings.llm)
    ok, detail = provider.check()
    problems += not ok
    _row(ok, "LLM provider", f"{provider.describe()} - {detail}")
    registry = build_default_registry(settings)
    _row(True, "Tools", ", ".join(f"{t.name} [{t.risk_level.label}]" for t in registry))
    try:
        parse_hotkey(settings.security.kill_switch_hotkey)
        _row(True, "Kill switch", settings.security.kill_switch_hotkey)
    except ValueError as exc:
        problems += 1
        _row(False, "Kill switch", str(exc))
    _row(True, "Logs", str(settings.log_dir))

    print("\nAccounts")
    from app.licensing import describe as describe_license

    lic_ok, lic_detail = describe_license(settings)
    problems += lic_ok is False
    _row(lic_ok, "Jarvis license", lic_detail)
    google = settings.integrations.google
    client_file, token_file = settings.resolve_path(google.client_file), settings.resolve_path(google.token_file)
    from app.integrations.google import GoogleClient

    if not client_file.exists():
        _row(None, "Google (Gmail, YouTube)", f"not set up - run `{how_to_run('--connect google')}` for the steps")
    else:
        client = GoogleClient(client_file, token_file)
        if client.connected():
            names = {"gmail.readonly": "read mail", "gmail.send": "send mail", "gmail.compose": "drafts",
                     "youtube.readonly": "YouTube", "contacts.readonly": "contacts"}
            have = [label for key, label in names.items() if any(s.endswith(key) for s in client.session.scopes())]
            _row(True, "Google (Gmail, YouTube)", "signed in: " + (", ".join(have) or "no permissions granted"))
        else:
            _row(None, "Google (Gmail, YouTube)", f"client file found; run `{how_to_run('--connect google')}` to sign in")
    _row(True, "WhatsApp / LinkedIn / Instagram", "use your installed apps and browser (no sign-in needed)")

    print("\nApplications in the catalog")
    resolver = AppResolver(settings.tools.applications.catalog)
    for key in settings.tools.applications.catalog:
        target = resolver.resolve(key)
        if target and target.launch:
            _row(True, target.name, f"{target.source}: {target.launch}")
        else:
            _row(None, resolver.display_name(key), "not found on this computer")
    print(f"  ({len(resolver.shortcuts())} Start Menu shortcuts indexed for other apps)")

    print("\nVoice")
    try:
        from app.voice.audio import Microphone

        devices = Microphone.list_input_devices()
        if devices:
            import sounddevice

            default = sounddevice.query_devices(kind="input")["name"]
            _row(True, "Microphone", f"default: {default} ({len(devices)} input devices)")
        else:
            problems += 1
            _row(False, "Microphone", "no input devices found")
    except Exception as exc:
        problems += 1
        _row(False, "Microphone", str(exc))

    try:
        import openwakeword

        paths = [p for p in openwakeword.get_pretrained_model_paths("onnx")
                 if settings.voice.wake_word_model in os.path.basename(p)]
        present = bool(paths) and all(os.path.exists(p) for p in paths)
        _row(present, "Wake word model", f"{settings.voice.wake_word_model}"
             + ("" if present else " - will download on first voice run"))
    except ImportError:
        problems += 1
        _row(False, "Wake word model", "openwakeword not installed")

    voice = settings.voice
    whisper_dir = settings.models_dir / "whisper"
    cached = any(voice.stt_model in p.name for p in whisper_dir.glob("*")) if whisper_dir.exists() else False
    if voice.stt_engine in ("auto", "cloud"):
        from app.voice.stt import CloudSTT

        cloud = CloudSTT(model=voice.stt_cloud_model)
        if cloud.available():
            ok, detail = _check_cloud_stt(cloud)
            if voice.stt_engine == "cloud":
                problems += not ok
            _row(ok if voice.stt_engine == "cloud" else (True if ok else None), "Cloud speech-to-text", detail)
        else:
            problems += voice.stt_engine == "cloud"
            _row(False if voice.stt_engine == "cloud" else None, "Cloud speech-to-text",
                 f"no {cloud.api_key_env} in .env - using the local model only")
    if voice.stt_engine in ("auto", "local"):
        _row(cached or None, "Local speech-to-text", f"faster-whisper {voice.stt_model}"
             + ("" if cached else " - will download on first voice run"))
    from app.voice.vad import SileroVAD

    try:
        SileroVAD()
        _row(True, "Speech detection", "Silero VAD (neural)" if voice.vad == "silero" else "available, but vad: energy is set")
    except Exception as exc:
        _row(None, "Speech detection", f"Silero VAD unavailable ({exc}); using loudness")

    try:
        from app.voice.tts import SapiSpeaker

        voices = SapiSpeaker().voices()
        _row(True, "Text-to-speech", f"{len(voices)} SAPI voices: {', '.join(v.split(' - ')[0] for v in voices[:4])}")
    except Exception as exc:
        problems += 1
        _row(False, "Text-to-speech", str(exc))

    from app import apikeys

    saved = apikeys.saved_provider(settings)
    env_file = USER_ROOT / ".env"
    if saved:
        print(f"\nAPI key: your {apikeys.LABELS[saved]} key, saved on this PC (change it: {how_to_run('--set-key')})")
    elif FROZEN:
        print(f"\nAPI key: none yet - start Jarvis.exe and paste one when asked (or run {how_to_run('--set-key')})")
    else:
        print(f"\n.env file: {'found' if env_file.exists() else 'missing (copy .env.example to .env)'}")
    print(f"\n{'All checks passed.' if not problems else f'{problems} problem(s) found.'}")
    return 1 if problems else 0


def input_volume() -> tuple[int, bool] | None:
    """Windows' input volume (percent) and mute state for the default microphone, or None.
    Read-only: this never changes the setting."""
    try:
        from ctypes import POINTER, cast

        import comtypes
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

        import gc

        comtypes.CoInitialize()
        try:
            device = AudioUtilities.GetMicrophone()
            endpoint = cast(device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None),
                            POINTER(IAudioEndpointVolume))
            result = round(endpoint.GetMasterVolumeLevelScalar() * 100), bool(endpoint.GetMute())
            del endpoint, device
            gc.collect()  # release the COM objects while COM is still initialised
            return result
        finally:
            comtypes.CoUninitialize()
    except Exception:
        return None


def _beep() -> None:
    try:
        import winsound

        winsound.Beep(880, 120)
    except Exception:
        pass


def _check_cloud_stt(cloud) -> tuple[bool, str]:
    """Key and model check by listing models (spends no audio quota)."""
    import json
    import urllib.error
    import urllib.request

    request = urllib.request.Request(
        f"{cloud.base_url}/models",
        headers={"Authorization": f"Bearer {os.environ.get(cloud.api_key_env, '')}", "User-Agent": "jarvis-agent",
                 "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as resp:
            ids = {m.get("id") for m in json.load(resp).get("data", []) if isinstance(m, dict)}
    except urllib.error.HTTPError as exc:
        return False, f"key rejected (HTTP {exc.code})" if exc.code in (401, 403) else f"HTTP {exc.code}"
    except Exception as exc:
        return False, f"not reachable ({exc}); the local model will be used"
    if cloud.model not in ids:
        whispers = ", ".join(sorted(i for i in ids if i and "whisper" in i)) or "none"
        return False, f"model '{cloud.model}' isn't available to this key (speech models: {whispers})"
    return True, f"{cloud.model} on {cloud.base_url.split('//')[-1].split('/')[0]}"


def run_mic_test(settings: Settings, rounds: int = 5) -> int:
    """`--mic-test`: shows what the microphone and the recogniser actually produce, so
    misheard words can be told apart from a quiet microphone or a noisy room."""
    import numpy as np

    from app.voice.assistant import VoiceIO
    from app.voice.audio import Microphone, VoiceUnavailable
    from app.voice.stt import build_stt
    from app.voice.tts import SilentSpeaker
    from app.voice.vad import load_vad, rms

    voice = settings.voice
    try:
        mic = Microphone(voice.sample_rate, voice.input_device)
        print("Loading speech models...")
        stt = build_stt(voice, download_root=settings.models_dir / "whisper")
        vad = load_vad(voice.vad)
        mic.start()
    except VoiceUnavailable as exc:
        print(f"Can't run the test: {exc}")
        return 1
    # More time to start speaking than in normal use, and a beep to say "now", for people who
    # can't see the screen while they talk.
    io = VoiceIO(mic, SilentSpeaker(), stt, voice.model_copy(update={"listen_timeout_s": 12.0}), vad=vad)
    level = input_volume()
    if level is not None:
        percent, muted = level
        print(f"Windows input volume for your microphone: {percent}%" + (" (MUTED)" if muted else ""))
    print(f"Speech recognition: {stt.describe()}.  Detection: {'silero' if vad else 'loudness'}.\n")
    try:
        print("Get ready - the test starts in 8 seconds (beeps count you in).")
        for left in range(8, 0, -1):
            if left <= 3:
                _beep()
            time.sleep(1.0)
        print("Stay quiet for two seconds to measure the room...")
        levels = [rms(f) for f in (mic.read(1.0) for _ in range(25)) if f is not None]
        noise = float(np.median(levels)) if levels else 0.0
        print(f"  room noise level: {noise:.0f} (16-bit scale; below ~300 is quiet, above ~1000 is noisy)\n")
        loud = []
        for n in range(1, rounds + 1):
            print(f"[{n}/{rounds}] Say something after the beep, e.g. \"Open WhatsApp and send hi to Chandu\"...")
            _beep()
            audio = io.record("listening")
            if audio is None:
                print("  heard no speech (nothing, or only a click/cough)\n")
                continue
            peak = int(np.abs(audio).max())
            loud.append(peak)
            seconds = audio.size / voice.sample_rate
            text = stt.transcribe(audio)
            print(f"  captured {seconds:.1f}s, peak level {peak} / 32767")
            print(f"  transcript: {text!r}\n" if text else "  transcript: (nothing intelligible)\n")
    except KeyboardInterrupt:
        print()
    finally:
        mic.stop()
    if not loud:
        print("No speech was captured in any round, so nothing can be concluded about your microphone. "
              "Either nothing was said after the beeps or the input is far too quiet to detect.")
    elif max(loud) < 3000:
        print("Your voice is quiet for this microphone. Raise the input volume in Windows "
              "(Settings > System > Sound > your microphone > Input volume) or move closer.")
    elif loud and max(loud) > 30000:
        print("Your voice is clipping (too loud): lower the microphone's input volume in Windows.")
    return 0
