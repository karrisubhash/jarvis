"""Speech-to-text clean-up, the cloud/hybrid engines (with a fake network) and neural endpointing."""

from __future__ import annotations

import io
import json
import urllib.error

import numpy as np
import pytest

from app.voice.audio import VoiceUnavailable
from app.voice.stt import (
    CloudSTT,
    HybridSTT,
    Segment,
    STTError,
    apply_corrections,
    build_prompt,
    collapse_repeats,
    finish_transcript,
    is_prompt_echo,
    keep_segment,
    wav_bytes,
)

AUDIO = (np.sin(np.arange(16000) / 5) * 8000).astype(np.int16)


# -- text clean-up -----------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("What's my battery level? What's my battery level?", "What's my battery level?"),
    ("Open Chrome. Open Chrome. Open Chrome.", "Open Chrome."),
    ("No, no.", "No, no."),                                    # a natural answer survives
    ("No. No. No. No.", "No."),
    ("Open Chrome. Close Notepad.", "Open Chrome. Close Notepad."),
])
def test_repeated_sentences_collapse(raw, expected):
    assert collapse_repeats(raw) == expected


def test_prompt_is_a_name_list_not_sentences():
    prompt = build_prompt(["WhatsApp", "VS Code", "whatsapp", "  Claude   Code "])
    assert prompt == "Jarvis, WhatsApp, VS Code, Claude Code."  # de-duplicated, whitespace tidied
    assert "?" not in prompt and ". " not in prompt            # nothing to quote back as a request


def test_prompt_is_bounded():
    assert len(build_prompt([f"Name{i}" * 3 for i in range(200)])) <= 610


@pytest.mark.parametrize("heard, echo", [
    ("Jarvis, WhatsApp", True),            # a run of words straight from the hint
    ("WhatsApp, VS Code", True),
    ("Open WhatsApp", False),              # a real command that merely contains a hint word
    ("WhatsApp", False),                   # a single word is a legitimate answer
])
def test_prompt_echo(heard, echo):
    assert is_prompt_echo(heard, "Jarvis, WhatsApp, VS Code, Claude Code.") is echo


def test_the_old_sentence_hint_is_not_a_command_source():
    """Regression: the hint used to contain "What's my battery level?", which Whisper then
    'heard' in background noise dozens of times."""
    from app.voice.stt import build_prompt

    assert "battery" not in build_prompt(["WhatsApp"]).lower()


@pytest.mark.parametrize("segment, kept", [
    (Segment("hello", -0.3, 0.01), True),
    (Segment("hello", -0.9, 0.8), False),          # probably not speech
    (Segment("hello", -2.0, 0.0), False),          # a wild guess
    (Segment("no no no no", -0.4, 0.0, 3.4), False),  # repetition loop
])
def test_low_confidence_segments_dropped(segment, kept):
    assert keep_segment(segment) is kept


@pytest.mark.parametrize("text", ["Thanks for watching!", "you", "Subtitles by the Amara.org community", "...",
                                  "Bye.", "Bye bye."])
def test_stock_hallucinations_dropped(text):
    assert finish_transcript([Segment(text)], "Jarvis.") == ""


def test_thank_you_is_dropped_only_when_the_recogniser_is_unsure():
    # Whisper invents "Thank you." from silence (unsure); a clearly spoken one deserves an answer.
    assert finish_transcript([Segment("Thank you.", -0.9, 0.5)], "Jarvis.") == ""
    assert finish_transcript([Segment("Thank you.", -0.2, 0.05)], "Jarvis.") == "Thank you."


@pytest.mark.parametrize("raw, fixed", [
    ("Send high message to Chandu.", "Send hi message to Chandu."),
    ("Send a high to Chandu", "Send a hi to Chandu"),
    ("tell him high", "tell him hi"),
    ("Say high to Rahul", "Say hi to Rahul"),
    ("Give me a high five", "Give me a high five"),
    ("It's high time", "It's high time"),
    ("send a high priority email", "send a high priority email"),
    ("set the brightness to high", "set the brightness to high"),
])
def test_greeting_hi_is_not_written_as_high(raw, fixed):
    from app.voice.stt import normalize_transcript

    assert normalize_transcript(raw) == fixed


@pytest.mark.parametrize("raw, fixed", [
    ("Kaal Nagesh.", "Call Nagesh."),                 # how "Call <name>" was heard in real use
    ("Kaal, Hansa.", "Call, Hansa."),
    ("Jarvis, kaal Nagesh", "Jarvis, Call Nagesh"),
    ("Woh kaal aayega", "Woh kaal aayega"),           # elsewhere in a sentence it is left alone
    ("Kaalam", "Kaalam"),                             # not a whole word
])
def test_kaal_at_the_start_is_call(raw, fixed):
    from app.voice.stt import normalize_transcript

    assert normalize_transcript(raw) == fixed


def test_corrections_are_whole_word_and_case_insensitive():
    fixes = {"cloud code": "Claude Code", "chukri": "Chandu"}
    assert apply_corrections("Open Cloud Code now", fixes) == "Open Claude Code now"
    assert apply_corrections("tell Chukri hi", fixes) == "tell Chandu hi"
    assert apply_corrections("a cloud codec", fixes) == "a cloud codec"   # not inside another word


@pytest.mark.parametrize("heard, meant", [
    ("Open Charge GPT.", "Open ChatGPT."),                                   # both heard in real use
    ("Ask chatbp.com to explain recursion.", "Ask ChatGPT.com to explain recursion."),
    ("Open VF code.", "Open VS Code."),
])
def test_the_shared_corrections_fix_what_was_misheard(heard, meant):
    """Read from settings.yaml itself (load_settings() would also load the real .env and local settings)."""
    import pathlib

    import yaml

    path = pathlib.Path(__file__).resolve().parents[1] / "app" / "config" / "settings.yaml"
    shared = yaml.safe_load(path.read_text(encoding="utf-8"))["voice"]["corrections"]
    assert apply_corrections(heard, shared) == meant


def test_finish_transcript_pipeline():
    segments = [Segment("Open Cloud Code.", -0.3), Segment("uh", -3.0), Segment(" Open Cloud Code.", -0.3)]
    assert finish_transcript(segments, "Jarvis.", {"cloud code": "Claude Code"}) == "Open Claude Code."


def test_wav_container_is_valid():
    import wave

    with wave.open(io.BytesIO(wav_bytes(AUDIO))) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (16000, 1, 2, 16000)


# -- cloud engine ------------------------------------------------------------------------------

class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def reply(payload) -> FakeResponse:
    return FakeResponse(json.dumps(payload).encode())


def http_error(code: int, message: str = "nope") -> urllib.error.HTTPError:
    body = io.BytesIO(json.dumps({"error": {"message": message}}).encode())
    return urllib.error.HTTPError("http://x", code, message, {}, body)


class Opener:
    def __init__(self, *outcomes):
        self.outcomes, self.requests = list(outcomes), []

    def __call__(self, request, timeout=None):
        self.requests.append((request, timeout))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@pytest.fixture(autouse=True)
def groq_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")


def cloud(opener, **kw) -> CloudSTT:
    return CloudSTT(opener=opener, prompt="Jarvis, WhatsApp.", **kw)


def test_cloud_request_carries_audio_model_language_and_hint():
    opener = Opener(reply({"text": " Open WhatsApp", "segments": [
        {"text": " Open WhatsApp", "avg_logprob": -0.3, "no_speech_prob": 0.0, "compression_ratio": 1.1}]}))
    assert cloud(opener).transcribe(AUDIO) == "Open WhatsApp"
    request, timeout = opener.requests[0]
    body = request.data
    assert request.get_header("Authorization") == "Bearer gsk_test"
    assert request.full_url.endswith("/audio/transcriptions") and timeout == 8.0
    for needle in (b"whisper-large-v3-turbo", b'name="language"', b"Jarvis, WhatsApp.", b"fLaC", b"verbose_json"):
        assert needle in body   # the audio goes up as FLAC (about half the size of WAV)


def test_flac_upload_is_smaller_and_wav_is_the_fallback(monkeypatch):
    from app.voice import stt

    speech = (np.sin(np.linspace(0, 400, 16000)) * 6000).astype(np.int16)
    data, extension, mime = stt.compress_audio(speech)
    assert (extension, mime) == ("flac", "audio/flac") and data[:4] == b"fLaC"
    assert len(data) < len(wav_bytes(speech))
    monkeypatch.setattr(stt, "flac_bytes", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no encoder")))
    assert stt.compress_audio(speech)[1] == "wav"


def test_a_rate_limited_main_model_falls_back_to_the_other_whisper_model():
    limited = urllib.error.HTTPError("u", 429, "limit", {}, io.BytesIO(b'{"error": {"message": "slow down"}}'))
    opener = Opener(limited, reply({"text": "Open Chrome."}))
    stt = cloud(opener, model="whisper-large-v3", fallback_model="whisper-large-v3-turbo")
    assert stt.transcribe(AUDIO) == "Open Chrome."
    assert b"whisper-large-v3-turbo" in opener.requests[1][0].data and b"whisper-large-v3\r\n" in opener.requests[0][0].data


def test_a_dropped_connection_mid_answer_is_a_recoverable_error_not_a_crash():
    import http.client

    broken = http.client.IncompleteRead(b"par", 100)
    with pytest.raises(STTError) as info:
        cloud(Opener(broken)).transcribe(AUDIO)
    assert info.value.kind == "server"


def test_hybrid_survives_any_cloud_crash_and_a_local_crash():
    class Boom:
        def available(self):
            return True

        def transcribe(self, audio):
            raise RuntimeError("bug")

    class LocalBoom:
        def transcribe(self, audio):
            raise RuntimeError("model crashed")

    stt = HybridSTT(Boom(), lambda: LocalBoom())
    stt._local_ready.wait(5)
    assert stt.transcribe(AUDIO) == ""   # never raises into the voice loop


def test_cloud_applies_the_confidence_filter():
    opener = Opener(reply({"segments": [
        {"text": "Thanks for watching!", "avg_logprob": -0.2, "no_speech_prob": 0.9},
        {"text": "garbage", "avg_logprob": -2.2, "no_speech_prob": 0.1}]}))
    assert cloud(opener).transcribe(AUDIO) == ""


def test_cloud_without_segments_uses_plain_text():
    assert cloud(Opener(reply({"text": "Close Notepad."}))).transcribe(AUDIO) == "Close Notepad."


@pytest.mark.parametrize("failure, kind", [
    (http_error(401, "bad key"), "auth"),
    (http_error(429, "slow down"), "rate_limit"),
    (http_error(503, "overloaded"), "server"),
    (http_error(400, "bad audio"), "bad_request"),
    (TimeoutError(), "timeout"),
    (urllib.error.URLError("dns failure"), "network"),
])
def test_cloud_failures_are_classified(failure, kind):
    with pytest.raises(STTError) as caught:
        cloud(Opener(failure)).transcribe(AUDIO)
    assert caught.value.kind == kind


def test_cloud_missing_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(STTError) as caught:
        cloud(Opener()).transcribe(AUDIO)
    assert caught.value.kind == "auth"


def test_empty_audio_costs_no_request():
    opener = Opener()
    assert cloud(opener).transcribe(np.zeros(0, np.int16)) == "" and not opener.requests


# -- hybrid ------------------------------------------------------------------------------------

class FakeLocal:
    def __init__(self, text="local text"):
        self.text, self.calls = text, 0

    def transcribe(self, audio):
        self.calls += 1
        return self.text


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def hybrid(opener, local=None, clock=None):
    return HybridSTT(cloud(opener), (lambda: local) if local else None, clock=clock or Clock(), preload=False)


def test_hybrid_prefers_the_cloud():
    local = FakeLocal()
    stt = hybrid(Opener(reply({"text": "from cloud"})), local)
    stt._load_local()
    assert stt.transcribe(AUDIO) == "from cloud" and local.calls == 0


def test_hybrid_falls_back_then_skips_the_cloud_while_it_cools_down():
    local, clock = FakeLocal(), Clock()
    opener = Opener(http_error(429), reply({"text": "cloud again"}))
    stt = hybrid(opener, local, clock)
    stt._load_local()
    assert stt.transcribe(AUDIO) == "local text"            # rate limited -> local
    assert stt.transcribe(AUDIO) == "local text"            # still cooling down: the cloud isn't even tried
    assert len(opener.requests) == 1
    clock.now += 61
    assert stt.transcribe(AUDIO) == "cloud again"           # cool-down over


def test_hybrid_without_a_key_is_local_only(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    local = FakeLocal()
    stt = HybridSTT(cloud(Opener()), lambda: local, preload=False)
    assert stt.cloud is None and stt.transcribe(AUDIO) == "local text"


def test_hybrid_with_nothing_configured_fails_loudly():
    with pytest.raises(VoiceUnavailable):
        HybridSTT(None, None)


def test_cloud_only_failure_returns_nothing_rather_than_crashing():
    stt = HybridSTT(cloud(Opener(urllib.error.URLError("offline"))), None, preload=False)
    assert stt.transcribe(AUDIO) == ""


# -- endpointing with the neural detector ----------------------------------------------------------

def _stream(speech, noise_rms, tail_s=18.0, seed=1):
    rng = np.random.default_rng(seed)
    n = 16000 + speech.size + int(tail_s * 16000)
    x = rng.normal(0, noise_rms, n).astype(np.float32)
    x[16000:16000 + speech.size] += speech
    x = np.clip(x, -32768, 32767).astype(np.int16)
    return [x[i:i + 1280] for i in range(0, n - 1279, 1280)]


def _voiced(seconds=2.5):
    """Speech-like audio: a harmonic stack with syllable-rate amplitude modulation."""
    t = np.arange(int(seconds * 16000)) / 16000
    carrier = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((140, 280, 420, 560, 700, 840), 1))
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * t) ** 2
    return (carrier * envelope * 5000).astype(np.int16)


@pytest.mark.parametrize("noise", [50, 300, 600])
def test_silero_ends_an_utterance_even_in_a_noisy_room(noise):
    """The loudness detector never heard the silence in steady noise and ran to the 15 s cap
    (the "15.0s of audio" recordings in the log). The neural detector must not."""
    from app.voice.vad import EndpointConfig, Endpointer, EndpointState, SileroVAD

    try:
        vad = SileroVAD()
    except VoiceUnavailable:
        pytest.skip("Silero model not installed")
    ep = Endpointer(EndpointConfig(), noise_floor=100.0, vad=vad)
    state = None
    for frame in _stream(_voiced(), noise):
        state = ep.push(frame)
        if state in (EndpointState.DONE, EndpointState.TIMEOUT):
            break
    assert state is EndpointState.DONE, f"never ended at noise {noise}"
    assert ep.audio().size / 16000 < 6.0


def test_loudness_detector_still_hangs_in_noise_which_is_why_silero_is_the_default():
    from app.voice.vad import EndpointConfig, Endpointer, EndpointState

    ep = Endpointer(EndpointConfig(), noise_floor=100.0)
    for frame in _stream(_voiced(), 600):
        if ep.push(frame) in (EndpointState.DONE, EndpointState.TIMEOUT):
            break
    assert ep.audio().size / 16000 >= 14.0  # ran to max_utterance_s


def test_trailing_silence_is_trimmed_but_the_last_word_is_kept():
    from app.voice.vad import EndpointConfig, Endpointer, EndpointState

    class Gate:
        """Speech while the frame is loud, silence otherwise."""
        def probability(self, frame):
            return 0.9 if np.abs(frame).max() > 1000 else 0.0

        def reset(self):
            pass

    ep = Endpointer(EndpointConfig(silence_ms=900), noise_floor=100, vad=Gate())
    loud = [np.full(1280, 4000, np.int16)] * 12
    quiet = [np.zeros(1280, np.int16)] * 20
    for frame in loud + quiet:
        if ep.push(frame) is EndpointState.DONE:
            break
    assert ep.state is EndpointState.DONE
    kept_s = ep.audio().size / 16000
    assert 12 * 0.08 <= kept_s <= 12 * 0.08 + 0.4   # all the speech, at most ~0.3 s of tail


def test_a_click_is_not_an_utterance():
    from app.voice.assistant import VoiceIO
    from app.voice.vad import EndpointConfig
    from types import SimpleNamespace

    class Mic:
        frame_samples, sample_rate, frame_ms = 1280, 16000, 80

        def __init__(self):
            self.frames = [np.full(1280, 5000, np.int16)] + [np.zeros(1280, np.int16)] * 40

        def read(self, timeout=1.0):
            return self.frames.pop(0) if self.frames else np.zeros(1280, np.int16)

    class Gate:
        def probability(self, frame):
            return 0.9 if np.abs(frame).max() > 1000 else 0.0

        def reset(self):
            pass

    settings = SimpleNamespace(listen_timeout_s=6, silence_ms=900, max_utterance_s=15, vad_start=0.5, vad_end=0.3)
    io = VoiceIO(Mic(), None, None, settings, vad=Gate())
    assert io.record() is None


@pytest.mark.parametrize("answer", ["Yes.", "No.", "Okay.", "OK", "Sure.", "Go ahead.", "Yeah", "Stop."])
def test_valid_confirmation_answers_are_never_dropped_as_noise(answer):
    """Answers to "Should I go ahead?" must reach the confirmer."""
    assert finish_transcript([Segment(answer, -0.3)], "Jarvis.") == answer
