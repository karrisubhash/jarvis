"""Voice logic tests. The `voice` marked test runs the real models (TTS -> STT, wake word)."""

import wave
from pathlib import Path

import numpy as np
import pytest

from app.voice.assistant import control_command
from app.voice.vad import EndpointConfig, Endpointer, EndpointState, NoiseTracker

FRAME = 1280


def tone(amplitude: float, frames: int = 1) -> list[np.ndarray]:
    t = np.arange(FRAME) / 16000
    return [(amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.int16) for _ in range(frames)]


def quiet(frames: int = 1) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [(rng.normal(0, 40, FRAME)).astype(np.int16) for _ in range(frames)]


def feed(endpointer, frames):
    state = None
    for frame in frames:
        state = endpointer.push(frame)
    return state


def test_endpointer_captures_utterance_and_stops_on_silence():
    ep = Endpointer(EndpointConfig(silence_ms=400), noise_floor=40)
    assert feed(ep, quiet(5)) is EndpointState.WAITING
    assert feed(ep, tone(3000, 10)) is EndpointState.SPEAKING
    assert feed(ep, quiet(5)) is EndpointState.DONE
    audio = ep.audio()
    assert audio.dtype == np.int16 and audio.size >= 10 * FRAME  # includes pre-roll


def test_endpointer_times_out_without_speech():
    ep = Endpointer(EndpointConfig(listen_timeout_s=1.0), noise_floor=40)
    assert feed(ep, quiet(13)) is EndpointState.TIMEOUT


def test_short_click_is_not_speech():
    ep = Endpointer(EndpointConfig(listen_timeout_s=1.0), noise_floor=40)
    assert feed(ep, tone(5000, 1) + quiet(12)) is EndpointState.TIMEOUT


def test_max_utterance_length():
    ep = Endpointer(EndpointConfig(max_utterance_s=1.0), noise_floor=40)
    assert feed(ep, tone(3000, 20)) is EndpointState.DONE


def test_noise_tracker_ignores_speech():
    tracker = NoiseTracker(initial=100)
    for frame in quiet(50):
        tracker.update(frame)
    settled = tracker.level
    for frame in tone(5000, 10):
        tracker.update(frame)
    assert settled < 80 and tracker.level < settled * 1.1


@pytest.mark.parametrize("text, expected", [
    ("Stop.", "stop"), ("Jarvis, stop!", "stop"), ("never mind", "stop"), ("OK, stop.", "stop"),
    ("Goodbye Jarvis", "exit"), ("hey jarvis exit", "exit"), ("Shut down.", "exit"),
    ("OK Jarvis, go to sleep.", "sleep"), ("Okay Jarvis go to sleep", "sleep"), ("Go to sleep, Jarvis.", "sleep"),
    ("Jarvis, please go to sleep now.", "sleep"), ("Stop listening.", "sleep"), ("That's all.", "sleep"),
    ("stop the backend server", None), ("open VS Code", None), ("sleep the computer", None),
    ("what time should I go to sleep", None),
    ("Okay.", "ack"), ("Got it, Jarvis.", "ack"), ("Thanks!", "thanks"), ("Thank you, Jarvis.", "thanks"),
    ("Thanks, that's all.", "sleep"), ("OK stop", "stop"), ("okay open notepad", None),
])
def test_control_commands(text, expected):
    assert control_command(text) == expected


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as wav:
        assert wav.getframerate() == 16000 and wav.getnchannels() == 1 and wav.getsampwidth() == 2
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)


@pytest.mark.parametrize("raw, expected", [
    ("No. No. No. No. No. No. No. No.", "No."),
    ("Open notepad. Open notepad. Open notepad.", "Open notepad."),
    ("No, no.", "No, no."),                      # a natural answer, kept
    ("Open Chrome. Close Notepad.", "Open Chrome. Close Notepad."),
    ("", ""),
])
def test_collapse_repeats(raw, expected):
    from app.voice.stt import collapse_repeats

    assert collapse_repeats(raw) == expected


class _FakeMic:
    def read(self, timeout=1.0):
        return np.zeros(FRAME, np.int16)

    def flush(self):
        pass


class _FakeWake:
    threshold = 0.5

    def __init__(self, scores):
        self.scores = list(scores)

    def score(self, frame):
        return self.scores.pop(0)

    def reset(self):
        pass


def _assistant(scores, statuses):
    from types import SimpleNamespace

    from app.voice.assistant import VoiceAssistant

    io = SimpleNamespace(mic=_FakeMic(), noise=NoiseTracker(), status=statuses.append)
    agent = SimpleNamespace(settings=SimpleNamespace(agent=SimpleNamespace(wake_word="hey jarvis")))
    return VoiceAssistant(agent, io, _FakeWake(scores), chime=False)


def test_wake_near_miss_is_reported_then_detection_still_works():
    statuses = []
    assistant = _assistant([0.0, 0.2, 0.32, 0.1, 0.0, 0.0, 0.7], statuses)
    assert assistant._await_activation() is True
    near = [s for s in statuses if s.startswith("almost heard")]
    assert near == ['almost heard "hey jarvis" (score 0.32, needs 0.50) - try again']


def test_ordinary_sound_is_not_a_near_miss():
    statuses = []
    assistant = _assistant([0.0, 0.05, 0.12, 0.0, 0.03, 0.0, 0.9], statuses)
    assert assistant._await_activation() is True
    assert not any(s.startswith("almost heard") for s in statuses)


@pytest.mark.parametrize("text, expected", [
    ("Hey Jarvis, open Notepad.", "open Notepad."),
    ("Jarvis open WhatsApp", "open WhatsApp"),
    ("OK Jarvis: what's the time?", "what's the time?"),
    ("open Jarvis settings", "open Jarvis settings"),  # only a leading wake phrase is removed
    ("Jarvis?", ""),
    ("Jervis", ""),                                    # misheard names: answered "Yes?", not sent to the model
    ("Javis.", ""),
    ("Hey Jervis, open Notepad.", "open Notepad."),
    ("Jarvis Notepad", "Notepad"),
])
def test_strip_wake_phrase(text, expected):
    from app.voice.assistant import strip_wake_phrase

    assert strip_wake_phrase(text) == expected


# -- conversation mode -------------------------------------------------------------------

class _ScriptedIO:
    """Stands in for VoiceIO: hands out scripted transcripts and records what Jarvis says."""

    def __init__(self, heard, followup=True):
        self.heard, self.said, self.flushes, self.followup = list(heard), [], 0, followup
        self.mic = self
        self.speaker = self  # `stop()` below, as on the real speaker

    last_said = ""

    def in_followup(self):
        return self.followup and bool(self.said)  # the user answers soon after Jarvis spoke

    def listen(self, status="listening", interrupt=None, allow_continue=True):
        if not self.heard:
            raise AssertionError("Jarvis kept listening after the script ended")
        return self.heard.pop(0)

    def say(self, text):
        self.said.append(text)

    def flush(self):
        self.flushes += 1

    def stop(self):
        pass

    def start(self):
        pass

    def stop(self):
        pass


class _RecordingAgent:
    def __init__(self):
        from types import SimpleNamespace

        from app.agent.cancellation import CancelToken

        self.requests, self.cancel = [], CancelToken()
        self.settings = SimpleNamespace(agent=SimpleNamespace(wake_word="hey jarvis"))

    def handle(self, text):
        from types import SimpleNamespace

        self.requests.append(text)
        return SimpleNamespace(text=f"Done: {text}")


def _run(heard, wakes=1, conversation=True, idle_sleep_s=300.0, followup=True):
    from app.voice.assistant import VoiceAssistant

    io, agent = _ScriptedIO(heard, followup), _RecordingAgent()
    assistant = VoiceAssistant(agent, io, wake=object(), chime=False, echo=lambda s: None,
                               conversation=conversation, idle_sleep_s=idle_sleep_s)
    activations = [True] * wakes + [False]  # the last False ends run() like Ctrl+C would
    assistant._await_activation = lambda: activations.pop(0)
    assistant.run()
    return agent.requests, io.said


def test_one_wake_word_then_many_requests_until_sleep():
    requests, said = _run([
        "Open Notepad.",
        None,                          # silence: keep listening, say nothing
        "",                            # noise that couldn't be made out: stay quiet
        "Hey Jarvis, what time is it?",
        "Stop.",
        "Okay.",                       # acknowledgement: no model call, nothing said
        "and set the volume to 30",
        "Thanks!",
        "OK Jarvis, go to sleep.",
    ])
    assert requests == ["Open Notepad.", "what time is it?", "and set the volume to 30"]
    assert said == ["Jarvis online.", "Done: Open Notepad.", "Done: what time is it?", "Okay.",
                    "Done: and set the volume to 30", "You're welcome.",
                    'Going to sleep. Say "hey jarvis" when you need me.']


def test_wakes_again_after_sleeping():
    requests, said = _run(["Open Notepad.", "Go to sleep.", "Is Chrome running?", "Go to sleep."], wakes=2)
    assert requests == ["Open Notepad.", "Is Chrome running?"]
    assert said.count('Going to sleep. Say "hey jarvis" when you need me.') == 2


def test_goodbye_quits_from_a_conversation():
    requests, said = _run(["Open Notepad.", "Goodbye."], wakes=3)
    assert requests == ["Open Notepad."] and said[-1] == "Goodbye."


def test_overheard_goodbye_sleep_and_stop_do_not_end_the_conversation_but_naming_jarvis_does():
    requests, said = _run(["Open Notepad.", "Okay bye.", "Good night.", "Stop.", "Jarvis, goodbye."], followup=False)
    assert requests == ["Open Notepad."] and said == ["Jarvis online.", "Done: Open Notepad.", "Goodbye."]


def test_falls_asleep_after_a_long_silence():
    requests, said = _run([None], idle_sleep_s=1e-9)
    assert requests == [] and said == ["Jarvis online.", "Going to sleep."]


def test_without_conversation_mode_each_request_needs_the_wake_word():
    requests, said = _run(["Open Notepad.", ""], wakes=2, conversation=False)
    assert requests == ["Open Notepad."] and said[-1] == "Sorry, I didn't catch that."


@pytest.mark.voice
def test_tts_to_stt_round_trip_and_wake_word(tmp_path):
    """Synthesise speech with SAPI, then run it through Whisper and openWakeWord."""
    from app.config.settings import PROJECT_ROOT
    from app.voice.stt import SpeechToText
    from app.voice.tts import SapiSpeaker
    from app.voice.wakeword import WakeWordDetector

    speaker = SapiSpeaker(rate=0)
    command = tmp_path / "command.wav"
    speaker.save_wav("Open Visual Studio Code.", command)
    stt = SpeechToText("base.en", download_root=PROJECT_ROOT / "data" / "models" / "whisper")
    text = stt.transcribe(_read_wav(command)).lower()
    assert "open" in text and "code" in text

    wake_audio = tmp_path / "wake.wav"
    speaker.save_wav("Hey Jarvis.", wake_audio)
    samples = np.concatenate([np.zeros(8000, np.int16), _read_wav(wake_audio), np.zeros(16000, np.int16)])
    detector = WakeWordDetector("hey_jarvis", threshold=0.5)
    best = max(detector.score(samples[i:i + FRAME]) for i in range(0, len(samples) - FRAME, FRAME))
    print(f"wake-word score on synthetic speech: {best:.2f}")
    assert best > 0.1  # synthetic SAPI voices score lower than real speech


class _WavMic:
    """A microphone that plays back recorded audio: silence, then the speech, then silence forever."""

    frame_samples, sample_rate, frame_ms = FRAME, 16000, 80

    def __init__(self, speech: np.ndarray, lead_s: float = 0.8):
        audio = np.concatenate([np.zeros(int(lead_s * 16000), np.int16), speech])
        audio = np.pad(audio, (0, (-audio.size) % FRAME))
        self.frames = [audio[i:i + FRAME] for i in range(0, audio.size, FRAME)]

    def read(self, timeout=1.0):
        return self.frames.pop(0) if self.frames else np.zeros(FRAME, np.int16)

    def flush(self):
        pass


@pytest.mark.voice
@pytest.mark.parametrize("phrase, must_contain", [
    ("Open Chrome.", ["open", "chrome"]),
    ("Close the Notepad window.", ["close", "notepad"]),
    ("What's my battery level?", ["battery"]),
])
def test_recording_and_recognition_end_to_end(tmp_path, phrase, must_contain):
    """Synthetic speech -> the real recording path (Silero endpointing) -> the real recogniser
    (cloud with local fallback). Only the microphone is faked."""
    from types import SimpleNamespace

    from app.config.settings import PROJECT_ROOT, load_settings
    from app.voice.assistant import VoiceIO
    from app.voice.stt import build_stt
    from app.voice.tts import SapiSpeaker
    from app.voice.vad import SileroVAD

    voice = load_settings().voice
    speaker = SapiSpeaker(rate=0)
    wav = tmp_path / "speech.wav"
    speaker.save_wav(phrase, wav)
    speaker.close()
    speech = _read_wav(wav)

    stt = build_stt(voice, download_root=PROJECT_ROOT / "data" / "models" / "whisper")
    io = VoiceIO(_WavMic(speech), SimpleNamespace(), stt, voice, vad=SileroVAD())
    text = io.listen()
    assert text is not None, "the recorder heard no speech"
    assert all(word in text.lower() for word in must_contain), f"heard {text!r}"
