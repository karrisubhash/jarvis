"""Barge-in (cutting Jarvis off while it talks): the stop-phrase rules, the echo reference, the monitor on
synthetic audio, VoiceIO.say and the assistant's reaction. No microphone, speaker or network."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app.voice.bargein import BargeInConfig, BargeInMonitor, EchoReference, stop_phrase

FRAME = 1280
SR = 16000
FS = FRAME / SR  # 0.08 s


# -- stop phrases ------------------------------------------------------------------------------------

@pytest.mark.parametrize("heard,spoken,expected", [
    ("Stop.", "Here is the weather for Pune today.", "stop"),
    ("Okay, stop it.", "The meeting is at five.", "stop"),
    ("Wait, wait.", "Opening Chrome now.", "stop"),
    ("Jarvis, stop.", "The weather is sunny.", "stop"),          # a stop word wins over "Jarvis"
    ("Hey Jarvis.", "The weather is sunny.", "wake"),
    ("Jarvis", "The weather is sunny.", "wake"),
    ("Thank you for listening.", "The weather is sunny.", None),   # Whisper's favourite invention
    ("Thanks, got it.", "The weather is sunny.", None),
    ("The sun is at a high of 31 degrees.", "mostly sunny with a high of thirty one", None),
    ("Press stop to end.", "Press stop to end the timer.", None),  # Jarvis's own word, heard as echo
    ("", "anything", None),
])
def test_stop_phrase(heard, spoken, expected):
    assert stop_phrase(heard, spoken) == expected


# -- echo reference ------------------------------------------------------------------------------------

def test_echo_reference_levels_by_time():
    ref = EchoReference(keep_s=5.0)
    loud = np.full(SR // 10, 3000, np.int16)  # 0.1 s at level 3000
    ref.push(loud, SR, at=10.0)
    ref.push(np.full(SR // 10, 500, np.int16), SR, at=10.1)
    assert ref.level(10.0, 10.05) == pytest.approx(3000)
    assert ref.level(10.12, 10.2) == pytest.approx(500)
    assert ref.level(11.0, 12.0) == 0.0
    ref.push(np.zeros(160, np.int16), SR, at=20.0)   # older than keep_s is forgotten
    assert ref.level(9.0, 11.0) == 0.0
    ref.clear()
    assert ref.level(0, 100) == 0.0


# -- the monitor ------------------------------------------------------------------------------------------

def tone(level: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(FRAME)
    return (x / np.sqrt(np.mean(x * x)) * level).astype(np.int16)


class Script:
    """A fake microphone fed from a list of (time, mic level) with the matching played level pushed into the
    echo reference, so the monitor sees what it would see live."""

    frame_samples = FRAME

    def __init__(self, frames, reference=None):
        self.frames = list(frames)
        self.i = 0
        self.reference = reference

    def read_stamped(self, timeout=0.05):
        if self.i >= len(self.frames):
            return None
        at, mic_level, played = self.frames[self.i]
        self.i += 1
        if self.reference is not None and played:
            self.reference.push(np.full(FRAME, played, np.int16), SR, at=at - 0.3)  # heard 0.3 s after playing
        return at, tone(mic_level, self.i)

    def done(self):
        return self.i >= len(self.frames)


class Wake:
    def __init__(self, scores=()):
        self.scores = list(scores)
        self.resets = 0

    def score(self, frame):
        return self.scores.pop(0) if self.scores else 0.0

    def reset(self):
        self.resets += 1


def echo_frames(seconds, start=0.0, played=3000, gain=0.2):
    return [(start + k * FS, played * gain, played) for k in range(int(seconds / FS))]


def make(frames, transcript="", wake=None, threshold=0.25, config=None):
    reference = EchoReference(keep_s=60)
    mic = Script(frames, reference)
    heard = []

    def transcribe(audio):
        heard.append(len(audio))
        if isinstance(transcript, Exception):
            raise transcript
        return transcript

    monitor = BargeInMonitor(mic, reference, transcribe, wake=wake, wake_threshold=threshold,
                             config=config or BargeInConfig())
    return monitor, mic, heard


def test_jarvis_own_echo_never_interrupts():
    monitor, mic, heard = make(echo_frames(6.0), transcript="stop")
    assert monitor.watch("Here is the weather.", mic.done) is None
    assert heard == []   # nothing stood out, so nothing was even transcribed
    assert monitor.echo_gain() == pytest.approx(0.2, rel=0.05)


def test_a_voice_louder_than_the_echo_saying_stop_interrupts():
    frames = echo_frames(3.0)
    frames += [(3.0 + k * FS, 3000 * 0.2 * 6, 3000) for k in range(5)]   # someone talks over Jarvis
    frames += echo_frames(2.0, start=3.4)
    monitor, mic, heard = make(frames, transcript="Stop!")
    assert monitor.watch("Here is the weather.", mic.done) == "stop"
    assert len(heard) == 1 and monitor.last_heard == "Stop!"


def test_other_speech_over_jarvis_is_checked_but_ignored():
    frames = echo_frames(3.0) + [(3.0 + k * FS, 4000, 3000) for k in range(5)] + echo_frames(1.0, start=3.4)
    monitor, mic, heard = make(frames, transcript="Thank you for watching.")
    assert monitor.watch("Here is the weather.", mic.done) is None
    assert len(heard) == 1


def test_a_cough_is_too_short_to_check():
    frames = echo_frames(3.0) + [(3.0, 4000, 3000)] + echo_frames(1.0, start=3.08)
    monitor, mic, heard = make(frames, transcript="stop")
    assert monitor.watch("Here is the weather.", mic.done) is None and heard == []


def test_a_voice_in_jarvis_pause_is_heard_without_any_echo_learned():
    frames = [(k * FS, 1500, 0) for k in range(5)] + [(0.4 + k * FS, 100, 0) for k in range(8)]
    monitor, mic, heard = make(frames, transcript="wait")
    assert monitor.watch("Okay.", mic.done) == "stop"


def test_before_the_echo_is_learned_jarvis_own_voice_is_not_a_reason_to_check():
    frames = [(k * FS, 1500, 3000) for k in range(6)]   # loud from the first frame, nothing learned yet
    monitor, mic, heard = make(frames, transcript="stop", config=BargeInConfig(learn_frames=50))
    assert monitor.watch("Here is the weather.", mic.done) is None and heard == []


def test_a_soft_voice_just_under_the_bar_does_not_teach_a_louder_echo():
    frames = echo_frames(3.0) + [(3.0 + k * FS, 3000 * 0.2 * 2.6, 3000) for k in range(30)]
    monitor, mic, _ = make(frames)
    monitor.watch("Here is the weather.", mic.done)
    assert monitor.echo_gain() == pytest.approx(0.2, rel=0.05)


def test_wake_word_while_speaking_interrupts_at_once():
    wake = Wake([0.0] * 10 + [0.4])
    monitor, mic, heard = make(echo_frames(5.0), wake=wake)
    assert monitor.watch("Here is the weather.", mic.done) == "wake"
    assert heard == [] and mic.i == 11 and wake.resets == 2   # reset before and after


def test_a_faint_wake_word_is_confirmed_by_transcription_once():
    wake = Wake([0.0] * 10 + [0.15, 0.16, 0.12] + [0.0] * 40)
    monitor, mic, heard = make(echo_frames(5.0), transcript="", wake=wake)
    assert monitor.watch("Here is the weather.", mic.done) is None
    assert len(heard) == 1                                   # one check for the whole phrase
    wake = Wake([0.0] * 10 + [0.15] + [0.0] * 40)
    monitor, mic, heard = make(echo_frames(5.0), transcript="Hey Jarvis!", wake=wake)
    assert monitor.watch("Here is the weather.", mic.done) == "wake"


def test_no_wake_word_check_when_jarvis_says_its_own_name():
    wake = Wake([0.9] * 100)
    monitor, mic, _ = make(echo_frames(2.0), wake=wake)
    assert monitor.watch("Jarvis online.", mic.done) is None and wake.resets == 0


def test_a_failing_transcription_never_breaks_speech():
    frames = echo_frames(3.0) + [(3.0 + k * FS, 4000, 3000) for k in range(5)] + echo_frames(1.0, start=3.4)
    monitor, mic, heard = make(frames, transcript=RuntimeError("offline"))
    assert monitor.watch("Here is the weather.", mic.done) is None and len(heard) == 1


def test_without_a_reference_only_the_wake_word_works():
    mic = Script([(k * FS, 5000, 0) for k in range(20)])
    monitor = BargeInMonitor(mic, None, lambda a: "stop", wake=Wake([0.0] * 19 + [0.5]))
    assert monitor.watch("Here is the weather.", mic.done) == "wake"


# -- VoiceIO.say -----------------------------------------------------------------------------------------

class SlowSpeaker:
    """Takes `seconds` to say anything, unless stopped."""

    def __init__(self, seconds=1.0):
        self.seconds, self.said, self.stops = seconds, [], 0
        self._stop = threading.Event()

    def say(self, text, wait=True):
        self.said.append(text)
        self._stop.clear()
        self._stop.wait(self.seconds)

    def stop(self):
        self.stops += 1
        self._stop.set()


class Mic:
    frame_samples = FRAME
    sample_rate = SR
    frame_ms = 80

    def __init__(self):
        self.flushes = 0

    def flush(self):
        self.flushes += 1

    def read(self, timeout=1.0):
        return None


class Monitor:
    def __init__(self, outcome=None, after=0.1, error=None):
        self.outcome, self.after, self.error = outcome, after, error
        self.spoken = []

    def watch(self, spoken, finished):
        self.spoken.append(spoken)
        if self.error:
            raise self.error
        deadline = time.monotonic() + self.after
        while not finished():
            if self.outcome and time.monotonic() >= deadline:
                return self.outcome
            time.sleep(0.01)
        return None


def voice_io(speaker, monitor=None):
    from app.config.settings import VoiceSettings
    from app.voice.assistant import VoiceIO

    io = VoiceIO(Mic(), speaker, stt=None, settings=VoiceSettings())
    io.barge_in = monitor
    return io


def test_say_is_cut_off_when_the_user_says_stop():
    speaker = SlowSpeaker(5.0)
    io = voice_io(speaker, Monitor("stop", after=0.1))
    started = time.monotonic()
    assert io.say("A very long answer.") == "stop"
    assert time.monotonic() - started < 2.5 and speaker.stops == 1 and io.interrupted == "stop"


def test_say_runs_to_the_end_without_interruption():
    speaker = SlowSpeaker(0.2)
    monitor = Monitor()
    io = voice_io(speaker, monitor)
    assert io.say("Done.") is None and speaker.stops == 0 and monitor.spoken == ["Done."]
    assert io.last_said == "Done."


def test_say_without_barge_in_or_not_interruptible_is_unchanged():
    speaker = SlowSpeaker(0.05)
    monitor = Monitor("stop", after=0.0)
    io = voice_io(speaker, monitor)
    assert io.say("Please say yes or no.", interruptible=False) is None and monitor.spoken == []
    assert voice_io(SlowSpeaker(0.05)).say("Hello.") is None


def test_a_broken_monitor_still_lets_the_sentence_finish():
    speaker = SlowSpeaker(0.2)
    io = voice_io(speaker, Monitor(error=RuntimeError("mic gone")))
    assert io.say("Hello.") is None and speaker.said == ["Hello."] and speaker.stops == 0


# -- the assistant's reaction -------------------------------------------------------------------------

def test_a_wake_interrupt_beeps_once_and_makes_the_next_words_a_request():
    from app.voice.assistant import VoiceAssistant

    io = SimpleNamespace(interrupted="wake", mic=None)
    agent = SimpleNamespace(settings=SimpleNamespace(agent=SimpleNamespace(wake_word="hey jarvis")))
    assistant = VoiceAssistant(agent, io, None, chime=False)
    assert assistant._take_wake_interrupt() is True and io.interrupted is None
    assert assistant._take_wake_interrupt() is False
    io.interrupted = "stop"
    assert assistant._take_wake_interrupt() is False   # "stop" just silences Jarvis


def test_conversation_treats_speech_after_a_wake_interrupt_as_addressed():
    from tests.test_voice import _RecordingAgent, _ScriptedIO
    from app.voice.assistant import VoiceAssistant

    class IO(_ScriptedIO):
        interrupted = None

        def say(self, text):
            super().say(text)
            self.interrupted = "wake" if text == "A long reply" else None

    io = IO(["first request", "what's the time in Delhi and also the date", "go to sleep"])
    agent = _RecordingAgent()
    assistant = VoiceAssistant(agent, io, None, chime=False, conversation=True)
    seen = []

    def process(text, addressed=True, followup=False):
        seen.append((text, addressed))
        if text == "go to sleep":
            return "sleep"
        if text == "first request":
            io.say("A long reply")   # the user said "Hey Jarvis" over this
        return None

    assistant._process = process
    assistant._service_background = lambda: None
    assert assistant._session() == "sleep"
    assert seen[1] == ("what's the time in Delhi and also the date", True)
