"""Regression tests for the voice-pipeline audit fixes. Fakes only: no audio devices, no network."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

import app.voice.assistant as assistant_module
from app.config.settings import VoiceSettings
from app.voice import audio as audio_module
from app.voice.assistant import VoiceAssistant, VoiceIO, ends_mid_sentence
from app.voice.audio import Microphone, VoiceUnavailable
from app.voice.edge_voice import EdgeVoice, VoiceChoice, warm_cache
from app.voice.piper_tts import PiperSpeaker
from app.voice.speech_text import speakable
from tests.test_piper_tts import FakeSink, FakeVoice


class Exhausted(BaseException):
    """The scripted microphone ran dry (a BaseException so the voice loop's guard can't swallow it)."""


# -- the voice loop ---------------------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now


class ScriptedIO:
    """What `_session` needs from VoiceIO: each listen() takes 200 s of (fake) time and returns the next item."""

    def __init__(self, clock, script, followup=False):
        self.clock, self.script, self.followup = clock, list(script), followup
        self.said: list[str] = []
        self.listens = 0
        self.interrupted = None
        self.last_said = ""
        self.mic = SimpleNamespace(flush=lambda: None, dead=False, start=lambda: None, stop=lambda: None)
        self.speaker = SimpleNamespace(say=lambda *a, **k: None, stop=lambda: None)
        self.noise = SimpleNamespace(update=lambda frame: None)
        self.status = lambda text: None

    def say(self, text, interruptible=True):
        self.said.append(text)

    def listen(self, status="", interrupt=None, allow_continue=True):
        self.clock.now += 200
        self.listens += 1
        if not self.script:
            raise Exhausted()
        return self.script.pop(0)

    def in_followup(self):
        return self.followup

    def seconds_since_spoke(self):
        return float("inf")


def _loop(monkeypatch, script, followup=False, handle=None, organizer=None):
    clock = Clock()
    monkeypatch.setattr(assistant_module, "time", SimpleNamespace(
        monotonic=clock.monotonic, perf_counter=time.perf_counter, sleep=lambda s: None))
    io = ScriptedIO(clock, script, followup)
    agent = SimpleNamespace(settings=SimpleNamespace(agent=SimpleNamespace(wake_word="hey jarvis")), registry=None,
                            handle=handle or (lambda text: SimpleNamespace(text="Done.")),
                            cancel=SimpleNamespace(reset=lambda: None))
    assistant = VoiceAssistant(agent, io, wake=object(), chime=False, echo=lambda s: None, idle_sleep_s=300.0,
                               organizer=organizer)
    return assistant, io


def test_overheard_chatter_does_not_keep_jarvis_awake(monkeypatch):
    assistant, io = _loop(monkeypatch, ["okay", "he said it was fine honestly", None])
    assert assistant._session() == "sleep"
    assert io.listens == 3 and io.said == ["Going to sleep."]    # 400 s after the last real request


def test_a_request_that_was_acted_on_does_keep_jarvis_awake(monkeypatch):
    assistant, io = _loop(monkeypatch, ["okay", "open notepad", None, None], followup=True)
    assert assistant._session() == "sleep"
    assert io.listens == 4 and io.said == ["Done.", "Going to sleep."]


def test_go_to_sleep_from_the_phone_ends_the_session_and_drops_what_was_heard(monkeypatch):
    assistant, io = _loop(monkeypatch, [])
    assert "already asleep" in assistant.request_sleep()          # not in a session: nothing to stop

    def listen(status="", interrupt=None, allow_continue=True):
        io.listens += 1
        assert "stopped listening" in assistant.request_sleep()
        assert interrupt is not None and interrupt()               # the wait for speech is cut short
        return "Saira, Saira, Chotana. Chotana."                    # a song, still being transcribed

    io.listen = listen
    handled = []
    assistant.agent.handle = lambda text: handled.append(text)
    assert assistant._session() == "sleep"
    assert handled == [] and io.said == ["Going to sleep."] and io.listens == 1
    assert "already asleep" in assistant.request_sleep()          # the session is over


class BrokenOrganizer:
    def __init__(self):
        self.calls = 0

    def has_due(self):
        return False

    def pop_due(self):
        self.calls += 1
        raise PermissionError("the file is locked")


def test_a_failing_announcement_does_not_end_the_session(monkeypatch):
    organizer = BrokenOrganizer()
    assistant, io = _loop(monkeypatch, [None, None], organizer=organizer)
    assert assistant._session() == "sleep"
    assert organizer.calls == 2


def test_a_request_that_blows_up_does_not_end_the_session(monkeypatch):
    def handle(text):
        raise RuntimeError("tool exploded")

    assistant, io = _loop(monkeypatch, ["open notepad", None, None], followup=True, handle=handle)
    assert assistant._session() == "sleep"
    assert "Something went wrong with that request." in io.said


def test_an_error_in_the_outer_loop_is_survived(monkeypatch):
    assistant, io = _loop(monkeypatch, [])
    calls = []

    def await_activation():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("wake word detector failed")
        return False

    assistant._await_activation = await_activation
    assistant.run()
    assert len(calls) == 2


def test_ctrl_c_still_ends_the_loop(monkeypatch):
    assistant, io = _loop(monkeypatch, [])

    def await_activation():
        raise KeyboardInterrupt

    assistant._await_activation = await_activation
    with pytest.raises(KeyboardInterrupt):
        assistant.run()


def test_a_stale_hey_jarvis_is_not_kept_for_the_next_wait(monkeypatch):
    assistant, io = _loop(monkeypatch, [])
    frames = [np.zeros(1280, dtype=np.int16) for _ in range(3)]
    assistant._ring.extend(frames)
    seen = iter([np.ones(1280, dtype=np.int16)])
    io.mic.read = lambda timeout=1.0: next(seen, None)
    assistant.wake = SimpleNamespace(reset=lambda: None, threshold=0.5, score=lambda frame: 0.9)
    assert assistant._await_activation() is True
    assert len(assistant._ring) == 1                              # only what was heard in this wait


def test_a_dead_microphone_is_announced_once_until_it_comes_back(monkeypatch):
    assistant, io = _loop(monkeypatch, [])
    io.mic.dead = True
    assistant._microphone_lost()
    assistant._microphone_lost()
    assert io.said == ["I can't hear the microphone."]
    io.mic.dead = False
    assistant._microphone_lost()
    io.mic.dead = True
    assistant._microphone_lost()
    assert io.said == ["I can't hear the microphone."] * 2


# -- the microphone ----------------------------------------------------------------------------------

class FakeStream:
    def __init__(self, sd):
        self.active, self.closed = True, False
        sd.streams.append(self)

    def start(self):
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        self.closed = True


class FakeSD:
    def __init__(self):
        self.streams: list[FakeStream] = []
        self.fail = False

    def query_devices(self):
        return [{"max_input_channels": 1, "name": "Microphone"}]

    def InputStream(self, **kwargs):
        if self.fail:
            raise OSError("device gone")
        return FakeStream(self)


@pytest.fixture
def mic(monkeypatch):
    monkeypatch.setattr(audio_module, "STALL_S", 0.025)       # three 10 ms empty reads
    microphone = Microphone()
    microphone._sd = FakeSD()
    microphone.start()
    return microphone


def _starve(microphone, reads=3):
    for _ in range(reads):
        assert microphone.read(timeout=0.01) is None


def test_a_stalled_microphone_is_restarted_then_reported_dead(mic):
    _starve(mic)
    assert len(mic._sd.streams) == 2 and mic._sd.streams[0].closed and not mic.dead   # restarted once
    _starve(mic)
    assert mic.dead                                                                     # still nothing


def test_a_microphone_that_delivers_again_is_alive_again(mic):
    _starve(mic, 6)
    assert mic.dead
    mic._callback(np.zeros((1280, 1), dtype=np.int16), 1280, None, None)
    assert mic.read(timeout=0.5) is not None and not mic.dead
    _starve(mic)
    assert not mic.dead                                       # a fresh stall starts the count again


def test_a_microphone_that_cannot_be_reopened_is_dead_at_once(mic):
    mic._sd.fail = True
    _starve(mic)
    assert mic.dead and len(mic._sd.streams) == 1


def test_a_microphone_stopped_on_purpose_is_left_alone(mic):
    mic.stop()
    _starve(mic, 6)
    assert len(mic._sd.streams) == 1 and not mic.dead


class StalledMic:
    frame_ms, frame_samples, sample_rate = 80, 1280, 16000

    def __init__(self):
        self.reads = 0

    def read(self, timeout=1.0):
        self.reads += 1
        return None


def test_a_one_second_stall_counts_as_a_second_not_as_one_frame():
    mic = StalledMic()
    io = VoiceIO(mic, speaker=None, stt=None, settings=VoiceSettings(listen_timeout_s=2.0))
    assert io.record() is None
    assert mic.reads <= 3                                     # 2 s of waiting, not 25 reads of 1 s each


# -- the speaker -------------------------------------------------------------------------------------

def _flaky(reopen_failures):
    sinks: list[FakeSink] = []
    state = {"failures": reopen_failures}

    def factory(rate):
        sink = FakeSink()
        if not sinks:
            sink.fail_after = 1                               # the first device dies mid-reply
        elif state["failures"] > 0:
            state["failures"] -= 1
            raise OSError("device not ready")
        sinks.append(sink)
        return sink

    return factory, sinks, state


def test_the_audio_device_is_reopened_with_backoff():
    factory, sinks, _ = _flaky(2)
    sleeps: list[float] = []
    speaker = PiperSpeaker(voice=FakeVoice(seconds=0.4), sink_factory=factory, sleep=sleeps.append)
    try:
        speaker.say("One. Two.", wait=True)
        speaker.say("Three.", wait=True)
        assert sleeps == [0.5, 1.0] and len(sinks) == 2 and sinks[1].writes and not speaker._closed
    finally:
        speaker.close()


def test_a_speaker_that_gave_up_on_the_device_speaks_again_when_it_is_back():
    factory, sinks, state = _flaky(4)                          # every retry in one outage fails
    sleeps: list[float] = []
    speaker = PiperSpeaker(voice=FakeVoice(seconds=0.4), sink_factory=factory, sleep=sleeps.append)
    try:
        speaker.say("One. Two.", wait=True)
        deadline = time.monotonic() + 5     # say() returns before the retries finish
        while not speaker._outage_logged and time.monotonic() < deadline:
            time.sleep(0.01)
        assert sleeps == [0.5, 1.0, 2.0] and not speaker._closed and speaker._player.is_alive()
        speaker.say("Three.", wait=True)                       # the device is back
        assert len(sinks) == 2 and sinks[1].writes
    finally:
        speaker.close()


def test_a_speaker_with_no_device_stays_quiet_without_hanging():
    factory, sinks, state = _flaky(10)
    speaker = PiperSpeaker(voice=FakeVoice(seconds=0.2), sink_factory=factory, sleep=lambda s: None)
    try:
        speaker.say("One. Two.", wait=True)
        speaker.say("Three.", wait=True)                       # one more try, fails, returns
        assert len(sinks) == 1 and not speaker._closed
        state["failures"] = 0
        speaker.say("Four.", wait=True)
        assert len(sinks) == 2 and sinks[1].writes
    finally:
        speaker.close()


# -- the online voice with nothing to fall back on ------------------------------------------------------

class FakeSapi:
    def __init__(self):
        self.said: list[str] = []
        self.stopped = 0

    def say(self, text, wait=True):
        self.said.append(text)

    def stop(self):
        self.stopped += 1


def _down(*args, **kwargs):
    raise OSError("no route to host")


def _online(*args, **kwargs):
    return np.ones(100, dtype=np.int16)


def test_the_windows_voice_speaks_when_the_online_voice_is_down_and_there_is_no_piper_voice():
    sapi = FakeSapi()
    voice = EdgeVoice(VoiceChoice(None), fetch=_down, sapi_factory=lambda: sapi)
    assert list(voice.synthesize("Hello there.")) == []
    assert sapi.said == ["Hello there."] and voice.last_source == "sapi"


def test_the_windows_voice_is_not_started_while_the_online_voice_works():
    built = []
    voice = EdgeVoice(VoiceChoice(None), fetch=_online, sapi_factory=lambda: built.append(1) or FakeSapi())
    assert len(list(voice.synthesize("Hello there."))) == 1
    assert built == []


def test_cache_warming_never_speaks_aloud():
    sapi, built = FakeSapi(), []
    voice = EdgeVoice(VoiceChoice(None), fetch=_down, sapi_factory=lambda: built.append(1) or sapi)
    warm_cache(voice, delay_s=0, sleep=lambda s: None)
    assert sapi.said == [] and built == []


def test_a_missing_windows_voice_means_silence_not_a_crash():
    def broken():
        raise VoiceUnavailable("pywin32 is required")

    voice = EdgeVoice(VoiceChoice(None), fetch=_down, sapi_factory=broken)
    assert list(voice.synthesize("Hello there.")) == [] and voice.last_source == ""


def test_the_speaker_waits_for_the_windows_voice_and_can_cut_it_off():
    sapi = FakeSapi()
    voice = EdgeVoice(VoiceChoice(None), fetch=_down, sapi_factory=lambda: sapi)
    speaker = PiperSpeaker(voice=voice, sink_factory=lambda rate: FakeSink())
    try:
        speaker.say("Hello there.", wait=True)
        assert sapi.said == ["Hello there."]
        speaker.stop()
        assert sapi.stopped == 1
    finally:
        speaker.close()


def test_build_edge_speaker_falls_back_to_the_windows_voice_without_a_piper_voice(tmp_path, monkeypatch):
    pytest.importorskip("edge_tts")
    pytest.importorskip("miniaudio")
    from app.voice import edge_voice, piper_tts

    monkeypatch.setattr(piper_tts, "SoundDeviceSink", lambda rate, device=None: FakeSink())
    monkeypatch.setattr(edge_voice, "warm_cache", lambda voice: None)
    settings = SimpleNamespace(data_dir=tmp_path, voice=SimpleNamespace(
        persona="jarvis", speech_rate=0, tts_voice="", tts_rate=1))
    speaker = edge_voice.build_edge_speaker(settings, cancel=None, piper_model=None)
    try:
        assert speaker._voice._sapi_factory is not None and speaker._voice.fallback is None
    finally:
        speaker.close()


# -- what is read aloud ---------------------------------------------------------------------------------

@pytest.mark.parametrize("text, spoken", [
    ("The song is 3:45 long.", "The song is 3:45 long."),
    ("Timer: 2:30 left.", "Timer: 2:30 left."),
    ("Set a timer for 2:30.", "Set a timer for 2:30."),
    ("Runtime 1:30:45", "Runtime 1:30:45."),
    ("It's 3:45.", "It's 3:45 AM."),
    ("Your alarm is set for 7:30.", "Your alarm is set for 7:30 AM."),
    ("Meet at 10:00", "Meet at 10 AM."),
    ("Next rain at 16:30", "Next rain at 4:30 PM."),
    ("Time now 16:33", "Time now 4:33 PM."),
    ("From 10:00-11:30", "From 10 AM to 11:30 AM."),
])
def test_only_clock_times_get_am_or_pm(text, spoken):
    assert speakable(text) == spoken


@pytest.mark.parametrize("text, spoken", [
    ("Call 98765-43210.", "Call 98765-43210."),
    ("Dial 555-1234.", "Dial 555-1234."),
    ("Open 24-7.", "Open 24-7."),
    ("Wait 3-5 minutes", "Wait 3 to 5 minutes."),
    ("Pages 10–12", "Pages 10 to 12."),
    ("Seasons 2019-2020.", "Seasons 2019 to 2020."),
    ("Date 2024-05-17", "Date 2024-05-17."),
])
def test_phone_numbers_and_ids_are_not_read_as_ranges(text, spoken):
    assert speakable(text) == spoken


# -- finished sentences ---------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "turn it on", "what's the weather like", "put the lights on", "what's my battery at", "switch the tv on",
    "what's the news about",
])
def test_complete_commands_are_not_waited_on(text):
    assert ends_mid_sentence(text) is False


@pytest.mark.parametrize("text", [
    "look at", "tell me about", "I'd like", "send a message to", "open chrome and", "text him about", "talk in",
])
def test_unfinished_requests_are_still_waited_on(text):
    assert ends_mid_sentence(text) is True
