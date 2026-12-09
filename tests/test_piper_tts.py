"""PiperSpeaker with a fake voice and a fake audio sink (no real audio, no network), and the
voice download helper with a fake opener."""

import io
import json
import threading
import time

import numpy as np
import pytest

from app.agent.cancellation import CancelToken
from app.voice import piper_tts
from app.voice.audio import VoiceUnavailable
from app.voice.piper_tts import PiperSpeaker, ensure_voice, prepare, voice_urls

RATE = 1000  # 1 sample = 1 ms, so a 40 ms block is 40 samples


# -- fakes ---------------------------------------------------------------------------------

class FakeChunk:
    def __init__(self, samples: np.ndarray):
        self.audio_int16_array = samples
        self.sample_rate = RATE


class FakeVoice:
    """Synthesises `seconds` of audio per piece, filled with the piece's number (1, 2, ...)."""

    def __init__(self, seconds: float = 0.4, synth_delay: float = 0.0, events: list | None = None):
        self.config = type("Config", (), {"sample_rate": RATE})()
        self.seconds, self.synth_delay = seconds, synth_delay
        self.events = events if events is not None else []
        self.calls: list[str] = []
        self.fail_on: str | None = None
        self.lock = threading.Lock()

    def synthesize(self, text, syn_config=None):
        if text == "Hello.":  # the speaker's warm-up call
            return
        with self.lock:
            self.calls.append(text)
            number = len(self.calls)
        self.events.append(("synth", number, time.perf_counter()))
        time.sleep(self.synth_delay)
        if self.fail_on and self.fail_on in text:
            raise RuntimeError("synthesis blew up")
        yield FakeChunk(np.full(int(self.seconds * RATE), number, dtype=np.int16))


class FakeSink:
    """Plays in (scaled) real time: each write blocks for the duration of its samples."""

    def __init__(self, rate=RATE, events: list | None = None):
        self.rate = rate
        self.events = events if events is not None else []
        self.writes: list[tuple[float, int, int]] = []  # (time, value, length)
        self.started = self.aborted = self.stopped = self.closed = 0
        self.fail_after: int | None = None
        self.first_write = threading.Event()

    def start(self):
        self.started += 1

    def write(self, samples):
        if self.fail_after is not None and len(self.writes) >= self.fail_after:
            raise OSError("device unplugged")
        self.writes.append((time.perf_counter(), int(samples[0]), len(samples)))
        self.events.append(("write", int(samples[0]), time.perf_counter()))
        self.first_write.set()
        time.sleep(len(samples) / self.rate)

    def abort(self):
        self.aborted += 1

    def stop(self):
        self.stopped += 1

    def close(self):
        self.closed += 1

    def values(self) -> list[int]:
        out: list[int] = []
        for _, value, _ in self.writes:
            if not out or out[-1] != value:
                out.append(value)
        return out


def make(seconds=0.4, synth_delay=0.0, cancel=None):
    events: list = []
    voice = FakeVoice(seconds=seconds, synth_delay=synth_delay, events=events)
    sink = FakeSink(events=events)
    speaker = PiperSpeaker(voice=voice, sink_factory=lambda rate: sink, cancel=cancel)
    return speaker, voice, sink, events


@pytest.fixture
def speaker_parts():
    made = []

    def factory(**kwargs):
        parts = make(**kwargs)
        made.append(parts[0])
        return parts

    yield factory
    for speaker in made:
        speaker.close()


# -- speaking --------------------------------------------------------------------------------

def test_sentences_are_played_in_order(speaker_parts):
    speaker, voice, sink, _ = speaker_parts()
    speaker.say("One. Two. Three.", wait=True)
    assert voice.calls == ["One.", "Two.", "Three."]
    assert sink.values() == [1, 2, 3]
    assert sum(length for _, _, length in sink.writes) == 3 * 400   # all audio played, nothing cut
    assert sink.aborted == 0 and sink.stopped >= 1                  # drained at the end, not aborted


def test_text_is_made_speakable_first(speaker_parts):
    speaker, voice, _, _ = speaker_parts(seconds=0.05)
    speaker.say("**Now** 31°C & 45%. See [docs](https://x.io/y).", wait=True)
    assert voice.calls == ["Now 31 degrees Celsius and 45 percent.", "See docs."]


def test_empty_text_is_ignored(speaker_parts):
    speaker, voice, sink, _ = speaker_parts()
    speaker.say("", wait=True)
    speaker.say("🙂 😀", wait=True)  # nothing speakable
    assert voice.calls == [] and sink.writes == []


def test_synthesis_overlaps_playback(speaker_parts):
    """Sentence 2 is being synthesised while sentence 1 is still playing."""
    speaker, voice, sink, events = speaker_parts(seconds=0.5, synth_delay=0.1)
    speaker.say("One. Two. Three.", wait=True)
    synth_two = next(t for kind, n, t in events if kind == "synth" and n == 2)
    last_of_one = max(t for kind, n, t in events if kind == "write" and n == 1)
    first_of_two = min(t for kind, n, t in events if kind == "write" and n == 2)
    assert synth_two < last_of_one                  # started before sentence 1 finished playing
    assert first_of_two - last_of_one < 0.15        # ...so there is no gap between the sentences


def test_say_without_wait_returns_at_once(speaker_parts):
    speaker, voice, sink, _ = speaker_parts(seconds=0.5)
    start = time.perf_counter()
    speaker.say("One. Two.", wait=False)
    assert time.perf_counter() - start < 0.1
    assert sink.writes == [] or len(sink.writes) < 5     # audio has barely started
    speaker.say("Three.", wait=True)                      # queued behind, in order
    assert sink.values() == [1, 2, 3]


def test_say_with_wait_returns_after_the_audio_is_played(speaker_parts):
    speaker, _, sink, _ = speaker_parts(seconds=0.4)
    speaker.say("One. Two.", wait=True)
    assert sum(length for _, _, length in sink.writes) == 800
    assert sink.stopped >= 1


def test_time_to_first_audio_is_recorded_and_logged(speaker_parts, caplog):
    speaker, _, _, _ = speaker_parts(seconds=0.1, synth_delay=0.15)
    with caplog.at_level("INFO", logger="jarvis.voice.piper"):
        speaker.say("Hello there.", wait=True)
    assert 0.14 < speaker.last_time_to_first_audio < 0.6
    assert any("time to first audio" in r.getMessage() for r in caplog.records)


# -- stop() ---------------------------------------------------------------------------------

def test_stop_silences_within_100ms_and_drops_the_queue(speaker_parts):
    speaker, voice, sink, _ = speaker_parts(seconds=2.0)
    speaker.say("One. Two. Three.", wait=False)
    speaker.say("Four.", wait=False)
    assert sink.first_write.wait(3)
    time.sleep(0.1)
    stopped_at = time.perf_counter()
    speaker.stop()
    calls_at_stop = len(voice.calls)
    time.sleep(0.5)
    late = [w for w in sink.writes if w[0] > stopped_at + 0.1]
    assert late == []                         # nothing played more than 100 ms after stop()
    assert sink.aborted >= 1
    assert sink.values() == [1]               # sentences 2-4 never played
    assert len(voice.calls) == calls_at_stop  # synthesis of the dropped speech stopped too


def test_stop_wakes_a_blocked_say(speaker_parts):
    speaker, _, sink, _ = speaker_parts(seconds=2.0)
    returned = threading.Event()
    thread = threading.Thread(target=lambda: (speaker.say("One. Two.", wait=True), returned.set()))
    thread.start()
    assert sink.first_write.wait(3)
    speaker.stop()
    assert returned.wait(0.5)
    thread.join(1)


def test_speaker_works_after_stop_and_cancel_token_is_untouched(speaker_parts):
    token = CancelToken()
    speaker, voice, sink, _ = speaker_parts(seconds=1.0, cancel=token)
    speaker.say("One. Two.", wait=False)
    assert sink.first_write.wait(3)
    speaker.stop()
    assert not token.cancelled            # stop() silences, it does not cancel the session
    before = len(sink.writes)
    speaker.say("Again.", wait=True)
    assert sink.values()[-1] == voice.calls.index("Again.") + 1
    assert len(sink.writes) > before


# -- cancel token ----------------------------------------------------------------------------

def test_cancel_token_cuts_speech_in_progress(speaker_parts):
    token = CancelToken()
    speaker, voice, sink, _ = speaker_parts(seconds=2.0, cancel=token)
    speaker.say("One. Two. Three.", wait=False)
    assert sink.first_write.wait(3)
    token.cancel("Ctrl+C")
    time.sleep(0.4)
    cancelled_at = time.perf_counter()
    time.sleep(0.4)
    assert [w for w in sink.writes if w[0] > cancelled_at] == []
    assert sink.values() == [1]


def test_speech_after_a_cancel_is_still_spoken(speaker_parts):
    """e.g. "Stopped." said once the task was cancelled."""
    token = CancelToken()
    token.cancel("stopped by the user")
    speaker, voice, sink, _ = speaker_parts(seconds=0.1, cancel=token)
    speaker.say("Stopped.", wait=True)
    assert voice.calls == ["Stopped."] and sink.values() == [1]


def test_cancel_wakes_a_waiting_say(speaker_parts):
    token = CancelToken()
    speaker, _, sink, _ = speaker_parts(seconds=2.0, cancel=token)
    done = threading.Event()
    threading.Thread(target=lambda: (speaker.say("One. Two.", wait=True), done.set()), daemon=True).start()
    assert sink.first_write.wait(3)
    token.cancel()
    assert done.wait(2)


# -- failures --------------------------------------------------------------------------------

def test_synthesis_error_does_not_hang_or_kill_the_speaker(speaker_parts):
    speaker, voice, sink, _ = speaker_parts(seconds=0.1)
    voice.fail_on = "Bad"
    speaker.say("Bad sentence.", wait=True)         # returns, silently
    assert isinstance(speaker.last_error, RuntimeError)
    voice.fail_on = None
    speaker.say("Good one.", wait=True)
    assert sink.values() and voice.calls[-1] == "Good one."


def test_audio_device_failure_mid_reply_does_not_hang_and_recovers():
    voice, sinks = FakeVoice(seconds=0.4), []

    def factory(rate):
        sink = FakeSink()
        if not sinks:
            sink.fail_after = 3
        sinks.append(sink)
        return sink

    speaker = PiperSpeaker(voice=voice, sink_factory=factory)
    try:
        speaker.say("One. Two.", wait=True)         # first sink dies after 3 blocks
        assert isinstance(speaker.last_error, OSError)
        # a fresh sink is opened at once and the rest of the reply is played on it
        assert len(sinks) == 2 and sinks[0].closed == 1 and sinks[1].values() == [1, 2]
        speaker.say("Three.", wait=True)
        assert len(sinks) == 2 and sinks[1].values() == [1, 2, voice.calls.index("Three.") + 1]
    finally:
        speaker.close()


def test_a_reply_whose_output_will_not_start_is_played_when_it_reopens():
    """2026-12-08: 'Error starting stream: ... There is no driver installed' lost a whole answer, although the
    output reopened at once and the next reply was heard."""
    voice, sinks = FakeVoice(seconds=0.2), []

    class WontStart(FakeSink):
        def start(self):
            raise OSError("Error starting stream: There is no driver installed on your system.")

    def factory(rate):
        sink = WontStart() if not sinks else FakeSink()
        sinks.append(sink)
        return sink

    speaker = PiperSpeaker(voice=voice, sink_factory=factory)
    try:
        speaker.say("Hello there.", wait=True)
        assert len(sinks) == 2 and sinks[1].values() == [1]
    finally:
        speaker.close()


def test_an_output_that_fails_again_gives_up_on_that_reply_but_not_the_next():
    voice, sinks = FakeVoice(seconds=0.2), []

    class WontStart(FakeSink):
        def start(self):
            raise OSError("no driver")

    def factory(rate):
        sink = WontStart() if len(sinks) < 2 else FakeSink()
        sinks.append(sink)
        return sink

    speaker = PiperSpeaker(voice=voice, sink_factory=factory)
    try:
        speaker.say("Lost.", wait=True)             # returns: no hang
        speaker.say("Heard.", wait=True)
        assert sinks[-1].values() == [voice.calls.index("Heard.") + 1]
    finally:
        speaker.close()


def test_no_audio_device_raises_voice_unavailable():
    def factory(rate):
        raise VoiceUnavailable("no audio output device found")

    with pytest.raises(VoiceUnavailable, match="no audio output"):
        PiperSpeaker(voice=FakeVoice(), sink_factory=factory)


def test_other_sink_errors_become_voice_unavailable():
    def factory(rate):
        raise RuntimeError("boom")

    with pytest.raises(VoiceUnavailable, match="boom"):
        PiperSpeaker(voice=FakeVoice(), sink_factory=factory)


def test_missing_voice_file_raises_voice_unavailable(tmp_path):
    with pytest.raises(VoiceUnavailable, match="not found"):
        PiperSpeaker(tmp_path / "nope.onnx", sink_factory=lambda rate: FakeSink())


def test_close_stops_threads_and_later_say_is_a_no_op():
    speaker, voice, sink, _ = make(seconds=0.1)
    speaker.say("One.", wait=True)
    speaker.close()
    speaker._player.join(2)
    speaker._synth.join(2)
    assert not speaker._player.is_alive() and not speaker._synth.is_alive()
    assert sink.closed == 1
    speaker.say("Two.", wait=True)  # must neither raise nor hang
    assert voice.calls == ["One."]


# -- text preparation --------------------------------------------------------------------------

def test_prepare_splits_sentences_and_cuts_overlong_ones_at_commas():
    assert prepare("Hello there. How are you?") == ["Hello there.", "How are you?"]
    long_sentence = ("First we check the inbox for anything new, then we sort the messages by sender and date, "
                     "after that we flag the urgent ones for you, and finally we read out the summary of each one.")
    pieces = prepare(long_sentence)
    assert len(pieces) >= 2 and " ".join(pieces) == long_sentence
    assert all(len(p.split()) >= 8 for p in pieces)
    assert prepare("Short, sentence, with, commas.") == ["Short, sentence, with, commas."]


def test_prepare_cannot_inject_raw_phonemes():
    assert all("[[" not in p and "]]" not in p for p in prepare("Say [[ həlˈoʊ ]] now."))


# -- ensure_voice ----------------------------------------------------------------------------

NAME = "en_GB-alan-medium"
CONFIG = json.dumps({"audio": {"sample_rate": 22050}, "phoneme_id_map": {"a": [1]}, "pad": "x" * 100}).encode()
MODEL = b"\x08\x07" * 5000   # 10 kB stands in for the model


class FakeResponse(io.BytesIO):
    def __init__(self, data: bytes, content_length: int | None = None, die_after: int | None = None):
        super().__init__(data)
        self.headers = {} if content_length is None else {"Content-Length": str(content_length)}
        self.die_after, self.sent = die_after, 0

    def read(self, size=-1):
        if self.die_after is not None and self.sent >= self.die_after:
            raise ConnectionResetError("connection lost")
        data = super().read(size if self.die_after is None else min(size, self.die_after - self.sent))
        self.sent += len(data)
        return data


class FakeOpener:
    def __init__(self, files: dict[str, bytes], **per_url):
        self.files, self.per_url, self.requested = files, per_url, []

    def __call__(self, request, timeout=None):
        url = request.full_url
        self.requested.append(url)
        if url not in self.files:
            import urllib.error
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        data = self.files[url]
        return FakeResponse(data, content_length=len(data), **self.per_url.get(url, {}))


def served():
    model_url, config_url = voice_urls(NAME)
    return model_url, config_url, {model_url: MODEL, config_url: CONFIG}


def test_voice_url_pattern_matches_the_official_repository():
    model_url, config_url = voice_urls("en_GB-alan-medium")
    base = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium"
    assert (model_url, config_url) == (base + ".onnx", base + ".onnx.json")
    assert voice_urls("en_US-libritts_r-high")[0].endswith("/en/en_US/libritts_r/high/en_US-libritts_r-high.onnx")


@pytest.mark.parametrize("bad", ["", "alan", "../../etc/passwd", "en_GB-alan-huge", "en_GB-al/an-medium",
                                 "en_gb-alan-medium", "en_GB-alan-medium.onnx"])
def test_bad_voice_names_are_rejected(bad, tmp_path):
    with pytest.raises(ValueError):
        ensure_voice(bad, tmp_path)


def test_ensure_voice_downloads_then_uses_the_cache(tmp_path):
    model_url, config_url, files = served()
    opener = FakeOpener(files)
    path = ensure_voice(NAME, tmp_path / "models" / "piper", opener=opener, min_onnx_bytes=1000)
    assert path == tmp_path / "models" / "piper" / f"{NAME}.onnx"
    assert path.read_bytes() == MODEL and (path.parent / f"{NAME}.onnx.json").read_bytes() == CONFIG
    assert sorted(p.name for p in path.parent.iterdir()) == [f"{NAME}.onnx", f"{NAME}.onnx.json"]
    assert sorted(opener.requested) == sorted([model_url, config_url])
    opener.requested.clear()
    assert ensure_voice(NAME, path.parent, opener=opener) == path
    assert opener.requested == []           # nothing fetched the second time


def test_interrupted_download_leaves_nothing_and_a_retry_succeeds(tmp_path):
    model_url, _, files = served()
    broken = FakeOpener(files, **{model_url: {"die_after": 3000}})
    with pytest.raises(VoiceUnavailable, match="could not download"):
        ensure_voice(NAME, tmp_path, opener=broken, min_onnx_bytes=1000)
    assert list(tmp_path.iterdir()) == []   # no partial model, no .part files, no orphan config
    path = ensure_voice(NAME, tmp_path, opener=FakeOpener(files), min_onnx_bytes=1000)
    assert path.read_bytes() == MODEL


def test_truncated_download_is_detected_by_content_length(tmp_path):
    model_url, config_url, files = served()

    class Short(FakeOpener):
        def __call__(self, request, timeout=None):
            response = super().__call__(request, timeout)
            if request.full_url == model_url:
                response.headers["Content-Length"] = str(len(MODEL) + 500)  # server promised more
            return response

    with pytest.raises(VoiceUnavailable, match="incomplete"):
        ensure_voice(NAME, tmp_path, opener=Short(files), min_onnx_bytes=1000)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("config", [b"not json at all" * 20, json.dumps({"audio": {}, "x": "y" * 100}).encode(),
                                    b"{}", b""])
def test_invalid_config_is_rejected_and_nothing_is_kept(tmp_path, config):
    model_url, config_url, files = served()
    files[config_url] = config
    with pytest.raises(VoiceUnavailable):
        ensure_voice(NAME, tmp_path, opener=FakeOpener(files), min_onnx_bytes=1000)
    assert list(tmp_path.iterdir()) == []


def test_trivially_small_model_is_rejected(tmp_path):
    model_url, _, files = served()
    files[model_url] = b"<html>error page</html>"
    with pytest.raises(VoiceUnavailable, match="too small"):
        ensure_voice(NAME, tmp_path, opener=FakeOpener(files))   # default minimum: 1 MB
    assert list(tmp_path.iterdir()) == []


def test_http_error_is_voice_unavailable(tmp_path):
    with pytest.raises(VoiceUnavailable):
        ensure_voice(NAME, tmp_path, opener=FakeOpener({}))
    assert list(tmp_path.iterdir()) == []


def test_stale_part_files_and_half_installed_voices_are_replaced(tmp_path):
    _, _, files = served()
    (tmp_path / f"{NAME}.onnx.part").write_bytes(b"old garbage")
    (tmp_path / f"{NAME}.onnx").write_bytes(MODEL[:100])         # model present, config missing
    path = ensure_voice(NAME, tmp_path, opener=FakeOpener(files), min_onnx_bytes=1000)
    assert path.read_bytes() == MODEL
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{NAME}.onnx", f"{NAME}.onnx.json"]


def test_download_uses_a_generic_user_agent(tmp_path):
    _, _, files = served()
    seen = []

    class Spy(FakeOpener):
        def __call__(self, request, timeout=None):
            seen.append(request.get_header("User-agent"))
            return super().__call__(request, timeout)

    ensure_voice(NAME, tmp_path, opener=Spy(files), min_onnx_bytes=1000)
    assert seen and all(agent and "@" not in agent for agent in seen)
    assert piper_tts.VOICES_URL.startswith("https://huggingface.co/rhasspy/piper-voices/")
