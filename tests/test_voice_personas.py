"""The Jarvis / Siri voices: choosing one, remembering the choice, the online voice with its offline backup,
the phrase cache, and the `voice` tool. The online service is replaced by a fake; nothing is spoken."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from app.agent.cancellation import CancelToken
from app.tools.base import ToolContext
from app.tools.voice import VoiceTool
from app.voice.edge_voice import (
    MAX_CACHE_FILES,
    OFFLINE_RETRY_S,
    PERSONAS,
    SAMPLE_RATE,
    EdgeVoice,
    VoiceChoice,
    _resample,
    persona_key,
)


def ctx() -> ToolContext:
    return ToolContext(CancelToken(), 5.0)


# -- which voice -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("spoken, key", [
    ("jarvis", "jarvis"), ("the Jarvis voice", "jarvis"), ("Iron Man", "jarvis"), ("British", "jarvis"),
    ("Siri", "siri"), ("the Siri voice", "siri"), ("iPhone", "siri"), ("female", "siri"),
    ("Friday", "friday"), ("Irish", "friday"), ("British Siri", "siri_uk"), ("Indian", "indian"),
    ("neerja", "indian_female"), ("a robot", None), ("chrome", None), ("", None),
])
def test_what_people_call_a_voice(spoken, key):
    assert persona_key(spoken) == key


def test_the_jarvis_voice_is_the_calm_british_male_one():
    assert PERSONAS["jarvis"].voice == "en-GB-RyanNeural"
    assert PERSONAS["siri"].voice == "en-US-AriaNeural"
    assert PERSONAS["friday"].voice == "en-IE-EmilyNeural"


def test_speech_parameters_have_the_form_the_service_wants():
    choice = VoiceChoice(None, "jarvis", 0)
    assert choice.speech() == ("en-GB-RyanNeural", "-4%", "+0Hz")
    choice.rate = 20
    assert choice.speech()[1] == "+16%"
    choice.rate = -50
    assert choice.speech()[1] == "-50%"                          # clamped to what the service accepts


def test_the_choice_is_remembered_between_runs(tmp_path):
    path = tmp_path / "voice.json"
    choice = VoiceChoice(path, "jarvis", 0)
    assert choice.set("the Siri voice") == "This is Siri."
    assert choice.faster() == 10
    again = VoiceChoice(path, "jarvis", 0)                      # what was chosen wins over the settings file
    assert (again.key, again.voice_id, again.rate) == ("siri", "en-US-AriaNeural", 10)
    assert json.loads(path.read_text()) == {"persona": "siri", "rate": 10}


def test_any_english_neural_voice_can_be_named_but_nothing_else():
    choice = VoiceChoice(None)
    assert choice.set("en-AU-NatashaNeural") == "This is en-AU-NatashaNeural."
    assert choice.speech()[0] == "en-AU-NatashaNeural"
    for bad in ("de-DE-KatjaNeural", "en-GB-RyanNeural; rm -rf", "robot"):
        with pytest.raises(ValueError):
            choice.set(bad)
    assert choice.voice_id == "en-AU-NatashaNeural"             # a refused name changes nothing


def test_a_broken_voice_file_is_ignored(tmp_path):
    path = tmp_path / "voice.json"
    path.write_text("{nope", encoding="utf-8")
    assert VoiceChoice(path, "friday", 0).key == "friday"
    path.write_text(json.dumps({"persona": "../../evil", "rate": "fast"}), encoding="utf-8")
    assert VoiceChoice(path, "friday", 0).key == "friday"


def test_reset_goes_back_to_jarvis(tmp_path):
    choice = VoiceChoice(tmp_path / "v.json", "siri", 10)
    choice.reset()
    assert (choice.key, choice.rate) == ("jarvis", 0)


# -- the voice itself ------------------------------------------------------------------------------------

def pcm(n=2400, value=7):
    return np.full(n, value, dtype=np.int16)


class Fetcher:
    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def __call__(self, text, voice, rate, pitch, timeout_s):
        self.calls.append((text, voice, rate, pitch))
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FallbackVoice:
    """Stands in for the offline Piper voice (22.05 kHz)."""

    config = SimpleNamespace(sample_rate=22050)

    def __init__(self):
        self.said = []

    def synthesize(self, text, syn_config=None):
        self.said.append(text)
        yield SimpleNamespace(audio_int16_array=np.full(2205, 3, dtype=np.int16))


def say(voice, text="Hello there."):
    return [c.audio_int16_array for c in voice.synthesize(text)]


def test_the_online_voice_is_asked_for_the_chosen_persona():
    fetch = Fetcher(pcm())
    voice = EdgeVoice(VoiceChoice(None, "siri"), fetch=fetch)
    chunks = say(voice, "Good evening.")
    assert len(chunks) == 1 and chunks[0].dtype == np.int16 and voice.last_source == "network"
    assert fetch.calls == [("Good evening.", "en-US-AriaNeural", "+0%", "+0Hz")]
    assert voice.config.sample_rate == SAMPLE_RATE == 24000


def test_short_phrases_are_cached_and_then_cost_nothing(tmp_path):
    fetch = Fetcher(pcm())
    voice = EdgeVoice(VoiceChoice(None, "jarvis"), cache_dir=tmp_path, fetch=fetch)
    say(voice, "Done.")
    assert say(voice, "Done.")[0].shape == (2400,) and voice.last_source == "cache" and len(fetch.calls) == 1
    offline = EdgeVoice(VoiceChoice(None, "jarvis"), cache_dir=tmp_path, fetch=Fetcher(OSError("down")))
    assert say(offline, "Done.") and offline.last_source == "cache"       # works without the internet


def test_the_cache_is_per_voice_and_per_pace(tmp_path):
    fetch = Fetcher(pcm(), pcm())
    choice = VoiceChoice(None, "jarvis")
    voice = EdgeVoice(choice, cache_dir=tmp_path, fetch=fetch)
    say(voice, "Done.")
    choice.set("siri")
    say(voice, "Done.")
    choice.faster()
    say(voice, "Done.")
    assert len(fetch.calls) == 3


def test_long_replies_are_not_cached(tmp_path):
    voice = EdgeVoice(VoiceChoice(None), cache_dir=tmp_path, fetch=Fetcher(pcm()))
    say(voice, "word " * 40)
    assert list(tmp_path.glob("*.npy")) == []


def test_the_cache_stays_small(tmp_path):
    voice = EdgeVoice(VoiceChoice(None), cache_dir=tmp_path, fetch=Fetcher(pcm(100)))
    for i in range(MAX_CACHE_FILES + 30):
        say(voice, f"Phrase number {i}.")
    assert len(list(tmp_path.glob("*.npy"))) <= MAX_CACHE_FILES


def test_a_damaged_cache_file_is_ignored(tmp_path):
    fetch = Fetcher(pcm())
    voice = EdgeVoice(VoiceChoice(None), cache_dir=tmp_path, fetch=fetch)
    say(voice, "Done.")
    for f in tmp_path.glob("*.npy"):
        f.write_bytes(b"not numpy")
    assert say(voice, "Done.") and len(fetch.calls) == 2


def test_when_the_online_voice_fails_the_offline_one_speaks():
    fallback = FallbackVoice()
    voice = EdgeVoice(VoiceChoice(None), fallback=fallback, fetch=Fetcher(OSError("no route")))
    chunks = say(voice)
    assert voice.last_source == "fallback" and fallback.said == ["Hello there."]
    assert chunks[0].size == round(2205 * 24000 / 22050)                   # brought to the same sample rate


def test_after_two_failures_it_stops_trying_for_a_while_then_tries_again():
    now = [100.0]
    fetch = Fetcher(OSError("down"), OSError("down"), pcm())
    voice = EdgeVoice(VoiceChoice(None), fallback=FallbackVoice(), fetch=fetch, clock=lambda: now[0])
    say(voice), say(voice)
    assert len(fetch.calls) == 2 and voice.offline()
    say(voice)
    assert len(fetch.calls) == 2                                           # not even tried: no timeout to wait for
    now[0] += OFFLINE_RETRY_S + 1
    say(voice)
    assert len(fetch.calls) == 3 and voice.last_source == "network" and not voice.offline()


def test_one_failure_in_a_row_does_not_switch_voices_for_good():
    fetch = Fetcher(OSError("blip"), pcm())
    voice = EdgeVoice(VoiceChoice(None), fallback=FallbackVoice(), fetch=fetch)
    say(voice)
    say(voice)
    assert voice.last_source == "network" and not voice.offline()


def test_with_no_backup_a_failure_is_silence_not_a_crash():
    voice = EdgeVoice(VoiceChoice(None), fetch=Fetcher(RuntimeError("boom")))
    assert say(voice) == []


def test_resampling_keeps_the_length_in_time():
    one_second = np.zeros(22050, dtype=np.int16)
    assert _resample(one_second, 22050).size == 24000
    assert _resample(one_second, 24000) is one_second


# -- through the real playback pipeline ------------------------------------------------------------------

def test_the_playback_pipeline_plays_the_online_voice():
    from app.voice.piper_tts import PiperSpeaker
    from tests.test_piper_tts import FakeSink

    sinks = []

    def sink_factory(rate):
        sink = FakeSink(rate)
        sinks.append(sink)
        return sink

    fetch = Fetcher(pcm(2400, 5))
    speaker = PiperSpeaker(cancel=CancelToken(), voice=EdgeVoice(VoiceChoice(None), fetch=fetch), sink_factory=sink_factory)
    try:
        speaker.say("Good evening. All systems are online.")
    finally:
        speaker.close()
    assert sinks and sinks[0].rate == 24000
    assert [c[0] for c in fetch.calls if c[0] != "Hello."] == ["Good evening.", "All systems are online."]
    assert sum(w[2] for w in sinks[0].writes) >= 2 * 2400                    # both sentences were played


# -- the voice tool --------------------------------------------------------------------------------------

def test_the_voice_tool_changes_the_voice_and_says_who_is_speaking():
    choice = VoiceChoice(None)
    tool = VoiceTool(choice)
    A = tool.Args
    assert tool.execute(A(action="set", name="siri"), ctx()).message == "This is Siri."
    assert choice.voice_id == "en-US-AriaNeural"
    assert tool.execute(A(action="status"), ctx()).message == "I'm using the Siri voice."
    assert tool.execute(A(action="faster"), ctx()).message == "Speaking faster."
    assert tool.execute(A(action="reset"), ctx()).message.startswith("Back to my usual voice")
    assert choice.key == "jarvis" and choice.rate == 0


def test_the_voice_tool_refuses_unknown_voices_and_missing_names():
    tool = VoiceTool(VoiceChoice(None))
    miss = tool.execute(tool.Args(action="set", name="a robot"), ctx())
    assert not miss.ok and "Try Jarvis, Friday, or Siri" in miss.message
    assert not tool.execute(tool.Args(action="set"), ctx()).ok


def test_the_voice_tool_has_a_limit_on_how_fast_it_goes():
    tool = VoiceTool(VoiceChoice(None, rate=50))
    assert tool.execute(tool.Args(action="faster"), ctx()).message == "That's as fast as I go."
    assert "Jarvis" in tool.execute(tool.Args(action="list"), ctx()).message


def test_the_tool_says_when_the_offline_voice_cannot_change():
    tool = VoiceTool(VoiceChoice(None), engine="piper")
    assert "tts_engine" in tool.execute(tool.Args(action="set", name="friday"), ctx()).message


# -- the quiet warm-up of the usual replies ---------------------------------------------------------------

def test_the_usual_replies_are_fetched_quietly_once(tmp_path):
    from app.voice.edge_voice import WARM_PHRASES, warm_cache

    fetch = Fetcher(pcm())
    voice = EdgeVoice(VoiceChoice(None), cache_dir=tmp_path, fetch=fetch)
    pauses = []
    first = warm_cache(voice, delay_s=5, sleep=pauses.append)
    assert first >= len(WARM_PHRASES) and pauses[0] == 5 and len(pauses) == first + 1
    calls = len(fetch.calls)
    assert warm_cache(voice, delay_s=0, sleep=lambda s: None) == 0        # already cached: nothing fetched again
    assert len(fetch.calls) == calls


def test_the_warm_up_stops_when_the_online_voice_is_not_working(tmp_path):
    from app.voice.edge_voice import warm_cache

    fetch = Fetcher(OSError("blocked"))
    voice = EdgeVoice(VoiceChoice(None), cache_dir=tmp_path, fallback=FallbackVoice(), fetch=fetch)
    assert warm_cache(voice, delay_s=0, sleep=lambda s: None) == 0
    assert len(fetch.calls) == 1 and list(tmp_path.glob("*.npy")) == []   # nothing from the backup voice is cached
