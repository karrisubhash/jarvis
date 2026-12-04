"""Listening: fewer wrongly ignored requests, a way to see what was ignored, and a faint "Hey Jarvis" that is
confirmed by speech recognition instead of being lost. No microphone, no model."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.voice.assistant import (
    ACTIVE_SESSION_S,
    VoiceAssistant,
    VoiceIO,
    overheard_local_verdict,
    sounds_like_song,
    sounds_like_wake_phrase,
)

FRAME = 1280


# -- who a command was meant for -------------------------------------------------------------------------

@pytest.mark.parametrize("text, active, verdict", [
    ("Open Microsoft Store and update WhatsApp.", True, "pass"),      # the request that was thrown away
    ("Open Microsoft Store and update WhatsApp.", False, "ask"),      # nobody is talking to Jarvis: check first
    ("Send hi to Chandu", True, "pass"), ("Remind me to call mom at 5", True, "pass"),
    ("Take it easy", True, "ask"), ("Make it quick", True, "ask"),    # said to people too: still checked
    ("What's the weather in Pune?", True, "ask"), ("Is it raining", True, "ask"),
    ("It's better as well.", True, "ignore"), ("Hm?", True, "ignore"), ("", True, "ignore"),
    ("open " + "the thing " * 12, True, "ask"),                        # a rambling sentence is not a command
])
def test_a_clear_command_in_an_active_conversation_is_taken_at_its_word(text, active, verdict):
    assert overheard_local_verdict(text, active=active) == verdict


class FakeIO:
    def __init__(self, since=1e9):
        self.since, self.said, self.last_said = since, [], ""
        self.mic = SimpleNamespace(sample_rate=16000)

    def seconds_since_spoke(self):
        return self.since

    def say(self, text):
        self.said.append(text)

    def in_followup(self):
        return False


class RecordingAgent:
    def __init__(self):
        self.handled = []
        self.settings = SimpleNamespace(agent=SimpleNamespace(wake_word="hey jarvis"))
        self.cancel = SimpleNamespace(reset=lambda: None)

    def handle(self, text, cancel=None, ambient=False):
        self.handled.append(text)
        return SimpleNamespace(text="ok")


def make(io=None, classifier=None, **kw):
    echoed = []
    assistant = VoiceAssistant(RecordingAgent(), io or FakeIO(), wake=object(), chime=False, echo=echoed.append,
                               classifier=classifier, **kw)
    assistant.echoed = echoed
    return assistant


def test_a_command_right_after_jarvis_spoke_runs_without_asking_the_model():
    asked = []
    assistant = make(FakeIO(since=17), classifier=lambda heard, last: asked.append(heard) or False)
    assistant._process("Open Microsoft Store and update WhatsApp.", addressed=False)
    assert assistant.agent.handled == ["Open Microsoft Store and update WhatsApp."] and asked == []


def test_the_same_command_long_after_is_still_checked():
    asked = []
    assistant = make(FakeIO(since=ACTIVE_SESSION_S + 60), classifier=lambda heard, last: asked.append(heard) or False)
    assistant._process("Open the door for me", addressed=False)
    assert assistant.agent.handled == [] and asked == ["Open the door for me"]


def test_open_listening_acts_on_anything_that_is_more_than_a_stray_word():
    assistant = make(listening="open", classifier=lambda heard, last: False)
    assistant._process("It's better as well.", addressed=False)
    assistant._process("Hmm", addressed=False)
    assert assistant.agent.handled == ["It's better as well."]          # a lone word is still noise


def test_strict_listening_checks_everything_that_nobody_addressed():
    asked = []
    assistant = make(FakeIO(since=5), classifier=lambda heard, last: asked.append(heard) or True, listening="strict")
    assistant._process("Open Notepad", addressed=False)
    assert assistant.agent.handled == ["Open Notepad"]


def test_what_was_ignored_is_shown_remembered_and_can_be_asked_for():
    io = FakeIO()
    assistant = make(io)
    assistant._process("It's better as well.", addressed=False)
    assistant._process("Open the door for me", addressed=False)          # no classifier: starts like a request, runs
    assert "  (ignored: It's better as well.)" in assistant.echoed
    assistant._process("What did you ignore?", addressed=True)
    assert io.said[-1].startswith("I ignored: It's better as well") and "Say Jarvis first" in io.said[-1]
    assert assistant.agent.handled == ["Open the door for me"]           # the question itself went to no model


def test_nothing_ignored_is_said_plainly():
    io = FakeIO()
    make(io)._process("what did you miss", addressed=True)
    assert io.said == ["I haven't ignored anything lately."]


def test_old_ignored_speech_is_not_reported(monkeypatch):
    import app.voice.assistant as module

    io = FakeIO()
    assistant = make(io)
    assistant._note_ignored("something old")
    clock = module.time.monotonic()
    monkeypatch.setattr(module.time, "monotonic", lambda: clock + 3600)
    assistant._process("what did you ignore", addressed=True)
    assert io.said == ["I haven't ignored anything lately."]


def test_saying_jarvis_still_overrides_everything():
    assistant = make(classifier=lambda heard, last: False)
    assistant._process("Jarvis open the door for me", addressed=False)
    assert assistant.agent.handled == ["open the door for me"]


# -- speech that follows a reply -------------------------------------------------------------------------
# On 2026-12-04 background talk kept answering Jarvis's replies, each reply opened the follow-up window again,
# and a song's lyrics were taken as a request and typed into an open document.

SONG = "Saira, Saira, Chotana. Chotana. Vera, Vera, Beats, Beats, and Sanger. Chotana."


@pytest.mark.parametrize("text, song", [
    (SONG, True),
    ("la la la la la la", True),
    ("na na na hey hey hey goodbye", True),
    ("open the file and the folder and the app", False),
    ("it's very very cold in Delhi today", False),                   # one repeat is ordinary speech
    ("send hi to Nogzai", False), ("Yes yes", False), ("", False),
])
def test_what_sounds_like_a_song(text, song):
    assert sounds_like_song(text) is song


def followup_assistant(last_said, decision=False):
    asked = []
    io = FakeIO(since=5)
    io.last_said = last_said
    assistant = make(io, classifier=lambda heard, last: asked.append((heard, last)) or decision)
    return assistant, asked


def test_a_song_right_after_a_reply_is_not_a_request():
    assistant, asked = followup_assistant("Understood. How can I assist you?", decision=True)
    assistant._process(SONG, addressed=True, followup=True)
    assert assistant.agent.handled == [] and asked == [] and f"  (ignored: {SONG})" in assistant.echoed


def test_talk_after_a_reply_is_checked_with_what_jarvis_said():
    assistant, asked = followup_assistant("Top stories: one, two, three.", decision=False)
    assistant._process("I think you don't discuss about the color. I'm here to talk.", addressed=True,
                       followup=True)
    assert assistant.agent.handled == [] and asked[0][1] == "Top stories: one, two, three."
    assistant, _ = followup_assistant("It's 24 degrees in Pune.", decision=True)
    assistant._process("And in Delhi?", addressed=True, followup=True)
    assert assistant.agent.handled == ["And in Delhi?"]


def test_follow_ups_that_need_no_check():
    assistant, asked = followup_assistant("Which contact should I message?")
    assistant._process("Nagesh, on WhatsApp.", addressed=True, followup=True)      # a short answer to the question
    assistant._process("Open the placements folder in VS Code", addressed=True, followup=True)
    assistant._process("Jarvis, la la la la", addressed=True, followup=True)       # named: never second-guessed
    assert assistant.agent.handled == ["Nagesh, on WhatsApp.", "Open the placements folder in VS Code",
                                       "la la la la"]
    assert asked == []


def test_the_first_request_after_the_wake_word_is_never_second_guessed():
    assistant, asked = followup_assistant("Going to sleep.")
    assistant._process("My son's birthday is on Friday, it's a big one", addressed=True)
    assert assistant.agent.handled == ["My son's birthday is on Friday, it's a big one"] and asked == []


# -- a faint wake word -----------------------------------------------------------------------------------

@pytest.mark.parametrize("heard", ["Hey Jarvis.", "hey, Jarvis", "Jarvish", "Hey Jarvas", "A Jarvis", "OK Travis",
                                   "hey jar vis", "Charvis"])
def test_what_speech_recognition_makes_of_hey_jarvis(heard):
    assert sounds_like_wake_phrase(heard)


@pytest.mark.parametrize("heard", ["", "Thank you for watching.", "I'm going to bed.", "Travis is here",
                                   "we should serve this to the customer later today on the new server ok"])
def test_other_speech_is_not_the_wake_word(heard):
    assert not sounds_like_wake_phrase(heard)


class Wake:
    threshold = 0.25

    def __init__(self, scores):
        self.scores = list(scores)

    def score(self, frame):
        return self.scores.pop(0)

    def reset(self):
        pass


class Mic:
    sample_rate = 16000
    frame_samples = FRAME

    def read(self, timeout=1.0):
        return np.ones(FRAME, np.int16)

    def flush(self):
        pass


def waiting(scores, transcript):
    from app.voice.vad import NoiseTracker

    heard = []
    stt = SimpleNamespace(transcribe=lambda audio: heard.append(len(audio)) or transcript)
    io = SimpleNamespace(mic=Mic(), noise=NoiseTracker(), status=lambda s: None, stt=stt)
    agent = SimpleNamespace(settings=SimpleNamespace(agent=SimpleNamespace(wake_word="hey jarvis")))
    assistant = VoiceAssistant(agent, io, Wake(scores), chime=False, echo=lambda s: None)
    return assistant, heard


# a "hey jarvis" that peaks at 0.17 (under the 0.25 threshold), then a loud real one
FAINT = [0.0, 0.05, 0.14, 0.17, 0.12, 0.0, 0.0, 0.0, 0.9]


def test_a_faint_hey_jarvis_is_confirmed_by_speech_recognition():
    assistant, heard = waiting(FAINT, "Hey Jarvis.")
    assert assistant._await_activation() is True
    assert len(heard) == 1 and heard[0] <= int(2.6 * 16000)             # one short clip was transcribed


def test_a_faint_sound_that_is_not_jarvis_stays_asleep():
    assistant, heard = waiting(FAINT, "Thank you for watching.")
    assert assistant._await_activation() is True                       # woken only by the loud one at the end
    assert len(heard) == 1
    assert assistant.wake.scores == []


def test_confirmation_can_be_turned_off():
    assistant, heard = waiting(FAINT, "Hey Jarvis.")
    assistant.verify_wake = False
    assert assistant._await_activation() is True and heard == []


def test_a_broken_recogniser_never_breaks_waiting():
    assistant, _ = waiting(FAINT, "x")
    assistant.io.stt = SimpleNamespace(transcribe=lambda audio: (_ for _ in ()).throw(RuntimeError("offline")))
    assert assistant._await_activation() is True


def test_confirmation_is_not_repeated_every_few_frames():
    assistant, heard = waiting([0.0, 0.15, 0.0, 0.0, 0.0, 0.15, 0.0, 0.0, 0.0, 0.9], "background chatter")
    assistant._await_activation()
    assert len(heard) == 1                                              # the second near miss came within 2 s


def test_the_voice_io_tracks_how_long_since_it_spoke():
    io = VoiceIO.__new__(VoiceIO)
    io.last_said_end = 0.0
    assert io.seconds_since_spoke() == float("inf")
