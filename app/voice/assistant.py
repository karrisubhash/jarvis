"""Voice front-end: wake word -> listen -> STT -> agent -> TTS -> back to waiting (README §11-12).

This thread owns the microphone and the speaker. Requests run on worker threads (see
`app.agent.tasks`): this loop waits for one for a few seconds, and a request that is still
busy moves to the background so the next one can be taken. Finished background requests are
announced, and questions that need a yes or no are asked, from this loop.
"""

from __future__ import annotations

import collections
import logging
import re
import threading
import time
from dataclasses import replace
from typing import Any, Callable

import numpy as np

from app.agent.brain import Agent
from app.agent.tasks import ConfirmationBroker, Run, TaskRunner, parse_task_command
from app.config.settings import VoiceSettings
from app.security.confirmation import Answer, ConfirmationRequest, interpret_answer
from app.voice.audio import Microphone
from app.voice.stt import SpeechToText
from app.voice.tts import Speaker
from app.voice.vad import EndpointConfig, Endpointer, EndpointState, NoiseTracker, SpeechDetector
from app.voice.wakeword import WakeWordDetector

log = logging.getLogger("jarvis.voice")

_STOP = {"stop", "cancel", "never mind", "nevermind", "forget it", "stop it"}
# Back to waiting for the wake word (Jarvis keeps running).
_SLEEP = {"go to sleep", "go back to sleep", "sleep", "sleep mode", "go to sleep mode", "you can sleep",
          "you can go to sleep", "stop listening", "that s all", "thats all", "that will be all",
          "goodnight", "good night", "put jarvis to sleep", "put yourself to sleep"}
# Quit Jarvis entirely.
_EXIT = {"exit", "quit", "goodbye", "bye", "bye bye", "shut down", "shut yourself down", "shut down jarvis",
         "turn off", "turn yourself off"}
# Acknowledgements answered locally - sending "Okay." to the model would waste a call.
_THANKS = {"thanks", "thank you", "thank you so much", "thanks a lot", "thank you very much", "cheers"}
_ACK = _THANKS | {"okay", "ok", "alright", "all right", "cool", "great", "nice", "good", "got it", "fine",
                  "perfect", "awesome", "understood", "sounds good", "okay cool", "very good"}
_LEAD = re.compile(r"^(?:(?:hey|hi|ok|okay|yo)\s+)?(?:jarvis\s+)?(?:(?:ok|okay|please|thanks|thank you)\s+)*")
_TRAIL = re.compile(r"(?:\s+(?:jarvis|now|please|thanks|thank you))+$")
# What speech recognition writes for "Hey Jarvis" (it is often heard with an accent, or half cut off).
_WAKE_SOUNDS = r"j[ae]r+[vw][iey][sz]h?|j[ae]r[vw]as|charvis|harvis|garvis|yarvis|jar\s?vis|jaar?vis|jav[iey]s"
# "Hey Jarvis, open Notepad" said while already awake: the request is "open Notepad". A misheard name counts too:
# on 2026-12-08 a lone "Jervis" was sent to the model as a request instead of being answered "Yes?".
_WAKE_PREFIX = re.compile(rf"^\s*(?:(?:hey|hi|ok|okay)[\s,]+)?(?:{_WAKE_SOUNDS})\b[\s,.!?:;-]*", re.IGNORECASE)
# Single words that are real commands. Any other lone word heard while Jarvis is just
# listening in the open ("No.", "Umm", "Hm?") is background noise, not a request.
_ONE_WORD_COMMANDS = {"mute", "unmute", "pause", "play", "resume", "next", "previous", "skip", "lock",
                      "volume", "brightness", "time", "date", "battery", "status", "help", "screenshot",
                      "louder", "quieter", "brighter", "darker"}
# Shorter than this (of actual speech) is a cough or a click, not a request.
_MIN_VOICED_MS = 240


def control_command(text: str) -> str | None:
    """Fixed phrases handled without the LLM: 'stop', 'sleep', 'exit', 'thanks', 'ack' or None.
    'OK Jarvis, go to sleep.' and 'Go to sleep now, Jarvis.' both mean 'sleep'."""
    whole = " ".join(re.sub(r"[^a-z ]+", " ", text.lower()).split())
    whole = re.sub(r"^(?:(?:hey|hi)\s+)?jarvis\s+|\s+jarvis$", "", whole).strip()
    if whole in _THANKS:
        return "thanks"
    if whole in _ACK:
        return "ack"
    phrase = _TRAIL.sub("", _LEAD.sub("", whole)).strip()
    for candidate in (phrase, _drop_filler(phrase)):
        if candidate in _EXIT:
            return "exit"
        if candidate in _SLEEP:
            return "sleep"
        if candidate in _STOP:
            return "stop"
    return None


# "Stop. You go to sleep." / "Can you just go to sleep now": filler around the command is ignored.
_FILLER = {"stop", "you", "can", "could", "would", "just", "now", "please", "ok", "okay", "hey", "and", "then",
           "jarvis", "will"}


def _drop_filler(phrase: str) -> str:
    return " ".join(w for w in phrase.split() if w not in _FILLER)


# A sentence that stops on one of these isn't finished: the speaker paused to think.
_DANGLING = {"to", "and", "the", "a", "an", "for", "with", "of", "by", "but", "or", "if",
             "because", "that", "saying", "say", "says", "from", "into", "then", "so", "my", "his",
             "her", "their", "our", "your", "as", "than", "also", "named", "called", "whether"}
# These end complete commands too ("turn it on", "what's my battery at", "the weather like"): they only dangle
# after a verb that needs an object.
_DANGLES_AFTER_VERB = re.compile(
    r"\b(?:look(?:ing)?|talk(?:ing)?|think(?:ing)?|tell|told|ask|remind|text|message|email|write|search|type|meet|"
    r"wait)\b(?:\s+\w+)?\s+(?:at|in|on|about)$|\b(?:would|i'd|you'd|we'd)\s+like$")


def ends_mid_sentence(text: str) -> bool:
    """True when the request breaks off mid-sentence ("send a message to"), so more is coming."""
    words = re.sub(r"[^a-z' ]+", " ", text.lower()).split()
    if len(words) < 2:
        return False
    return words[-1] in _DANGLING or _DANGLES_AFTER_VERB.search(" ".join(words)) is not None


# Words a request to an assistant starts with. Speech that doesn't (a remark, a story, a fragment)
# isn't worth even a tiny model call when nobody addressed Jarvis.
_REQUEST_STARTS = {
    "open", "close", "launch", "start", "run", "play", "pause", "resume", "stop", "skip", "next", "previous",
    "mute", "unmute", "set", "turn", "increase", "decrease", "raise", "lower", "volume", "brightness", "search",
    "google", "look", "find", "show", "go", "switch", "lock", "send", "text", "message", "call", "email", "write",
    "type", "create", "make", "save", "delete", "rename", "copy", "paste", "click", "scroll", "press", "read",
    "check", "tell", "what", "whats", "who", "whos", "when", "where", "which", "how", "why", "is", "are", "do",
    "does", "can", "could", "would", "will", "please", "remind", "remember", "take", "list", "give", "get",
    "bring", "explain", "define", "translate", "calculate", "convert", "weather", "time", "battery", "wake",
}
_OPENERS = re.compile(r"^(?:(?:ok|okay|so|and|now|then|hey|just|also|jarvis)\s+)+", re.I)
# Verbs that almost only ever start a command to an assistant. Said while Jarvis is awake, "Open Microsoft Store
# and update WhatsApp" is a request even if nobody said "Jarvis" first: asking a small model whether it was
# meant for Jarvis only ever got such commands thrown away (it did, on 2026-11-18). Looser verbs ("take",
# "make", "tell", "what", "is") are also said to other people, so those are still checked.
_STRONG_IMPERATIVES = {
    "open", "close", "launch", "play", "pause", "resume", "skip", "mute", "unmute", "set", "turn", "increase",
    "decrease", "raise", "lower", "search", "google", "switch", "lock", "send", "text", "message", "call", "email",
    "type", "create", "save", "delete", "rename", "copy", "paste", "click", "scroll", "press", "remind", "add",
    "convert", "calculate", "cancel", "update", "install", "download", "remember", "forget", "snooze", "whatsapp",
}
_MAX_COMMAND_WORDS = 18


ACTIVE_SESSION_S = 120.0     # a conversation is "active" for this long after Jarvis last spoke


def overheard_local_verdict(text: str, active: bool = False) -> str:
    """What to do with speech nobody addressed to Jarvis, before any model is asked:
    'ignore' (not a request), 'pass' (a clear command) or 'ask' (sounds like a request or question; a tiny
    model call decides whether it really was meant for Jarvis). `active` = in the middle of a conversation
    with Jarvis, when an unmistakable command ("open ...", "send ...") is taken at its word."""
    words = re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("’", "'")).split()
    if not words:
        return "ignore"
    if len(words) == 1:
        return "pass" if words[0] in _ONE_WORD_COMMANDS else "ignore"
    first = _OPENERS.sub("", " ".join(words)).split(" ", 1)[0].replace("'", "")
    if active and first in _STRONG_IMPERATIVES and len(words) <= _MAX_COMMAND_WORDS:
        return "pass"
    return "ask" if first in _REQUEST_STARTS else "ignore"


def sounds_like_song(text: str) -> bool:
    """Lyrics or chanting, not a request: words repeated back to back more than once ("Oh oh, moonlight.
    Moonlight. Ride, ride" - in real use a song's lyrics were typed into an open document), or a long stretch
    made of a few words over and over."""
    words = re.sub(r"[^\w' ]+", " ", text.lower()).split()
    if len(words) < 4:
        return False
    repeats = sum(1 for a, b in zip(words, words[1:]) if a == b)
    return repeats >= 2 or (len(words) >= 8 and len(set(words)) / len(words) < 0.5)


_WAKE_PHRASE =re.compile(rf"\b(?:{_WAKE_SOUNDS})\b|\b(?:hey|hi|ok|okay)[\s,.]+travis\b", re.I)
_ASK_IGNORED = {"what did you ignore", "what did you miss", "what did you just ignore", "what did you just miss",
                "what did you hear", "what have you ignored", "what have you missed", "what did you not hear",
                "what did you ignore just now", "what did you miss just now"}


def sounds_like_wake_phrase(text: str) -> bool:
    """True if the transcript contains 'Jarvis' (or what speech recognition makes of it). Only used to
    confirm a wake word that was heard faintly, so a short clip with the name in it is enough."""
    return bool(text) and len(text.split()) <= 8 and _WAKE_PHRASE.search(text) is not None


def strip_wake_phrase(text: str) -> str:
    return _WAKE_PREFIX.sub("", text, count=1).strip()


def looks_like_chatter(text: str) -> bool:
    """A lone word that isn't a command: not worth a model call when nobody addressed Jarvis."""
    words = re.sub(r"[^a-z' ]+", " ", text.lower()).split()
    return len(words) <= 1 and (not words or words[0] not in _ONE_WORD_COMMANDS)


def is_ignore(reply: str) -> bool:
    """The model's way of saying 'that wasn't meant for me' (offered only for overheard speech)."""
    return reply.strip().strip(".!").upper() == "IGNORE"


class VoiceIO:
    """Speaking and listening, shared by the main loop and the voice confirmer."""

    def __init__(self, mic: Microphone, speaker: Speaker, stt: SpeechToText, settings: VoiceSettings,
                 status: Callable[[str], None] = lambda s: None, vad: SpeechDetector | None = None):
        self.mic = mic
        self.speaker = speaker
        self.stt = stt
        self.settings = settings
        self.status = status
        self.vad = vad
        self.noise = NoiseTracker()
        self.last_said = ""
        self.last_said_end = 0.0   # monotonic time Jarvis last finished speaking (0 = never)
        # Listening while speaking, so the user can cut Jarvis off (app.voice.bargein); None = off.
        self.barge_in: Any = None
        self.interrupted: str | None = None  # how the last say() was cut off: 'wake', 'stop' or None
        self._endpoint = EndpointConfig(
            frame_ms=mic.frame_ms,
            listen_timeout_s=settings.listen_timeout_s,
            silence_ms=settings.silence_ms,
            max_utterance_s=settings.max_utterance_s,
            vad_start=settings.vad_start,
            vad_end=settings.vad_end,
        )

    def say(self, text: str, interruptible: bool = True) -> str | None:
        """Speak and wait until it's said. With barge-in on, the microphone is watched meanwhile: if the user
        says "stop" or calls Jarvis, it stops talking at once. Returns how it was cut off ('wake' = listen
        for a request, 'stop') or None when it was said to the end; also kept in `interrupted`."""
        monitor = self.barge_in if interruptible else None
        self.interrupted = None
        if monitor is None:
            self.speaker.say(text, wait=True)
        else:
            self.mic.flush()  # only what is heard while this is said
            finished = threading.Event()

            def speak() -> None:
                try:
                    self.speaker.say(text, wait=True)
                finally:
                    finished.set()

            threading.Thread(target=speak, name="say", daemon=True).start()
            try:
                self.interrupted = monitor.watch(text, finished.is_set)
            except Exception:
                log.exception("Barge-in monitor failed; finishing the sentence without it")
                finished.wait(60)
            if self.interrupted is not None:
                self.speaker.stop()
                finished.wait(2.0)
                self.echo_interrupted(text)
        self.mic.flush()  # don't let Jarvis hear itself
        self.last_said = text
        self.last_said_end = time.monotonic()
        return self.interrupted

    def echo_interrupted(self, text: str) -> None:
        log.info("Stopped talking (%s) during: %r", self.interrupted, text[:80])
        self.status("stopped talking - listening" if self.interrupted == "wake" else "stopped talking")

    def seconds_since_spoke(self) -> float:
        """How long since Jarvis last finished speaking (infinity if it hasn't)."""
        return time.monotonic() - self.last_said_end if self.last_said_end else float("inf")

    def in_followup(self) -> bool:
        """True shortly after Jarvis finished speaking: what is said now is most likely the user's
        answer or next request (longer after Jarvis asked a question)."""
        if not self.last_said_end:
            return False
        question = self.last_said.rstrip().endswith("?")
        window = self.settings.followup_question_window_s if question else self.settings.followup_window_s
        return time.monotonic() - self.last_said_end <= window

    def record(self, status: str = "listening", interrupt: Callable[[], bool] | None = None,
               timeout_s: float | None = None) -> np.ndarray | None:
        """Record one utterance. None if nobody started speaking in time, if it was only a
        click or cough, or if `interrupt()` became true before anyone spoke."""
        self.status(status)
        if self.vad is not None:
            self.vad.reset()
        config = self._endpoint if timeout_s is None else replace(self._endpoint, listen_timeout_s=timeout_s)
        endpointer = Endpointer(config, noise_floor=self.noise.level, vad=self.vad)
        silence = np.zeros(self.mic.frame_samples, dtype=np.int16)
        stall_frames = max(1, round(1000 / config.frame_ms))   # a read that timed out waited a full second
        while True:
            frame = self.mic.read(timeout=1.0)
            if frame is None:
                frames = [silence] * stall_frames
            else:
                if endpointer.state is EndpointState.WAITING:
                    self.noise.update(frame)  # keep the noise floor current during long conversations
                frames = [frame]
            for item in frames:
                state = endpointer.push(item)
                if state is not EndpointState.WAITING and state is not EndpointState.SPEAKING:
                    break
            if state is EndpointState.TIMEOUT:
                return None
            if state is EndpointState.DONE:
                break
            if interrupt is not None and state is EndpointState.WAITING and interrupt():
                return None  # never cut in on someone who has started talking
        if endpointer.voiced_ms < _MIN_VOICED_MS:
            log.info("Ignored a %d ms sound (not speech)", endpointer.voiced_ms)
            return None
        return endpointer.audio()

    def _transcribe(self, audio: np.ndarray) -> str:
        self.status("transcribing")
        started = time.perf_counter()
        try:
            text = self.stt.transcribe(audio)
        except Exception:  # nothing the recogniser does may end the voice session
            log.exception("Speech recognition failed")
            text = ""
        log.info("STT %.1fs of audio in %d ms: %r", audio.size / self.mic.sample_rate,
                 (time.perf_counter() - started) * 1000, text)
        return text

    def listen(self, status: str = "listening", interrupt: Callable[[], bool] | None = None,
               allow_continue: bool = True) -> str | None:
        """Record and transcribe. None = no speech; '' = speech that couldn't be understood.
        If the request breaks off mid-sentence ("send a message to"), wait briefly for the rest
        and transcribe it all together, instead of acting on half of it."""
        audio = self.record(status, interrupt)
        if audio is None:
            return None
        text = self._transcribe(audio)
        wait = self.settings.continue_wait_s
        if allow_continue and wait > 0 and text and ends_mid_sentence(text):
            log.info("Request ends mid-sentence (%r); waiting %.1f s for the rest", text, wait)
            more = self.record("listening", timeout_s=wait)
            if more is not None:
                gap = np.zeros(int(0.2 * self.mic.sample_rate), dtype=np.int16)
                text = self._transcribe(np.concatenate([audio, gap, more])) or text
        return text


class VoiceConfirmer:
    """Asks for confirmation out loud; anything but a clear yes is a no."""

    def __init__(self, io: VoiceIO, echo: Callable[[str], None] = print):
        self.io = io
        self.echo = echo

    def confirm(self, request: ConfirmationRequest) -> Answer:
        self.echo(f"  ! {request.question}")
        self.io.say(request.question)
        for attempt in range(2):
            answer_text = self.io.listen(allow_continue=False)
            if answer_text:
                self.echo(f"You: {answer_text}")
            answer = interpret_answer(answer_text)
            if answer.verdict != "unclear":
                log.info("Confirmation answer %r -> %s%s", answer_text, answer.verdict,
                         " (with a correction)" if answer.extra else "")
                return answer
            if attempt == 0:
                # They may not have heard it ("What?"), or someone else spoke: ask the question again.
                log.info("Confirmation answer %r -> unclear; asking again", answer_text)
                self.io.say(f"Sorry. {request.question} Please say yes or no.")
        self.io.say("I'll take that as a no.")
        return Answer("no")


class VoiceAssistant:
    """Wake word -> request(s) -> back to sleep.

    In conversation mode one "Hey Jarvis" starts a session: Jarvis keeps listening for
    requests until told "go to sleep" (or after `idle_sleep_s` without speech). Without it,
    every request needs the wake word.

    With a `runner`, requests run on worker threads and slow ones continue in the background.
    """

    def __init__(self, agent: Agent, io: VoiceIO, wake: WakeWordDetector | None, name: str = "Jarvis",
                 chime: bool = True, echo: Callable[[str], None] = print,
                 conversation: bool = True, idle_sleep_s: float = 300.0,
                 runner: TaskRunner | None = None, broker: ConfirmationBroker | None = None,
                 background_after_s: float = 6.0,
                 classifier: Callable[[str, str], bool | None] | None = None,
                 organizer: Any = None, listening: str = "balanced", verify_wake: bool = True):
        # organizer: timers, alarms and reminders that fall due are spoken from this loop
        self.organizer = organizer
        self._due_routines: list[Any] = []   # scheduled routines whose time has come, not started yet
        self._routines_checked = 0.0
        # How much of what is heard while awake counts as a request (see VoiceSettings.listening)
        self.listening = listening if listening in ("strict", "balanced", "open") else "balanced"
        # A wake word that scored too low is confirmed by transcribing the last moment of audio
        self.verify_wake = verify_wake
        self._ring: collections.deque[np.ndarray] = collections.deque(maxlen=40)    # ~3 s of microphone frames
        self._last_verify = 0.0
        self._ignored: collections.deque[tuple[float, str]] = collections.deque(maxlen=6)
        # classifier(heard, last_reply) -> True (a request for Jarvis), False (not), None (can't tell)
        self.classifier = classifier
        self.agent = agent
        self.io = io
        self.wake = wake
        self.name = name
        self.chime = chime
        self.echo = echo
        self.conversation = conversation and wake is not None  # push-to-talk is one request per Enter
        self.idle_sleep_s = idle_sleep_s
        self.runner = runner
        self.broker = broker
        self.background_after_s = background_after_s
        self._task_started = 0.0
        self._announced = False
        self._ignored_this_turn = False   # the last request was dropped: it doesn't keep Jarvis awake
        self._mic_warned = False
        self._awake = False                       # in a conversation session (listening without the wake word)
        self._sleep_requested = threading.Event()  # "go to sleep" sent from the phone

    # -- agent events: without a runner, say "working on it" for slow requests (README §47)
    def on_agent_event(self, event: str, data: dict[str, Any]) -> None:
        if getattr(data.get("task"), "origin", ""):
            return  # sent from the phone: nothing to say out loud at the PC
        if self.runner is not None:
            self.runner.on_event(event, data)
            return
        if event == "task_started":
            self._task_started = time.monotonic()
            self._announced = False
        elif event == "tool_started" and not self._announced and time.monotonic() - self._task_started > 4:
            self._announced = True
            self.io.speaker.say("Working on it.", wait=False)

    def run(self) -> None:
        self.io.mic.start()
        try:
            self.io.say(f"{self.name} online.")
            while True:
                try:
                    if not self._take_wake_interrupt() and not self._await_activation():
                        break
                    outcome = self._session() if self.conversation else self._single_request()
                except Exception:
                    log.exception("The voice loop hit an error; carrying on")
                    time.sleep(1.0)    # a fault that repeats must not spin
                    continue
                if outcome == "exit":
                    break
        finally:
            if self.runner is not None:
                self.runner.cancel_all("Jarvis is shutting down")
            self.io.mic.stop()

    def _single_request(self) -> str | None:
        text = self.io.listen()
        if text is None:
            return None
        if not text:
            self.io.say("Sorry, I didn't catch that.")
            return None
        return self._process(text)

    def request_sleep(self) -> str:
        """'Go to sleep' sent from somewhere else (the phone): stop listening at the PC, as if it had been said
        here. The session ends at its next quiet moment, and anything heard meanwhile is dropped. Returns what to
        tell the sender."""
        wake = self.agent.settings.agent.wake_word
        if not self._awake:
            return f'I\'m already asleep at the PC. Say "{wake}" there when you need me.'
        self._sleep_requested.set()
        return f'Going to sleep: I\'ve stopped listening at the PC. Say "{wake}" there when you need me.'

    def _session(self) -> str:
        """Keep taking requests until 'go to sleep', 'goodbye' or a long silence."""
        self._sleep_requested.clear()  # asked before this session began
        self._awake = True
        try:
            return self._session_loop()
        finally:
            self._awake = False

    def _asked_to_sleep(self) -> bool:
        if not self._sleep_requested.is_set():
            return False
        self._sleep_requested.clear()
        log.info("Going to sleep (asked from the phone)")
        self.io.say("Going to sleep.")
        return True

    def _session_loop(self) -> str:
        last_activity = time.monotonic()
        first = True  # the first request after the wake word is meant for Jarvis
        self._warm_connection()
        while True:
            if self._asked_to_sleep():
                return "sleep"
            self._service_safely()
            if self._take_wake_interrupt():
                first = True  # the user called Jarvis while it was talking: what follows is for Jarvis
            self.io.mic.flush()  # nothing captured while Jarvis was busy or talking
            try:
                text = self.io.listen('awake - say "go to sleep" when done', interrupt=self._has_work)
            except Exception:
                log.exception("Listening failed; trying again")
                time.sleep(0.5)
                continue
            if self.runner is not None and self.runner.active():
                last_activity = time.monotonic()  # busy is not idle
            if self._asked_to_sleep():
                if text:
                    log.info("Dropped %r: heard after being asked to go to sleep", text)
                return "sleep"
            if text is None:  # nobody spoke (or there is something to announce)
                self._microphone_lost()
                if self.idle_sleep_s and time.monotonic() - last_activity >= self.idle_sleep_s:
                    log.info("Conversation idle for %.0f s; going to sleep", self.idle_sleep_s)
                    self.io.say("Going to sleep.")
                    return "sleep"
                continue
            if not text:
                # Background noise or speech that couldn't be made out. Saying "sorry" every
                # time would make an always-listening assistant chatty, so stay quiet.
                continue
            # Meant for Jarvis: the first request, or one that follows Jarvis's last words closely
            # (an answer to its question, "and in Delhi?"). Everything else was merely overheard.
            followup = not first and self.io.in_followup()
            try:
                outcome = self._process(text, addressed=first or followup, followup=followup)
            except Exception:
                log.exception("Handling %r failed; carrying on", text)
                self._say_failure()
                outcome = None
            if outcome in ("sleep", "exit"):
                return outcome
            first = self._take_wake_interrupt()
            if not self._ignored_this_turn:
                last_activity = time.monotonic()  # only a request that was acted on keeps Jarvis awake

    def _service_safely(self) -> None:
        """`_service_background` for the voice loop: a timer that can't be saved, a routine or an announcement
        that fails must not end the session."""
        try:
            self._service_background()
        except Exception:
            log.exception("Announcing background work failed; carrying on")

    def _say_failure(self) -> None:
        try:
            self.io.say("Something went wrong with that request.")
        except Exception:
            log.exception("Could not say that a request failed")

    def _microphone_lost(self) -> None:
        """Say once that the microphone has stopped delivering sound (see Microphone.dead), and again only
        after it has come back and gone away again."""
        if not getattr(self.io.mic, "dead", False):
            self._mic_warned = False
        elif not self._mic_warned:
            self._mic_warned = True
            log.error("The microphone is not delivering any sound")
            self.echo(f"{self.name}: I can't hear the microphone.")
            self.io.say("I can't hear the microphone.")

    def _take_wake_interrupt(self) -> bool:
        """True (once) if the user cut Jarvis off by calling it ("Hey Jarvis" / "Jarvis, ..." while it
        talked): beep and listen for a request, as after the wake word."""
        if getattr(self.io, "interrupted", None) != "wake":
            return False
        self.io.interrupted = None
        if self.chime:
            threading.Thread(target=_beep, daemon=True).start()
        return True

    def _process(self, text: str, addressed: bool = True, followup: bool = False) -> str | None:
        """Handle one transcribed request. Returns 'sleep' or 'exit' to leave the session.
        `addressed` is False for speech merely overheard while Jarvis is awake. `followup`: it counts as
        addressed only because it came soon after Jarvis spoke, so it gets a light check (see _plausible_followup)."""
        self.echo(f"You: {text}")
        self._ignored_this_turn = False
        command = control_command(text)
        meant_for_jarvis = addressed or _WAKE_PREFIX.match(text) is not None or re.search(r"\bjarvis\b", text, re.I)
        if command in ("exit", "sleep", "stop") and not meant_for_jarvis:
            log.info("Ignored %r: a %s command that nobody addressed to Jarvis", text, command)
            self._note_ignored(text)  # "okay, bye" on someone's phone call must not quit Jarvis
            return None
        if command == "exit":
            self.io.say("Goodbye.")
            return "exit"
        if command == "sleep":
            log.info("Going to sleep on request")
            self.io.say(f'Going to sleep. Say "{self.agent.settings.agent.wake_word}" when you need me.')
            return "sleep"
        if command == "stop":
            self._stop_everything()
            return None
        if command == "thanks":
            self.io.say("You're welcome.")
            return None
        if command == "ack":
            self._ignored_this_turn = not meant_for_jarvis
            return None  # "okay" after a reply: nothing to do, keep listening

        if " ".join(re.sub(r"[^a-z ]+", " ", strip_wake_phrase(text).lower()).split()) in _ASK_IGNORED:
            self.io.say(self._say_ignored())
            return None

        direct = _WAKE_PREFIX.match(text) is not None
        request = strip_wake_phrase(text)
        if not request:  # just "Jarvis?"
            self.io.say("Yes?")
            return None

        if self.runner is not None:
            task_command = parse_task_command(request)
            if task_command is not None:
                if task_command[0] != "status" and not meant_for_jarvis:
                    log.info("Ignored %r: a task command that nobody addressed to Jarvis", text)
                    self._note_ignored(text)
                    return None
                self._task_command(*task_command)
                return None

        named = direct or re.search(r"\bjarvis\b", text, re.I) is not None
        overheard = not addressed and not named and self.listening != "open"
        if overheard and not self._worth_answering(request):
            return None
        if followup and not named and self.listening != "open" and not self._plausible_followup(request):
            return None
        if not addressed and not direct and self.listening == "open" and looks_like_chatter(request):
            self._note_ignored(request)
            return None
        self._dispatch(request)
        return None

    def _worth_answering(self, request: str) -> bool:
        """Speech nobody addressed to Jarvis: a TV, other people, a fragment. Most is dropped by
        cheap local rules; what sounds like a request is checked by a tiny model call that sees what
        Jarvis last said. It never reaches the quick path or the tool-carrying model unless it passes."""
        since_spoke = getattr(self.io, "seconds_since_spoke", lambda: float("inf"))()
        verdict = overheard_local_verdict(request, active=since_spoke <= ACTIVE_SESSION_S)
        if verdict == "ignore":
            log.info("Ignored background speech: %r", request)
            self._note_ignored(request)
            return False
        if verdict == "pass" or self.classifier is None or self.listening == "open":
            return True  # a clear command, or no way to check: it starts like a request
        try:
            decision = self.classifier(request, self.io.last_said)
        except Exception:
            log.exception("Checking overheard speech failed; treating it as a request")
            return True
        if decision is False:
            log.info("Ignored background speech (not for Jarvis): %r", request)
            self._note_ignored(request)
            return False
        return True

    def _plausible_followup(self, request: str) -> bool:
        """Speech soon after Jarvis spoke is usually the user's answer or next request, but a song, the TV or people
        talking nearby land there too, and each reply to them opened the window again (on 2026-12-04 a song's
        lyrics were typed into an open document that way). A follow-up that starts like a request, or a short
        answer to Jarvis's question, goes ahead at once; lyrics are dropped; anything else is checked by the same
        tiny model call as overheard speech, which sees what Jarvis last said."""
        verdict = overheard_local_verdict(request, active=True)
        if verdict == "pass":
            return True
        if sounds_like_song(request):
            log.info("Ignored background speech (sounds like a song): %r", request)
            self._note_ignored(request)
            return False
        if verdict == "ask":
            return True
        last = getattr(self.io, "last_said", "") or ""
        if last.rstrip().endswith("?") and len(request.split()) <= 6:
            return True  # "Mom." / "The 10th." / "Yes, the second one"
        if self.classifier is None:
            return True
        try:
            decision = self.classifier(request, last)
        except Exception:
            log.exception("Checking a follow-up failed; treating it as a request")
            return True
        if decision is False:
            log.info("Ignored background speech after a reply (not for Jarvis): %r", request)
            self._note_ignored(request)
            return False
        return True

    def _note_ignored(self, text: str) -> None:
        """Remember what was dropped (and show it), so "what did you ignore?" can be answered and so a wrongly
        ignored request is easy to notice."""
        self._ignored_this_turn = True
        self._ignored.append((time.monotonic(), text.strip()))
        self.echo(f"  (ignored: {text.strip()})")

    def _say_ignored(self) -> str:
        recent = [t for when, t in self._ignored if time.monotonic() - when <= 600][-3:]
        if not recent:
            return "I haven't ignored anything lately."
        return "I ignored: " + "; ".join(t.rstrip(".!? ") for t in recent) + ". Say Jarvis first, and I'll act on it."

    # -- running requests ------------------------------------------------------------

    def _warm_connection(self) -> None:
        """The wake word was just heard: open the connection to the speech service now, in the
        background, so it is ready by the time the user finishes speaking."""
        warm = getattr(getattr(self.io, "stt", None), "warm", None)
        if warm is not None:
            threading.Thread(target=warm, name="warm-connection", daemon=True).start()

    def _dispatch(self, request: str, ambient: bool = False) -> None:
        if self.runner is None:
            reply = self.agent.handle(request)
            self._deliver(reply)
            self.agent.cancel.reset()  # a finished task's cancel must not cut off the reply
            return
        if self.runner.at_capacity():
            self.io.say(f"I'm already working on {len(self.runner.background())} things. "
                        "Say stop, or wait for one to finish.")
            return
        run = self.runner.start(request, ambient=ambient)
        self._wait_foreground(run)

    def _wait_foreground(self, run: Run) -> None:
        """Wait for the request. If it takes longer than `background_after_s`, let it carry on
        in the background. Questions it asks meanwhile are asked here, and don't count as time."""
        deadline = time.monotonic() + self.background_after_s
        try:
            while not run.finished.wait(0.1):
                pending = self.broker.next() if self.broker is not None else None
                if pending is not None:
                    pending.resolve(self._ask(pending.request))
                    deadline = time.monotonic() + self.background_after_s
                    continue
                if time.monotonic() >= deadline:
                    run.detached = True
                    others = len(self.runner.background()) - 1
                    self.io.say("Working on that. Go ahead with the next one." if others <= 0
                                else f"On it. That's {others + 1} things in progress.")
                    return
        except KeyboardInterrupt:
            self.agent.cancel.cancel("interrupted by the user")
            raise
        self._deliver(run.reply)
        self.runner.forget(run)

    def _deliver(self, reply) -> None:
        if reply is None:
            self.io.say("Something went wrong with that request.")
            return
        if is_ignore(reply.text):
            log.info("The model judged the speech was not for Jarvis; staying quiet")
            return
        self.echo(f"{self.name}: {reply.text}")
        self.io.say(reply.text)

    def _ask(self, request: ConfirmationRequest) -> bool:
        return VoiceConfirmer(self.io, self.echo).confirm(request)

    def _has_work(self) -> bool:
        """Something for this loop to do besides listening: a question to ask or a result to read out."""
        if self._sleep_requested.is_set():
            return True
        if self.broker is not None and self.broker.waiting():
            return True
        if self.organizer is not None and self.organizer.has_due():
            return True
        if self._routines_due():
            return True
        return self.runner is not None and self.runner.has_unannounced()

    def _routines_due(self) -> bool:
        """Scheduled routines whose time has come (checked at most every 20 seconds)."""
        registry = getattr(self.agent, "registry", None)
        store = getattr(registry.get("routine"), "store", None) if registry is not None else None
        if store is None:
            return False
        now = time.monotonic()
        if now - self._routines_checked >= 20:
            self._routines_checked = now
            try:
                from datetime import datetime

                self._due_routines.extend(store.due(datetime.now()))
            except Exception:
                log.exception("Checking scheduled routines failed")
        return bool(self._due_routines)

    def _start_due_routines(self) -> None:
        """Say which scheduled routine is starting, then run it like a request: in the background when
        multitasking (its result is announced when it finishes), otherwise right here."""
        while self._due_routines:
            routine = self._due_routines.pop(0)
            log.info("Scheduled routine due: %s", routine.name)
            notice = f"Running your {routine.name} routine."
            self.echo(f"{self.name}: {notice}")
            self.io.say(notice)
            request = f"run {routine.name}"
            if self.runner is not None and not self.runner.at_capacity():
                self.runner.start(request).detached = True
            else:
                self._deliver(self.agent.handle(request))

    def _wake_confirmed(self, score: float) -> bool:
        """A wake word that scored under the threshold: a real "Hey Jarvis" in a quiet voice or an accent
        scores 0.1-0.25, and the same score comes from speech that merely sounds a bit like it. Transcribing the
        last moment of audio tells them apart: if it contains "Jarvis", wake up. Costs one short speech-to-text
        call, only when the wake word model was nearly sure."""
        stt = getattr(self.io, "stt", None)
        now = time.monotonic()
        if not self.verify_wake or stt is None or not self._ring or now - self._last_verify < 2.0:
            return False
        self._last_verify = now
        try:
            audio = np.concatenate(list(self._ring))[-int(2.6 * self.io.mic.sample_rate):]
            heard = stt.transcribe(audio)
        except Exception:
            log.debug("Could not check a faint wake word", exc_info=True)
            return False
        confirmed = sounds_like_wake_phrase(heard)
        log.info("Faint wake word (score %.2f) heard as %r -> %s", score, heard, "woke up" if confirmed else "ignored")
        return confirmed

    def _announce_due(self) -> None:
        """Say the timers, alarms and reminders that have fallen due. Tones first for timers and alarms,
        so they are noticed over music; a reminder that fell due while Jarvis was off is said as missed."""
        if self.organizer is None:
            return
        for item, late in self.organizer.pop_due():
            log.info("Due: %s %r (late=%s)", item.kind, item.text, late)
            text = item.spoken(late)
            self.echo(f"{self.name}: {text}")
            if item.kind in ("timer", "alarm"):
                _alert_tone()
            self.io.say(text)

    def _service_background(self) -> None:
        self._announce_due()
        if self._routines_due():
            self._start_due_routines()
        if self.broker is not None:
            while True:
                pending = self.broker.next()
                if pending is None:
                    break
                pending.resolve(self._ask(pending.request))
        if self.runner is not None:
            for run in self.runner.pop_finished():
                self._announce(run)

    def _announce(self, run: Run) -> None:
        reply = run.reply
        if reply is not None and not getattr(reply, "shared", True):
            # It ran in a conversation of its own: tell the main one what happened.
            self.agent.add_note(f"'{run.text}' -> {reply.text}")
        if reply is not None and reply.text.strip() == "Stopped.":
            return  # the user stopped it; no need to read that back
        self._deliver(reply)

    def _stop_everything(self) -> None:
        stopped = self.runner.cancel_all("stopped by the user") if self.runner is not None else 0
        if self.broker is not None:
            self.broker.cancel_all()
        power = self._cancel_pending_power()
        self.io.speaker.stop()
        if power:
            self.io.say(f"Stopped. The scheduled {power} is cancelled.")
        else:
            self.io.say("Stopped." if stopped else "Okay.")

    def _cancel_pending_power(self) -> str | None:
        """Cancel a shutdown / restart / sleep / sign out that is waiting out its delay."""
        registry = getattr(self.agent, "registry", None)
        cancel = getattr(registry.get("pc"), "cancel_pending", None) if registry is not None else None
        return cancel() if cancel is not None else None

    def _task_command(self, kind: str, index: int | None) -> None:
        assert self.runner is not None
        if kind == "status":
            self.io.say(self.runner.status())
        elif kind == "stop_all":
            self._stop_everything()
        else:
            run = self.runner.cancel_one(index, "stopped by the user")
            self.io.say(f"Cancelled: {run.summary()}." if run is not None else "There's no task like that.")

    # -- waiting for the wake word -------------------------------------------------------

    def _await_activation(self) -> bool:
        if self.wake is None:  # push-to-talk
            try:
                input(f"\n[Press Enter, then speak to {self.name}] ")
            except EOFError:
                return False
            self.io.mic.flush()
            return True

        wake_word = self.agent.settings.agent.wake_word
        self.io.status(f'waiting for "{wake_word}"')
        self.wake.reset()
        self.io.mic.flush()
        self._ring.clear()  # a "Hey Jarvis" from before must not be transcribed again as a near miss
        threshold = self.wake.threshold
        floor = max(0.1, threshold * 0.3)  # well above what ordinary speech and noise score
        near_miss = 0.0
        while True:
            if self._has_work():  # a background request finished while Jarvis was asleep
                self._service_safely()
                if self._take_wake_interrupt():  # "Hey Jarvis" while it announced something
                    return True
                self.wake.reset()
                self.io.mic.flush()
                self._ring.clear()
                self.io.status(f'waiting for "{wake_word}"')
                continue
            frame = self.io.mic.read(timeout=1.0)
            if frame is None:
                self._microphone_lost()
                continue
            self.io.noise.update(frame)
            self._ring.append(frame)
            score = self.wake.score(frame)
            if score >= threshold:
                log.info("Wake word detected (score %.2f)", score)
                self.wake.reset()
                self._warm_connection()
                if self.chime:
                    threading.Thread(target=_beep, daemon=True).start()
                return True
            if score >= floor:
                near_miss = max(near_miss, score)
            elif near_miss and score < floor / 2:
                # The attempt is over and fell short. Saying how close it came separates
                # "not heard at all" from "nearly", and shows what threshold would work.
                log.info("Wake word near miss (score %.2f, threshold %.2f)", near_miss, threshold)
                if self._wake_confirmed(near_miss):
                    self.wake.reset()
                    self._warm_connection()
                    if self.chime:
                        threading.Thread(target=_beep, daemon=True).start()
                    return True
                self.io.status(f'almost heard "{wake_word}" (score {near_miss:.2f}, needs {threshold:.2f}) - try again')
                near_miss = 0.0


def _alert_tone() -> None:
    try:
        import winsound

        for _ in range(3):
            winsound.Beep(1040, 180)
            winsound.Beep(780, 180)
    except Exception:
        pass


def _beep() -> None:
    try:
        import winsound

        winsound.Beep(880, 90)
    except Exception:
        pass
