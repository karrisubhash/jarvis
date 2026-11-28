"""Barge-in: cutting Jarvis off while it is talking ("stop", "wait", "Jarvis...", "Hey Jarvis").

The microphone hears Jarvis's own voice through the speakers, so "is someone speaking?" can't tell the
user from Jarvis. Two signals can:

1. The wake word. The "hey jarvis" model keeps running on the microphone while Jarvis talks. Jarvis's own
   replies don't say it (a reply that contains "Jarvis" skips this check), so a hit is the user: Jarvis
   stops and listens for a request ("wake").
2. Speech louder than Jarvis's own echo. The speaker reports every block it plays (EchoReference). How
   loudly that comes back into the microphone is learned while Jarvis talks (the echo gain). A stretch
   of sound clearly louder than the echo expected at that moment - or a voice in Jarvis's pauses - is
   someone else. That short clip is transcribed, and only a stop phrase ("stop", "wait", "enough",
   "Jarvis") that Jarvis wasn't saying itself cuts it off ("stop", or "wake" for "Jarvis"): a cough, a
   laugh or the TV don't. Without a reference (the Windows SAPI voice) only the wake word works.

Everything here runs on the voice loop's thread, between the speaker's blocks; nothing is sent anywhere
except the short clip transcription (the same speech-to-text as requests).
"""

from __future__ import annotations

import collections
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

log = logging.getLogger("jarvis.voice.bargein")

# What cuts Jarvis off when heard over its own voice. "jarvis" means "listen to me" (a request follows).
# Never "thank you" / "thanks" / "bye": Whisper invents them from echo and noise ("Thank you for listening."
# cut Jarvis off in the first live test).
_STOP_WORDS = re.compile(
    r"\b(?:stop(?:\s+it|\s+talking)?|wait|enough|that'?s enough|quiet|be quiet|shut up|silence|cancel|"
    r"pause|hold on|hang on|okay okay|ok ok|no no|never ?mind|jarvis)\b", re.I)


def _rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    x = samples.astype(np.float32)
    return float(np.sqrt(np.mean(x * x)))


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z']+", text.lower()))


def stop_phrase(heard: str, spoken: str) -> str | None:
    """What a clip heard over Jarvis's voice asks for: 'stop' (a stop word: "stop", "Jarvis, wait"), 'wake'
    (only "Jarvis" / "Hey Jarvis": listen for a request), or None. Words Jarvis was saying itself don't count:
    its echo is in the clip too."""
    own = _words(spoken)
    called = False
    for match in _STOP_WORDS.finditer(heard or ""):
        words = _words(match.group(0))
        if words and words <= own:
            continue  # Jarvis said this itself ("...press stop to end")
        if "jarvis" in words:
            called = True
            continue
        return "stop"
    return "wake" if called else None


class EchoReference:
    """The loudness of what the speaker played, in 20 ms steps with the time each step was played.
    Fed by the speaker's playback thread (`push`), read by the barge-in monitor."""

    STEP_S = 0.02

    def __init__(self, keep_s: float = 20.0, clock: Callable[[], float] = time.monotonic):
        self._items: collections.deque[tuple[float, float]] = collections.deque()
        self._lock = threading.Lock()
        self._keep_s = keep_s
        self._clock = clock

    def push(self, samples: np.ndarray, sample_rate: int, at: float | None = None) -> None:
        start = self._clock() if at is None else at
        step = max(1, int(sample_rate * self.STEP_S))
        levels = [(start + i / sample_rate, _rms(samples[i:i + step])) for i in range(0, len(samples), step)]
        with self._lock:
            self._items.extend(levels)
            cutoff = start - self._keep_s
            while self._items and self._items[0][0] < cutoff:
                self._items.popleft()

    def level(self, t0: float, t1: float) -> float:
        """The loudest step played between t0 and t1 (0 if nothing was played)."""
        with self._lock:
            return max((rms for t, rms in self._items if t0 <= t <= t1), default=0.0)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


@dataclass
class BargeInConfig:
    ratio: float = 3.0          # this much louder than the expected echo counts as someone else talking
    min_speech_ms: int = 240    # shorter than this is a click or a cough
    end_ms: int = 400           # this much quiet after it ends the clip
    max_clip_s: float = 2.5     # a clip is checked after at most this long
    echo_window_s: float = 0.6  # played sound reaches the microphone within this long (latency + room)
    quiet_ref: float = 60.0     # played level under this is silence (a pause between Jarvis's sentences)
    loud_ref: float = 400.0     # played level over this teaches the echo gain
    min_voice: float = 250.0    # microphone level a voice reaches at the least
    learn_frames: int = 12      # echo-gain samples needed before Jarvis's own speech can be told apart
    gain_percentile: float = 85  # the echo gain covers this share of the echo levels seen
    confirm_wake: float = 0.1   # a wake-word score this high (under the threshold) is checked by transcription


class BargeInMonitor:
    """Watches the microphone while Jarvis speaks. `watch()` returns 'wake', 'stop' or None."""

    def __init__(self, mic: Any, reference: EchoReference | None, transcribe: Callable[[np.ndarray], str] | None,
                 wake: Any = None, wake_threshold: float = 0.5, config: BargeInConfig | None = None,
                 sample_rate: int = 16000):
        self.mic = mic
        self.reference = reference
        self.transcribe = transcribe
        self.wake = wake
        self.wake_threshold = wake_threshold
        self.config = config or BargeInConfig()
        self.sample_rate = sample_rate
        self._ratios: collections.deque[float] = collections.deque(maxlen=250)  # mic level / played level
        self.noise = 150.0
        self.last_heard = ""   # the last clip's transcript (for the log and "what did you hear?")
        self.peak_wake = 0.0   # the highest wake-word score while Jarvis last spoke (logged, for tuning)

    # -- echo model --------------------------------------------------------------------------------

    def echo_gain(self) -> float | None:
        """How loud Jarvis's own voice comes back, relative to what was played (None until learned). A high
        percentile, so it covers the loudest echo rather than the average."""
        if len(self._ratios) < self.config.learn_frames:
            return None
        return float(np.percentile(np.fromiter(self._ratios, float), self.config.gain_percentile))

    def _threshold(self, played: float) -> float:
        """The microphone level above which the sound isn't (only) Jarvis's echo."""
        floor = max(self.config.min_voice, self.noise * 4)
        if played <= self.config.quiet_ref:
            return floor
        gain = self.echo_gain()
        if gain is None:
            return float("inf")  # not learned yet: Jarvis's speech can't be told apart from a voice
        return max(floor, self.config.ratio * gain * played)

    def _learn(self, level: float, played: float) -> None:
        if played >= self.config.loud_ref:
            self._ratios.append(level / played)
        elif played <= self.config.quiet_ref and level < self.noise * 2:
            self.noise = 0.95 * self.noise + 0.05 * max(level, 1.0)

    # -- watching ----------------------------------------------------------------------------------

    def _read(self, timeout: float) -> tuple[float, np.ndarray] | None:
        stamped = getattr(self.mic, "read_stamped", None)
        if stamped is not None:
            return stamped(timeout=timeout)
        frame = self.mic.read(timeout=timeout)
        return None if frame is None else (time.monotonic(), frame)

    def watch(self, spoken: str, finished: Callable[[], bool]) -> str | None:
        """Listen while Jarvis says `spoken`, until `finished()`. 'wake' = the user called Jarvis (listen for
        a request), 'stop' = the user told it to stop, None = it was said to the end."""
        cfg = self.config
        frame_s = self.mic.frame_samples / self.sample_rate if hasattr(self.mic, "frame_samples") else 0.08
        use_wake = self.wake is not None and "jarvis" not in spoken.lower()
        if use_wake:
            self.wake.reset()
        self.peak_wake = 0.0
        clip: list[np.ndarray] = []
        voiced_s = 0.0
        last_loud = 0.0
        recent: collections.deque[np.ndarray] = collections.deque(maxlen=max(1, int(2.0 / frame_s)))
        confirm_at: float | None = None   # a faint wake-word score: check the last 2 s once it has finished
        rearm_at = 0.0
        try:
            while True:
                item = self._read(timeout=0.05)
                if item is None:
                    if finished():
                        break
                    continue
                at, frame = item
                level = _rms(frame)
                played = self.reference.level(at - cfg.echo_window_s - frame_s, at) if self.reference else None
                loud = False
                if played is not None:
                    threshold = self._threshold(played)
                    loud = level > threshold
                    # Learn the echo only from sound that is clearly echo: a voice just under the bar (someone
                    # talking softly over Jarvis) must not teach it that its echo is that loud.
                    if not clip and (threshold == float("inf") or level < 0.6 * threshold):
                        self._learn(level, played)

                recent.append(frame)
                if use_wake:
                    # Measured on this laptop at full volume: Jarvis's own speech scores at most 0.07 on the raw
                    # microphone; "Hey Jarvis" over it 0.08-0.43. A full score interrupts at once; a faint one
                    # (>= confirm_wake) is checked by transcribing the last 2 s, as the idle wake loop does.
                    score = self.wake.score(frame)
                    self.peak_wake = max(self.peak_wake, score)
                    if score >= self.wake_threshold:
                        log.info("Barge-in: wake word while speaking (score %.2f)", score)
                        return "wake"
                    if score >= cfg.confirm_wake and confirm_at is None and at >= rearm_at:
                        confirm_at = at + 0.4  # let the rest of the phrase come in
                    if confirm_at is not None and at >= confirm_at:
                        confirm_at, rearm_at = None, at + 1.5  # one check per phrase
                        outcome = self._check(list(recent), float("inf"), spoken, reason="faint wake word")
                        if outcome:
                            return outcome

                if loud:
                    clip.append(frame)
                    voiced_s += frame_s
                    last_loud = at
                elif clip:
                    clip.append(frame)
                if clip and (at - last_loud >= cfg.end_ms / 1000 or len(clip) * frame_s >= cfg.max_clip_s):
                    outcome = self._check(clip, voiced_s, spoken)
                    clip, voiced_s = [], 0.0
                    if outcome:
                        return outcome
                if finished() and not clip:
                    break
            return None
        finally:
            if use_wake:
                self.wake.reset()
                if self.peak_wake >= 0.1:
                    log.info("Barge-in: highest wake-word score while speaking %.2f (needs %.2f)",
                             self.peak_wake, self.wake_threshold)

    def _check(self, clip: list[np.ndarray], voiced_s: float, spoken: str, reason: str = "louder than the echo") -> str | None:
        if voiced_s * 1000 < self.config.min_speech_ms or self.transcribe is None:
            return None
        log.debug("Barge-in: checking %.1f s of audio (%s)", len(clip) * 0.08, reason)
        audio = np.concatenate(clip)
        try:
            heard = self.transcribe(audio) or ""
        except Exception:
            log.exception("Barge-in clip couldn't be transcribed")
            return None
        self.last_heard = heard
        outcome = stop_phrase(heard, spoken)
        log.info("Barge-in check: heard %r over %r -> %s", heard, spoken[:60], outcome or "carry on")
        return outcome
