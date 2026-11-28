"""Voice activity detection and utterance endpointing.

Two detectors decide whether a frame contains speech:
- `SileroVAD`: a small neural network (the Silero model bundled with faster-whisper) that
  tells speech apart from noise, music, fans and keyboard clatter. Default.
- loudness against a tracked noise floor (`NoiseTracker`): the fallback when the model
  can't be loaded. A noisy room keeps it "speaking" until `max_utterance_s`, which is
  why the Silero model is preferred.

The `Endpointer` is pure logic over int16 frames, so it is unit-testable without a microphone.
"""

from __future__ import annotations

import logging
import os
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np

log = logging.getLogger("jarvis.voice.vad")


def rms(frame: np.ndarray) -> float:
    if frame.size == 0:
        return 0.0
    samples = frame.astype(np.float32)
    return float(np.sqrt(np.mean(samples * samples)))


class NoiseTracker:
    """Tracks the ambient noise level: follows quiet frames, ignores speech."""

    def __init__(self, initial: float = 100.0):
        self.level = initial

    def update(self, frame: np.ndarray) -> float:
        energy = rms(frame)
        if energy < self.level * 2:
            self.level = 0.95 * self.level + 0.05 * max(energy, 1.0)
        else:
            self.level *= 1.002  # drift up slowly if the room gets louder
        return self.level


class SpeechDetector(Protocol):
    def probability(self, frame: np.ndarray) -> float: ...
    def reset(self) -> None: ...


class SileroVAD:
    """Streaming Silero VAD (v6, as bundled with faster-whisper 1.2+).

    The model takes 512-sample chunks (32 ms at 16 kHz) plus 64 samples of context and
    carries a recurrent state, so frames of any length can be pushed one after another.
    About 0.5 ms of CPU per chunk.
    """

    CHUNK = 512
    CONTEXT = 64

    def __init__(self, model_path: str | None = None):
        from app.voice.audio import VoiceUnavailable

        try:
            import onnxruntime
        except ImportError as exc:
            raise VoiceUnavailable("the 'onnxruntime' package is not installed") from exc
        path = model_path or default_silero_path()
        if not path or not os.path.exists(path):
            raise VoiceUnavailable("the Silero VAD model was not found (it comes with faster-whisper 1.2+)")
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.log_severity_level = 4
        try:
            self._session = onnxruntime.InferenceSession(path, sess_options=options,
                                                         providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise VoiceUnavailable(f"could not load the Silero VAD model: {exc}") from exc
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), np.float32)
        self._c = np.zeros((1, 1, 128), np.float32)
        self._context = np.zeros(self.CONTEXT, np.float32)
        self._pending = np.zeros(0, np.float32)
        self._last = 0.0

    def probability(self, frame: np.ndarray) -> float:
        """Speech probability for this frame: the highest over its 32 ms chunks."""
        samples = np.concatenate([self._pending, frame.astype(np.float32) / 32768.0])
        best = None
        offset = 0
        while offset + self.CHUNK <= samples.size:
            chunk = samples[offset:offset + self.CHUNK]
            batch = np.concatenate([self._context, chunk])[None, :]
            out, self._h, self._c = self._session.run(None, {"input": batch, "h": self._h, "c": self._c})
            self._context = chunk[-self.CONTEXT:]
            prob = float(np.ravel(out)[0])
            best = prob if best is None else max(best, prob)
            offset += self.CHUNK
        self._pending = samples[offset:]
        if best is not None:
            self._last = best
        return self._last


def default_silero_path() -> str | None:
    try:
        import faster_whisper
    except ImportError:
        return None
    return os.path.join(os.path.dirname(faster_whisper.__file__), "assets", "silero_vad_v6.onnx")


def load_vad(kind: str) -> SpeechDetector | None:
    """The configured detector, or None for loudness-based detection."""
    if kind != "silero":
        return None
    from app.voice.audio import VoiceUnavailable

    try:
        return SileroVAD()
    except VoiceUnavailable as exc:
        log.warning("Silero VAD unavailable (%s); falling back to loudness-based detection", exc)
        return None


class EndpointState(Enum):
    WAITING = "waiting"     # no speech yet
    SPEAKING = "speaking"
    DONE = "done"           # speech followed by enough silence (or max length reached)
    TIMEOUT = "timeout"     # no speech started in time


@dataclass
class EndpointConfig:
    frame_ms: int = 80
    listen_timeout_s: float = 6.0
    silence_ms: int = 700
    max_utterance_s: float = 15.0
    min_speech_ms: int = 160
    threshold_ratio: float = 3.0
    min_threshold: float = 300.0
    pre_roll_frames: int = 5
    # Speech-probability thresholds (Silero): start above `vad_start`, keep counting a
    # frame as speech while above `vad_end`. The gap stops short dips ending an utterance.
    vad_start: float = 0.5
    vad_end: float = 0.3


class Endpointer:
    def __init__(self, config: EndpointConfig, noise_floor: float = 100.0, vad: SpeechDetector | None = None):
        self.config = config
        self.noise = noise_floor
        self.vad = vad
        self.state = EndpointState.WAITING
        self._pre_roll: deque[np.ndarray] = deque(maxlen=config.pre_roll_frames + config.min_speech_ms // config.frame_ms + 1)
        self._frames: list[np.ndarray] = []
        self._elapsed_ms = 0
        self._voiced_run_ms = 0
        self._speech_ms = 0
        self._silence_run_ms = 0
        self.voiced_ms = 0  # frames judged to be speech; tells a word from a cough or a click

    @property
    def threshold(self) -> float:
        return max(self.noise * self.config.threshold_ratio, self.config.min_threshold)

    def _is_speech(self, frame: np.ndarray) -> bool:
        if self.vad is None:
            return rms(frame) >= self.threshold
        prob = self.vad.probability(frame)
        cutoff = self.config.vad_end if self.state is EndpointState.SPEAKING else self.config.vad_start
        return prob >= cutoff

    def push(self, frame: np.ndarray) -> EndpointState:
        if self.state in (EndpointState.DONE, EndpointState.TIMEOUT):
            return self.state
        cfg = self.config
        self._elapsed_ms += cfg.frame_ms
        voiced = self._is_speech(frame)

        if self.state is EndpointState.WAITING:
            self._pre_roll.append(frame)
            self._voiced_run_ms = self._voiced_run_ms + cfg.frame_ms if voiced else 0
            if self._voiced_run_ms >= cfg.min_speech_ms:
                self.state = EndpointState.SPEAKING
                self._frames = list(self._pre_roll)
                self._speech_ms = len(self._frames) * cfg.frame_ms
                self.voiced_ms = self._voiced_run_ms
            elif self._elapsed_ms >= cfg.listen_timeout_s * 1000 and self._voiced_run_ms == 0:
                # Never give up in the middle of a word that has just begun: the next frames
                # either confirm it (and recording starts, with the first syllable kept) or end it.
                self.state = EndpointState.TIMEOUT
            return self.state

        self._frames.append(frame)
        self._speech_ms += cfg.frame_ms
        if voiced:
            self.voiced_ms += cfg.frame_ms
        self._silence_run_ms = 0 if voiced else self._silence_run_ms + cfg.frame_ms
        if self._silence_run_ms >= cfg.silence_ms or self._speech_ms >= cfg.max_utterance_s * 1000:
            self.state = EndpointState.DONE
        return self.state

    def start_speaking(self, frames: list[np.ndarray]) -> None:
        """Begin in the SPEAKING state with audio already captured (the wake-word loop
        heard something and wants the rest of the utterance)."""
        self.state = EndpointState.SPEAKING
        self._frames = list(frames)
        self._speech_ms = len(self._frames) * self.config.frame_ms
        self.voiced_ms = self._speech_ms

    def audio(self) -> np.ndarray:
        if not self._frames:
            return np.zeros(0, dtype=np.int16)
        frames = self._frames
        # Drop most of the trailing silence: it costs upload and decoding time and is
        # where Whisper invents words. Keep a little so the last word isn't clipped.
        keep_tail = max(0, (self._silence_run_ms - 240) // self.config.frame_ms)
        if keep_tail and self.state is EndpointState.DONE and keep_tail < len(frames):
            frames = frames[:len(frames) - keep_tail]
        return np.concatenate(frames).astype(np.int16)
