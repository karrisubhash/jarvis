"""Microphone capture: one continuous 16 kHz mono int16 stream shared by the wake-word
detector and utterance recording."""

from __future__ import annotations

import logging
import queue
import time

import numpy as np

log = logging.getLogger("jarvis.voice.audio")

FRAME_SAMPLES = 1280  # 80 ms at 16 kHz - the chunk size openWakeWord is designed for
STALL_S = 3.0         # this long without a single frame means the stream is not delivering audio


class VoiceUnavailable(RuntimeError):
    """Voice mode can't run (no microphone, missing package, model download failed...)."""


class Microphone:
    def __init__(self, sample_rate: int = 16000, device: int | str | None = None,
                 frame_samples: int = FRAME_SAMPLES, max_buffer_s: float = 30.0):
        try:
            import sounddevice
        except ImportError as exc:
            raise VoiceUnavailable("the 'sounddevice' package is not installed") from exc
        self._sd = sounddevice
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.device = device
        # (monotonic time the frame was captured, samples): the time lines the microphone up with what the
        # speaker was playing then (see app.voice.bargein).
        self._queue: queue.Queue[tuple[float, np.ndarray]] = queue.Queue(
            maxsize=max(1, int(max_buffer_s * sample_rate / frame_samples)))
        self._stream = None
        self._wanted = False          # started and not stopped on purpose
        self.dead = False             # True while the microphone delivers nothing even after a restart
        self._empty_s = 0.0           # seconds of consecutive reads that found no audio
        self._restarted = False       # the stream was restarted and has not delivered a frame since

    @property
    def frame_ms(self) -> int:
        return int(1000 * self.frame_samples / self.sample_rate)

    @staticmethod
    def list_input_devices() -> list[tuple[int, str]]:
        import sounddevice

        return [(i, d["name"]) for i, d in enumerate(sounddevice.query_devices()) if d["max_input_channels"] > 0]

    def resolve_device(self) -> int | None:
        """The input device to use (None = system default). Raises VoiceUnavailable."""
        try:
            devices = self._sd.query_devices()
        except Exception as exc:
            raise VoiceUnavailable(f"audio system unavailable: {exc}") from exc
        inputs = [i for i, d in enumerate(devices) if d["max_input_channels"] > 0]
        if not inputs:
            raise VoiceUnavailable("no microphone found")
        if self.device is None:
            return None
        if isinstance(self.device, int):
            if self.device not in inputs:
                raise VoiceUnavailable(f"input device #{self.device} is not a microphone")
            return self.device
        wanted = str(self.device).lower()
        for index in inputs:
            if wanted in devices[index]["name"].lower():
                return index
        raise VoiceUnavailable(f"no microphone matching '{self.device}'")

    def _callback(self, indata, frames, time_info, status) -> None:  # runs on the audio thread
        item = (time.monotonic(), indata[:, 0].copy())
        try:
            self._queue.put_nowait(item)
        except queue.Full:  # drop the oldest audio rather than block the audio thread
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(item)
            except (queue.Empty, queue.Full):
                pass

    def start(self) -> None:
        if self._stream is not None:
            return
        device = self.resolve_device()
        try:
            self._stream = self._sd.InputStream(
                samplerate=self.sample_rate, channels=1, dtype="int16",
                blocksize=self.frame_samples, device=device, callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:
            self._stream = None
            raise VoiceUnavailable(f"could not open the microphone: {exc}") from exc
        self._wanted = True
        log.info("Microphone started (device=%s)", device if device is not None else "default")

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        stamped = self.read_stamped(timeout)
        return None if stamped is None else stamped[1]

    def read_stamped(self, timeout: float = 1.0) -> tuple[float, np.ndarray] | None:
        """(monotonic time it was captured, frame), or None if nothing came in time."""
        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty:
            self._empty_s += timeout
            if self._empty_s >= STALL_S:
                self._empty_s = 0.0
                self._recover()
            return None
        self._empty_s = 0.0
        self._restarted = False
        self.dead = False
        return item

    def _recover(self) -> None:
        """No audio for STALL_S: the device went away or the stream stopped. Restart it once; if that doesn't
        bring sound back either, `dead` is set (the voice loop says so) and the stream is checked again later."""
        if not self._wanted:
            return                      # stopped on purpose
        newly_dead = not self.dead and self._restarted
        if self._restarted:
            self.dead = True
        log.log(logging.ERROR if newly_dead else logging.WARNING if not self.dead else logging.DEBUG,
                "The microphone delivered no audio for %.0f s (stream active: %s)%s; restarting it", STALL_S,
                getattr(self._stream, "active", "unknown"), " and still none after a restart" if newly_dead else "")
        self._close_stream()
        try:
            self.start()
        except VoiceUnavailable as exc:
            self.dead = True
            log.log(logging.ERROR if newly_dead or not self._restarted else logging.DEBUG,
                    "Could not restart the microphone: %s", exc)
        self._restarted = True

    def flush(self) -> None:
        """Discard buffered audio (e.g. Jarvis's own voice, or audio captured while busy)."""
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def stop(self) -> None:
        self._wanted = False
        self._close_stream()

    def _close_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:           # an unplugged device can fail to close; nothing more to do for it
                log.debug("Closing the microphone stream failed", exc_info=True)
