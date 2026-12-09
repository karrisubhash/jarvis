"""Natural-sounding offline text-to-speech with Piper (https://github.com/OHF-Voice/piper1-gpl).

`PiperSpeaker` is a drop-in `Speaker` (see tts.py): `say(text, wait=True)`, `stop()`, `close()`.

Pipeline, all on threads of its own so `say(wait=False)` never blocks the caller:

    say() -> request queue -> [synthesis thread] -> audio queue -> [playback thread] -> sound card

The synthesis thread turns a reply into sentences (`speakable` + `split_sentences`) and
synthesises them one by one; the playback thread, which owns the audio output stream, plays
sentence 1 while sentence 2 is still being synthesised. `stop()` bumps a generation counter:
playback is cut within one 40 ms block (the stream is aborted, not drained), queued speech is
dropped and every waiting `say(wait=True)` returns. The `cancel` token, if given, cuts speech
that is in progress when it fires (Ctrl+C / kill switch); speech requested *after* the token
was already cancelled is still spoken, so "Stopped." can be said after a cancel.

piper-tts is GPL-3.0 licensed; voices are separate downloads with their own licences.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from app.agent.cancellation import CancelToken
from app.voice.audio import VoiceUnavailable
from app.voice.speech_text import speakable, split_sentences

log = logging.getLogger("jarvis.voice.piper")

DEFAULT_VOICE = "en_GB-alan-medium"
VOICES_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

_BLOCK_MS = 40            # playback is written in blocks this long; stop() acts between blocks
_AUDIO_QUEUE_SENTENCES = 3  # how far synthesis may run ahead of playback
_REOPEN_DELAYS_S = (0.0, 0.5, 1.0, 2.0)  # a device that just went away (Bluetooth, USB) is often back within seconds
_LONG_SENTENCE_WORDS = 28   # longer sentences are cut at commas so the first audio starts sooner
_MIN_PIECE_WORDS = 8


# -- audio sinks ---------------------------------------------------------------------------

class AudioSink(Protocol):
    """What the playback thread needs from an output device (faked in tests)."""

    def start(self) -> None: ...
    def write(self, samples: np.ndarray) -> None: ...   # blocks for about the duration of `samples`
    def abort(self) -> None: ...                        # drop buffered audio at once
    def stop(self) -> None: ...                         # let buffered audio finish, then idle
    def close(self) -> None: ...


class SoundDeviceSink:
    """Mono int16 output stream on the default (or the given) output device."""

    def __init__(self, sample_rate: int, device: int | str | None = None):
        try:
            import sounddevice
        except ImportError as exc:
            raise VoiceUnavailable("the 'sounddevice' package is not installed") from exc
        try:
            if not any(d["max_output_channels"] > 0 for d in sounddevice.query_devices()):
                raise VoiceUnavailable("no audio output device found")
            self._stream = sounddevice.OutputStream(samplerate=sample_rate, channels=1, dtype="int16",
                                                    device=device, latency="low")
        except VoiceUnavailable:
            raise
        except Exception as exc:
            raise VoiceUnavailable(f"could not open the audio output: {exc}") from exc
        self._active = False

    def start(self) -> None:
        if not self._active:
            self._stream.start()
            self._active = True

    def write(self, samples: np.ndarray) -> None:
        self._stream.write(samples.reshape(-1, 1))

    def abort(self) -> None:
        if self._active:
            self._stream.abort()
            self._active = False

    def stop(self) -> None:
        if self._active:
            self._stream.stop()
            self._active = False

    def close(self) -> None:
        try:
            self._stream.close()
        except Exception:
            pass


# -- requests ------------------------------------------------------------------------------

@dataclass(eq=False)
class _Request:
    text: str
    generation: int
    t_call: float
    cancel_armed: bool
    done: threading.Event = field(default_factory=threading.Event)
    first_audio_logged: bool = False
    replayed: bool = False   # the output failed once during this reply and was reopened for it


_END = object()  # end-of-request marker in the audio queue


def _clauses(sentence: str) -> list[str]:
    """Cut an over-long sentence at commas/semicolons into pieces of at least a few words,
    so synthesis of the first piece (and so the first audio) is quick."""
    if len(sentence.split()) <= _LONG_SENTENCE_WORDS:
        return [sentence]
    pieces: list[str] = []
    current = ""
    for part in re.split(r"(?<=[,;:])\s+", sentence):
        current = f"{current} {part}".strip()
        if len(current.split()) >= _MIN_PIECE_WORDS:
            pieces.append(current)
            current = ""
    if current:
        if pieces and len(current.split()) < _MIN_PIECE_WORDS:
            pieces[-1] = f"{pieces[-1]} {current}"
        else:
            pieces.append(current)
    return pieces


def prepare(text: str) -> list[str]:
    """Reply text -> the pieces that are synthesised one at a time."""
    text = speakable(text).replace("[[", "[").replace("]]", "]")  # never let text inject raw phonemes
    pieces: list[str] = []
    for sentence in split_sentences(text):
        pieces.extend(_clauses(sentence))
    return [p for p in pieces if re.search(r"\w", p)]


# -- the speaker ---------------------------------------------------------------------------

class PiperSpeaker:
    def __init__(self, model_path: Path | str | None = None, cancel: CancelToken | None = None,
                 length_scale: float | None = None, device: int | str | None = None, *,
                 voice: Any = None, sink_factory: Callable[[int], AudioSink] | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        """`model_path` is the voice's `.onnx` file (its `.onnx.json` sits beside it; see
        `ensure_voice`). `voice`, `sink_factory` and `sleep` exist for tests. Raises `VoiceUnavailable`
        if the voice can't be loaded or there is no audio output."""
        self.cancel = cancel
        self._sleep = sleep
        self._outage_logged = False
        self.model_path = Path(model_path) if model_path else None
        # tap(samples, sample_rate): told about each block just before it is played (barge-in uses it to
        # know what echo of Jarvis's own voice the microphone will hear). Must be quick and never raise.
        self.tap: Callable[[np.ndarray, int], None] | None = None
        self.last_time_to_first_audio: float | None = None
        self.last_error: Exception | None = None
        self._generation = 0
        self._closed = False
        self._lock = threading.Lock()
        self._live: set[_Request] = set()
        self._requests: queue.Queue[_Request | None] = queue.Queue()
        self._audio: queue.Queue[tuple[_Request, Any]] = queue.Queue(maxsize=_AUDIO_QUEUE_SENTENCES)

        if voice is None:
            voice = self._load_voice(self.model_path)
        self._voice = voice
        self.sample_rate = int(voice.config.sample_rate)
        self._syn_config = None
        if length_scale is not None:
            try:
                from piper import SynthesisConfig
                self._syn_config = SynthesisConfig(length_scale=length_scale)
            except ImportError:
                pass
        self._sink_factory = sink_factory or (lambda rate: SoundDeviceSink(rate, device))

        self._ready = threading.Event()
        self._error: Exception | None = None
        self._player = threading.Thread(target=self._play_loop, name="speech-playback", daemon=True)
        self._player.start()
        if not self._ready.wait(10) or self._error is not None:
            self._closed = True
            if isinstance(self._error, VoiceUnavailable):
                raise self._error
            raise VoiceUnavailable(f"could not start the audio output: {self._error or 'timed out'}")
        self._synth = threading.Thread(target=self._synth_loop, name="speech-synthesis", daemon=True)
        self._synth.start()

    @staticmethod
    def _load_voice(model_path: Path | None) -> Any:
        if model_path is None or not model_path.exists():
            raise VoiceUnavailable(f"Piper voice not found: {model_path}")
        try:
            from piper import PiperVoice
        except ImportError as exc:
            raise VoiceUnavailable("the 'piper-tts' package is not installed") from exc
        try:
            return PiperVoice.load(model_path)
        except Exception as exc:
            raise VoiceUnavailable(f"could not load the Piper voice {model_path.name}: {exc}") from exc

    # -- public interface (same contract as SapiSpeaker) -------------------------------------

    def say(self, text: str, wait: bool = True) -> None:
        if not text or self._closed:
            return
        request = _Request(text=text, generation=self._generation, t_call=time.perf_counter(),
                           cancel_armed=self.cancel is not None and not self.cancel.cancelled)
        with self._lock:
            self._live.add(request)
        self._requests.put(request)
        if wait:
            while not request.done.wait(0.1):
                if not (self._player.is_alive() and self._synth.is_alive()):
                    return

    def stop(self) -> None:
        """Silence what is being said and drop everything queued. Does not touch the cancel token."""
        with self._lock:
            self._generation += 1
            stale, self._live = self._live, set()
        for request in stale:  # wake every say(wait=True)
            request.done.set()
        interrupt = getattr(self._voice, "interrupt", None)
        if interrupt is not None:      # a voice that speaks by itself (the Windows fallback) must be told too
            try:
                interrupt()
            except Exception:
                log.debug("Interrupting the voice failed", exc_info=True)

    def close(self) -> None:
        self._closed = True
        self.stop()
        self._requests.put(None)

    def voices(self) -> list[str]:
        return [self.model_path.stem] if self.model_path else []

    # -- internals -------------------------------------------------------------------------

    def _stale(self, request: _Request) -> bool:
        if self._closed or request.generation != self._generation or request.done.is_set():
            return True
        return request.cancel_armed and self.cancel is not None and self.cancel.cancelled

    def _finish(self, request: _Request) -> None:
        with self._lock:
            self._live.discard(request)
        request.done.set()

    def _put_audio(self, request: _Request, item: Any) -> bool:
        """Queue audio for playback, giving up if the request goes stale. False = dropped."""
        while True:
            if self._stale(request):
                return False
            try:
                self._audio.put((request, item), timeout=0.05)
                return True
            except queue.Full:
                continue

    def _synth_loop(self) -> None:
        try:
            self._warm_up()
        except Exception:
            log.debug("Piper warm-up failed", exc_info=True)
        while True:
            request = self._requests.get()
            if request is None:
                self._put_audio_forced(None)
                return
            try:
                for piece in prepare(request.text):
                    if self._stale(request):
                        break
                    for chunk in self._voice.synthesize(piece, self._syn_config):
                        if self._stale(request) or not self._put_audio(request, chunk):
                            break
            except Exception as exc:
                self.last_error = exc
                log.exception("Piper synthesis failed")
            finally:
                if not self._put_audio(request, _END):
                    self._finish(request)

    def _put_audio_forced(self, item: Any) -> None:
        try:
            self._audio.put(item, timeout=1)
        except queue.Full:
            pass

    def _warm_up(self) -> None:
        """The first inference is slow (graph optimisation); pay for it at start-up, not on the first reply."""
        warm_up = getattr(self._voice, "warm_up", None)   # a voice that can fall back to speaking must not do it here
        if warm_up is not None:
            warm_up()
            return
        for _ in self._voice.synthesize("Hello.", self._syn_config):
            pass

    def _play_loop(self) -> None:
        sink: AudioSink | None = None
        try:
            try:
                sink = self._sink_factory(self.sample_rate)
            except Exception as exc:
                self._error = exc
                return
            finally:
                self._ready.set()
            block = max(1, int(self.sample_rate * _BLOCK_MS / 1000))
            playing = False
            while True:
                entry = self._audio.get()
                if entry is None:
                    return
                request, item = entry
                if item is _END:
                    if playing and self._audio.empty():  # nothing more to play: let the device drain
                        playing = False
                        try:
                            sink.stop()
                        except Exception:
                            log.debug("Audio stop failed", exc_info=True)
                    self._finish(request)
                    continue
                if self._stale(request):
                    if playing:  # stop() landed between two sentences: cut the buffered tail
                        playing = False
                        sink.abort()
                    continue
                if sink is None:   # the device was gone at the last reply: one more try for this one
                    sink = self._reopen_sink((0.0,))
                    if sink is None:
                        self._finish(request)
                        continue
                try:
                    if not playing:
                        sink.start()
                        playing = True
                    if not self._play(sink, request, item.audio_int16_array, block):
                        playing = False  # aborted by stop()/cancel
                except Exception as exc:  # device unplugged, driver error...
                    self.last_error = exc
                    log.error("Audio output failed: %s", exc)
                    playing = False
                    try:
                        sink.close()
                    except Exception:
                        pass
                    sink = self._reopen_sink(_REOPEN_DELAYS_S)
                    # A reopened output plays this reply after all. On 2026-12-08 "There is no driver installed"
                    # lost a whole answer, although the output reopened at once and the next reply was heard.
                    if sink is not None and not request.replayed and not self._stale(request):
                        request.replayed = True
                        try:
                            sink.start()
                            playing = True
                            if not self._play(sink, request, item.audio_int16_array, block):
                                playing = False
                            log.info("Audio output reopened; the reply goes on")
                            continue
                        except Exception as again:
                            self.last_error = again
                            log.error("Audio output failed again: %s", again)
                            playing = False
                            try:
                                sink.close()
                            except Exception:
                                pass
                            sink = None     # tried again at the next reply
                    self._finish(request)
        finally:
            self._closed = True
            if sink is not None:
                try:
                    sink.abort()
                    sink.close()
                except Exception:
                    pass

    def _reopen_sink(self, delays: tuple[float, ...]) -> AudioSink | None:
        """Open the audio output again, trying once per entry of `delays` (waiting that long first). None if it
        stays unavailable: the speaker then stays usable and tries again at the next reply."""
        for delay in delays:
            if delay:
                self._sleep(delay)
            if self._closed:
                return None
            try:
                sink = self._sink_factory(self.sample_rate)
            except Exception as exc:
                self.last_error = exc
                log.warning("Could not reopen the audio output: %s", exc)
                continue
            self._outage_logged = False
            return sink
        if not self._outage_logged:
            self._outage_logged = True
            log.error("The audio output is unavailable; Jarvis stays silent until it is back "
                      "(trying again at each reply)")
        return None

    def _play(self, sink: AudioSink, request: _Request, samples: np.ndarray, block: int) -> bool:
        """Write `samples` in short blocks. False if it was cut short by stop()/cancel."""
        for start in range(0, len(samples), block):
            if self._stale(request):
                sink.abort()
                return False
            piece = samples[start:start + block]
            if self.tap is not None:
                try:
                    self.tap(piece, self.sample_rate)
                except Exception:
                    log.debug("Playback tap failed", exc_info=True)
            sink.write(piece)
            if not request.first_audio_logged:
                request.first_audio_logged = True
                elapsed = time.perf_counter() - request.t_call
                self.last_time_to_first_audio = elapsed
                log.info("time to first audio: %.0f ms (%d chars)", elapsed * 1000, len(request.text))
        return True


# -- voice download ------------------------------------------------------------------------

_VOICE_NAME = re.compile(r"^([a-z]{2,3})_([A-Z]{2,3})-([A-Za-z0-9_]+)-(x_low|low|medium|high)$")
_MIN_ONNX_BYTES = 1_000_000


def voice_urls(name: str) -> tuple[str, str]:
    """(model URL, config URL) for a voice named `<lang>_<REGION>-<speaker>-<quality>`."""
    match = _VOICE_NAME.match(name)
    if not match:
        raise ValueError(f"not a Piper voice name: {name!r} (expected e.g. en_GB-alan-medium)")
    lang, region, speaker, quality = match.groups()
    base = f"{VOICES_URL}/{lang}/{lang}_{region}/{speaker}/{quality}/{name}"
    return f"{base}.onnx", f"{base}.onnx.json"


def _download(opener: Callable[..., Any], url: str, dest: Path, timeout: float) -> int:
    request = urllib.request.Request(url, headers={"User-Agent": "voice-assistant-voice-downloader"})
    written = 0
    with opener(request, timeout=timeout) as response:
        expected = None
        headers = getattr(response, "headers", None)
        if headers is not None and headers.get("Content-Length"):
            expected = int(headers["Content-Length"])
        with open(dest, "wb") as out:
            while True:
                data = response.read(1 << 20)
                if not data:
                    break
                out.write(data)
                written += len(data)
    if expected is not None and written != expected:
        raise OSError(f"incomplete download: got {written} of {expected} bytes")
    return written


def ensure_voice(name: str, directory: Path, *, opener: Callable[..., Any] | None = None,
                 timeout: float = 60.0, min_onnx_bytes: int = _MIN_ONNX_BYTES) -> Path:
    """Return the path of `<directory>/<name>.onnx`, downloading the voice (and its `.onnx.json`)
    from the official Piper voices repository first if either file is missing.

    Files are downloaded under a temporary name and renamed only once complete and checked, so
    a failed or interrupted download never leaves a partial voice behind. The config file is
    renamed last: if it exists, the model is complete. Raises `VoiceUnavailable` on failure."""
    model_url, config_url = voice_urls(name)  # validates `name` (no path tricks)
    directory = Path(directory)
    model, config = directory / f"{name}.onnx", directory / f"{name}.onnx.json"
    if model.is_file() and config.is_file():
        return model
    opener = opener or urllib.request.urlopen
    try:
        directory.mkdir(parents=True, exist_ok=True)
        log.info("Downloading Piper voice %s ...", name)
        part_model, part_config = directory / f"{name}.onnx.part", directory / f"{name}.onnx.json.part"
        for path in (part_model, part_config):
            path.unlink(missing_ok=True)
        try:
            if _download(opener, config_url, part_config, timeout) < 100:
                raise OSError("voice config is empty")
            try:
                parsed = json.loads(part_config.read_text(encoding="utf-8"))
                int(parsed["audio"]["sample_rate"])
                parsed["phoneme_id_map"]
            except (ValueError, KeyError, TypeError) as exc:
                raise OSError(f"voice config is not valid: {exc}") from exc
            size = _download(opener, model_url, part_model, timeout)
            if size < min_onnx_bytes:
                raise OSError(f"voice model is too small ({size} bytes)")
            os.replace(part_model, model)
            os.replace(part_config, config)
        finally:
            for path in (part_model, part_config):
                path.unlink(missing_ok=True)
    except (OSError, urllib.error.URLError) as exc:
        raise VoiceUnavailable(f"could not download the Piper voice {name}: {exc}") from exc
    log.info("Piper voice ready: %s", model)
    return model
