"""Speech-to-text (README §13).

Default: Whisper large-v3-turbo on Groq's free API. It is far more accurate than the small
local models on accented English and on names ("Chandu", "LeetCode", "Claude Code"), and
answers in about half a second. When Groq is unreachable or rate-limited, the local
faster-whisper model takes over automatically.

Shared clean-up for both engines:
- The vocabulary hint (`initial_prompt`) is a list of names, never full sentences. The old
  hint contained "What's my battery level?", and Whisper "heard" exactly that in background
  noise dozens of times, so Jarvis kept reading out the battery level.
- Low-confidence segments, Whisper's stock hallucinations ("thanks for watching") and
  echoes of the hint itself are dropped; repeated sentences are collapsed.
- User-defined corrections fix words that are still misheard.
"""

from __future__ import annotations

import http.client
import io
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from app import __version__
from app.net import shared_opener
from app.voice.audio import VoiceUnavailable

log = logging.getLogger("jarvis.voice.stt")

# Phrases Whisper invents from silence or noise (compared after lower-casing and stripping punctuation).
_HALLUCINATIONS = {
    "", "you", "uh", "um", "hmm", "mm", "mhm", "huh", "so", "the", "i", "a",
    "thanks for watching", "thank you for watching", "thanks for watching bye",
    "please subscribe", "subscribe", "like and subscribe", "dont forget to subscribe",
    "see you next time", "see you in the next video", "subtitles by the amara org community",
    "transcribed by", "music", "applause", "silence", "laughter",
    # "bye" invented from silence would shut Jarvis down, so it is never trusted ("goodbye" still quits).
    "bye", "bye bye",
}
# Whisper's favourite invention on silence, but also something people really say. Dropped only
# when the recogniser itself isn't confident, so a clearly spoken "thank you" still gets an answer.
_POLITE = {"thank you", "thanks", "thank you very much", "thanks a lot", "thank you so much"}
# Spoken commands are short; this bounds decoding time on audio Whisper can't make sense of.
_MAX_TOKENS = 128


@dataclass
class Segment:
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    compression_ratio: float = 1.0


class STTError(Exception):
    def __init__(self, message: str, kind: str):
        super().__init__(message)
        self.kind = kind  # auth | rate_limit | network | timeout | server | bad_request


# -- text clean-up -------------------------------------------------------------

def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("’", "'")).split()


def collapse_repeats(text: str, min_run: int = 3) -> str:
    """Whisper's repetition loop on unclear audio:
    'No. No. No. No.' -> 'No.'  and  "What's my battery level? What's my battery level?" -> once.
    A sentence of two or more words repeated even once is collapsed; one-word units need a
    run of `min_run`, since 'No, no.' is a natural answer."""
    units = re.findall(r"[^.!?,]+[.!?,]*", text)

    def key(unit: str) -> str:
        return re.sub(r"[^a-z0-9 ]", "", unit.lower()).strip()

    out: list[str] = []
    i = 0
    while i < len(units):
        j = i
        while j + 1 < len(units) and key(units[i]) and key(units[j + 1]) == key(units[i]):
            j += 1
        run = j - i + 1
        needed = 2 if len(key(units[i]).split()) >= 2 else min_run
        out.extend(units[i:i + 1] if run >= needed else units[i:j + 1])
        i = j + 1
    return "".join(out).strip()


def build_prompt(vocabulary: Iterable[str]) -> str:
    """Whisper's hint: names it should spell this way. A plain list, not sentences, so
    there is nothing quotable for it to hallucinate on unclear audio."""
    seen: dict[str, None] = {}
    for word in ["Jarvis", *vocabulary]:
        word = " ".join(str(word).split())
        if word and word.lower() not in {w.lower() for w in seen}:
            seen[word] = None
    terms = list(seen)
    prompt = ", ".join(terms)
    while len(prompt) > 600 and len(terms) > 1:  # Whisper reads at most ~224 tokens of hint
        terms.pop()
        prompt = ", ".join(terms)
    return prompt + "."


def is_prompt_echo(text: str, prompt: str) -> bool:
    """True when the 'transcript' is just a run of words from the hint (2+ words)."""
    words, hint = _words(text), _words(prompt)
    if len(words) < 2 or not hint:
        return False
    n = len(words)
    return any(hint[i:i + n] == words for i in range(len(hint) - n + 1))


def keep_segment(seg: Segment) -> bool:
    if seg.no_speech_prob > 0.6 and seg.avg_logprob < -0.8:
        return False  # most likely not speech at all
    if seg.avg_logprob < -1.5:
        return False  # a wild guess
    if seg.compression_ratio > 2.6:
        return False  # a repetition loop
    return True


def apply_corrections(text: str, corrections: Mapping[str, str]) -> str:
    for wrong, right in corrections.items():
        if wrong.strip():
            text = re.sub(rf"(?<![\w']){re.escape(wrong.strip())}(?![\w'])", right, text, flags=re.IGNORECASE)
    return text


# "send high to Chandu" / "a high message": Whisper writes the word "hi" as "high" when it is the
# greeting someone asks to be sent. Only after a sending verb, or before "message", so "give me a
# high five", "it's high time" and "a high level" are left alone.
_SEND_VERB = r"(?:send|sent|say|says|text|message|write|tell|wish|type|drop)"
_HIGH_COMPOUND = (r"five|fives|time|level|levels|priority|school|speed|quality|volume|brightness|risk|score|"
                  r"resolution|temperature|importance|alert|performance|end|way|up|definition|contrast|res")
_HI_AFTER_VERB = re.compile(
    rf"\b({_SEND_VERB}\s+(?:(?:him|her|them|me|us)\s+)?(?:(?:a|an|the)\s+)?)high\b(?!\s+(?:{_HIGH_COMPOUND})\b)", re.I)
_HI_BEFORE_MESSAGE = re.compile(r"\bhigh(\s+(?:messages?|texts?)\b)", re.I)


def fix_greeting(text: str) -> str:
    text = _HI_AFTER_VERB.sub(lambda m: m.group(1) + "hi", text)
    return _HI_BEFORE_MESSAGE.sub(lambda m: "hi" + m.group(1), text)


# "Call <name>." came out as "Kaal <name>." (2026-12-08) and was answered with the time. Only the first word of a
# request is changed (after "Jarvis,"), so Hindi or Telugu speech that uses the word elsewhere is left alone.
_KAAL = re.compile(r"^(\s*(?:(?:hey|hi|ok|okay)[\s,]+)?(?:jarvis[\s,.!]+)?)kaal\b", re.I)


def fix_call(text: str) -> str:
    return _KAAL.sub(lambda m: m.group(1) + "Call", text, count=1)


def normalize_transcript(text: str, corrections: Mapping[str, str] | None = None) -> str:
    """What Jarvis acts on: the user's word corrections (names that are always misheard), then
    the "high" -> "hi" greeting fix and "Kaal" -> "Call" at the start."""
    return fix_call(fix_greeting(apply_corrections(text, corrections or {})))


def _confident(segments: Sequence[Segment]) -> bool:
    kept = [s for s in segments if s.text.strip()]
    return bool(kept) and all(s.avg_logprob > -0.4 and s.no_speech_prob < 0.2 for s in kept)


def finish_transcript(segments: Sequence[Segment], prompt: str, corrections: Mapping[str, str] | None = None) -> str:
    """Segments -> the request text ('' when nothing intelligible was said)."""
    parts = [s.text.strip() for s in segments if keep_segment(s) and s.text.strip()]
    text = collapse_repeats(" ".join(parts).strip())
    spoken = " ".join(_words(text)).replace("'", "")
    if spoken in _HALLUCINATIONS or (spoken in _POLITE and not _confident(segments)):
        return ""
    if is_prompt_echo(text, prompt):
        log.info("Dropped an echo of the vocabulary hint: %r", text)
        return ""
    return normalize_transcript(text, corrections)


def wav_bytes(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(audio.astype(np.int16).tobytes())
    return buffer.getvalue()


def flac_bytes(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Lossless FLAC (about half the size of WAV: a quicker upload on a weak connection),
    encoded with PyAV, which faster-whisper already brings along."""
    import av  # imported here: only the cloud path needs it

    buffer = io.BytesIO()
    container = av.open(buffer, mode="w", format="flac")
    try:
        stream = container.add_stream("flac", rate=sample_rate)
        stream.layout = "mono"
        samples = np.ascontiguousarray(audio.astype(np.int16).reshape(1, -1))
        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate = sample_rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    finally:
        container.close()
    return buffer.getvalue()


def compress_audio(audio: np.ndarray, sample_rate: int = 16000) -> tuple[bytes, str, str]:
    """(bytes, file extension, MIME type) for the upload: FLAC, or WAV if FLAC can't be made."""
    try:
        data = flac_bytes(audio, sample_rate)
        if data:
            return data, "flac", "audio/flac"
    except Exception as exc:  # any encoder problem: the WAV path always works
        log.debug("FLAC encoding failed (%s); sending WAV", exc)
    return wav_bytes(audio, sample_rate), "wav", "audio/wav"


# -- engines -------------------------------------------------------------------

class LocalSTT:
    """faster-whisper on the CPU: offline, but slower and less accurate than the cloud model."""

    def __init__(self, model: str = "base.en", device: str = "cpu", compute_type: str = "int8",
                 language: str = "en", download_root: Path | None = None,
                 prompt: str = "", corrections: Mapping[str, str] | None = None):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise VoiceUnavailable("the 'faster-whisper' package is not installed") from exc
        try:
            self.model = WhisperModel(
                model, device=device, compute_type=compute_type,
                download_root=str(download_root) if download_root else None,
            )
        except Exception as exc:
            raise VoiceUnavailable(f"could not load the Whisper model '{model}': {exc}") from exc
        self.model_name = model
        self.language = language
        self.prompt = prompt or build_prompt([])
        self.corrections = dict(corrections or {})

    def describe(self) -> str:
        return f"local {self.model_name}"

    def transcribe(self, audio: np.ndarray) -> str:
        """int16 mono 16 kHz audio -> text ('' when nothing intelligible was said)."""
        if audio.size == 0:
            return ""
        samples = audio.astype(np.float32) / 32768.0
        segments, _ = self.model.transcribe(
            samples,
            language=self.language,
            beam_size=5,
            condition_on_previous_text=False,
            initial_prompt=self.prompt,
            # A single pass. By default Whisper retries unclear audio at up to five higher
            # temperatures; on noise that once took 161 s and produced "No. No. No. ...".
            temperature=0.0,
            max_new_tokens=_MAX_TOKENS,
            without_timestamps=True,
        )
        return finish_transcript(
            [Segment(s.text, s.avg_logprob, s.no_speech_prob, s.compression_ratio) for s in segments],
            self.prompt, self.corrections)


SpeechToText = LocalSTT  # the name earlier code and tests use


class CloudSTT:
    """Whisper on an OpenAI-compatible transcription endpoint (Groq by default)."""

    def __init__(self, model: str = "whisper-large-v3-turbo", language: str = "en",
                 base_url: str = "https://api.groq.com/openai/v1", api_key_env: str = "GROQ_API_KEY",
                 timeout_s: float = 8.0, prompt: str = "", corrections: Mapping[str, str] | None = None,
                 opener: Any = None, sample_rate: int = 16000, fallback_model: str | None = None):
        self.model = model
        self.fallback_model = fallback_model
        self.language = language
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.prompt = prompt or build_prompt([])
        self.corrections = dict(corrections or {})
        self.sample_rate = sample_rate
        self._open = opener or shared_opener()

    def describe(self) -> str:
        return f"{self.model} (cloud)"

    def warm(self) -> None:
        """Open the connection ahead of time (called when the wake word is heard)."""
        if self.available() and hasattr(self._open, "warm"):
            self._open.warm(self.base_url)

    def available(self) -> bool:
        return bool(os.environ.get(self.api_key_env))

    def _body(self, audio: np.ndarray, boundary: str, model: str | None = None) -> bytes:
        fields = {"model": model or self.model, "response_format": "verbose_json", "temperature": "0",
                  "prompt": self.prompt}
        if self.language:
            fields["language"] = self.language
        parts = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode("utf-8")
            for name, value in fields.items()
        ]
        data, extension, mime = compress_audio(audio, self.sample_rate)
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.{extension}"\r\n'
                     f"Content-Type: {mime}\r\n\r\n".encode("utf-8"))
        parts.append(data)
        parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
        return b"".join(parts)

    def transcribe(self, audio: np.ndarray) -> str:
        """The main model; when it is rate-limited, the faster fallback model (each Groq model has
        its own allowance), so a busy minute costs a little accuracy instead of the cloud."""
        try:
            return self._transcribe_with(self.model, audio)
        except STTError as exc:
            if exc.kind == "rate_limit" and self.fallback_model and self.fallback_model != self.model:
                log.info("%s is rate-limited; using %s for this clip", self.model, self.fallback_model)
                return self._transcribe_with(self.fallback_model, audio)
            raise

    def _transcribe_with(self, model: str, audio: np.ndarray) -> str:
        if audio.size == 0:
            return ""
        key = os.environ.get(self.api_key_env)
        if not key:
            raise STTError(f"no {self.api_key_env} in .env", "auth")
        boundary = uuid.uuid4().hex
        request = urllib.request.Request(
            f"{self.base_url}/audio/transcriptions", data=self._body(audio, boundary, model),
            headers={"Authorization": f"Bearer {key}", "User-Agent": f"jarvis-agent/{__version__}",
                     "Content-Type": f"multipart/form-data; boundary={boundary}", "Accept": "application/json"})
        try:
            with self._open(request, timeout=self.timeout_s) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as exc:
            raise _http_error(exc) from exc
        except (socket.timeout, TimeoutError) as exc:
            raise STTError("speech recognition timed out", "timeout") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise STTError("speech recognition timed out", "timeout") from exc
            raise STTError(f"speech service unreachable: {exc.reason}", "network") from exc
        except (OSError, ValueError, http.client.HTTPException) as exc:
            # includes a connection dropped halfway through the answer (IncompleteRead)
            raise STTError(f"speech service error: {exc}", "server") from exc
        raw_segments = data.get("segments")
        if isinstance(raw_segments, list) and raw_segments:
            segments = [Segment(str(s.get("text", "")), float(s.get("avg_logprob", 0.0)),
                                float(s.get("no_speech_prob", 0.0)), float(s.get("compression_ratio", 1.0)))
                        for s in raw_segments if isinstance(s, dict)]
        else:
            segments = [Segment(str(data.get("text", "")))]
        return finish_transcript(segments, self.prompt, self.corrections)


def _http_error(exc: urllib.error.HTTPError) -> STTError:
    try:
        detail = json.loads(exc.read().decode("utf-8", "replace") or "{}").get("error", {}).get("message", "")
    except (ValueError, AttributeError):
        detail = ""
    detail = str(detail or exc.reason)[:200]
    if exc.code in (401, 403):
        return STTError(f"speech service rejected the API key: {detail}", "auth")
    if exc.code == 429:
        return STTError(f"speech service rate limit: {detail}", "rate_limit")
    if exc.code >= 500:
        return STTError(f"speech service HTTP {exc.code}: {detail}", "server")
    return STTError(f"speech service HTTP {exc.code}: {detail}", "bad_request")


# How long to stop trying the cloud after each kind of failure (seconds).
_COOLDOWN_S = {"auth": 3600.0, "rate_limit": 60.0, "network": 20.0, "timeout": 20.0, "server": 30.0, "bad_request": 0.0}


class HybridSTT:
    """Cloud first, local fallback. The local model loads in the background at start-up,
    so a dropped connection mid-conversation doesn't stall on a model load."""

    def __init__(self, cloud: CloudSTT | None, local_factory: Callable[[], LocalSTT] | None,
                 clock: Callable[[], float] = time.monotonic, preload: bool = True):
        if cloud is None and local_factory is None:
            raise VoiceUnavailable("no speech-to-text engine configured")
        self.cloud = cloud if cloud is not None and cloud.available() else None
        if cloud is not None and self.cloud is None:
            log.warning("No %s in .env: using local speech recognition only", cloud.api_key_env)
        self._local_factory = local_factory
        self._local: LocalSTT | None = None
        self._local_error: str | None = None
        self._local_ready = threading.Event()
        self._clock = clock
        self._skip_cloud_until = 0.0
        if local_factory is None:
            self._local_ready.set()
        elif self.cloud is None:
            self._load_local()  # it's the only engine: load it now and fail loudly
            if self._local is None:
                raise VoiceUnavailable(self._local_error or "local speech model unavailable")
        elif preload:
            threading.Thread(target=self._load_local, name="stt-local-load", daemon=True).start()

    def _load_local(self) -> None:
        try:
            self._local = self._local_factory()  # type: ignore[misc]
        except VoiceUnavailable as exc:
            self._local_error = str(exc)
            log.warning("Local speech model unavailable: %s", exc)
        finally:
            self._local_ready.set()

    def describe(self) -> str:
        names = []
        if self.cloud is not None:
            names.append(self.cloud.describe())
        if self._local_factory is not None:
            names.append("local fallback" if self.cloud is not None else "local")
        return " + ".join(names)

    def transcribe(self, audio: np.ndarray) -> str:
        if self.cloud is not None and self._clock() >= self._skip_cloud_until:
            try:
                return self.cloud.transcribe(audio)
            except STTError as exc:
                cooldown = _COOLDOWN_S.get(exc.kind, 30.0)
                self._skip_cloud_until = self._clock() + cooldown
                log.warning("Cloud speech recognition failed (%s: %s); using the local model for %.0f s",
                            exc.kind, exc, cooldown)
            except Exception as exc:  # a bug or odd network error must never end the voice session
                self._skip_cloud_until = self._clock() + 20.0
                log.exception("Cloud speech recognition crashed (%s); using the local model", type(exc).__name__)
        if self._local_factory is None:
            return ""
        if not self._local_ready.is_set():
            if self._local is None and not self._local_ready.wait(30):
                return ""
        if self._local is None:
            return ""
        try:
            return self._local.transcribe(audio)
        except Exception:
            log.exception("Local speech recognition failed")
            return ""

    def warm(self) -> None:
        """Pre-open the cloud connection (the wake word was just heard, speech follows)."""
        if self.cloud is not None:
            try:
                self.cloud.warm()
            except Exception:
                log.debug("Could not warm the cloud connection", exc_info=True)


def build_stt(voice, download_root: Path | None = None, extra_vocabulary: Iterable[str] = ()) -> HybridSTT:
    """The speech recogniser the settings ask for (`voice.stt_engine`): cloud with a local
    fallback by default, or either alone. `extra_vocabulary` adds names Jarvis knows by itself
    (contacts, installed apps, what it remembers) to the words Whisper should spell right."""
    prompt = build_prompt([*voice.vocabulary, *extra_vocabulary])
    corrections = voice.corrections
    cloud = None
    if voice.stt_engine in ("auto", "cloud"):
        cloud = CloudSTT(model=voice.stt_cloud_model, language=voice.language, timeout_s=voice.stt_cloud_timeout_s,
                         prompt=prompt, corrections=corrections, sample_rate=voice.sample_rate,
                         fallback_model=voice.stt_cloud_fallback_model or None)
        if voice.stt_engine == "cloud" and not cloud.available():
            raise VoiceUnavailable(f"stt_engine is 'cloud' but there is no {cloud.api_key_env} in .env")
    local_factory = None
    if voice.stt_engine in ("auto", "local"):
        def local_factory() -> LocalSTT:
            return LocalSTT(voice.stt_model, voice.stt_device, voice.stt_compute_type, voice.language,
                            download_root=download_root, prompt=prompt, corrections=corrections)
    return HybridSTT(cloud, local_factory)
