"""Neural voices from Microsoft's online speech service (the ones Edge reads pages aloud with), as a voice for
the same sentence-by-sentence playback pipeline Piper uses (`PiperSpeaker` takes any object with
`.config.sample_rate` and `.synthesize(text, config)`).

Why: the Marvel-JARVIS sound the user asked for is a calm British male voice, and the best free one is
`en-GB-RyanNeural`; a "Siri-like" voice is `en-US-AriaNeural`. They sound far more natural than the offline
Piper voice, and they cost no CPU.

What it costs, plainly:
* Every sentence Jarvis says is sent to Microsoft to be turned into audio (replies can quote a message or an
  email). Set `voice.tts_engine: piper` to keep speech fully offline.
* It is the unofficial interface of a free service, so it can change or stop working. When it fails (offline,
  blocked, changed) the next sentence is spoken by the Piper voice instead, and after two failures in a row
  Jarvis stops trying for 45 seconds so replies don't each wait for a timeout.
* Short, repeated phrases ("Done.", "Sent.") are kept on disk (`data/tts_cache`), so they are instant and work
  offline after the first time.

The voice can be changed by speech ("change your voice to Siri"); the choice lives in `data/voice.json`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from app.voice.audio import VoiceUnavailable

log = logging.getLogger("jarvis.voice.edge")

SAMPLE_RATE = 24000
MAX_CACHED_CHARS = 90
MAX_CACHE_FILES = 400
OFFLINE_RETRY_S = 45.0
_VOICE_ID = re.compile(r"^en-[A-Z]{2}-[A-Za-z]+Neural$")


@dataclass(frozen=True)
class Persona:
    voice: str          # Microsoft voice id
    label: str          # how it is named when spoken
    rate: int = 0       # percent, relative to the voice's usual pace
    pitch: int = 0      # Hz, relative


PERSONAS: dict[str, Persona] = {
    "jarvis": Persona("en-GB-RyanNeural", "Jarvis", rate=-4),               # calm British male: the film's J.A.R.V.I.S.
    "thomas": Persona("en-GB-ThomasNeural", "Thomas, a British voice"),
    "friday": Persona("en-IE-EmilyNeural", "Friday", rate=-2),              # F.R.I.D.A.Y. is Irish
    "siri": Persona("en-US-AriaNeural", "Siri"),
    "siri_male": Persona("en-US-AndrewNeural", "the male Siri"),
    "siri_uk": Persona("en-GB-SoniaNeural", "the British Siri"),
    "siri_uk_male": Persona("en-GB-ThomasNeural", "the British male Siri"),
    "indian": Persona("en-IN-PrabhatNeural", "the Indian English male"),
    "indian_female": Persona("en-IN-NeerjaNeural", "the Indian English female"),
}
_ALIASES = {
    "british": "jarvis", "british_male": "jarvis", "male": "jarvis", "butler": "jarvis", "marvel": "jarvis",
    "iron_man": "jarvis", "ironman": "jarvis", "jarvis_voice": "jarvis", "default": "jarvis", "ryan": "jarvis",
    "irish": "friday", "emily": "friday",
    "female": "siri", "american": "siri", "us": "siri", "aria": "siri", "apple": "siri", "iphone": "siri",
    "american_male": "siri_male", "andrew": "siri_male", "male_siri": "siri_male", "siri_us_male": "siri_male",
    "british_siri": "siri_uk", "uk_siri": "siri_uk", "siri_british": "siri_uk", "british_male_siri": "siri_uk_male",
    "siri_british_male": "siri_uk_male", "british_siri_male": "siri_uk_male",
    "british_female": "siri_uk", "sonia": "siri_uk", "uk": "siri_uk", "daniel": "siri_uk_male",
    "indian_male": "indian", "india": "indian", "prabhat": "indian", "neerja": "indian_female",
}


def persona_key(name: str) -> str | None:
    """The preset a spoken name means ("the Siri voice", "Iron Man" -> 'siri', 'jarvis'), or None."""
    key = re.sub(r"[^a-z0-9]+", "_", name.lower().replace("’", "'")).strip("_")
    key = re.sub(r"^(?:the|a|an|your|my)_", "", key)
    key = re.sub(r"_(?:voice|style|accent)$", "", key)
    key = _ALIASES.get(key, key)
    return key if key in PERSONAS else None


class VoiceChoice:
    """Which voice and pace are in use. Shared by the speaker (reads it for every sentence) and the `voice` tool
    (changes it), and remembered in a small file between runs."""

    def __init__(self, path: Path | None = None, persona: str = "jarvis", rate: int = 0):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.key = persona_key(persona) or "jarvis"
        self.voice_id = PERSONAS[self.key].voice
        if persona and persona_key(persona) is None and _VOICE_ID.match(persona):
            self.key, self.voice_id = "custom", persona
        self.rate = max(-50, min(50, int(rate)))
        self._load()

    def _load(self) -> None:
        if self.path is None:
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        try:
            self.rate = max(-50, min(50, int(data.get("rate", self.rate))))
        except (TypeError, ValueError):
            pass
        chosen = str(data.get("persona", ""))
        if persona_key(chosen):
            self.key = persona_key(chosen) or self.key
            self.voice_id = PERSONAS[self.key].voice
        elif _VOICE_ID.match(chosen):
            self.key, self.voice_id = "custom", chosen

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"persona": self.key if self.key != "custom" else self.voice_id,
                                             "rate": self.rate}), encoding="utf-8")
        except OSError:
            log.warning("Could not save the voice choice", exc_info=True)

    def speech(self) -> tuple[str, str, str]:
        """(voice id, rate, pitch) in the form the service wants: 'en-GB-RyanNeural', '-4%', '+0Hz'."""
        base = PERSONAS.get(self.key)
        rate = max(-50, min(50, (base.rate if base else 0) + self.rate))
        pitch = base.pitch if base else 0
        return self.voice_id, f"{rate:+d}%", f"{pitch:+d}Hz"

    def label(self) -> str:
        persona = PERSONAS.get(self.key)
        return persona.label if persona else self.voice_id

    def set(self, name: str) -> str:
        """Switch voice. Returns what to say; raises ValueError if there is no such voice."""
        key = persona_key(name)
        with self._lock:
            if key is not None:
                self.key, self.voice_id = key, PERSONAS[key].voice
            elif _VOICE_ID.match(name.strip()):
                self.key, self.voice_id = "custom", name.strip()
            else:
                raise ValueError(f"I don't have a voice called {name.strip()[:30]}.")
            self._save()
            return f"This is {self.label()}."

    def faster(self, step: int = 10) -> int:
        with self._lock:
            self.rate = max(-50, min(50, self.rate + step))
            self._save()
            return self.rate

    def reset(self) -> None:
        with self._lock:
            self.key, self.voice_id, self.rate = "jarvis", PERSONAS["jarvis"].voice, 0
            self._save()


_choices: dict[str, VoiceChoice] = {}


def get_choice(settings: Any) -> VoiceChoice:
    """The one VoiceChoice for these settings (the speaker and the voice tool share it)."""
    path = settings.data_dir / "voice.json"
    key = str(path)
    if key not in _choices:
        _choices[key] = VoiceChoice(path, settings.voice.persona, settings.voice.speech_rate)
    return _choices[key]


# -- synthesis ---------------------------------------------------------------------------------

class _Config:
    sample_rate = SAMPLE_RATE


class _Chunk:
    def __init__(self, samples: np.ndarray):
        self.audio_int16_array = samples


async def _stream(text: str, voice: str, rate: str, pitch: str) -> bytes:
    import edge_tts

    data = bytearray()
    async for chunk in edge_tts.Communicate(text, voice, rate=rate, pitch=pitch).stream():
        if chunk["type"] == "audio":
            data += chunk["data"]
    return bytes(data)


def fetch_network(text: str, voice: str, rate: str, pitch: str, timeout_s: float) -> np.ndarray:
    """Speech for `text` as mono int16 samples at 24 kHz. Raises on any failure."""
    import miniaudio

    mp3 = asyncio.run(asyncio.wait_for(_stream(text, voice, rate, pitch), timeout_s))
    if not mp3:
        raise RuntimeError("the speech service returned no audio")
    decoded = miniaudio.decode(mp3, output_format=miniaudio.SampleFormat.SIGNED16, nchannels=1,
                               sample_rate=SAMPLE_RATE)
    return np.array(decoded.samples, dtype=np.int16)


def _resample(samples: np.ndarray, source_rate: int) -> np.ndarray:
    if source_rate == SAMPLE_RATE or samples.size == 0:
        return samples
    n = int(round(samples.size * SAMPLE_RATE / source_rate))
    x = np.linspace(0, samples.size - 1, num=n)
    return np.interp(x, np.arange(samples.size), samples.astype(np.float32)).astype(np.int16)


class EdgeVoice:
    """Quacks like a PiperVoice: `.config.sample_rate`, `.synthesize(text, config)`."""

    config = _Config()

    def __init__(self, choice: VoiceChoice, cache_dir: Path | None = None, fallback: Any = None,
                 timeout_s: float = 8.0, fetch: Callable[..., np.ndarray] | None = None,
                 clock: Callable[[], float] = time.monotonic, sapi_factory: Callable[[], Any] | None = None):
        self.choice = choice
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.fallback = fallback            # a PiperVoice, or None
        # Last resort when the online voice fails and there is no Piper voice: the Windows voice, built on first
        # use (so nothing starts while the online voice works) and spoken straight from here.
        self._sapi_factory = sapi_factory
        self._sapi: Any = None
        self.timeout_s = timeout_s
        self._fetch = fetch or fetch_network
        self._clock = clock
        self._failures = 0
        self._retry_at = 0.0
        self.last_source = ""               # "cache" | "network" | "fallback" | "" (for tests and the log)

    # -- the disk cache of short phrases ---------------------------------------------------------

    def _cache_path(self, text: str, voice: str, rate: str, pitch: str) -> Path | None:
        if self.cache_dir is None or len(text) > MAX_CACHED_CHARS:
            return None
        digest = hashlib.sha1(f"{voice}|{rate}|{pitch}|{text}".encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.npy"

    def _cache_get(self, path: Path | None) -> np.ndarray | None:
        if path is None or not path.exists():
            return None
        try:
            samples = np.load(path, allow_pickle=False)
        except (OSError, ValueError):
            return None
        return samples if samples.dtype == np.int16 and samples.ndim == 1 and samples.size else None

    def _cache_put(self, path: Path | None, samples: np.ndarray) -> None:
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
            with os.fdopen(fd, "wb") as f:
                np.save(f, samples, allow_pickle=False)
            os.replace(tmp, path)
            files = sorted(path.parent.glob("*.npy"), key=lambda p: p.stat().st_mtime)
            for old in files[:max(0, len(files) - MAX_CACHE_FILES)]:
                old.unlink(missing_ok=True)
        except OSError:
            log.debug("Could not cache a phrase", exc_info=True)

    # -- synthesis -------------------------------------------------------------------------------

    def offline(self) -> bool:
        return self._clock() < self._retry_at

    def warm_up(self) -> None:
        for _ in self.synthesize("Hello.", speak_offline=False):
            pass

    def interrupt(self) -> None:
        """Silence the Windows voice if it is speaking (PiperSpeaker.stop calls this)."""
        if self._sapi is not None:
            self._sapi.stop()

    def _speak_with_sapi(self, text: str) -> bool:
        if self._sapi is None:
            if self._sapi_factory is None:
                return False
            try:
                self._sapi = self._sapi_factory()
            except Exception as exc:
                log.warning("No Windows voice to fall back on (%s)", exc)
                self._sapi_factory = None
                return False
        self._sapi.say(text, wait=True)
        return True

    def synthesize(self, text: str, syn_config: Any = None, speak_offline: bool = True) -> Iterator[_Chunk]:
        """Speech for `text`. When there is no way to make audio at all (online voice down, no Piper voice) and
        `speak_offline` is set, the Windows voice says it directly and nothing is yielded."""
        voice, rate, pitch = self.choice.speech()
        path = self._cache_path(text, voice, rate, pitch)
        samples = self._cache_get(path)
        self.last_source = "cache" if samples is not None else ""
        if samples is None and not self.offline():
            try:
                samples = self._fetch(text, voice, rate, pitch, self.timeout_s)
            except Exception as exc:
                self._failures += 1
                log.warning("The online voice failed (%s: %s)%s", type(exc).__name__, str(exc)[:80],
                            "; using the offline voice for a while" if self._failures >= 2 else "")
                if self._failures >= 2:
                    self._retry_at = self._clock() + OFFLINE_RETRY_S
                samples = None
            else:
                self._failures = 0
                self.last_source = "network"
                self._cache_put(path, samples)
        if samples is None and self.fallback is not None:
            parts = [np.asarray(c.audio_int16_array) for c in self.fallback.synthesize(text)]
            if parts:
                samples = _resample(np.concatenate(parts), int(self.fallback.config.sample_rate))
                self.last_source = "fallback"
        if samples is None and self.fallback is None and speak_offline and self._speak_with_sapi(text):
            self.last_source = "sapi"
        if samples is not None and samples.size:
            yield _Chunk(samples)


# What Jarvis says all day long. Fetched once, quietly, a little after start-up, so they are instant from then on.
WARM_PHRASES = (
    "Jarvis online.", "Yes?", "Okay.", "Done.", "Stopped.", "Sent.", "Opened.", "You're welcome.", "Goodbye.",
    "Going to sleep.", "Please say yes or no.", "I'll take that as a no.", "Sorry, I didn't catch that.",
    "Working on that. Go ahead with the next one.", "Which one?", "Message sent.", "Calling.",
)
WARM_DELAY_S = 15.0


def warm_cache(voice: "EdgeVoice", phrases: tuple[str, ...] = WARM_PHRASES, delay_s: float = WARM_DELAY_S,
               sleep: Callable[[float], None] = time.sleep) -> int:
    """Synthesise `phrases` (as the speaker will split them) so they are in the disk cache. Gives up at the
    first failure. Returns how many were fetched."""
    from app.voice.piper_tts import prepare

    sleep(delay_s)
    fetched = 0
    for phrase in phrases:
        for piece in prepare(phrase):
            if voice.offline():
                return fetched
            for _ in voice.synthesize(piece, speak_offline=False):
                pass
            if voice.last_source == "network":
                fetched += 1
                sleep(0.3)               # gently: this runs while Jarvis may be listening and talking
            elif voice.last_source == "fallback":
                return fetched           # the online voice isn't working: don't fill the cache with the other one
    return fetched


def build_edge_speaker(settings: Any, cancel: Any, piper_model: Path | None = None) -> Any:
    """A speaker that uses the online voice and, if it can't, the Piper voice. Raises VoiceUnavailable
    if the packages aren't installed or there is no sound output."""
    try:
        import edge_tts  # noqa: F401
        import miniaudio  # noqa: F401
    except ImportError as exc:
        raise VoiceUnavailable("the 'edge-tts' and 'miniaudio' packages are not installed "
                               "(pip install edge-tts miniaudio)") from exc
    from app.voice.piper_tts import PiperSpeaker

    fallback = None
    if piper_model is not None and piper_model.exists():
        try:
            fallback = PiperSpeaker._load_voice(piper_model)
        except VoiceUnavailable as exc:
            log.info("No offline backup voice (%s)", exc)
    def windows_voice() -> Any:
        from app.voice.tts import SapiSpeaker

        return SapiSpeaker(settings.voice.tts_voice, settings.voice.tts_rate, cancel)

    voice = EdgeVoice(get_choice(settings), settings.data_dir / "tts_cache", fallback=fallback,
                      sapi_factory=windows_voice if fallback is None else None)
    speaker = PiperSpeaker(cancel=cancel, voice=voice)
    threading.Thread(target=warm_cache, args=(voice,), name="voice-warm", daemon=True).start()
    return speaker
