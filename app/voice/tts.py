"""Text-to-speech via the built-in Windows SAPI voices - offline, no extra install."""

from __future__ import annotations

import logging
import queue
import threading
from pathlib import Path
from typing import Protocol

from app.agent.cancellation import CancelToken
from app.voice.audio import VoiceUnavailable
from app.voice.speech_text import speakable

log = logging.getLogger("jarvis.voice.tts")

_ASYNC = 1           # SVSFlagsAsync
_PURGE = 2           # SVSFPurgeBeforeSpeak - interrupts whatever is being said
_NOT_XML = 16        # SVSFIsNotXML - never interpret text as SAPI markup
_SAFT16kHz16BitMono = 18
_SSFM_CREATE_FOR_WRITE = 3


class Speaker(Protocol):
    def say(self, text: str, wait: bool = True) -> None: ...
    def stop(self) -> None: ...


class SilentSpeaker:
    def say(self, text: str, wait: bool = True) -> None:
        pass

    def stop(self) -> None:
        pass


class SapiSpeaker:
    """SAPI voice on a thread of its own.

    COM objects belong to the thread that made them, and several tasks may want to speak at
    the same time. So one speech thread owns the voice and everyone else queues: sentences
    come out in order, never over each other, and `stop()` silences the current sentence and
    everything queued before it."""

    def __init__(self, voice: str = "", rate: int = 1, cancel: CancelToken | None = None):
        try:
            import win32com.client
        except ImportError as exc:
            raise VoiceUnavailable("pywin32 is required for Windows text-to-speech") from exc
        self._client = win32com.client
        self.voice_name = voice
        self.rate = rate
        self.cancel = cancel
        self._queue: queue.Queue[tuple[str, threading.Event, int] | None] = queue.Queue()
        self._generation = 0
        self._voices: list[str] = []
        self._ready = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._loop, name="speech", daemon=True)
        self._thread.start()
        if not self._ready.wait(10) or self._error is not None:
            raise VoiceUnavailable(f"could not start text-to-speech: {self._error or 'timed out'}")

    def _configure(self, sp_voice) -> None:
        if self.voice_name:
            for token in sp_voice.GetVoices():
                if self.voice_name.lower() in token.GetDescription().lower():
                    sp_voice.Voice = token
                    break
            else:
                log.warning("TTS voice '%s' not found; using the default voice", self.voice_name)
        sp_voice.Rate = self.rate

    def _loop(self) -> None:
        import pythoncom

        pythoncom.CoInitialize()
        try:
            try:
                voice = self._client.Dispatch("SAPI.SpVoice")
                self._configure(voice)
                self._voices = [token.GetDescription() for token in voice.GetVoices()]
            except Exception as exc:
                self._error = exc
                return
            finally:
                self._ready.set()
            while True:
                item = self._queue.get()
                if item is None:
                    return
                text, done, generation = item
                try:
                    if generation == self._generation:
                        voice.Speak(text, _ASYNC | _NOT_XML)
                        while not voice.WaitUntilDone(80):
                            if generation != self._generation:  # stop() was called
                                voice.Speak("", _ASYNC | _PURGE)
                                break
                except Exception:
                    log.exception("Text-to-speech failed")
                finally:
                    done.set()
        finally:
            pythoncom.CoUninitialize()

    def voices(self) -> list[str]:
        return list(self._voices)

    def say(self, text: str, wait: bool = True) -> None:
        text = speakable(text) if text else ""
        if not text:
            return
        done = threading.Event()
        self._queue.put((text, done, self._generation))
        if wait:
            while not done.wait(0.1):
                if not self._thread.is_alive():
                    return

    def stop(self) -> None:
        """Silence what is being said and drop everything queued."""
        self._generation += 1

    def close(self) -> None:
        self._queue.put(None)

    def save_wav(self, text: str, path: Path) -> None:
        """Render speech to a 16 kHz mono WAV file (used for testing the voice pipeline)."""
        stream = self._client.Dispatch("SAPI.SpFileStream")
        audio_format = self._client.Dispatch("SAPI.SpAudioFormat")
        audio_format.Type = _SAFT16kHz16BitMono
        stream.Format = audio_format
        stream.Open(str(path), _SSFM_CREATE_FOR_WRITE, False)
        writer = self._client.Dispatch("SAPI.SpVoice")
        self._configure(writer)
        writer.AudioOutputStream = stream
        writer.Speak(text, _NOT_XML)
        stream.Close()
