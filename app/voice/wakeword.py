"""Wake-word detection with openWakeWord's pre-trained "hey jarvis" model (README §12).

Runs locally on every 80 ms audio frame; nothing reaches the LLM until it fires.
"""

from __future__ import annotations

import logging
import os

import numpy as np

from app.voice.audio import VoiceUnavailable

log = logging.getLogger("jarvis.voice.wakeword")


class WakeWordDetector:
    def __init__(self, model_name: str = "hey_jarvis", threshold: float = 0.5):
        try:
            import openwakeword
            from openwakeword.model import Model
            from openwakeword.utils import download_models
        except ImportError as exc:
            raise VoiceUnavailable("the 'openwakeword' package is not installed") from exc

        if model_name not in openwakeword.MODELS:
            raise VoiceUnavailable(f"unknown wake-word model '{model_name}' (have: {', '.join(openwakeword.MODELS)})")
        expected = [p for p in openwakeword.get_pretrained_model_paths("onnx") if model_name in os.path.basename(p)]
        if not expected or not all(os.path.exists(p) for p in expected):
            log.info("Downloading wake-word model %s", model_name)
            try:
                download_models(model_names=[model_name])
            except Exception as exc:
                raise VoiceUnavailable(f"could not download the wake-word model: {exc}") from exc

        self.model = Model(wakeword_models=[model_name], inference_framework="onnx")
        self.threshold = threshold
        self.last_score = 0.0

    def score(self, frame: np.ndarray) -> float:
        scores = self.model.predict(frame)
        self.last_score = max(scores.values(), default=0.0)
        return self.last_score

    def detected(self, frame: np.ndarray) -> bool:
        return self.score(frame) >= self.threshold

    def reset(self) -> None:
        self.model.reset()
