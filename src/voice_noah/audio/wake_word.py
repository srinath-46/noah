"""Wake-word detection via openWakeWord with 512->1280 int16 buffering."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path
import time
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from voice_noah.config import ConfigError, WakeWordConfig


@dataclass(slots=True)
class WakeDetection:
    """Result emitted by `WakeWordDetector.process_frame`."""

    detected: bool
    label: str
    score: float


@runtime_checkable
class WakeWordBackend(Protocol):
    """Protocol for wake-word scoring models accepting 1280-sample int16 chunks."""

    def predict(self, pcm_int16: np.ndarray) -> dict[str, float]:
        """Score a 1D int16 PCM chunk (1280 samples @ 16kHz) and return label->score."""
        ...


class OpenWakeWordBackend:
    """Lazy-loading wrapper around `openwakeword.model.Model`."""

    def __init__(
        self,
        model_name: str = "hey_jarvis",
        custom_model_path: str | None = None,
        inference_framework: str = "onnx",
        *,
        openwakeword_module: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.custom_model_path = custom_model_path
        self.inference_framework = inference_framework
        self._oww_module = openwakeword_module
        self._model: Any | None = None
        self.active_model_source: str = ""

        # Fail fast if an explicit custom_model_path is missing
        if self.custom_model_path is not None:
            path = Path(self.custom_model_path)
            if not path.is_file():
                raise ConfigError(
                    f"Configured wake_word.custom_model_path does not exist: {path}"
                )
            suffix = path.suffix.lower()
            if suffix not in (".onnx", ".tflite"):
                raise ConfigError(
                    f"Unsupported custom wake word model extension {suffix!r} for {path}; expected .onnx or .tflite"
                )

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        oww = self._oww_module
        if oww is None:
            oww = importlib.import_module("openwakeword")
        model_cls = getattr(getattr(oww, "model", oww), "Model", None)
        if model_cls is None:
            model_mod = importlib.import_module("openwakeword.model")
            model_cls = getattr(model_mod, "Model")

        if self.custom_model_path is not None:
            model_path = str(Path(self.custom_model_path))
            self._model = model_cls(
                wakeword_models=[model_path],
                inference_framework=self.inference_framework,
            )
            self.active_model_source = model_path
        else:
            self._model = model_cls(
                wakeword_models=[self.model_name],
                inference_framework=self.inference_framework,
            )
            self.active_model_source = self.model_name

        return self._model

    def initialize(self) -> None:
        """Explicitly instantiate the underlying openWakeWord model."""
        self._ensure_model()

    def predict(self, pcm_int16: np.ndarray) -> dict[str, float]:
        model = self._ensure_model()
        chunk = np.asarray(pcm_int16, dtype=np.int16).ravel()
        raw_scores = model.predict(chunk)
        return {str(label): float(score) for label, score in dict(raw_scores).items()}


def float32_to_int16(frame_float32: np.ndarray) -> np.ndarray:
    """Convert normalized float32 audio in [-1.0, 1.0] to 1D int16 PCM."""
    arr = np.asarray(frame_float32, dtype=np.float32).ravel()
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(arr, -1.0, 1.0)
    return np.round(clipped * 32767.0).astype(np.int16)


class WakeWordDetector:
    """Buffers 512-sample float32 frames into 1280-sample int16 chunks for wake scoring."""

    CHUNK_SAMPLES = 1280

    def __init__(
        self,
        config: WakeWordConfig | None = None,
        backend: WakeWordBackend | None = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or WakeWordConfig()
        self._backend = backend
        self._clock = clock or time.monotonic
        self._buffer = np.empty(0, dtype=np.int16)
        self._last_trigger_at: float | None = None

        # Validate custom_model_path immediately even if backend is lazily instantiated
        if self._backend is None and self.config.custom_model_path is not None:
            path = Path(self.config.custom_model_path)
            if not path.is_file():
                raise ConfigError(
                    f"Configured wake_word.custom_model_path does not exist: {path}"
                )

    @property
    def backend(self) -> WakeWordBackend:
        if self._backend is None:
            self._backend = OpenWakeWordBackend(
                model_name=self.config.model_name,
                custom_model_path=self.config.custom_model_path,
                inference_framework=self.config.inference_framework,
            )
        return self._backend

    @property
    def buffered_samples(self) -> int:
        return int(self._buffer.size)

    def reset(self) -> None:
        """Clear pending PCM buffer and cooldown state."""
        self._buffer = np.empty(0, dtype=np.int16)
        self._last_trigger_at = None

    def process_frame(
        self,
        frame_float32: np.ndarray,
        *,
        now: float | None = None,
    ) -> WakeDetection:
        """Buffer an incoming float32 frame and score complete 1280-sample int16 chunks."""
        if not self.config.enabled:
            return WakeDetection(detected=False, label=self.config.model_name, score=0.0)

        pcm_int16 = float32_to_int16(frame_float32)
        if pcm_int16.size > 0:
            self._buffer = (
                pcm_int16
                if self._buffer.size == 0
                else np.concatenate((self._buffer, pcm_int16))
            )

        best_label = self.config.model_name
        best_score = 0.0
        triggered = False
        current_time = self._clock() if now is None else float(now)

        while self._buffer.size >= self.CHUNK_SAMPLES:
            chunk = self._buffer[: self.CHUNK_SAMPLES]
            self._buffer = self._buffer[self.CHUNK_SAMPLES :]
            scores = self.backend.predict(chunk)
            if not scores:
                continue
            chunk_label, chunk_score = max(scores.items(), key=lambda kv: float(kv[1]))
            chunk_score_f = float(chunk_score)
            if chunk_score_f >= best_score:
                best_score = chunk_score_f
                best_label = str(chunk_label)

            if chunk_score_f >= self.config.threshold:
                in_cooldown = (
                    self._last_trigger_at is not None
                    and (current_time - self._last_trigger_at) < self.config.cooldown_seconds
                )
                if not in_cooldown:
                    triggered = True
                    self._last_trigger_at = current_time

        return WakeDetection(detected=triggered, label=best_label, score=best_score)


__all__ = [
    "OpenWakeWordBackend",
    "WakeDetection",
    "WakeWordBackend",
    "WakeWordDetector",
    "float32_to_int16",
]
