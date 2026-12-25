"""Speech-to-Text via faster-whisper with CUDA float16 default and CPU int8 fallback."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import logging
from typing import Any, Protocol, runtime_checkable

import numpy as np

from voice_noah.config import STTConfig

_logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TranscriptResult:
    """Structured speech-to-text transcription output."""

    text: str
    language: str
    duration_s: float


@runtime_checkable
class STTBackend(Protocol):
    """Protocol for Speech-to-Text transcription backends."""

    def transcribe(self, audio_float32_16k: np.ndarray, language: str) -> TranscriptResult:
        """Transcribe a 1D float32 16kHz audio array into `TranscriptResult`."""
        ...


class FasterWhisperBackend:
    """Lazy-loading `faster-whisper` backend with automatic CUDA -> CPU/int8 fallback."""

    SAMPLE_RATE = 16000

    def __init__(
        self,
        model_size: str = "small.en",
        device: str = "cuda",
        compute_type: str = "float16",
        *,
        faster_whisper_module: Any | None = None,
    ) -> None:
        self.model_size = model_size
        self.requested_device = device
        self.requested_compute_type = compute_type
        self.active_device = device
        self.active_compute_type = compute_type
        self.fallback_reason: str | None = None
        self._fw_module = faster_whisper_module
        self._model: Any | None = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        fw = self._fw_module
        if fw is None:
            fw = importlib.import_module("faster_whisper")
        whisper_model_cls = getattr(fw, "WhisperModel")

        try:
            self._model = whisper_model_cls(
                self.model_size,
                device=self.requested_device,
                compute_type=self.requested_compute_type,
            )
            self.active_device = self.requested_device
            self.active_compute_type = self.requested_compute_type
            self.fallback_reason = None
        except Exception as exc:
            if self.requested_device.lower() == "cpu":
                raise
            _logger.warning(
                "CUDA WhisperModel init failed (%s); falling back to cpu/int8", exc
            )
            self.fallback_reason = f"CUDA init failed: {exc}"
            self._model = whisper_model_cls(
                self.model_size,
                device="cpu",
                compute_type="int8",
            )
            self.active_device = "cpu"
            self.active_compute_type = "int8"

        return self._model

    def initialize(self) -> None:
        """Explicitly load the underlying WhisperModel (with CUDA fallback if needed)."""
        self._ensure_model()

    def transcribe(
        self,
        audio_float32_16k: np.ndarray,
        language: str = "en",
    ) -> TranscriptResult:
        arr = np.asarray(audio_float32_16k, dtype=np.float32).ravel()
        if arr.size == 0:
            return TranscriptResult(text="", language=language, duration_s=0.0)

        model = self._ensure_model()
        segments, info = model.transcribe(arr, language=language, vad_filter=False)
        text_parts = [
            str(getattr(seg, "text", "")).strip()
            for seg in segments
            if getattr(seg, "text", "").strip()
        ]
        text = " ".join(text_parts).strip()
        detected_lang = str(getattr(info, "language", language) or language)
        duration_val = getattr(info, "duration", None)
        duration_s = (
            float(duration_val)
            if duration_val is not None
            else arr.size / float(self.SAMPLE_RATE)
        )
        return TranscriptResult(text=text, language=detected_lang, duration_s=duration_s)


class WhisperSTT:
    """High-level STT wrapper configured from `STTConfig`."""

    def __init__(
        self,
        config: STTConfig | None = None,
        backend: STTBackend | None = None,
    ) -> None:
        self.config = config or STTConfig()
        self._backend = backend

    @property
    def backend(self) -> STTBackend:
        if self._backend is None:
            self._backend = FasterWhisperBackend(
                model_size=self.config.model_size,
                device=self.config.device,
                compute_type=self.config.compute_type,
            )
        return self._backend

    def transcribe(
        self,
        audio_float32_16k: np.ndarray,
        language: str | None = None,
    ) -> TranscriptResult:
        arr = np.asarray(audio_float32_16k, dtype=np.float32).ravel()
        lang = language or self.config.language
        if arr.size == 0:
            return TranscriptResult(text="", language=lang, duration_s=0.0)
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        arr = np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)
        return self.backend.transcribe(arr, language=lang)


__all__ = [
    "FasterWhisperBackend",
    "STTBackend",
    "TranscriptResult",
    "WhisperSTT",
]
