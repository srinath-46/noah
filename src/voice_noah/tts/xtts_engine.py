"""Coqui XTTS-v2 consented voice-cloning engine (strictly lazy-loaded)."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any, Callable

import numpy as np

from voice_noah.tts.base import SpeechAudio


class VoiceClonePermissionError(RuntimeError):
    """Raised when XTTS voice cloning is invoked without consent or valid .wav."""


class XTTSEngine:
    """Lazy-loading Coqui XTTS-v2 engine requiring explicit consent and .wav file."""

    name: str = "xtts"
    MODEL_ID: str = "tts_models/multilingual/multi-dataset/xtts_v2"

    def __init__(
        self,
        reference_wav: str | Path | None = None,
        consent_confirmed: bool = False,
        language: str = "en",
        device: str = "cuda",
        sample_rate: int = 24000,
        *,
        tts_module: Any | None = None,
        tts_factory: Callable[..., Any] | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        self.reference_wav = str(reference_wav) if reference_wav is not None else None
        self.consent_confirmed = bool(consent_confirmed)
        self.language = language
        self.device = device
        self.sample_rate = sample_rate
        self._tts_module = tts_module
        self._tts_factory = tts_factory
        self._model: Any | None = None

    def validate_voice_clone_ready(self) -> tuple[bool, str | None]:
        """Validate consent and reference `.wav` preconditions without loading weights."""
        if not self.consent_confirmed:
            return False, "voice_clone_consent_not_confirmed"
        if not self.reference_wav or not self.reference_wav.strip():
            return False, "missing_reference_wav"
        wav_path = Path(self.reference_wav)
        if wav_path.suffix.lower() != ".wav":
            return False, "reference_wav_must_end_in_wav"
        if not wav_path.is_file():
            return False, "reference_wav_file_not_found"
        return True, None

    def is_available(self) -> bool:
        """Return True only if consent + `.wav` are valid and Coqui TTS is importable."""
        ready, _ = self.validate_voice_clone_ready()
        if not ready:
            return False
        if (
            self._model is not None
            or self._tts_factory is not None
            or self._tts_module is not None
        ):
            return True
        return importlib.util.find_spec("TTS") is not None

    @property
    def is_loaded(self) -> bool:
        """Return True if XTTS-v2 model weights have been instantiated."""
        return self._model is not None

    def _require_authorized(self) -> Path:
        ready, reason = self.validate_voice_clone_ready()
        if not ready:
            raise VoiceClonePermissionError(
                f"XTTS-v2 refuses to initialize/synthesize ({reason})"
            )
        assert self.reference_wav is not None
        return Path(self.reference_wav)

    def _ensure_model(self) -> Any:
        self._require_authorized()
        if self._model is not None:
            return self._model

        if self._tts_factory is not None:
            model = self._tts_factory(self.MODEL_ID, device=self.device)
        else:
            mod = self._tts_module
            if mod is None:
                mod = importlib.import_module("TTS.api")
            tts_cls = getattr(mod, "TTS")
            model = tts_cls(self.MODEL_ID)
            to_fn = getattr(model, "to", None)
            if callable(to_fn):
                model = to_fn(self.device) or model

        self._model = model
        return self._model

    def initialize(self) -> None:
        """Initialize XTTS-v2 weights strictly after consent and `.wav` validation."""
        self._ensure_model()

    def synthesize(self, text: str) -> SpeechAudio:
        wav_path = self._require_authorized()
        cleaned = text.strip()
        if not cleaned:
            return SpeechAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self.sample_rate,
                engine_name=self.name,
            )

        model = self._ensure_model()
        raw_audio = model.tts(
            text=cleaned,
            speaker_wav=str(wav_path),
            language=self.language,
        )
        if hasattr(raw_audio, "detach"):
            raw_audio = raw_audio.detach().cpu().numpy()
        arr = np.asarray(raw_audio, dtype=np.float32).ravel()
        return SpeechAudio(
            samples=arr,
            sample_rate=self.sample_rate,
            engine_name=self.name,
        )


__all__ = ["VoiceClonePermissionError", "XTTSEngine"]
