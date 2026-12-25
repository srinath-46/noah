"""TTS Router selecting Kokoro-82M by default with consented XTTS-v2 support."""

from __future__ import annotations

import logging
from pathlib import Path

from voice_noah.config import TTSConfig
from voice_noah.tts.base import SpeechAudio, TTSEngine
from voice_noah.tts.edge_engine import EdgeTTSEngine
from voice_noah.tts.kokoro_engine import KokoroTTSEngine
from voice_noah.tts.xtts_engine import XTTSEngine

_logger = logging.getLogger(__name__)


class TTSRouter:
    """Routes synthesis to Kokoro-82M by default or consented XTTS-v2 with fallback."""

    def __init__(
        self,
        config: TTSConfig | None = None,
        *,
        kokoro_engine: TTSEngine | None = None,
        xtts_engine: TTSEngine | None = None,
        edge_engine: TTSEngine | None = None,
    ) -> None:
        self.config = config or TTSConfig()
        self.kokoro_engine: TTSEngine = kokoro_engine or KokoroTTSEngine(
            voice=self.config.kokoro_voice,
            speed=self.config.kokoro_speed,
        )
        self._xtts_engine: TTSEngine | None = xtts_engine
        self._edge_engine: TTSEngine | None = edge_engine
        self.fallback_reason: str | None = None
        self.active_engine_name: str = self.kokoro_engine.name
        self.last_engine_used: str = self.kokoro_engine.name

        # Perform initial selection without loading XTTS weights
        self.select_engine()

    @property
    def xtts_engine(self) -> TTSEngine | None:
        return self._xtts_engine

    def _get_or_create_xtts_wrapper(self) -> TTSEngine:
        if self._xtts_engine is None:
            self._xtts_engine = XTTSEngine(
                reference_wav=self.config.voice_clone_reference_wav,
                consent_confirmed=self.config.voice_clone_consent_confirmed,
                language=self.config.xtts_language,
                device=self.config.xtts_device,
            )
        return self._xtts_engine

    def _evaluate_xtts_eligibility(self) -> tuple[bool, str | None]:
        cfg = self.config
        if not cfg.voice_clone_enabled:
            if cfg.default_engine == "xtts":
                return False, "voice_clone_disabled"
            return False, None

        if not cfg.voice_clone_consent_confirmed:
            return False, "voice_clone_consent_not_confirmed"

        wav = cfg.voice_clone_reference_wav
        if not wav or not wav.strip():
            return False, "missing_reference_wav"

        wav_path = Path(wav)
        if wav_path.suffix.lower() != ".wav":
            return False, "invalid_reference_wav_extension"
        if not wav_path.is_file():
            return False, "reference_wav_not_found"

        xtts = self._get_or_create_xtts_wrapper()
        if not xtts.is_available():
            return False, "xtts_unavailable"

        return True, None

    def select_engine(self) -> TTSEngine:
        """Select XTTS-v2 (if consented), Edge TTS (if configured), or Kokoro-82M."""
        eligible, reason = self._evaluate_xtts_eligibility()
        if eligible:
            engine = self._get_or_create_xtts_wrapper()
            self.active_engine_name = engine.name
            self.fallback_reason = None
            return engine

        if self.config.default_engine == "edge":
            if self._edge_engine is None:
                self._edge_engine = EdgeTTSEngine()
            if self._edge_engine.is_available():
                self.active_engine_name = self._edge_engine.name
                self.fallback_reason = None
                return self._edge_engine
            reason = "edge_tts_unavailable"

        self.active_engine_name = self.kokoro_engine.name
        self.fallback_reason = reason
        return self.kokoro_engine

    def synthesize(self, text: str) -> SpeechAudio:
        """Synthesize `text` using selected engine, falling back to Kokoro on XTTS error."""
        engine = self.select_engine()
        if engine is not self.kokoro_engine:
            try:
                audio = engine.synthesize(text)
                self.last_engine_used = engine.name
                self.fallback_reason = None
                return audio
            except Exception as exc:
                self.fallback_reason = f"xtts_runtime_error: {exc}"
                _logger.warning(
                    "XTTS-v2 synthesis failed (%s); falling back to %s",
                    exc,
                    self.kokoro_engine.name,
                )

        audio = self.kokoro_engine.synthesize(text)
        self.last_engine_used = self.kokoro_engine.name
        return audio


__all__ = ["TTSRouter"]
