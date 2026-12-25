"""Kokoro-82M TTS engine (default local startup voice synthesis at 24kHz)."""

from __future__ import annotations

import importlib
import importlib.util
import threading
from typing import Any, Callable

import numpy as np

from voice_noah.tts.base import SpeechAudio


def _to_float32_1d(chunk: Any) -> np.ndarray:
    if hasattr(chunk, "detach"):
        chunk = chunk.detach().cpu().numpy()
    elif hasattr(chunk, "cpu") and hasattr(chunk, "numpy"):
        chunk = chunk.cpu().numpy()
    arr = np.asarray(chunk, dtype=np.float32).ravel()
    if arr.size == 0:
        return arr
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)


class KokoroTTSEngine:
    """Lazy-loading Kokoro-82M wrapper using `kokoro.KPipeline` (24kHz float32)."""

    name: str = "kokoro"

    def __init__(
        self,
        voice: str = "am_michael",
        speed: float = 1.0,
        lang_code: str = "a",
        sample_rate: int = 24000,
        *,
        kokoro_module: Any | None = None,
        pipeline_factory: Callable[..., Any] | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        if speed <= 0.0:
            raise ValueError("speed must be > 0")
        self.voice = voice
        self.speed = speed
        self.lang_code = lang_code
        self.sample_rate = sample_rate
        self._kokoro_module = kokoro_module
        self._pipeline_factory = pipeline_factory
        self._pipeline: Any | None = None
        self._init_lock = threading.Lock()

    def is_available(self) -> bool:
        if self._pipeline is not None or self._pipeline_factory is not None or self._kokoro_module is not None:
            return True
        return importlib.util.find_spec("kokoro") is not None

    def _ensure_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        with self._init_lock:
            if self._pipeline is not None:
                return self._pipeline
            if self._pipeline_factory is not None:
                self._pipeline = self._pipeline_factory(lang_code=self.lang_code)
                return self._pipeline
            mod = self._kokoro_module
            if mod is None:
                # torch >=2.16 removed torch.jit.script, still referenced by spacy/curated_transformers.
                try:
                    torch_mod = importlib.import_module("torch")
                    jit_mod = getattr(torch_mod, "jit", None)
                    if jit_mod is not None and not hasattr(jit_mod, "script"):
                        jit_mod.script = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)
                except Exception:
                    pass
                mod = importlib.import_module("kokoro")
            kpipeline_cls = getattr(mod, "KPipeline")
            self._pipeline = kpipeline_cls(lang_code=self.lang_code)
            return self._pipeline

    def initialize(self) -> None:
        """Explicitly initialize the Kokoro pipeline."""
        self._ensure_pipeline()

    def synthesize(self, text: str) -> SpeechAudio:
        cleaned = text.strip()
        if not cleaned:
            return SpeechAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self.sample_rate,
                engine_name=self.name,
            )

        pipeline = self._ensure_pipeline()
        audio_segments: list[np.ndarray] = []
        for item in pipeline(cleaned, voice=self.voice, speed=self.speed):
            if hasattr(item, "audio"):
                raw_audio = item.audio
            elif isinstance(item, tuple) and len(item) >= 3:
                raw_audio = item[2]
            else:
                raw_audio = item
            if raw_audio is None:
                continue
            seg = _to_float32_1d(raw_audio)
            if seg.size > 0:
                audio_segments.append(seg)

        samples = (
            np.concatenate(audio_segments).astype(np.float32, copy=False)
            if audio_segments
            else np.zeros(0, dtype=np.float32)
        )
        return SpeechAudio(
            samples=samples,
            sample_rate=self.sample_rate,
            engine_name=self.name,
        )


__all__ = ["KokoroTTSEngine"]
