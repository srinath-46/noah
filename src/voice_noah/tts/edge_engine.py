"""Microsoft Edge Neural TTS engine for natural Indian English, Tanglish, and Tamil."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import re
from typing import Any

import numpy as np

from voice_noah.tts.base import SpeechAudio

_TAMIL_SCRIPT_RE = re.compile(r"[\u0B80-\u0BFF]")


def _decode_mp3_to_float32(mp3_bytes: bytes, target_rate: int = 24000) -> tuple[np.ndarray, int]:
    """Decode MP3 bytes to 1D float32 PCM using PyAV (`av`)."""
    import av

    container = av.open(io.BytesIO(mp3_bytes), format="mp3")
    resampler = av.AudioResampler(format="flt", layout="mono", rate=target_rate)
    chunks: list[np.ndarray] = []
    for frame in container.decode(audio=0):
        for out_frame in resampler.resample(frame):
            arr = out_frame.to_ndarray()
            chunks.append(np.asarray(arr, dtype=np.float32).ravel())
    for out_frame in resampler.resample(None):
        arr = out_frame.to_ndarray()
        chunks.append(np.asarray(arr, dtype=np.float32).ravel())
    container.close()

    if not chunks:
        return np.zeros(0, dtype=np.float32), target_rate
    return np.concatenate(chunks).astype(np.float32, copy=False), target_rate


class EdgeTTSEngine:
    """Free neural TTS supporting expressive Indian English/Tanglish and Tamil."""

    name: str = "edge"

    def __init__(
        self,
        voice: str = "en-IN-NeerjaExpressiveNeural",
        tamil_voice: str = "ta-IN-PallaviNeural",
        rate: str = "+4%",
        pitch: str = "+6Hz",
        sample_rate: int = 24000,
    ) -> None:
        self.voice = voice
        self.tamil_voice = tamil_voice
        self.rate = rate
        self.pitch = pitch
        self.sample_rate = sample_rate

    def is_available(self) -> bool:
        return (
            importlib.util.find_spec("edge_tts") is not None
            and importlib.util.find_spec("av") is not None
        )

    def _select_voice(self, text: str) -> str:
        if _TAMIL_SCRIPT_RE.search(text):
            return self.tamil_voice
        return self.voice

    async def _synthesize_bytes(self, text: str, voice_name: str) -> bytes:
        import edge_tts

        comm = edge_tts.Communicate(
            text=text,
            voice=voice_name,
            rate=self.rate,
            pitch=self.pitch,
        )
        buf = bytearray()
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                data = chunk.get("data")
                if isinstance(data, (bytes, bytearray)):
                    buf.extend(data)
        return bytes(buf)

    def synthesize(self, text: str) -> SpeechAudio:
        cleaned = text.strip()
        if not cleaned:
            return SpeechAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self.sample_rate,
                engine_name=self.name,
            )

        voice_name = self._select_voice(cleaned)
        mp3_bytes = asyncio.run(self._synthesize_bytes(cleaned, voice_name))
        if not mp3_bytes:
            return SpeechAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self.sample_rate,
                engine_name=self.name,
            )

        samples, rate = _decode_mp3_to_float32(mp3_bytes, target_rate=self.sample_rate)
        return SpeechAudio(
            samples=samples,
            sample_rate=rate,
            engine_name=self.name,
        )


__all__ = ["EdgeTTSEngine"]
