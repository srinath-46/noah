"""Audio capture abstractions, sounddevice wrapper, simulation source, and waveform helpers."""

from __future__ import annotations

from collections import deque
import importlib
import math
import queue
import threading
from typing import Any, Callable, Iterable, Literal, Protocol, runtime_checkable

import numpy as np

from voice_noah.events import WaveformFrame


@runtime_checkable
class AudioSource(Protocol):
    """Protocol producing normalized 1D float32 mono frames at 16kHz."""

    def start(self) -> None:
        """Start capturing audio frames."""
        ...

    def stop(self) -> None:
        """Stop capturing audio frames and release resources."""
        ...

    def read_frame(self) -> np.ndarray | None:
        """Return next 1D float32 frame of length `frame_samples` in [-1.0, 1.0], or None."""
        ...


def normalize_audio_frame(samples: Any, frame_samples: int = 512) -> np.ndarray:
    """Coerce an array-like audio buffer into a 1D float32 array in [-1.0, 1.0]."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1) if arr.shape[1] == 1 else np.mean(arr, axis=1, dtype=np.float32)
    else:
        arr = np.ravel(arr).astype(np.float32, copy=False)

    # Replace NaN/Inf safely before clipping
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

    if arr.size < frame_samples:
        padded = np.zeros(frame_samples, dtype=np.float32)
        padded[: arr.size] = arr
        arr = padded
    elif arr.size > frame_samples:
        arr = arr[:frame_samples]

    return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)


def compute_waveform_frame(
    samples: np.ndarray | Iterable[float],
    source: Literal["mic", "tts", "idle"] = "mic",
    num_bars: int = 32,
) -> WaveformFrame:
    """Compute a normalized `WaveformFrame` with `num_bars` amplitude bars and RMS."""
    if num_bars <= 0:
        raise ValueError("num_bars must be > 0")

    arr = np.asarray(samples, dtype=np.float32).ravel()
    if arr.size == 0:
        return WaveformFrame(samples=[0.0] * num_bars, rms=0.0, source=source)

    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

    arr = np.clip(arr, -1.0, 1.0)
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float32), dtype=np.float32)))
    rms = max(0.0, min(1.0, rms))

    # Split into `num_bars` buckets using array_split so any frame length works cleanly
    buckets = np.array_split(np.abs(arr), num_bars)
    bars: list[float] = []
    for bucket in buckets:
        if bucket.size == 0:
            bars.append(0.0)
        else:
            val = float(np.sqrt(np.mean(np.square(bucket, dtype=np.float32), dtype=np.float32)))
            if math.isnan(val) or math.isinf(val):
                val = 0.0
            bars.append(max(0.0, min(1.0, val)))

    return WaveformFrame(samples=bars, rms=rms, source=source)


class SoundDeviceAudioSource:
    """Microphone capture backed by `sounddevice.InputStream` (lazy-imported)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_samples: int = 512,
        device: int | str | None = None,
        max_queue_frames: int = 32,
        read_timeout: float = 0.05,
        sounddevice_module: Any | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        if frame_samples <= 0:
            raise ValueError("frame_samples must be > 0")
        if max_queue_frames <= 0:
            raise ValueError("max_queue_frames must be > 0")

        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.device = device
        self.max_queue_frames = max_queue_frames
        self.read_timeout = read_timeout
        self._sd = sounddevice_module
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue_frames)
        self._stream: Any | None = None
        self._lock = threading.Lock()
        self._running = False
        self.dropped_frames = 0

    def _get_sounddevice(self) -> Any:
        if self._sd is None:
            self._sd = importlib.import_module("sounddevice")
        return self._sd

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        _time_info: Any,
        _status: Any,
    ) -> None:
        del frames
        frame = normalize_audio_frame(indata, frame_samples=self.frame_samples)
        # Non-blocking bounded enqueue: drop oldest frame on overflow
        for _ in range(self.max_queue_frames + 2):
            try:
                self._queue.put_nowait(frame)
                return
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self.dropped_frames += 1
                except queue.Empty:
                    continue

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            sd = self._get_sounddevice()
            self._clear_queue_unlocked()
            stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.frame_samples,
                device=self.device,
                channels=1,
                dtype="float32",
                callback=self._audio_callback,
            )
            stream.start()
            self._stream = stream
            self._running = True

    def stop(self) -> None:
        with self._lock:
            stream = self._stream
            self._stream = None
            self._running = False
            self._clear_queue_unlocked()
        if stream is not None:
            try:
                stream.stop()
            finally:
                close_fn = getattr(stream, "close", None)
                if callable(close_fn):
                    close_fn()

    def _clear_queue_unlocked(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def read_frame(self) -> np.ndarray | None:
        if not self.is_running:
            return None
        try:
            return self._queue.get(timeout=self.read_timeout)
        except queue.Empty:
            return None


class SimulatedAudioSource:
    """Deterministic `AudioSource` yielding 1D float32 512-sample frames for tests."""

    def __init__(
        self,
        frames: Iterable[np.ndarray] | None = None,
        sample_rate: int = 16000,
        frame_samples: int = 512,
        frame_generator: Callable[[int], np.ndarray | None] | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        if frame_samples <= 0:
            raise ValueError("frame_samples must be > 0")

        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self._frame_generator = frame_generator
        self._frames: deque[np.ndarray] = deque()
        self._lock = threading.Lock()
        self._running = False
        self._index = 0

        if frames is not None:
            for item in frames:
                self.push_audio(item)

    def start(self) -> None:
        with self._lock:
            self._running = True

    def stop(self) -> None:
        with self._lock:
            self._running = False

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def push_frame(self, frame: np.ndarray) -> None:
        normalized = normalize_audio_frame(frame, frame_samples=self.frame_samples)
        with self._lock:
            self._frames.append(normalized)

    def push_audio(self, samples: np.ndarray) -> None:
        """Split an arbitrary-length audio array into exact `frame_samples` frames."""
        raw = np.asarray(samples)
        if raw.size == 0:
            return
        if np.issubdtype(raw.dtype, np.integer):
            arr = raw.astype(np.float32).ravel() / 32768.0
        else:
            arr = raw.astype(np.float32, copy=False).ravel()
        for offset in range(0, arr.size, self.frame_samples):
            chunk = arr[offset : offset + self.frame_samples]
            self.push_frame(chunk)

    def push_silence(self, num_frames: int) -> None:
        for _ in range(num_frames):
            self.push_frame(np.zeros(self.frame_samples, dtype=np.float32))

    def push_sine(
        self,
        num_frames: int,
        amplitude: float = 0.5,
        freq_hz: float = 440.0,
    ) -> None:
        total_samples = num_frames * self.frame_samples
        t = np.arange(total_samples, dtype=np.float32) / float(self.sample_rate)
        wave = (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
        self.push_audio(wave)

    def read_frame(self) -> np.ndarray | None:
        with self._lock:
            if not self._running:
                return None
            if self._frames:
                self._index += 1
                return self._frames.popleft()
            gen = self._frame_generator
            idx = self._index
            if gen is not None:
                self._index += 1
        if gen is not None:
            generated = gen(idx)
            if generated is None:
                return None
            return normalize_audio_frame(generated, frame_samples=self.frame_samples)
        return None


__all__ = [
    "AudioSource",
    "SimulatedAudioSource",
    "SoundDeviceAudioSource",
    "compute_waveform_frame",
    "normalize_audio_frame",
]
