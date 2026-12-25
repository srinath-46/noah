"""TTS base contracts, SpeechAudio model, SoundDevicePlaybackSink, and barge-in controller."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import threading
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from voice_noah.audio.capture import compute_waveform_frame
from voice_noah.events import EventBus, WaveformFrame


@dataclass(slots=True)
class SpeechAudio:
    """Synthesized speech buffer with native engine sample rate (e.g., 24kHz)."""

    samples: np.ndarray
    sample_rate: int
    engine_name: str = ""

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {self.sample_rate}")
        arr = np.asarray(self.samples, dtype=np.float32).ravel()
        if arr.size > 0:
            if not np.all(np.isfinite(arr)):
                arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
            arr = np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)
        self.samples = arr


@runtime_checkable
class TTSEngine(Protocol):
    """Protocol implemented by Kokoro-82M and XTTS-v2 TTS engines."""

    name: str

    def is_available(self) -> bool:
        """Return True if this engine can be initialized and used."""
        ...

    def synthesize(self, text: str) -> SpeechAudio:
        """Synthesize `text` into a `SpeechAudio` buffer."""
        ...


@runtime_checkable
class AudioPlaybackSink(Protocol):
    """Chunked audio output sink supporting immediate barge-in stop."""

    def play_chunk(self, samples: np.ndarray, sample_rate: int) -> None:
        """Write one chunk of 1D float32 audio at `sample_rate`."""
        ...

    def stop(self) -> None:
        """Immediately halt audio output and clear buffered samples."""
        ...


class SoundDevicePlaybackSink:
    """`AudioPlaybackSink` backed by lazy-imported `sounddevice.OutputStream`."""

    def __init__(
        self,
        device: int | str | None = None,
        *,
        sounddevice_module: Any | None = None,
    ) -> None:
        self.device = device
        self._sd = sounddevice_module
        self._stream: Any | None = None
        self._stream_sample_rate: int | None = None
        self._lock = threading.Lock()

    def _get_sounddevice(self) -> Any:
        if self._sd is None:
            self._sd = importlib.import_module("sounddevice")
        return self._sd

    def _ensure_stream(self, sample_rate: int) -> Any:
        with self._lock:
            if self._stream is not None and self._stream_sample_rate == sample_rate:
                return self._stream
            old_stream = self._stream
            self._stream = None
            self._stream_sample_rate = None

        if old_stream is not None:
            self._close_stream(old_stream)

        sd = self._get_sounddevice()
        stream = sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=self.device,
        )
        stream.start()
        with self._lock:
            self._stream = stream
            self._stream_sample_rate = sample_rate
        return stream

    @staticmethod
    def _close_stream(stream: Any) -> None:
        try:
            abort_fn = getattr(stream, "abort", None)
            if callable(abort_fn):
                abort_fn()
            else:
                stop_fn = getattr(stream, "stop", None)
                if callable(stop_fn):
                    stop_fn()
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                close_fn()

    def play_chunk(self, samples: np.ndarray, sample_rate: int) -> None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1, 1)
        if arr.size == 0:
            return
        stream = self._ensure_stream(sample_rate)
        stream.write(arr)

    def stop(self) -> None:
        with self._lock:
            stream = self._stream
            self._stream = None
            self._stream_sample_rate = None
        if stream is not None:
            self._close_stream(stream)


class AudioPlaybackController:
    """Plays `SpeechAudio` in ~20-40ms chunks with <50ms barge-in `stop()`."""

    def __init__(
        self,
        sink: AudioPlaybackSink | None = None,
        *,
        event_bus: EventBus | None = None,
        waveform_callback: Callable[[WaveformFrame], None] | None = None,
        chunk_duration_ms: float = 30.0,
        num_bars: int = 32,
    ) -> None:
        if chunk_duration_ms <= 0.0:
            raise ValueError("chunk_duration_ms must be > 0")
        if num_bars <= 0:
            raise ValueError("num_bars must be > 0")

        self._sink: AudioPlaybackSink = sink or SoundDevicePlaybackSink()
        self._event_bus = event_bus
        self._waveform_callback = waveform_callback
        self.chunk_duration_ms = chunk_duration_ms
        self.num_bars = num_bars

        self._lock = threading.Lock()
        self._playing = False
        self._generation = 0
        self._cancel_event: threading.Event | None = None
        self._thread: threading.Thread | None = None

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    def play(
        self,
        audio: SpeechAudio,
        *,
        blocking: bool = False,
        on_complete: Callable[[bool], None] | None = None,
    ) -> None:
        """Start chunked playback of `audio`. Interrupts any active playback first."""
        # Stop any previous playback cleanly before starting the new generation
        self.stop()

        if audio.samples.size == 0:
            if on_complete is not None:
                on_complete(False)
            return

        cancel_event = threading.Event()
        with self._lock:
            self._generation += 1
            gen_id = self._generation
            self._cancel_event = cancel_event
            self._playing = True
            if blocking:
                self._thread = None
            else:
                thread = threading.Thread(
                    target=self._playback_loop,
                    args=(audio, gen_id, cancel_event, on_complete),
                    name=f"voice-noah-tts-playback-{gen_id}",
                    daemon=True,
                )
                if self._generation == gen_id and not cancel_event.is_set():
                    self._thread = thread
                    try:
                        thread.start()
                    except Exception:
                        self._playing = False
                        self._thread = None
                        self._cancel_event = None
                        raise

        if blocking:
            self._playback_loop(audio, gen_id, cancel_event, on_complete)

    def _emit_waveform(self, chunk: np.ndarray) -> None:
        frame = compute_waveform_frame(chunk, source="tts", num_bars=self.num_bars)
        if self._waveform_callback is not None:
            self._waveform_callback(frame)
        if self._event_bus is not None:
            self._event_bus.emit_waveform_updated(frame)

    def _playback_loop(
        self,
        audio: SpeechAudio,
        gen_id: int,
        cancel_event: threading.Event,
        on_complete: Callable[[bool], None] | None,
    ) -> None:
        chunk_samples = max(
            1, int(round(audio.sample_rate * (self.chunk_duration_ms / 1000.0)))
        )
        interrupted = False
        try:
            samples = audio.samples
            for offset in range(0, samples.size, chunk_samples):
                if cancel_event.is_set():
                    interrupted = True
                    break
                chunk = samples[offset : offset + chunk_samples]
                self._emit_waveform(chunk)
                if cancel_event.is_set():
                    interrupted = True
                    break
                self._sink.play_chunk(chunk, audio.sample_rate)
            if cancel_event.is_set():
                interrupted = True
        finally:
            with self._lock:
                if self._generation == gen_id:
                    self._playing = False
                    self._thread = None
                    self._cancel_event = None
            if on_complete is not None:
                on_complete(interrupted)

    def stop(self) -> None:
        """Idempotent, thread-safe halt returning within <50ms on barge-in."""
        with self._lock:
            cancel_event = self._cancel_event
            thread = self._thread
            was_playing = self._playing or (cancel_event is not None)
            if cancel_event is not None:
                cancel_event.set()
            self._playing = False

        if was_playing:
            self._sink.stop()

        if (
            thread is not None
            and thread is not threading.current_thread()
            and thread.is_alive()
        ):
            thread.join(timeout=0.04)

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for current non-blocking playback to finish; returns True if finished."""
        with self._lock:
            thread = self._thread
        if thread is None:
            return True
        if thread is not threading.current_thread() and thread.is_alive():
            thread.join(timeout=timeout)
        return not thread.is_alive()


__all__ = [
    "AudioPlaybackController",
    "AudioPlaybackSink",
    "SoundDevicePlaybackSink",
    "SpeechAudio",
    "TTSEngine",
]
