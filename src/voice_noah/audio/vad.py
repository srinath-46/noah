"""Silero VAD v5 wrapper and interruptible barge-in speech tracker."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import importlib
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from voice_noah.config import VADConfig


class VADEvent(str, Enum):
    """Events produced by `BargeInVAD` across listening and speaking modes."""

    NONE = "none"
    SPEECH_START = "speech_start"
    SPEECH_ACTIVE = "speech_active"
    BARGE_IN = "barge_in"
    UTTERANCE_COMPLETE = "utterance_complete"
    NO_SPEECH_TIMEOUT = "no_speech_timeout"


@dataclass(slots=True)
class VADResult:
    """Detailed outcome for a single processed audio frame."""

    event: VADEvent
    probability: float = 0.0
    audio: np.ndarray | None = None
    pre_roll_frames: int = 0


@runtime_checkable
class VADBackend(Protocol):
    """Stateful frame-level speech probability backend (e.g., Silero VAD v5)."""

    def speech_probability(self, frame_float32_16k: np.ndarray) -> float:
        """Return speech probability in [0.0, 1.0] for one 512-sample 16kHz frame."""
        ...

    def reset(self) -> None:
        """Clear stateful recurrent/hidden state between utterances."""
        ...


class SileroVADV5Backend:
    """Lazy-loading Silero VAD v5 backend (`silero_vad` + `torch`)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        onnx: bool = False,
        *,
        silero_vad_module: Any | None = None,
        torch_module: Any | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.onnx = onnx
        self._silero_vad = silero_vad_module
        self._torch = torch_module
        self._model: Any | None = None

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._torch is None:
            self._torch = importlib.import_module("torch")
        if self._model is None:
            if self._silero_vad is None:
                self._silero_vad = importlib.import_module("silero_vad")
            loader = getattr(self._silero_vad, "load_silero_vad")
            if self.onnx:
                self._model = loader(onnx=True)
            else:
                try:
                    self._model = loader()
                except AttributeError:
                    self._model = loader(onnx=True)
        return self._model, self._torch

    def speech_probability(self, frame_float32_16k: np.ndarray) -> float:
        model, torch = self._ensure_loaded()
        arr = np.asarray(frame_float32_16k, dtype=np.float32).ravel()
        tensor = torch.from_numpy(arr)
        with torch.no_grad():
            prob = model(tensor, self.sample_rate)
        if hasattr(prob, "item"):
            return float(prob.item())
        return float(prob)

    def reset(self) -> None:
        if self._model is not None and hasattr(self._model, "reset_states"):
            self._model.reset_states()


class BargeInVAD:
    """Dual-mode VAD state machine supporting barge-in and utterance capture.

    Modes:
      - `monitoring_barge_in` (during SPEAKING): keeps a bounded pre-roll ring buffer
        and emits `VADEvent.BARGE_IN` once `barge_in_min_frames` consecutive frames
        meet or exceed `barge_in_threshold`, preserving pre-roll frames into capture.
      - `capturing_utterance` (during LISTENING): tracks `speech_started`, enforces
        `no_speech_timeout_seconds` before speech starts, and emits
        `VADEvent.UTTERANCE_COMPLETE` with concatenated float32 audio after
        `silence_end_seconds` of silence or `max_utterance_seconds`.
    """

    def __init__(
        self,
        config: VADConfig | None = None,
        backend: VADBackend | None = None,
        *,
        sample_rate: int = 16000,
        pre_roll_frames: int | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        self.config = config or VADConfig()
        self._backend = backend
        self.sample_rate = sample_rate
        ring_len = (
            pre_roll_frames
            if pre_roll_frames is not None
            else max(self.config.barge_in_min_frames + 3, 6)
        )
        if ring_len < self.config.barge_in_min_frames:
            ring_len = self.config.barge_in_min_frames

        self._mode: Literal["monitoring_barge_in", "capturing_utterance"] = (
            "capturing_utterance"
        )
        self._pre_roll: deque[np.ndarray] = deque(maxlen=ring_len)
        self._preserved_pre_roll: list[np.ndarray] = []
        self._just_barged_in = False

        # Barge-in counters
        self._consecutive_barge_in_frames = 0

        # Utterance capture state
        self._speech_started = False
        self._utterance_frames: list[np.ndarray] = []
        self._onset_buffer: deque[np.ndarray] = deque(maxlen=2)
        self._wait_samples = 0
        self._silence_samples = 0
        self._utterance_samples = 0

    @property
    def backend(self) -> VADBackend:
        if self._backend is None:
            self._backend = SileroVADV5Backend(sample_rate=self.sample_rate)
        return self._backend

    @property
    def mode(self) -> Literal["monitoring_barge_in", "capturing_utterance"]:
        return self._mode

    @property
    def speech_started(self) -> bool:
        return self._speech_started

    @property
    def preserved_pre_roll_frames(self) -> list[np.ndarray]:
        return [f.copy() for f in self._preserved_pre_roll]

    def reset(self) -> None:
        """Reset all tracking state and clear underlying VAD backend hidden state."""
        self._pre_roll.clear()
        self._preserved_pre_roll.clear()
        self._just_barged_in = False
        self._consecutive_barge_in_frames = 0
        self._speech_started = False
        self._utterance_frames.clear()
        self._onset_buffer.clear()
        self._wait_samples = 0
        self._silence_samples = 0
        self._utterance_samples = 0
        self.backend.reset()

    def start_monitoring_barge_in(self) -> None:
        """Switch to `monitoring_barge_in` mode during assistant speech playback."""
        self._mode = "monitoring_barge_in"
        self._pre_roll.clear()
        self._preserved_pre_roll.clear()
        self._just_barged_in = False
        self._consecutive_barge_in_frames = 0
        self._speech_started = False
        self._utterance_frames.clear()
        self._onset_buffer.clear()
        self._wait_samples = 0
        self._silence_samples = 0
        self._utterance_samples = 0
        self.backend.reset()

    def start_capturing_utterance(self, *, preserve_pre_roll: bool = True) -> None:
        """Switch to `capturing_utterance` mode during LISTENING."""
        if self._just_barged_in and preserve_pre_roll:
            # Already transitioned on BARGE_IN with pre-roll seeded; consume and avoid double-seeding
            self._mode = "capturing_utterance"
            self._just_barged_in = False
            self._preserved_pre_roll.clear()
            return

        pre_roll = list(self._preserved_pre_roll) if preserve_pre_roll else []
        self._mode = "capturing_utterance"
        self._just_barged_in = False
        self._consecutive_barge_in_frames = 0
        self._onset_buffer.clear()
        self._wait_samples = 0
        self._silence_samples = 0

        if pre_roll:
            self._speech_started = True
            self._utterance_frames = [f.copy() for f in pre_roll]
            self._utterance_samples = sum(f.size for f in self._utterance_frames)
            self._preserved_pre_roll.clear()
        else:
            self._speech_started = False
            self._utterance_frames = []
            self._utterance_samples = 0
            self._preserved_pre_roll.clear()
            self.backend.reset()

    def process_frame(self, frame_float32_16k: np.ndarray) -> VADResult:
        """Process a single 1D float32 16kHz audio frame according to current mode."""
        frame = np.asarray(frame_float32_16k, dtype=np.float32).ravel()
        prob = float(self.backend.speech_probability(frame))
        if self._mode == "monitoring_barge_in":
            return self._process_barge_in_frame(frame, prob)
        return self._process_capture_frame(frame, prob)

    def _process_barge_in_frame(self, frame: np.ndarray, prob: float) -> VADResult:
        self._pre_roll.append(frame.copy())
        if prob >= self.config.barge_in_threshold:
            self._consecutive_barge_in_frames += 1
        else:
            self._consecutive_barge_in_frames = 0

        if self._consecutive_barge_in_frames >= self.config.barge_in_min_frames:
            pre_roll_list = [f.copy() for f in self._pre_roll]
            self._pre_roll.clear()
            self._preserved_pre_roll = [f.copy() for f in pre_roll_list]
            self._consecutive_barge_in_frames = 0

            # Transition directly into utterance capture with pre-roll preserved
            self._mode = "capturing_utterance"
            self._just_barged_in = True
            self._speech_started = True
            self._utterance_frames = [f.copy() for f in pre_roll_list]
            self._utterance_samples = sum(f.size for f in self._utterance_frames)
            self._silence_samples = 0
            self._wait_samples = 0

            # Clear recurrent state on barge-in handoff so next utterance starts clean
            self.backend.reset()

            pre_roll_audio = (
                np.concatenate(pre_roll_list).astype(np.float32, copy=False)
                if pre_roll_list
                else np.empty(0, dtype=np.float32)
            )
            return VADResult(
                event=VADEvent.BARGE_IN,
                probability=prob,
                audio=pre_roll_audio,
                pre_roll_frames=len(pre_roll_list),
            )

        return VADResult(event=VADEvent.NONE, probability=prob)

    def _process_capture_frame(self, frame: np.ndarray, prob: float) -> VADResult:
        self._just_barged_in = False
        is_speech = prob >= self.config.threshold

        if not self._speech_started:
            if is_speech:
                self._speech_started = True
                self._silence_samples = 0
                # Include brief pre-onset buffer so initial consonant isn't clipped
                self._utterance_frames = list(self._onset_buffer)
                self._onset_buffer.clear()
                self._utterance_frames.append(frame.copy())
                self._utterance_samples = sum(f.size for f in self._utterance_frames)
                if (self._utterance_samples / float(self.sample_rate)) + 1e-9 >= self.config.max_utterance_seconds:
                    return self._finalize_utterance(prob)
                return VADResult(event=VADEvent.SPEECH_START, probability=prob)

            self._onset_buffer.append(frame.copy())
            self._wait_samples += frame.size
            if (self._wait_samples / float(self.sample_rate)) + 1e-9 >= self.config.no_speech_timeout_seconds:
                self._reset_capture_buffers()
                self.backend.reset()
                return VADResult(event=VADEvent.NO_SPEECH_TIMEOUT, probability=prob)
            return VADResult(event=VADEvent.NONE, probability=prob)

        # Speech already started
        self._utterance_frames.append(frame.copy())
        self._utterance_samples += frame.size

        if is_speech:
            self._silence_samples = 0
        else:
            self._silence_samples += frame.size

        silence_s = self._silence_samples / float(self.sample_rate)
        utterance_s = self._utterance_samples / float(self.sample_rate)
        if (
            silence_s + 1e-9 >= self.config.silence_end_seconds
            or utterance_s + 1e-9 >= self.config.max_utterance_seconds
        ):
            return self._finalize_utterance(prob)

        return VADResult(event=VADEvent.SPEECH_ACTIVE, probability=prob)

    def _reset_capture_buffers(self) -> None:
        self._speech_started = False
        self._just_barged_in = False
        self._preserved_pre_roll.clear()
        self._utterance_frames.clear()
        self._onset_buffer.clear()
        self._wait_samples = 0
        self._silence_samples = 0
        self._utterance_samples = 0

    def _finalize_utterance(self, prob: float) -> VADResult:
        audio = (
            np.concatenate(self._utterance_frames).astype(np.float32, copy=False)
            if self._utterance_frames
            else np.empty(0, dtype=np.float32)
        )
        self._reset_capture_buffers()
        self.backend.reset()
        return VADResult(
            event=VADEvent.UTTERANCE_COMPLETE,
            probability=prob,
            audio=audio,
        )


__all__ = [
    "BargeInVAD",
    "SileroVADV5Backend",
    "VADBackend",
    "VADEvent",
    "VADResult",
]
