"""Audio capture, wake word, Silero VAD v5 barge-in, and Whisper STT."""

from __future__ import annotations

from voice_noah.audio.capture import (
    AudioSource,
    SimulatedAudioSource,
    SoundDeviceAudioSource,
    compute_waveform_frame,
    normalize_audio_frame,
)
from voice_noah.audio.stt import (
    FasterWhisperBackend,
    STTBackend,
    TranscriptResult,
    WhisperSTT,
)
from voice_noah.audio.vad import (
    BargeInVAD,
    SileroVADV5Backend,
    VADBackend,
    VADEvent,
    VADResult,
)
from voice_noah.audio.wake_word import (
    OpenWakeWordBackend,
    WakeDetection,
    WakeWordBackend,
    WakeWordDetector,
    float32_to_int16,
)

__all__ = [
    "AudioSource",
    "BargeInVAD",
    "FasterWhisperBackend",
    "OpenWakeWordBackend",
    "STTBackend",
    "SileroVADV5Backend",
    "SimulatedAudioSource",
    "SoundDeviceAudioSource",
    "TranscriptResult",
    "VADBackend",
    "VADEvent",
    "VADResult",
    "WakeDetection",
    "WakeWordBackend",
    "WakeWordDetector",
    "WhisperSTT",
    "compute_waveform_frame",
    "float32_to_int16",
    "normalize_audio_frame",
]
