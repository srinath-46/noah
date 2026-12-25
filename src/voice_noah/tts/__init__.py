"""Text-to-Speech engines and chunked playback controller for Voice Noah."""

from __future__ import annotations

from voice_noah.tts.base import (
    AudioPlaybackController,
    AudioPlaybackSink,
    SoundDevicePlaybackSink,
    SpeechAudio,
    TTSEngine,
)
from voice_noah.tts.kokoro_engine import KokoroTTSEngine
from voice_noah.tts.router import TTSRouter
from voice_noah.tts.xtts_engine import VoiceClonePermissionError, XTTSEngine

__all__ = [
    "AudioPlaybackController",
    "AudioPlaybackSink",
    "KokoroTTSEngine",
    "SoundDevicePlaybackSink",
    "SpeechAudio",
    "TTSEngine",
    "TTSRouter",
    "VoiceClonePermissionError",
    "XTTSEngine",
]
