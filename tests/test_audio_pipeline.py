"""Unit & integration tests for M2 Audio Pipeline (AC2: Capture, Wake Word, VAD, STT)."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from voice_noah.audio import (
    AudioSource,
    BargeInVAD,
    FasterWhisperBackend,
    OpenWakeWordBackend,
    SileroVADV5Backend,
    SimulatedAudioSource,
    SoundDeviceAudioSource,
    TranscriptResult,
    VADEvent,
    WakeWordDetector,
    WhisperSTT,
    compute_waveform_frame,
)
from voice_noah.config import ConfigError, STTConfig, VADConfig, WakeWordConfig
from voice_noah.events import EventBus
from voice_noah.tts import AudioPlaybackController, SpeechAudio


def test_audio_package_imports_are_lazy() -> None:
    heavy_modules = ("sounddevice", "openwakeword", "silero_vad", "torch", "faster_whisper")
    for mod in heavy_modules:
        assert mod not in sys.modules, f"{mod} should not be eagerly imported by voice_noah.audio"


def test_simulated_audio_source_and_waveform_helper() -> None:
    src = SimulatedAudioSource(sample_rate=16000, frame_samples=512)
    assert isinstance(src, AudioSource)

    # Not started -> returns None
    src.push_sine(2, amplitude=0.5, freq_hz=440.0)
    assert src.read_frame() is None

    src.start()
    frame1 = src.read_frame()
    frame2 = src.read_frame()
    assert frame1 is not None and frame2 is not None
    assert frame1.shape == (512,)
    assert frame1.dtype == np.float32
    assert float(np.max(np.abs(frame1))) <= 1.0

    # Out-of-range / NaN values are clamped safely
    bad_frame = np.full(512, 5.0, dtype=np.float32)
    bad_frame[0] = np.nan
    src.push_frame(bad_frame)
    clamped = src.read_frame()
    assert clamped is not None
    assert clamped[0] == 0.0
    assert float(np.max(clamped)) == pytest.approx(1.0)

    wf = compute_waveform_frame(frame1, source="mic", num_bars=32)
    assert wf.source == "mic"
    assert len(wf.samples) == 32
    assert 0.0 < wf.rms <= 1.0
    assert all(0.0 <= b <= 1.0 for b in wf.samples)

    src.stop()
    assert src.read_frame() is None


def test_sounddevice_audio_source_bounded_queue_drops_oldest() -> None:
    created_streams: list[object] = []

    class FakeInputStream:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.started = False
            self.stopped = False
            self.closed = False
            created_streams.append(self)

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            self.stopped = True

        def close(self) -> None:
            self.closed = True

    fake_sd = SimpleNamespace(InputStream=FakeInputStream)
    src = SoundDeviceAudioSource(
        sample_rate=16000,
        frame_samples=512,
        max_queue_frames=2,
        read_timeout=0.01,
        sounddevice_module=fake_sd,
    )
    src.start()
    assert len(created_streams) == 1

    # Push 3 distinct frames into a maxsize=2 queue -> oldest (0.1) should be dropped
    src._audio_callback(np.full((512, 1), 0.1, dtype=np.float32), 512, None, None)
    src._audio_callback(np.full((512, 1), 0.2, dtype=np.float32), 512, None, None)
    src._audio_callback(np.full((512, 1), 0.3, dtype=np.float32), 512, None, None)

    assert src.dropped_frames == 1
    f_a = src.read_frame()
    f_b = src.read_frame()
    assert f_a is not None and f_b is not None
    assert float(f_a[0]) == pytest.approx(0.2, abs=1e-5)
    assert float(f_b[0]) == pytest.approx(0.3, abs=1e-5)
    src.stop()


def test_wake_word_512_to_1280_int16_buffering_and_cooldown() -> None:
    class FakeWakeBackend:
        def __init__(self) -> None:
            self.chunks: list[np.ndarray] = []
            self.scores: list[float] = [0.1, 0.85, 0.90, 0.92]

        def predict(self, pcm_int16: np.ndarray) -> dict[str, float]:
            assert pcm_int16.dtype == np.int16
            assert pcm_int16.shape == (1280,)
            self.chunks.append(pcm_int16.copy())
            idx = len(self.chunks) - 1
            score = self.scores[idx] if idx < len(self.scores) else 0.0
            return {"hey_jarvis": score}

    backend = FakeWakeBackend()
    cfg = WakeWordConfig(model_name="hey_jarvis", threshold=0.5, cooldown_seconds=1.5)
    detector = WakeWordDetector(config=cfg, backend=backend)

    # 5 frames of 512 samples = 2560 samples = exact 2 chunks of 1280 samples
    frame = np.full(512, 0.5, dtype=np.float32)

    d1 = detector.process_frame(frame, now=10.0)
    assert d1.detected is False and len(backend.chunks) == 0 and detector.buffered_samples == 512

    d2 = detector.process_frame(frame, now=10.03)
    assert d2.detected is False and len(backend.chunks) == 0 and detector.buffered_samples == 1024

    # Frame 3 brings total to 1536 -> 1 chunk (1280), 256 left; score=0.1 -> no trigger
    d3 = detector.process_frame(frame, now=10.06)
    assert d3.detected is False and len(backend.chunks) == 1 and detector.buffered_samples == 256

    # Frame 4 brings total to 768 -> 0 new chunks
    d4 = detector.process_frame(frame, now=10.09)
    assert d4.detected is False and len(backend.chunks) == 1 and detector.buffered_samples == 768

    # Frame 5 brings total to 1280 -> 2nd chunk, score=0.85 -> triggers!
    d5 = detector.process_frame(frame, now=10.12)
    assert d5.detected is True
    assert d5.label == "hey_jarvis"
    assert d5.score == pytest.approx(0.85)
    assert len(backend.chunks) == 2
    assert detector.buffered_samples == 0
    assert int(backend.chunks[0][0]) == round(0.5 * 32767)

    # Next 3 frames within cooldown (< 1.5s) -> score=0.90 suppressed
    for t in (10.5, 10.6, 10.7):
        res = detector.process_frame(frame, now=t)
    assert len(backend.chunks) == 3
    assert res.detected is False
    assert res.score == pytest.approx(0.90)

    # After cooldown (>= 1.5s from 10.12 -> 11.7) -> score=0.92 triggers again
    for t in (11.65, 11.70):
        res2 = detector.process_frame(frame, now=t)
    assert len(backend.chunks) == 4
    assert res2.detected is True
    assert res2.score == pytest.approx(0.92)


def test_openwakeword_backend_builtin_and_custom_models(tmp_path: Path) -> None:
    init_calls: list[dict[str, object]] = []

    class FakeModel:
        def __init__(self, **kwargs: object) -> None:
            init_calls.append(kwargs)

        def predict(self, chunk: np.ndarray) -> dict[str, float]:
            assert chunk.dtype == np.int16
            return {"custom": 0.91}

    fake_oww = SimpleNamespace(model=SimpleNamespace(Model=FakeModel))

    # Built-in default model
    builtin = OpenWakeWordBackend(
        model_name="hey_jarvis",
        inference_framework="onnx",
        openwakeword_module=fake_oww,
    )
    assert builtin.predict(np.zeros(1280, dtype=np.int16)) == {"custom": 0.91}
    assert init_calls[-1] == {
        "wakeword_models": ["hey_jarvis"],
        "inference_framework": "onnx",
    }

    # Custom .onnx and .tflite model readiness
    onnx_model = tmp_path / "hey_noah.onnx"
    onnx_model.write_bytes(b"fake-onnx")
    custom_onnx = OpenWakeWordBackend(
        custom_model_path=str(onnx_model),
        inference_framework="onnx",
        openwakeword_module=fake_oww,
    )
    custom_onnx.initialize()
    assert init_calls[-1] == {
        "wakeword_models": [str(onnx_model)],
        "inference_framework": "onnx",
    }

    tflite_model = tmp_path / "hey_noah.tflite"
    tflite_model.write_bytes(b"fake-tflite")
    custom_tflite = OpenWakeWordBackend(
        custom_model_path=str(tflite_model),
        inference_framework="tflite",
        openwakeword_module=fake_oww,
    )
    custom_tflite.initialize()
    assert init_calls[-1] == {
        "wakeword_models": [str(tflite_model)],
        "inference_framework": "tflite",
    }

    # Missing custom_model_path raises ConfigError immediately
    missing = tmp_path / "does_not_exist.onnx"
    with pytest.raises(ConfigError):
        OpenWakeWordBackend(custom_model_path=str(missing), openwakeword_module=fake_oww)

    with pytest.raises(ConfigError):
        WakeWordDetector(config=WakeWordConfig(custom_model_path=str(missing)))


def test_silero_vad_v5_backend_lazy_loading_and_reset() -> None:
    calls: list[str] = []

    class FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr

    class FakeModel:
        def __call__(self, tensor: FakeTensor, sample_rate: int) -> object:
            calls.append(f"call:{sample_rate}:{tensor.arr.size}")
            return SimpleNamespace(item=lambda: 0.77)

        def reset_states(self) -> None:
            calls.append("reset_states")

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    fake_torch = SimpleNamespace(
        from_numpy=lambda arr: FakeTensor(arr),
        no_grad=lambda: _NoGrad(),
    )
    fake_silero = SimpleNamespace(load_silero_vad=lambda **_kwargs: FakeModel())

    backend = SileroVADV5Backend(
        sample_rate=16000,
        silero_vad_module=fake_silero,
        torch_module=fake_torch,
    )
    # Not loaded yet until speech_probability is called
    backend.reset()
    assert calls == []

    prob = backend.speech_probability(np.zeros(512, dtype=np.float32))
    assert prob == pytest.approx(0.77)
    backend.reset()
    assert calls == ["call:16000:512", "reset_states"]


def test_barge_in_vad_stops_tts_resets_backend_and_preserves_preroll() -> None:
    class ScriptedVADBackend:
        def __init__(self, probs: list[float]) -> None:
            self._probs = list(probs)
            self.reset_count = 0

        def speech_probability(self, _frame: np.ndarray) -> float:
            return self._probs.pop(0) if self._probs else 0.0

        def reset(self) -> None:
            self.reset_count += 1

    # During SPEAKING: 1 low frame, 2 high (spike), 1 low (resets spike), then 3 high -> BARGE_IN!
    # Then 2 more speech frames and 25 silent frames (25 * 0.032 = 0.8s) -> UTTERANCE_COMPLETE!
    probs = [0.1, 0.8, 0.85, 0.1, 0.75, 0.82, 0.90, 0.85, 0.80] + [0.05] * 25
    backend = ScriptedVADBackend(probs)
    vad = BargeInVAD(
        config=VADConfig(
            threshold=0.5,
            barge_in_threshold=0.6,
            barge_in_min_frames=3,
            silence_end_seconds=0.8,
        ),
        backend=backend,
        sample_rate=16000,
        pre_roll_frames=4,
    )

    class InterruptibleSink:
        def __init__(self) -> None:
            self.stop_event = threading.Event()
            self.stopped = False

        def play_chunk(self, _samples: np.ndarray, _sr: int) -> None:
            self.stop_event.wait(timeout=0.03)

        def stop(self) -> None:
            self.stopped = True
            self.stop_event.set()

    sink = InterruptibleSink()
    bus = EventBus()
    playback = AudioPlaybackController(sink=sink, event_bus=bus, chunk_duration_ms=30.0)
    playback.play(SpeechAudio(samples=np.ones(24000, dtype=np.float32) * 0.2, sample_rate=24000))
    assert playback.is_playing is True

    vad.start_monitoring_barge_in()
    reset_before_barge_in = backend.reset_count

    # Create tagged frames so we can verify exact pre-roll preservation
    tagged_frames = [np.full(512, float(i + 1) * 0.01, dtype=np.float32) for i in range(9)]

    barge_in_step = None
    barge_in_idx = -1
    for i in range(7):
        res = vad.process_frame(tagged_frames[i])
        if res.event == VADEvent.BARGE_IN:
            barge_in_step = res
            barge_in_idx = i
            t0 = time.perf_counter()
            playback.stop()
            stop_elapsed_ms = (time.perf_counter() - t0) * 1000.0
            bus.emit_barge_in_triggered()
            vad.start_capturing_utterance(preserve_pre_roll=True)
            break

    assert barge_in_idx == 6
    assert barge_in_step is not None
    assert stop_elapsed_ms < 50.0
    assert playback.is_playing is False
    assert sink.stopped is True
    # VADBackend.reset() called on barge-in handoff
    assert backend.reset_count == reset_before_barge_in + 1

    # Feed remaining speech + 25 silence frames until UTTERANCE_COMPLETE
    utterance_audio = None
    for frame in tagged_frames[7:] + [np.zeros(512, dtype=np.float32) for _ in range(25)]:
        res = vad.process_frame(frame)
        if res.event == VADEvent.UTTERANCE_COMPLETE:
            utterance_audio = res.audio
            break

    assert utterance_audio is not None
    # Pre-roll ring_len=4 captured frames [3, 4, 5, 6] + frames [7, 8] + 25 silence = 31 frames
    assert utterance_audio.shape == (31 * 512,)
    assert float(utterance_audio[0]) == pytest.approx(0.04, abs=1e-5)  # frame idx 3 (0.04)
    assert float(utterance_audio[3 * 512]) == pytest.approx(0.07, abs=1e-5)  # frame idx 6


def test_barge_in_vad_speech_started_and_no_speech_timeout() -> None:
    class SilentBackend:
        def __init__(self) -> None:
            self.resets = 0

        def speech_probability(self, _frame: np.ndarray) -> float:
            return 0.05

        def reset(self) -> None:
            self.resets += 1

    backend = SilentBackend()
    vad = BargeInVAD(
        config=VADConfig(
            threshold=0.5,
            no_speech_timeout_seconds=4.0,
            silence_end_seconds=0.8,
        ),
        backend=backend,
        sample_rate=16000,
    )
    vad.start_capturing_utterance(preserve_pre_roll=False)

    silence = np.zeros(512, dtype=np.float32)
    # 124 frames = 3.968s < 4.0s -> must NOT trigger silence_end or timeout yet
    events = [vad.process_frame(silence).event for _ in range(124)]
    assert VADEvent.UTTERANCE_COMPLETE not in events
    assert VADEvent.NO_SPEECH_TIMEOUT not in events
    assert vad.speech_started is False

    # 125th frame = 4.000s -> NO_SPEECH_TIMEOUT
    timeout_res = vad.process_frame(silence)
    assert timeout_res.event == VADEvent.NO_SPEECH_TIMEOUT


def test_faster_whisper_cuda_fallback_and_transcription() -> None:
    init_attempts: list[tuple[str, str, str]] = []

    class FakeWhisperModel:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            init_attempts.append((model_size, device, compute_type))
            if device == "cuda":
                raise RuntimeError("CUDA driver unavailable")

        def transcribe(self, audio: np.ndarray, language: str, vad_filter: bool = False):
            assert audio.dtype == np.float32
            assert vad_filter is False
            segments = [
                SimpleNamespace(text=" Hello "),
                SimpleNamespace(text=" Noah "),
            ]
            info = SimpleNamespace(language=language, duration=len(audio) / 16000.0)
            return segments, info

    fake_fw = SimpleNamespace(WhisperModel=FakeWhisperModel)
    backend = FasterWhisperBackend(
        model_size="small.en",
        device="cuda",
        compute_type="float16",
        faster_whisper_module=fake_fw,
    )
    stt = WhisperSTT(config=STTConfig(), backend=backend)

    # Empty audio short-circuits safely
    empty_res = stt.transcribe(np.zeros(0, dtype=np.float32))
    assert empty_res == TranscriptResult(text="", language="en", duration_s=0.0)
    assert init_attempts == []

    # Real audio triggers CUDA attempt then automatic cpu/int8 fallback
    audio = np.ones(16000, dtype=np.float32) * 0.25
    res = stt.transcribe(audio)
    assert init_attempts == [
        ("small.en", "cuda", "float16"),
        ("small.en", "cpu", "int8"),
    ]
    assert backend.active_device == "cpu"
    assert backend.active_compute_type == "int8"
    assert backend.fallback_reason is not None and "CUDA" in backend.fallback_reason
    assert res.text == "Hello Noah"
    assert res.language == "en"
    assert res.duration_s == pytest.approx(1.0)
