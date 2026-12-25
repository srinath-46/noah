"""Unit & integration tests for M2 TTS Router & Barge-In Playback (AC4)."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from voice_noah.config import TTSConfig
from voice_noah.events import EventBus, WaveformFrame
from voice_noah.tts import (
    AudioPlaybackController,
    KokoroTTSEngine,
    SoundDevicePlaybackSink,
    SpeechAudio,
    TTSRouter,
    VoiceClonePermissionError,
    XTTSEngine,
)


def test_default_router_selects_kokoro_without_loading_xtts() -> None:
    router = TTSRouter(TTSConfig())
    assert router.active_engine_name == "kokoro"
    assert router.fallback_reason is None
    assert router.xtts_engine is None
    assert "TTS" not in sys.modules
    assert "kokoro" not in sys.modules


def test_kokoro_engine_lazy_pipeline_24khz_float32() -> None:
    created: list[str] = []

    class FakePipeline:
        def __init__(self, lang_code: str) -> None:
            created.append(lang_code)

        def __call__(self, text: str, voice: str, speed: float):
            assert text == "System nominal."
            assert voice == "am_michael"
            assert speed == pytest.approx(1.0)
            yield ("g1", "p1", np.full(1200, 0.25, dtype=np.float32))
            yield ("g2", "p2", np.full(1200, -0.25, dtype=np.float32))

    fake_kokoro = SimpleNamespace(KPipeline=FakePipeline)
    engine = KokoroTTSEngine(
        voice="am_michael",
        speed=1.0,
        kokoro_module=fake_kokoro,
    )
    assert engine.is_available() is True
    assert created == []  # lazy until synthesize/initialize

    audio = engine.synthesize("System nominal.")
    assert created == ["a"]
    assert isinstance(audio, SpeechAudio)
    assert audio.sample_rate == 24000
    assert audio.samples.dtype == np.float32
    assert audio.samples.shape == (2400,)
    assert audio.engine_name == "kokoro"

    empty = engine.synthesize("   ")
    assert empty.samples.size == 0
    assert empty.sample_rate == 24000


def test_xtts_engine_refuses_without_consent_or_valid_wav(tmp_path: Path) -> None:
    wav_file = tmp_path / "voice.wav"
    wav_file.write_bytes(b"RIFF....WAVEfmt ")
    mp3_file = tmp_path / "voice.mp3"
    mp3_file.write_bytes(b"ID3")

    factory_calls: list[str] = []

    def fake_factory(model_id: str, device: str = "cuda"):
        factory_calls.append(f"{model_id}:{device}")
        return SimpleNamespace(
            tts=lambda text, speaker_wav, language: np.ones(2400, dtype=np.float32) * 0.4
        )

    # 1. Consent not confirmed -> refuses initialize & synthesize
    no_consent = XTTSEngine(
        reference_wav=wav_file,
        consent_confirmed=False,
        tts_factory=fake_factory,
    )
    assert no_consent.is_available() is False
    with pytest.raises(VoiceClonePermissionError):
        no_consent.initialize()
    with pytest.raises(VoiceClonePermissionError):
        no_consent.synthesize("Hello")
    assert factory_calls == []

    # 2. Missing .wav file -> refuses
    missing_wav = XTTSEngine(
        reference_wav=tmp_path / "missing.wav",
        consent_confirmed=True,
        tts_factory=fake_factory,
    )
    assert missing_wav.is_available() is False
    with pytest.raises(VoiceClonePermissionError):
        missing_wav.synthesize("Hello")

    # 3. Wrong extension (.mp3) -> refuses
    wrong_ext = XTTSEngine(
        reference_wav=mp3_file,
        consent_confirmed=True,
        tts_factory=fake_factory,
    )
    assert wrong_ext.is_available() is False
    with pytest.raises(VoiceClonePermissionError):
        wrong_ext.synthesize("Hello")

    # 4. Consented + valid .wav -> succeeds and lazy-loads only on synthesize()
    valid_xtts = XTTSEngine(
        reference_wav=wav_file,
        consent_confirmed=True,
        language="en",
        device="cuda",
        tts_factory=fake_factory,
    )
    assert valid_xtts.is_available() is True
    assert valid_xtts.is_loaded is False
    assert factory_calls == []

    out = valid_xtts.synthesize("Cloning active.")
    assert valid_xtts.is_loaded is True
    assert len(factory_calls) == 1
    assert out.sample_rate == 24000
    assert out.engine_name == "xtts"
    assert out.samples.shape == (2400,)


def test_tts_router_xtts_selection_and_kokoro_fallbacks(tmp_path: Path) -> None:
    wav_file = tmp_path / "noah_ref.wav"
    wav_file.write_bytes(b"RIFF....WAVEfmt ")

    class StubKokoro:
        name = "kokoro"

        def __init__(self) -> None:
            self.calls: list[str] = []

        def is_available(self) -> bool:
            return True

        def synthesize(self, text: str) -> SpeechAudio:
            self.calls.append(text)
            return SpeechAudio(
                samples=np.full(1200, 0.2, dtype=np.float32),
                sample_rate=24000,
                engine_name="kokoro",
            )

    class StubXTTS:
        name = "xtts"

        def __init__(self, *, available: bool = True, fail_runtime: bool = False) -> None:
            self._available = available
            self._fail_runtime = fail_runtime
            self.calls: list[str] = []

        def is_available(self) -> bool:
            return self._available

        def synthesize(self, text: str) -> SpeechAudio:
            self.calls.append(text)
            if self._fail_runtime:
                raise RuntimeError("XTTS CUDA OOM")
            return SpeechAudio(
                samples=np.full(1200, 0.5, dtype=np.float32),
                sample_rate=24000,
                engine_name="xtts",
            )

    # Case A: Valid .wav + consent + enabled -> selects XTTS
    kokoro_a = StubKokoro()
    xtts_a = StubXTTS(available=True)
    router_a = TTSRouter(
        TTSConfig(
            voice_clone_enabled=True,
            voice_clone_consent_confirmed=True,
            voice_clone_reference_wav=str(wav_file),
        ),
        kokoro_engine=kokoro_a,
        xtts_engine=xtts_a,
    )
    assert router_a.active_engine_name == "xtts"
    res_a = router_a.synthesize("Hello Tobi.")
    assert res_a.engine_name == "xtts"
    assert router_a.last_engine_used == "xtts"
    assert kokoro_a.calls == []

    # Case B: Missing .wav -> falls back to Kokoro without calling XTTS
    kokoro_b = StubKokoro()
    xtts_b = StubXTTS(available=True)
    router_b = TTSRouter(
        TTSConfig(
            voice_clone_enabled=True,
            voice_clone_consent_confirmed=True,
            voice_clone_reference_wav=str(tmp_path / "missing.wav"),
        ),
        kokoro_engine=kokoro_b,
        xtts_engine=xtts_b,
    )
    assert router_b.active_engine_name == "kokoro"
    assert router_b.fallback_reason == "reference_wav_not_found"
    res_b = router_b.synthesize("Fallback test")
    assert res_b.engine_name == "kokoro"
    assert xtts_b.calls == []

    # Case C: Consent False -> falls back to Kokoro
    kokoro_c = StubKokoro()
    xtts_c = StubXTTS(available=True)
    router_c = TTSRouter(
        TTSConfig(
            voice_clone_enabled=True,
            voice_clone_consent_confirmed=False,
            voice_clone_reference_wav=str(wav_file),
        ),
        kokoro_engine=kokoro_c,
        xtts_engine=xtts_c,
    )
    assert router_c.active_engine_name == "kokoro"
    assert router_c.fallback_reason == "voice_clone_consent_not_confirmed"
    res_c = router_c.synthesize("No consent")
    assert res_c.engine_name == "kokoro"
    assert xtts_c.calls == []

    # Case D: XTTS runtime error -> falls back transparently to Kokoro
    kokoro_d = StubKokoro()
    xtts_d = StubXTTS(available=True, fail_runtime=True)
    router_d = TTSRouter(
        TTSConfig(
            voice_clone_enabled=True,
            voice_clone_consent_confirmed=True,
            voice_clone_reference_wav=str(wav_file),
        ),
        kokoro_engine=kokoro_d,
        xtts_engine=xtts_d,
    )
    res_d = router_d.synthesize("Recover cleanly")
    assert res_d.engine_name == "kokoro"
    assert router_d.last_engine_used == "kokoro"
    assert router_d.fallback_reason is not None and "XTTS CUDA OOM" in router_d.fallback_reason
    assert len(xtts_d.calls) == 1
    assert len(kokoro_d.calls) == 1


def test_chunked_24khz_playback_waveform_and_fast_barge_in_stop() -> None:
    class RecordingSink:
        def __init__(self, chunk_delay_s: float = 0.0) -> None:
            self.chunk_delay_s = chunk_delay_s
            self.chunks: list[tuple[int, int]] = []
            self.stop_calls = 0
            self.first_chunk_event = threading.Event()
            self._abort_wait = threading.Event()

        def play_chunk(self, samples: np.ndarray, sample_rate: int) -> None:
            self.chunks.append((samples.size, sample_rate))
            self.first_chunk_event.set()
            if self.chunk_delay_s > 0:
                self._abort_wait.wait(timeout=self.chunk_delay_s)

        def stop(self) -> None:
            self.stop_calls += 1
            self._abort_wait.set()

    # 1. Normal complete playback in ~30ms chunks @ 24kHz (720 samples/chunk)
    bus = EventBus()
    waveforms: list[WaveformFrame] = []
    bus.subscribe("waveform_updated", waveforms.append)

    sink = RecordingSink()
    controller = AudioPlaybackController(
        sink=sink,
        event_bus=bus,
        chunk_duration_ms=30.0,
        num_bars=32,
    )
    audio = SpeechAudio(samples=np.full(2400, 0.5, dtype=np.float32), sample_rate=24000)
    controller.play(audio, blocking=True)

    assert controller.is_playing is False
    # 2400 / 720 = 3 full chunks + 1 tail chunk of 240
    assert sink.chunks == [(720, 24000), (720, 24000), (720, 24000), (240, 24000)]
    assert len(waveforms) == 4
    assert all(wf.source == "tts" and len(wf.samples) == 32 for wf in waveforms)
    assert waveforms[0].rms == pytest.approx(0.5, abs=1e-4)

    # 2. Barge-in stop mid-playback must complete in <50ms and be idempotent
    slow_sink = RecordingSink(chunk_delay_s=0.03)
    ctrl2 = AudioPlaybackController(sink=slow_sink, chunk_duration_ms=30.0)
    long_audio = SpeechAudio(samples=np.ones(24000, dtype=np.float32) * 0.3, sample_rate=24000)
    ctrl2.play(long_audio, blocking=False)
    assert slow_sink.first_chunk_event.wait(timeout=1.0)
    assert ctrl2.is_playing is True

    t0 = time.perf_counter()
    ctrl2.stop()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0
    assert ctrl2.is_playing is False
    assert slow_sink.stop_calls == 1

    # Idempotent second stop
    ctrl2.stop()
    assert slow_sink.stop_calls == 1


def test_sounddevice_playback_sink_uses_speech_sample_rate() -> None:
    events: list[tuple[str, object]] = []

    class FakeOutputStream:
        def __init__(self, **kwargs: object) -> None:
            events.append(("init", kwargs))

        def start(self) -> None:
            events.append(("start", None))

        def write(self, data: np.ndarray) -> None:
            events.append(("write", data.shape))

        def abort(self) -> None:
            events.append(("abort", None))

        def close(self) -> None:
            events.append(("close", None))

    fake_sd = SimpleNamespace(OutputStream=FakeOutputStream)
    sink = SoundDevicePlaybackSink(sounddevice_module=fake_sd)
    sink.play_chunk(np.zeros(720, dtype=np.float32), 24000)
    sink.stop()
    sink.stop()  # idempotent when no active stream

    assert events[0][0] == "init"
    assert events[0][1]["samplerate"] == 24000
    assert ("start", None) in events
    assert ("write", (720, 1)) in events
    assert events.count(("abort", None)) == 1
    assert events.count(("close", None)) == 1


def test_playback_controller_concurrent_play_stop_no_unstarted_join_race(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_noah.tts.base as tts_base

    class NoOpSink:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.stop_calls = 0

        def play_chunk(self, samples: np.ndarray, sample_rate: int) -> None:
            time.sleep(0.0005)

        def stop(self) -> None:
            with self._lock:
                self.stop_calls += 1

    audio = SpeechAudio(samples=np.ones(7200, dtype=np.float32) * 0.25, sample_rate=24000)
    sink = NoOpSink()
    controller = AudioPlaybackController(sink=sink, chunk_duration_ms=30.0)

    # 1. High-contention concurrent play(blocking=False) + stop() stress race
    errors: list[BaseException] = []
    errors_lock = threading.Lock()
    iterations = 150
    barrier = threading.Barrier(2)

    def player_worker() -> None:
        try:
            for _ in range(iterations):
                barrier.wait(timeout=2.0)
                controller.play(audio, blocking=False)
        except BaseException as exc:  # pragma: no cover - assertion checks empty
            with errors_lock:
                errors.append(exc)

    def stopper_worker() -> None:
        try:
            for _ in range(iterations):
                barrier.wait(timeout=2.0)
                controller.stop()
        except BaseException as exc:  # pragma: no cover - assertion checks empty
            with errors_lock:
                errors.append(exc)

    t_play = threading.Thread(target=player_worker)
    t_stop = threading.Thread(target=stopper_worker)
    t_play.start()
    t_stop.start()
    t_play.join(timeout=10.0)
    t_stop.join(timeout=10.0)

    controller.stop()
    assert controller.wait(timeout=1.0) is True
    assert errors == []
    assert controller.is_playing is False

    # 2. Targeted Thread-creation/start race window: stop() triggered right as Thread is constructed
    real_thread_cls = threading.Thread
    thread_created = threading.Event()

    class SlowInitThread(real_thread_cls):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            thread_created.set()
            time.sleep(0.005)

    monkeypatch.setattr(tts_base.threading, "Thread", SlowInitThread)

    race_errors: list[BaseException] = []

    def targeted_player() -> None:
        try:
            controller.play(audio, blocking=False)
        except BaseException as exc:  # pragma: no cover
            race_errors.append(exc)

    def targeted_stopper() -> None:
        try:
            assert thread_created.wait(timeout=1.0)
            controller.stop()
        except BaseException as exc:  # pragma: no cover
            race_errors.append(exc)

    p = real_thread_cls(target=targeted_player)
    s = real_thread_cls(target=targeted_stopper)
    p.start()
    s.start()
    p.join(timeout=2.0)
    s.join(timeout=2.0)

    controller.stop()
    assert controller.wait(timeout=1.0) is True
    assert race_errors == []
    assert controller.is_playing is False

    # 3. blocking=True interrupted by concurrent stop() completes cleanly without deadlock
    blocking_done = threading.Event()
    interrupted_flags: list[bool] = []

    def blocking_player() -> None:
        controller.play(
            audio,
            blocking=True,
            on_complete=lambda interrupted: interrupted_flags.append(interrupted),
        )
        blocking_done.set()

    bp = real_thread_cls(target=blocking_player)
    bp.start()
    time.sleep(0.003)
    controller.stop()
    assert blocking_done.wait(timeout=1.0) is True
    bp.join(timeout=1.0)
    assert controller.is_playing is False
    assert interrupted_flags in ([True], [False])
