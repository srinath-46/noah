"""Adversarial, boundary, concurrency, and regression tests for Voice Noah."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from voice_noah.actions.executor import ActionExecutor
from voice_noah.actions.policy import SafetyPolicy, is_shell_or_script_interpreter
from voice_noah.actions.telemetry import TelemetryProvider
from voice_noah.app import VoiceNoahOrchestrator
from voice_noah.audio.capture import SimulatedAudioSource, compute_waveform_frame
from voice_noah.audio.stt import TranscriptResult, WhisperSTT
from voice_noah.audio.vad import BargeInVAD, VADEvent
from voice_noah.audio.wake_word import WakeWordDetector
from voice_noah.brain.gemini_client import BrainResponse
from voice_noah.config import (
    ConfigError,
    HUDConfig,
    RGBConfig,
    SafetyConfig,
    TTSConfig,
    VADConfig,
    VoiceNoahConfig,
    WakeWordConfig,
    load_config,
)
from voice_noah.events import AssistantState, EventBus, ScreenFrame, ToolCall
from voice_noah.hud.controller import HUDStateController
from voice_noah.rgb.controller import RGBSyncController
from voice_noah.rgb.lumenrig_presets import (
    LightingConfig,
    LightingMode,
    RGBColor,
    generate_frame_colors,
)
from voice_noah.rgb.openrgb_client import OpenRGBClient, RGBDevice
from voice_noah.tts.base import AudioPlaybackController, SpeechAudio
from voice_noah.tts.kokoro_engine import KokoroTTSEngine
from voice_noah.tts.router import TTSRouter


# ---------------------------------------------------------------------------
# 1. Safety Boundary & Path/Shell Bypass Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device_path",
    [
        "\\\\.\\C:\\Windows\\win.ini",
        "\\\\.\\C:\\Windows\\System32\\drivers\\etc\\hosts",
        "//./C:/Windows/System32/cmd.exe",
        "\\\\.\\c:\\Program Files\\SomeApp\\config.json",
        "\\\\.\\C:\\ProgramData\\app\\secret.txt",
    ],
)
def test_safety_policy_blocks_win32_device_namespace_system_paths(device_path: str) -> None:
    """Win32 device-namespace paths (`\\\\.\\C:\\Windows\\...`) must be denied."""
    policy = SafetyPolicy(SafetyConfig())
    allowed, reason = policy.is_path_allowed_for_modification(device_path)
    assert allowed is False, f"Device-namespace system path {device_path!r} bypassed guard"
    assert reason

    cwd_ok, cwd_reason = policy.validate_shell_cwd("\\\\.\\C:\\Windows\\System32")
    assert cwd_ok is False
    assert cwd_reason


@pytest.mark.parametrize(
    ("app_name", "args"),
    [
        ("python", "-c import os; os.system('calc')"),
        ("python.exe", "-m http.server"),
        ("python3.11", ["-c", "print(1)"]),
        ("python3.11.exe", ["-c", "print(1)"]),
        ("python3.12.exe", ["-m", "venv", "env"]),
    ],
)
def test_shell_guard_catches_string_args_and_versioned_python_launchers(
    app_name: str,
    args: Any,
) -> None:
    """`launch_app` must escalate string-typed inline args and versioned `python3.xx`."""
    assert is_shell_or_script_interpreter(app_name, args) is True


# ---------------------------------------------------------------------------
# 2. Config Numeric Boundary Tests (NaN / Inf)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_env",
    [
        {"VOICE_NOAH_HUD__ACTION_CARD_TTL_SECONDS": "nan"},
        {"VOICE_NOAH_HUD__ACTION_CARD_TTL_SECONDS": "inf"},
        {"VOICE_NOAH_SAFETY__CONFIRMATION_TIMEOUT_SECONDS": "nan"},
        {"VOICE_NOAH_RGB__UPDATE_HZ": "inf"},
        {"VOICE_NOAH_TTS__KOKORO_SPEED": "nan"},
        {"VOICE_NOAH_VAD__NO_SPEECH_TIMEOUT_SECONDS": "nan"},
        {"VOICE_NOAH_WAKE_WORD__COOLDOWN_SECONDS": "nan"},
    ],
)
def test_config_rejects_nan_and_inf_numeric_overrides(bad_env: dict[str, str]) -> None:
    """Non-finite floats (`nan`, `inf`) must raise `ConfigError` instead of breaking TTL/loops."""
    with pytest.raises(ConfigError):
        load_config(environ=bad_env, auto_discover=False)


def test_config_dataclasses_reject_nan_and_inf_directly() -> None:
    with pytest.raises(ConfigError):
        HUDConfig(action_card_ttl_seconds=float("nan"))
    with pytest.raises(ConfigError):
        SafetyConfig(confirmation_timeout_seconds=float("nan"))
    with pytest.raises(ConfigError):
        RGBConfig(update_hz=float("inf"))
    with pytest.raises(ConfigError):
        TTSConfig(kokoro_speed=float("nan"))
    with pytest.raises(ConfigError):
        VADConfig(silence_end_seconds=float("nan"))
    with pytest.raises(ConfigError):
        WakeWordConfig(cooldown_seconds=float("nan"))


# ---------------------------------------------------------------------------
# 3. Audio / VAD / Waveform Boundary & State-Leakage Regression Tests
# ---------------------------------------------------------------------------


def test_barge_in_vad_does_not_leak_stale_preroll_across_utterances() -> None:
    """Stale barge-in pre-roll must not bleed into a subsequent `start_capturing_utterance()`."""

    class _ScriptedVAD:
        def __init__(self, probs: list[float]) -> None:
            self._probs = list(probs)
            self.resets = 0

        def speech_probability(self, _frame: np.ndarray) -> float:
            return self._probs.pop(0) if self._probs else 0.0

        def reset(self) -> None:
            self.resets += 1

    # 3 barge-in frames (>= 0.6), then 25 silent frames (>= 0.8s) -> UTTERANCE_COMPLETE
    probs = [0.9, 0.9, 0.9] + [0.05] * 25 + [0.05]
    vad = BargeInVAD(
        config=VADConfig(
            threshold=0.5,
            barge_in_threshold=0.6,
            barge_in_min_frames=3,
            silence_end_seconds=0.8,
        ),
        backend=_ScriptedVAD(probs),
        sample_rate=16000,
        pre_roll_frames=4,
    )

    vad.start_monitoring_barge_in()
    barge_frame = np.full(512, 0.77, dtype=np.float32)
    events = [vad.process_frame(barge_frame).event for _ in range(3)]
    assert events[-1] == VADEvent.BARGE_IN

    # Orchestrator calls start_capturing_utterance(preserve_pre_roll=True) on barge-in
    vad.start_capturing_utterance(preserve_pre_roll=True)

    # Complete first utterance with 25 silent frames
    silence = np.zeros(512, dtype=np.float32)
    completed = None
    for _ in range(25):
        res = vad.process_frame(silence)
        if res.event == VADEvent.UTTERANCE_COMPLETE:
            completed = res.audio
            break
    assert completed is not None

    # Starting a fresh utterance capture (default preserve_pre_roll=True) must start clean
    vad.start_capturing_utterance()
    assert vad.speech_started is False
    assert vad.preserved_pre_roll_frames == []


def test_barge_in_vad_enforces_max_utterance_seconds_cap() -> None:
    """Continuous uninterrupted speech must finalize at `max_utterance_seconds`."""

    class _AlwaysSpeechVAD:
        def speech_probability(self, _frame: np.ndarray) -> float:
            return 0.95

        def reset(self) -> None:
            pass

    vad = BargeInVAD(
        config=VADConfig(threshold=0.5, silence_end_seconds=0.8, max_utterance_seconds=0.16),
        backend=_AlwaysSpeechVAD(),
        sample_rate=16000,
    )
    vad.start_capturing_utterance(preserve_pre_roll=False)
    frame = np.full(512, 0.3, dtype=np.float32)

    # 0.16s @ 16kHz = 2560 samples = 5 frames of 512 samples
    results = [vad.process_frame(frame) for _ in range(5)]
    assert [r.event for r in results[:-1]] == [
        VADEvent.SPEECH_START,
        VADEvent.SPEECH_ACTIVE,
        VADEvent.SPEECH_ACTIVE,
        VADEvent.SPEECH_ACTIVE,
    ]
    assert results[-1].event == VADEvent.UTTERANCE_COMPLETE
    assert results[-1].audio is not None
    assert results[-1].audio.size == 5 * 512


def test_compute_waveform_frame_handles_empty_and_short_arrays() -> None:
    empty_wf = compute_waveform_frame(np.zeros(0, dtype=np.float32), source="idle", num_bars=32)
    assert len(empty_wf.samples) == 32
    assert empty_wf.rms == 0.0

    # Shorter than num_bars (e.g. 4 samples for 32 bars) must not crash or produce NaN
    short_wf = compute_waveform_frame(np.array([0.2, -0.4, 0.6, np.nan], dtype=np.float32), num_bars=32)
    assert len(short_wf.samples) == 32
    assert all(0.0 <= s <= 1.0 for s in short_wf.samples)
    assert 0.0 <= short_wf.rms <= 1.0


# ---------------------------------------------------------------------------
# 4. TTS Consent, Kokoro Result Object, and Directory `.wav` Edge Cases
# ---------------------------------------------------------------------------


def test_kokoro_engine_handles_pipeline_result_objects_and_tuples() -> None:
    """`kokoro` 0.9.x `KPipeline` yields Result objects with `.audio` (not always tuples)."""

    class _FakeResult:
        def __init__(self, audio: np.ndarray) -> None:
            self.graphemes = "hi"
            self.phonemes = "haɪ"
            self.audio = audio

    class _FakePipeline:
        def __init__(self, lang_code: str) -> None:
            self.lang_code = lang_code

        def __call__(self, _text: str, voice: str, speed: float):
            del voice, speed
            yield _FakeResult(np.full(600, 0.2, dtype=np.float32))
            yield ("g", "p", np.full(600, -0.2, dtype=np.float32))

    engine = KokoroTTSEngine(kokoro_module=SimpleNamespace(KPipeline=_FakePipeline))
    audio = engine.synthesize("Hello Noah")
    assert audio.samples.shape == (1200,)
    assert audio.sample_rate == 24000


def test_tts_router_rejects_directory_named_dot_wav(tmp_path: Path) -> None:
    """A directory whose name ends with `.wav` must fall back to Kokoro-82M."""
    fake_wav_dir = tmp_path / "voice.wav"
    fake_wav_dir.mkdir()

    kokoro = KokoroTTSEngine(
        pipeline_factory=lambda lang_code: (
            lambda _text, voice, speed: [("g", "p", np.zeros(240, dtype=np.float32))]
        )
    )
    router = TTSRouter(
        TTSConfig(
            voice_clone_enabled=True,
            voice_clone_consent_confirmed=True,
            voice_clone_reference_wav=str(fake_wav_dir),
        ),
        kokoro_engine=kokoro,
    )
    assert router.active_engine_name == "kokoro"
    assert router.fallback_reason == "reference_wav_not_found"


# ---------------------------------------------------------------------------
# 5. Concurrency & Orchestrator Barge-In / Shutdown Race Regression Tests
# ---------------------------------------------------------------------------


def test_action_executor_concurrent_tick_and_resolve_at_exact_expiry() -> None:
    """Concurrent `tick(expires_at)` and `resolve_confirmation(tok, True, now=expires_at)` must never execute."""
    exec_calls = 0

    class _SpyController:
        def launch_app(self, app_name: str, args: Any = None) -> dict[str, Any]:
            return {"launched": app_name}

        def control_media(self, command: str) -> dict[str, Any]:
            return {"command": command}

        def control_volume(self, action: str, level: int | None = None) -> dict[str, Any]:
            return {"action": action}

        def close_app(self, app_name: str) -> dict[str, Any]:
            nonlocal exec_calls
            exec_calls += 1
            return {"target": app_name, "count": 1}

        def modify_file(self, path: str, operation: str, content: str | None = None) -> dict[str, Any]:
            return {}

        def run_shell(self, command: str, cwd: str | None = None, timeout_seconds: float | None = None) -> dict[str, Any]:
            return {}

    executor = ActionExecutor(
        policy=SafetyPolicy(SafetyConfig(confirmation_timeout_seconds=10.0)),
        controller=_SpyController(),
    )
    res = executor.execute(ToolCall("c1", "close_app", {"app_name": "notepad.exe"}), now=100.0)
    tok = res.confirmation_token
    assert tok is not None

    barrier = threading.Barrier(2)

    def _run_tick() -> Any:
        barrier.wait()
        return executor.tick(now=110.0)

    def _run_resolve() -> Any:
        barrier.wait()
        return executor.resolve_confirmation(tok, True, now=110.0)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_tick = pool.submit(_run_tick)
        f_res = pool.submit(_run_resolve)
        f_tick.result()
        resolved = f_res.result()

    assert exec_calls == 0
    assert resolved is not None
    assert resolved.status == "rejected"


def _make_minimal_orchestrator(
    *,
    tts_engine: Any,
    brain: Any,
    sink: Any,
) -> VoiceNoahOrchestrator:
    cfg = VoiceNoahConfig(
        stt=VoiceNoahConfig().stt,
        rgb=RGBConfig(enabled=False),
    )
    bus = EventBus()
    vad_backend = SimpleNamespace(speech_probability=lambda _f: 0.0, reset=lambda: None)
    stt_backend = SimpleNamespace(
        transcribe=lambda audio, language: TranscriptResult("", language, 0.0)
    )
    wake_backend = SimpleNamespace(predict=lambda _c: {"hey_jarvis": 0.0})
    telemetry = TelemetryProvider(
        psutil_module=SimpleNamespace(
            cpu_percent=lambda interval=None: 10.0,
            virtual_memory=lambda: SimpleNamespace(percent=20.0, used=4 * 1024**3, total=32 * 1024**3),
        ),
        nvml_loader=lambda: None,
        event_bus=bus,
    )
    return VoiceNoahOrchestrator(
        config=cfg,
        event_bus=bus,
        audio_source=SimulatedAudioSource(),
        wake_word_detector=WakeWordDetector(cfg.wake_word, backend=wake_backend),
        vad=BargeInVAD(cfg.vad, backend=vad_backend),
        stt=WhisperSTT(cfg.stt, backend=stt_backend),
        brain=brain,
        tts_router=TTSRouter(cfg.tts, kokoro_engine=tts_engine),
        playback=AudioPlaybackController(sink, event_bus=bus, chunk_duration_ms=30.0),
        telemetry=telemetry,
        screen_capturer=SimpleNamespace(
            capture_png_or_jpeg=lambda **_kw: ScreenFrame(b"x", "image/jpeg", 1, 1)
        ),
        rgb_controller=RGBSyncController(
            config=cfg.rgb,
            client=SimpleNamespace(
                is_connected=False,
                devices=[RGBDevice(0, "Strip", "T", "ledstrip", 8)],
                connect=lambda *_a: SimpleNamespace(connected=False),
                disconnect=lambda: None,
                update_all_devices=lambda _c: False,
            ),
            event_bus=bus,
        ),
        hud_controller=HUDStateController(event_bus=bus),
    )


def test_orchestrator_does_not_start_playback_if_barged_in_during_tts_synthesis() -> None:
    """If barge-in occurs while TTS synthesis is running, `_speak_text` must NOT play stale audio."""

    class _SpySink:
        def __init__(self) -> None:
            self.played_chunks: list[int] = []

        def play_chunk(self, samples: np.ndarray, _sr: int) -> None:
            self.played_chunks.append(int(samples.size))

        def stop(self) -> None:
            pass

    orchestrator_holder: list[VoiceNoahOrchestrator] = []

    class _BargeInDuringSynthKokoro:
        name = "kokoro"

        def is_available(self) -> bool:
            return True

        def synthesize(self, _text: str) -> SpeechAudio:
            # Simulate audio thread triggering barge-in mid-synthesis
            orchestrator_holder[0].handle_barge_in(np.ones(512, dtype=np.float32) * 0.6)
            return SpeechAudio(samples=np.ones(2400, dtype=np.float32) * 0.2, sample_rate=24000)

    class _StaticBrain:
        def generate(self, **_kwargs: Any) -> BrainResponse:
            return BrainResponse(text="Long reply that gets interrupted during synthesis.")

    sink = _SpySink()
    orch = _make_minimal_orchestrator(
        tts_engine=_BargeInDuringSynthKokoro(),
        brain=_StaticBrain(),
        sink=sink,
    )
    orchestrator_holder.append(orch)

    orch.process_text("Hello", speak_async=False)

    assert orch.state == AssistantState.LISTENING
    assert orch.playback.is_playing is False
    assert sink.played_chunks == []


def test_orchestrator_does_not_speak_after_stop_called_during_brain_generate() -> None:
    """If `stop()` is called while `brain.generate()` is in-flight, playback must not start."""

    class _SpySink:
        def __init__(self) -> None:
            self.played_chunks: list[int] = []

        def play_chunk(self, samples: np.ndarray, _sr: int) -> None:
            self.played_chunks.append(int(samples.size))

        def stop(self) -> None:
            pass

    class _SimpleKokoro:
        name = "kokoro"

        def is_available(self) -> bool:
            return True

        def synthesize(self, _text: str) -> SpeechAudio:
            return SpeechAudio(samples=np.ones(2400, dtype=np.float32) * 0.2, sample_rate=24000)

    orchestrator_holder: list[VoiceNoahOrchestrator] = []

    class _StopMidBrain:
        def generate(self, **_kwargs: Any) -> BrainResponse:
            orchestrator_holder[0].stop()
            return BrainResponse(text="Response arriving after shutdown.")

    sink = _SpySink()
    orch = _make_minimal_orchestrator(
        tts_engine=_SimpleKokoro(),
        brain=_StopMidBrain(),
        sink=sink,
    )
    orchestrator_holder.append(orch)

    orch.process_text("Hello", speak_async=False)

    assert orch.state == AssistantState.IDLE
    assert orch.playback.is_playing is False
    assert sink.played_chunks == []


# ---------------------------------------------------------------------------
# 6. OpenRGB & Lighting Boundary Tests
# ---------------------------------------------------------------------------


def test_rgb_color_generation_handles_zero_led_count_and_zero_brightness() -> None:
    cfg = LightingConfig(mode=LightingMode.SPECTRUM, brightness=0.0, speed=100.0)
    assert generate_frame_colors(cfg, time_sec=1.0, led_count=0) == []

    off_colors = generate_frame_colors(cfg, time_sec=1.0, led_count=8)
    assert off_colors == [RGBColor(0, 0, 0)] * 8


def test_openrgb_client_rejects_empty_colors_or_zero_leds_safely() -> None:
    client = OpenRGBClient()
    assert client.update_all_devices([]) is False
    assert client.update_device_leds(0, 0, [RGBColor(255, 0, 0)]) is False
    assert client.update_device_leds(0, 8, []) is False
