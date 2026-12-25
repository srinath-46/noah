"""End-to-end offline integration tests for Voice Noah Orchestrator (AC1-AC5)."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest

from voice_noah.actions.executor import ActionExecutor
from voice_noah.actions.policy import SafetyPolicy
from voice_noah.actions.telemetry import TelemetryProvider
from voice_noah.app import VoiceNoahOrchestrator, build_orchestrator
from voice_noah.audio.capture import SimulatedAudioSource
from voice_noah.audio.stt import TranscriptResult, WhisperSTT
from voice_noah.audio.vad import BargeInVAD
from voice_noah.audio.wake_word import WakeWordDetector
from voice_noah.brain.gemini_client import BrainError, GeminiFlashBrain
from voice_noah.config import (
    BrainConfig,
    HUDConfig,
    RGBConfig,
    SafetyConfig,
    STTConfig,
    TTSConfig,
    VADConfig,
    VoiceNoahConfig,
    WakeWordConfig,
)
from voice_noah.events import (
    AssistantState,
    CardStatus,
    EventBus,
    ScreenFrame,
    ToolCall,
)
from voice_noah.hud.controller import HUDStateController
from voice_noah.main import main as cli_main
from voice_noah.rgb.controller import RGBSyncController
from voice_noah.rgb.openrgb_client import RGBDevice
from voice_noah.tts.base import AudioPlaybackController, SpeechAudio
from voice_noah.tts.router import TTSRouter


# ---------------------------------------------------------------------------
# Deterministic Offline Fakes
# ---------------------------------------------------------------------------


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class _FakeWakeWordBackend:
    def __init__(self, target_label: str = "hey_jarvis") -> None:
        self.target_label = target_label
        self.chunks_seen = 0

    def predict(self, pcm_int16: np.ndarray) -> dict[str, float]:
        self.chunks_seen += 1
        peak = int(np.max(np.abs(pcm_int16))) if pcm_int16.size else 0
        score = 0.92 if peak > 10000 else 0.02
        return {self.target_label: score}


class _EnergyVADBackend:
    """Deterministic VAD backend representing Silero VAD v5 frame probabilities."""

    def __init__(self) -> None:
        self.reset_calls = 0

    def speech_probability(self, frame_float32_16k: np.ndarray) -> float:
        peak = float(np.max(np.abs(frame_float32_16k))) if frame_float32_16k.size else 0.0
        return 0.95 if peak >= 0.4 else 0.05

    def reset(self) -> None:
        self.reset_calls += 1


class _ScriptedSTTBackend:
    def __init__(self, transcripts: list[str]) -> None:
        self._transcripts = list(transcripts)
        self.calls: list[np.ndarray] = []

    def transcribe(self, audio_float32_16k: np.ndarray, language: str) -> TranscriptResult:
        self.calls.append(audio_float32_16k.copy())
        text = self._transcripts.pop(0) if self._transcripts else ""
        return TranscriptResult(
            text=text,
            language=language,
            duration_s=audio_float32_16k.size / 16000.0,
        )


@dataclass
class _FakePart:
    text: str | None = None
    inline_data: Any | None = None
    function_call: Any | None = None
    function_response: Any | None = None

    @classmethod
    def from_text(cls, *, text: str) -> _FakePart:
        return cls(text=text)

    @classmethod
    def from_bytes(cls, *, data: bytes, mime_type: str) -> _FakePart:
        return cls(inline_data=SimpleNamespace(data=data, mime_type=mime_type))

    @classmethod
    def from_function_response(cls, *, name: str, response: dict[str, Any]) -> _FakePart:
        return cls(function_response=SimpleNamespace(name=name, response=response))

    @classmethod
    def from_function_call(cls, *, name: str, args: dict[str, Any]) -> _FakePart:
        return cls(function_call=SimpleNamespace(name=name, args=args))


@dataclass
class _FakeContent:
    role: str
    parts: list[Any]


def _fake_genai_types() -> SimpleNamespace:
    return SimpleNamespace(
        Part=_FakePart,
        Content=_FakeContent,
        FunctionDeclaration=lambda **kw: SimpleNamespace(**kw),
        Tool=lambda **kw: SimpleNamespace(**kw),
        GenerateContentConfig=lambda **kw: SimpleNamespace(**kw),
    )


class _ScriptedGeminiClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeKokoroEngine:
    name = "kokoro"

    def __init__(self, duration_seconds: float = 0.36) -> None:
        self.duration_seconds = duration_seconds
        self.synthesized_texts: list[str] = []

    def is_available(self) -> bool:
        return True

    def synthesize(self, text: str) -> SpeechAudio:
        self.synthesized_texts.append(text)
        n = int(24000 * self.duration_seconds)
        t = np.arange(n, dtype=np.float32) / 24000.0
        samples = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        return SpeechAudio(samples=samples, sample_rate=24000, engine_name="kokoro")


class _FakePlaybackSink:
    def __init__(self, chunk_delay_s: float = 0.015) -> None:
        self.chunk_delay_s = chunk_delay_s
        self.played_chunks: list[tuple[int, int]] = []
        self.stop_calls = 0

    def play_chunk(self, samples: np.ndarray, sample_rate: int) -> None:
        self.played_chunks.append((int(samples.size), int(sample_rate)))
        if self.chunk_delay_s > 0.0:
            time.sleep(self.chunk_delay_s)

    def stop(self) -> None:
        self.stop_calls += 1


class _FakeWindowsController:
    def __init__(self) -> None:
        self.launched: list[str] = []
        self.closed: list[str] = []
        self.shell_commands: list[str] = []
        self.file_ops: list[tuple[str, str]] = []

    def launch_app(self, app_name: str, args: list[str] | None = None) -> dict[str, Any]:
        self.launched.append(app_name)
        return {"launched": app_name, "args": list(args or []), "pid": 1234}

    def control_media(self, command: str) -> dict[str, Any]:
        return {"command": command}

    def control_volume(self, action: str, level: int | None = None) -> dict[str, Any]:
        return {"action": action, "level": level}

    def close_app(self, app_name: str) -> dict[str, Any]:
        self.closed.append(app_name)
        return {"target": app_name, "terminated_pids": [999], "count": 1, "found": True}

    def modify_file(self, path: str, operation: str, content: str | None = None) -> dict[str, Any]:
        self.file_ops.append((path, operation))
        return {"path": path, "operation": operation}

    def run_shell(
        self, command: str, cwd: str | None = None, timeout_seconds: float | None = None
    ) -> dict[str, Any]:
        self.shell_commands.append(command)
        return {"command": command, "returncode": 0, "stdout": "ok", "stderr": ""}


class _FakeOpenRGBClient:
    def __init__(self) -> None:
        self.is_connected = True
        self.devices = [RGBDevice(id=0, name="Desktop Strip", vendor="Test", type="ledstrip", led_count=12)]
        self.updates: list[list[tuple[int, int, int]]] = []

    def connect(self, host: str | None = None, port: int | None = None) -> Any:
        self.is_connected = True
        return SimpleNamespace(connected=True)

    def disconnect(self) -> None:
        self.is_connected = False

    def update_all_devices(self, colors: list[Any]) -> bool:
        self.updates.append([(c.r, c.g, c.b) for c in colors])
        return True


class _FakeScreenCapturer:
    def capture_png_or_jpeg(self, max_width: int = 1280, quality: int = 80) -> ScreenFrame:
        return ScreenFrame(data=b"\xff\xd8fake", mime_type="image/jpeg", width=1280, height=720)


def _fake_psutil() -> SimpleNamespace:
    return SimpleNamespace(
        cpu_percent=lambda interval=None: 18.4,
        virtual_memory=lambda: SimpleNamespace(
            percent=42.0,
            used=13.44 * (1024**3),
            total=32.0 * (1024**3),
        ),
    )


def _build_test_orchestrator(
    *,
    clock: _FakeClock,
    transcripts: list[str],
    gemini_outcomes: list[Any],
    chunk_delay_s: float = 0.015,
) -> tuple[VoiceNoahOrchestrator, dict[str, Any]]:
    bus = EventBus()
    cfg = VoiceNoahConfig(
        wake_word=WakeWordConfig(model_name="hey_jarvis", threshold=0.5, cooldown_seconds=0.5),
        vad=VADConfig(
            threshold=0.5,
            barge_in_threshold=0.6,
            barge_in_min_frames=3,
            no_speech_timeout_seconds=4.0,
            silence_end_seconds=0.8,
            max_utterance_seconds=10.0,
        ),
        stt=STTConfig(device="cpu", compute_type="int8"),
        brain=BrainConfig(api_key="test-key", local_llm_enabled=False),
        tts=TTSConfig(default_engine="kokoro"),
        rgb=RGBConfig(enabled=True, sync_with_assistant_state=True),
        hud=HUDConfig(action_card_ttl_seconds=3.0, telemetry_poll_seconds=1.0),
        safety=SafetyConfig(confirmation_timeout_seconds=20.0),
    )

    audio_src = SimulatedAudioSource(sample_rate=16000, frame_samples=512)
    wake_backend = _FakeWakeWordBackend("hey_jarvis")
    wake_detector = WakeWordDetector(cfg.wake_word, backend=wake_backend, clock=clock)
    vad_backend = _EnergyVADBackend()
    vad = BargeInVAD(cfg.vad, backend=vad_backend, sample_rate=16000)
    stt_backend = _ScriptedSTTBackend(transcripts)
    stt = WhisperSTT(cfg.stt, backend=stt_backend)

    gemini_client = _ScriptedGeminiClient(gemini_outcomes)
    brain = GeminiFlashBrain(
        cfg.brain,
        client=gemini_client,
        genai_types=_fake_genai_types(),
        event_bus=bus,
    )

    kokoro = _FakeKokoroEngine(duration_seconds=0.45)
    tts_router = TTSRouter(cfg.tts, kokoro_engine=kokoro)
    sink = _FakePlaybackSink(chunk_delay_s=chunk_delay_s)
    playback = AudioPlaybackController(sink, event_bus=bus, chunk_duration_ms=30.0)

    win_ctrl = _FakeWindowsController()
    telemetry = TelemetryProvider(
        psutil_module=_fake_psutil(),
        nvml_loader=lambda: None,
        event_bus=bus,
    )
    rgb_client = _FakeOpenRGBClient()
    rgb_ctrl = RGBSyncController(config=cfg.rgb, client=rgb_client, event_bus=bus)
    executor = ActionExecutor(
        policy=SafetyPolicy(cfg.safety),
        controller=win_ctrl,
        telemetry=telemetry,
        screen_capturer=_FakeScreenCapturer(),
        rgb_controller=rgb_ctrl,
        event_bus=bus,
        action_card_ttl_seconds=cfg.hud.action_card_ttl_seconds,
    )
    hud = HUDStateController(event_bus=bus, default_card_ttl_seconds=cfg.hud.action_card_ttl_seconds)

    orchestrator = build_orchestrator(
        cfg,
        event_bus=bus,
        audio_source=audio_src,
        wake_word_detector=wake_detector,
        vad=vad,
        stt=stt,
        brain=brain,
        tts_router=tts_router,
        playback=playback,
        telemetry=telemetry,
        screen_capturer=_FakeScreenCapturer(),
        rgb_controller=rgb_ctrl,
        action_executor=executor,
        hud_controller=hud,
        clock=clock,
    )
    refs = {
        "bus": bus,
        "audio_src": audio_src,
        "wake_backend": wake_backend,
        "vad_backend": vad_backend,
        "stt_backend": stt_backend,
        "gemini_client": gemini_client,
        "kokoro": kokoro,
        "sink": sink,
        "win_ctrl": win_ctrl,
        "rgb_client": rgb_client,
        "rgb_ctrl": rgb_ctrl,
        "executor": executor,
        "hud": hud,
    }
    return orchestrator, refs


# ---------------------------------------------------------------------------
# E2E Tests
# ---------------------------------------------------------------------------


def test_e2e_wake_stt_gemini_rgb_confirm_tts_and_barge_in() -> None:
    # Arrange
    clock = _FakeClock(start=100.0)
    turn1_rgb = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=_FakeContent(
                    role="model",
                    parts=[
                        _FakePart.from_function_call(
                            name="set_rgb_lighting",
                            args={"preset": "cyber-pulse"},
                        )
                    ],
                )
            )
        ],
        function_calls=[],
        text="",
    )
    turn2_close = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=_FakeContent(
                    role="model",
                    parts=[
                        _FakePart.from_function_call(
                            name="close_app",
                            args={"app_name": "notepad.exe"},
                        )
                    ],
                )
            )
        ],
        function_calls=[],
        text="",
    )
    orchestrator, refs = _build_test_orchestrator(
        clock=clock,
        transcripts=[
            "Set lights to cyber pulse and close notepad",
            "yes go ahead",
        ],
        gemini_outcomes=[turn1_rgb, turn2_close],
        chunk_delay_s=0.02,
    )

    bus: EventBus = refs["bus"]
    hud: HUDStateController = refs["hud"]
    rgb_ctrl: RGBSyncController = refs["rgb_ctrl"]
    rgb_client: _FakeOpenRGBClient = refs["rgb_client"]
    executor: ActionExecutor = refs["executor"]
    win_ctrl: _FakeWindowsController = refs["win_ctrl"]
    sink: _FakePlaybackSink = refs["sink"]

    state_history: list[AssistantState] = []
    barge_in_events: list[str] = []
    bus.subscribe("state_changed", lambda _old, new: state_history.append(new))
    bus.subscribe("barge_in_triggered", lambda: barge_in_events.append("barge_in"))

    orchestrator.start(start_audio=True, start_rgb=False)
    assert orchestrator.state == AssistantState.IDLE
    assert hud.telemetry is not None and hud.telemetry.cpu_percent == pytest.approx(18.4)
    assert orchestrator.tts_router.active_engine_name == "kokoro"
    assert "TTS" not in sys.modules
    assert "ollama" not in sys.modules

    try:
        # 1. Wake word detection (3 frames of amplitude 0.7 -> 1536 samples -> 1280 chunk)
        wake_frame = np.full(512, 0.7, dtype=np.float32)
        for _ in range(3):
            orchestrator.step_audio_frame(wake_frame, now=clock.advance(0.032))

        assert orchestrator.state == AssistantState.LISTENING
        assert hud.state == AssistantState.LISTENING
        assert rgb_ctrl.last_state == AssistantState.LISTENING

        # 2. Spoken utterance + silence -> STT -> Gemini tool calls (RGB + gated close_app)
        speech_frame = np.full(512, 0.65, dtype=np.float32)
        silence_frame = np.zeros(512, dtype=np.float32)
        for _ in range(4):
            orchestrator.step_audio_frame(speech_frame, now=clock.advance(0.032))
        for _ in range(25):
            orchestrator.step_audio_frame(silence_frame, now=clock.advance(0.032))

        # Verify RGB voice command ran immediately and close_app is awaiting confirmation
        assert rgb_ctrl.manual_override_active is True
        assert len(rgb_client.updates) >= 1
        assert executor.has_pending_confirmation() is True
        assert win_ctrl.closed == []
        assert any(c.status == CardStatus.PENDING_CONFIRM for c in hud.cards)

        # Verify TTS entered SPEAKING with Kokoro-82M
        assert orchestrator.state == AssistantState.SPEAKING
        assert orchestrator.tts_router.last_engine_used == "kokoro"
        assert orchestrator.playback.is_playing is True

        # 3. Silero VAD v5 Barge-In during active TTS playback
        t_barge_start = time.monotonic()
        for _ in range(3):
            orchestrator.step_audio_frame(speech_frame, now=clock.advance(0.032))
        barge_elapsed_ms = (time.monotonic() - t_barge_start) * 1000.0

        assert barge_elapsed_ms < 100.0
        assert barge_in_events == ["barge_in"]
        assert sink.stop_calls >= 1
        assert orchestrator.playback.is_playing is False
        assert orchestrator.state == AssistantState.LISTENING
        assert hud.state == AssistantState.LISTENING
        assert rgb_ctrl.last_state == AssistantState.LISTENING
        assert orchestrator.vad.mode == "capturing_utterance"
        assert orchestrator.vad.speech_started is True

        # 4. Spoken approval ("yes go ahead") -> executes close_app without re-calling Gemini
        for _ in range(2):
            orchestrator.step_audio_frame(speech_frame, now=clock.advance(0.032))
        for _ in range(25):
            orchestrator.step_audio_frame(silence_frame, now=clock.advance(0.032))

        assert win_ctrl.closed == ["notepad.exe"]
        assert executor.has_pending_confirmation() is False
        assert len(refs["gemini_client"].calls) == 2  # NOT called a 3rd time for "yes go ahead"

        # Wait for confirmation TTS response to finish cleanly -> IDLE
        assert orchestrator.playback.wait(timeout=2.0) is True
        deadline = time.monotonic() + 1.0
        while orchestrator.state != AssistantState.IDLE and time.monotonic() < deadline:
            time.sleep(0.005)
        assert orchestrator.state == AssistantState.IDLE

        # 5. Deterministic 3.0s card expiry via orchestrator.tick
        assert any(c.status == CardStatus.SUCCESS for c in hud.cards)
        orchestrator.tick(now=clock.advance(3.1))
        assert hud.cards == []

        assert AssistantState.LISTENING in state_history
        assert AssistantState.THINKING in state_history
        assert AssistantState.SPEAKING in state_history
    finally:
        orchestrator.stop()


def test_e2e_pending_confirmation_reprompt_and_rejection() -> None:
    # Arrange
    clock = _FakeClock(start=200.0)
    shell_turn = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=_FakeContent(
                    role="model",
                    parts=[
                        _FakePart.from_function_call(
                            name="run_shell_command",
                            args={"command": "Get-Process"},
                        )
                    ],
                )
            )
        ],
        function_calls=[],
        text="",
    )
    orchestrator, refs = _build_test_orchestrator(
        clock=clock,
        transcripts=[],
        gemini_outcomes=[shell_turn],
        chunk_delay_s=0.0,
    )
    win_ctrl: _FakeWindowsController = refs["win_ctrl"]
    executor: ActionExecutor = refs["executor"]
    hud: HUDStateController = refs["hud"]

    # Act 1: Request gated shell command
    resp1 = orchestrator.process_text(
        "List running processes", now=clock.now, speak_async=False
    )
    assert resp1 is not None
    assert resp1.pending_confirmation_token is not None
    assert executor.has_pending_confirmation() is True
    assert win_ctrl.shell_commands == []

    # Act 2: Ambiguous spoken reply -> keeps confirmation pending and re-prompts
    resp2 = orchestrator.process_text(
        "maybe later", now=clock.advance(1.0), speak_async=False
    )
    assert resp2 is not None
    assert executor.has_pending_confirmation() is True
    assert win_ctrl.shell_commands == []

    # Act 3: Rejection -> cancels cleanly without executing shell command
    resp3 = orchestrator.process_text(
        "no cancel that", now=clock.advance(1.0), speak_async=False
    )
    assert resp3 is not None
    assert executor.has_pending_confirmation() is False
    assert win_ctrl.shell_commands == []
    assert any(c.status == CardStatus.WARNING for c in hud.cards)
    orchestrator.stop()


def test_e2e_brain_error_recovers_cleanly_to_idle_with_error_card() -> None:
    # Arrange
    clock = _FakeClock(start=300.0)
    orchestrator, refs = _build_test_orchestrator(
        clock=clock,
        transcripts=[],
        gemini_outcomes=[RuntimeError("429 RESOURCE_EXHAUSTED")],
        chunk_delay_s=0.0,
    )
    hud: HUDStateController = refs["hud"]
    rgb_ctrl: RGBSyncController = refs["rgb_ctrl"]

    # Act
    resp = orchestrator.process_text("Explain quantum computing", now=clock.now, speak_async=False)

    # Assert: never stuck in THINKING; ERROR card emitted; RGB synced back to IDLE
    assert resp is not None
    assert isinstance(resp.error, BrainError)
    assert resp.error.code == "rate_limited"
    assert orchestrator.state == AssistantState.IDLE
    assert hud.state == AssistantState.IDLE
    assert rgb_ctrl.last_state == AssistantState.IDLE
    assert any(c.status == CardStatus.ERROR for c in hud.cards)
    orchestrator.stop()


def test_e2e_stt_error_recovers_to_idle_with_error_card_and_idle_waveform() -> None:
    # Arrange
    clock = _FakeClock(start=350.0)
    orchestrator, refs = _build_test_orchestrator(
        clock=clock,
        transcripts=[],
        gemini_outcomes=[],
        chunk_delay_s=0.0,
    )
    bus: EventBus = refs["bus"]
    hud: HUDStateController = refs["hud"]
    rgb_ctrl: RGBSyncController = refs["rgb_ctrl"]

    class _FailingSTTBackend:
        def transcribe(self, _audio: np.ndarray, _language: str) -> TranscriptResult:
            raise RuntimeError("Whisper CUDA context lost")

    orchestrator.stt = WhisperSTT(orchestrator.config.stt, backend=_FailingSTTBackend())
    orchestrator._set_state(AssistantState.LISTENING)
    waveforms: list[str] = []
    bus.subscribe("waveform_updated", lambda wf: waveforms.append(wf.source))

    # Act
    result = orchestrator.process_utterance(
        np.full(512, 0.5, dtype=np.float32),
        now=clock.now,
        speak_async=False,
    )

    # Assert
    assert result is None
    assert orchestrator.state == AssistantState.IDLE
    assert hud.state == AssistantState.IDLE
    assert rgb_ctrl.last_state == AssistantState.IDLE
    assert waveforms[-1] == "idle"
    assert any(c.status == CardStatus.ERROR and c.title == "STT Error" for c in hud.cards)
    orchestrator.stop()


def test_cli_main_headless_once_and_demo_flags(tmp_path: Any, capsys: Any) -> None:
    # 1. --headless --demo --once
    rc_demo = cli_main(["--headless", "--demo", "--once"])
    assert rc_demo == 0
    out_demo = capsys.readouterr().out
    assert "Voice Noah demo complete" in out_demo

    # 2. --headless --once
    rc_once = cli_main(["--headless", "--once"])
    assert rc_once == 0
    out_once = capsys.readouterr().out
    assert "Voice Noah headless check OK" in out_once

    # 3. Invalid --config file returns exit code 2 cleanly
    missing_cfg = tmp_path / "does_not_exist.yaml"
    rc_bad = cli_main(["--headless", "--config", str(missing_cfg)])
    assert rc_bad == 2


@pytest.mark.parametrize("interrupt_kind", ["barge_in", "stop"])
@pytest.mark.parametrize("blocking", [False, True])
def test_e2e_speak_text_playback_launch_race_prevents_stale_audio(
    interrupt_kind: str,
    blocking: bool,
) -> None:
    clock = _FakeClock(start=400.0)
    orchestrator, refs = _build_test_orchestrator(
        clock=clock,
        transcripts=[],
        gemini_outcomes=[],
        chunk_delay_s=0.02,
    )
    sink: _FakePlaybackSink = refs["sink"]

    play_entered = threading.Event()
    allow_play = threading.Event()
    orig_play = orchestrator.playback.play

    def _gated_play(
        audio: SpeechAudio,
        *,
        blocking: bool = False,
        on_complete: Any = None,
    ) -> None:
        play_entered.set()
        assert allow_play.wait(timeout=2.0)
        orig_play(audio, blocking=blocking, on_complete=on_complete)

    orchestrator.playback.play = _gated_play  # type: ignore[method-assign]

    errors: list[BaseException] = []

    def _speak_worker() -> None:
        try:
            orchestrator._speak_text("Testing concurrent interruption", blocking=blocking)
        except BaseException as exc:  # pragma: no cover - surfaced in assertion
            errors.append(exc)

    def _interrupt_worker() -> None:
        try:
            if interrupt_kind == "barge_in":
                orchestrator.handle_barge_in()
            else:
                orchestrator.stop()
        except BaseException as exc:  # pragma: no cover - surfaced in assertion
            errors.append(exc)

    t_speak = threading.Thread(target=_speak_worker, daemon=True)
    t_interrupt = threading.Thread(target=_interrupt_worker, daemon=True)
    try:
        t_speak.start()
        assert play_entered.wait(timeout=2.0)

        # Launch interrupt while _speak_text is at the playback launch boundary,
        # then release play() so any TOCTOU window would start stale playback.
        t_interrupt.start()
        time.sleep(0.02)
        allow_play.set()

        t_speak.join(timeout=2.0)
        t_interrupt.join(timeout=2.0)
        assert not t_speak.is_alive()
        assert not t_interrupt.is_alive()
        assert errors == []

        chunks_after_interrupt = len(sink.played_chunks)
        time.sleep(0.05)

        expected_state = (
            AssistantState.LISTENING
            if interrupt_kind == "barge_in"
            else AssistantState.IDLE
        )
        assert orchestrator.state == expected_state
        assert orchestrator.playback.is_playing is False
        assert sink.stop_calls >= 1
        assert len(sink.played_chunks) == chunks_after_interrupt
    finally:
        allow_play.set()
        orchestrator.stop()


@pytest.mark.parametrize("interrupt_kind", ["barge_in", "stop"])
def test_e2e_speak_text_superseded_during_synthesis_never_starts_playback(
    interrupt_kind: str,
) -> None:
    clock = _FakeClock(start=450.0)
    orchestrator, refs = _build_test_orchestrator(
        clock=clock,
        transcripts=[],
        gemini_outcomes=[],
        chunk_delay_s=0.02,
    )
    sink: _FakePlaybackSink = refs["sink"]
    kokoro: _FakeKokoroEngine = refs["kokoro"]

    synth_started = threading.Event()
    allow_synth = threading.Event()
    orig_synthesize = kokoro.synthesize

    def _blocking_synthesize(text: str) -> SpeechAudio:
        synth_started.set()
        assert allow_synth.wait(timeout=2.0)
        return orig_synthesize(text)

    kokoro.synthesize = _blocking_synthesize  # type: ignore[method-assign]

    errors: list[BaseException] = []

    def _speak_worker() -> None:
        try:
            orchestrator._speak_text("Should be aborted before playback", blocking=False)
        except BaseException as exc:  # pragma: no cover - surfaced in assertion
            errors.append(exc)

    t_speak = threading.Thread(target=_speak_worker, daemon=True)
    try:
        t_speak.start()
        assert synth_started.wait(timeout=2.0)

        if interrupt_kind == "barge_in":
            orchestrator.handle_barge_in()
        else:
            orchestrator.stop()

        allow_synth.set()
        t_speak.join(timeout=2.0)
        assert not t_speak.is_alive()
        assert errors == []

        expected_state = (
            AssistantState.LISTENING
            if interrupt_kind == "barge_in"
            else AssistantState.IDLE
        )
        assert orchestrator.state == expected_state
        assert orchestrator.playback.is_playing is False
        assert sink.played_chunks == []
    finally:
        allow_synth.set()
        orchestrator.stop()
