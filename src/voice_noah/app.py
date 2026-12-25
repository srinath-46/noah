"""Voice Noah central orchestrator wiring audio, Brain, TTS, Actions, RGB, and HUD."""

from __future__ import annotations

from collections import deque
import logging
import re
import threading
import time
from typing import Any, Callable
import uuid

import numpy as np

from voice_noah.actions.executor import ActionExecutor
from voice_noah.actions.policy import SafetyPolicy
from voice_noah.actions.telemetry import TelemetryProvider
from voice_noah.audio.capture import (
    AudioSource,
    SoundDeviceAudioSource,
    compute_waveform_frame,
    normalize_audio_frame,
)
from voice_noah.audio.stt import WhisperSTT
from voice_noah.audio.vad import BargeInVAD, VADEvent
from voice_noah.audio.wake_word import WakeWordDetector
from voice_noah.brain.gemini_client import (
    BrainError,
    BrainResponse,
    GeminiFlashBrain,
    LLMClientProtocol,
    assert_zero_local_llm_vram,
)
from voice_noah.brain.screen_capture import MSSScreenCapturer, ScreenCapturerProtocol
from voice_noah.config import VoiceNoahConfig, load_config
from voice_noah.events import (
    ActionCard,
    AssistantState,
    CardStatus,
    EventBus,
    ScreenFrame,
    TelemetrySnapshot,
    ToolCall,
    WaveformFrame,
)
from voice_noah.hud.controller import HUDStateController
from voice_noah.rgb.controller import RGBSyncController
from voice_noah.tts.base import AudioPlaybackController, SoundDevicePlaybackSink
from voice_noah.tts.router import TTSRouter

_logger = logging.getLogger(__name__)

_MAX_HISTORY_MESSAGES = 40


class VoiceNoahOrchestrator:
    """Coordinates Voice Noah's end-to-end voice, Brain, TTS, action, RGB, and HUD loop."""

    def __init__(
        self,
        *,
        config: VoiceNoahConfig | None = None,
        event_bus: EventBus | None = None,
        audio_source: AudioSource | None = None,
        wake_word_detector: WakeWordDetector | None = None,
        vad: BargeInVAD | None = None,
        stt: WhisperSTT | None = None,
        brain: LLMClientProtocol | None = None,
        tts_router: TTSRouter | None = None,
        playback: AudioPlaybackController | None = None,
        telemetry: TelemetryProvider | None = None,
        screen_capturer: ScreenCapturerProtocol | None = None,
        rgb_controller: RGBSyncController | None = None,
        action_executor: ActionExecutor | None = None,
        hud_controller: HUDStateController | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or VoiceNoahConfig()
        assert_zero_local_llm_vram(self.config)

        self.event_bus = event_bus or EventBus()
        self._clock = clock or time.monotonic

        self.audio_source: AudioSource = audio_source or SoundDeviceAudioSource(
            sample_rate=self.config.audio.sample_rate,
            frame_samples=self.config.audio.frame_samples,
            device=self.config.audio.input_device,
        )
        self.wake_word_detector = wake_word_detector or WakeWordDetector(
            self.config.wake_word,
            clock=self._clock,
        )
        self.vad = vad or BargeInVAD(
            self.config.vad,
            sample_rate=self.config.audio.sample_rate,
        )
        self.stt = stt or WhisperSTT(self.config.stt)
        self.brain: LLMClientProtocol = brain or GeminiFlashBrain(
            self.config.brain,
            event_bus=self.event_bus,
        )
        self.tts_router = tts_router or TTSRouter(self.config.tts)
        self.playback = playback or AudioPlaybackController(
            SoundDevicePlaybackSink(device=self.config.audio.output_device),
            event_bus=self.event_bus,
        )
        self.telemetry = telemetry or TelemetryProvider(event_bus=self.event_bus)
        self.screen_capturer: ScreenCapturerProtocol = (
            screen_capturer or MSSScreenCapturer()
        )
        self.rgb_controller = rgb_controller or RGBSyncController(
            config=self.config.rgb,
            event_bus=self.event_bus,
        )
        self.action_executor = action_executor or ActionExecutor(
            policy=SafetyPolicy(self.config.safety),
            telemetry=self.telemetry,
            screen_capturer=self.screen_capturer,
            rgb_controller=self.rgb_controller,
            event_bus=self.event_bus,
            vision_max_width=self.config.brain.vision_max_width,
            vision_jpeg_quality=self.config.brain.vision_jpeg_quality,
            action_card_ttl_seconds=self.config.hud.action_card_ttl_seconds,
        )
        self.hud_controller = hud_controller or HUDStateController(
            event_bus=self.event_bus,
            default_card_ttl_seconds=self.config.hud.action_card_ttl_seconds,
        )
        if getattr(self.hud_controller, "_event_bus", None) is not self.event_bus:
            self.hud_controller.attach_event_bus(self.event_bus)

        self._state_lock = threading.Lock()
        self._playback_gate_lock = threading.Lock()
        self._state = AssistantState.IDLE
        self._speaking_generation = 0
        self._history: deque[dict[str, Any]] = deque(maxlen=_MAX_HISTORY_MESSAGES)
        self._tts_cache: dict[str, Any] = {}
        self._last_telemetry_at: float | None = None
        self._stop_event = threading.Event()
        self._started = False
        self._use_stt_wake_word = (
            wake_word_detector is None
            and self.config.wake_word.enabled
            and self.config.wake_word.custom_model_path is None
            and self.config.wake_word.model_name.strip().lower() in {"hey_noah", "noah"}
        )
        self._is_unlocked = not self._use_stt_wake_word

    # ------------------------------------------------------------------
    # State & Lifecycle
    # ------------------------------------------------------------------

    @property
    def state(self) -> AssistantState:
        with self._state_lock:
            return self._state

    @property
    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def _set_state(self, new_state: AssistantState) -> bool:
        with self._state_lock:
            old_state = self._state
            if old_state == new_state:
                return False
            self._state = new_state

        self.event_bus.emit_state_changed(old_state, new_state)
        if self.rgb_controller is not None:
            self.rgb_controller.on_assistant_state_changed(new_state)
        if new_state == AssistantState.IDLE and self._use_stt_wake_word:
            self._is_unlocked = False
            self.vad.start_capturing_utterance(preserve_pre_roll=False)
        return True

    def _transition_state_if_generation(
        self,
        expected_gen: int,
        expected_state: AssistantState,
        new_state: AssistantState,
    ) -> bool:
        """Atomically transition state only if generation and current state still match."""
        with self._state_lock:
            if (
                self._speaking_generation != expected_gen
                or self._state != expected_state
                or expected_state == new_state
            ):
                return False
            self._state = new_state

        self.event_bus.emit_state_changed(expected_state, new_state)
        if self.rgb_controller is not None:
            self.rgb_controller.on_assistant_state_changed(new_state)
        if new_state == AssistantState.IDLE and self._use_stt_wake_word:
            self._is_unlocked = False
            self.vad.start_capturing_utterance(preserve_pre_roll=False)
        return True

    def _emit_idle_waveform(self) -> None:
        frame = WaveformFrame(samples=[0.0] * 32, rms=0.0, source="idle")
        self.event_bus.emit_waveform_updated(frame)
        if getattr(self.hud_controller, "_event_bus", None) is not self.event_bus:
            self.hud_controller.update_waveform(frame)

    def _emit_card(
        self,
        *,
        title: str,
        detail: str,
        status: CardStatus,
        now: float | None = None,
    ) -> ActionCard:
        current_time = self._clock() if now is None else float(now)
        card = ActionCard(
            card_id=f"card-{uuid.uuid4().hex[:10]}",
            title=title,
            detail=detail,
            status=status,
            created_at=current_time,
            ttl_seconds=(
                None
                if status == CardStatus.PENDING_CONFIRM
                else self.config.hud.action_card_ttl_seconds
            ),
        )
        self.event_bus.emit_card_emitted(card)
        return card

    def start(self, *, start_audio: bool = True, start_rgb: bool = True) -> None:
        """Start audio capture, LumenRig/OpenRGB sync loop, and initial telemetry."""
        self._stop_event.clear()
        self._started = True
        if start_rgb and self.rgb_controller is not None and self.config.rgb.enabled:
            self.rgb_controller.start()
            self.rgb_controller.on_assistant_state_changed(self.state)
        if start_audio:
            if self._use_stt_wake_word:
                self.vad.start_capturing_utterance(preserve_pre_roll=False)
            self.audio_source.start()
            self._prewarm_tts_async()
        self.poll_telemetry()

    def _prewarm_tts_async(self) -> None:
        """Warm up default TTS and pre-cache common static phrases in the background."""
        active = self.tts_router.active_engine_name
        if active == "kokoro":
            engine = self.tts_router.kokoro_engine
            if not engine.is_available():
                return
        elif active != "edge":
            return

        def _warm() -> None:
            try:
                if active == "kokoro" and hasattr(self.tts_router.kokoro_engine, "initialize"):
                    self.tts_router.kokoro_engine.initialize()
                for phrase in ("Wrong pass.", "Ready, Tobi."):
                    self._tts_cache[phrase] = self.tts_router.synthesize(phrase)
            except Exception:
                _logger.debug("Background TTS pre-warm failed", exc_info=True)

        threading.Thread(target=_warm, name="voice-noah-tts-warmup", daemon=True).start()

    def stop(self) -> None:
        """Stop loops, audio playback, audio capture, RGB sync, and telemetry."""
        self._stop_event.set()
        self._started = False
        with self._playback_gate_lock:
            with self._state_lock:
                self._speaking_generation += 1
            try:
                self.playback.stop()
            except Exception:
                _logger.debug("Playback stop failed during orchestrator shutdown", exc_info=True)
        try:
            self.audio_source.stop()
        except Exception:
            _logger.debug("AudioSource stop failed during orchestrator shutdown", exc_info=True)
        if self.rgb_controller is not None:
            try:
                self.rgb_controller.stop()
            except Exception:
                _logger.debug("RGB controller stop failed during shutdown", exc_info=True)
        try:
            self.telemetry.shutdown()
        except Exception:
            _logger.debug("Telemetry shutdown failed", exc_info=True)
        self._set_state(AssistantState.IDLE)
        self._emit_idle_waveform()

    def poll_telemetry(self, *, now: float | None = None) -> TelemetrySnapshot:
        """Collect system telemetry and ensure HUD receives the update."""
        current_time = self._clock() if now is None else float(now)
        snap = self.telemetry.poll_once()
        if getattr(self.telemetry, "_event_bus", None) is not self.event_bus:
            self.event_bus.emit_telemetry_updated(snap)
        self._last_telemetry_at = current_time
        return snap

    def tick(self, now: float | None = None) -> None:
        """Drive deterministic HUD card expiry, confirmation timeouts, and telemetry."""
        current_time = self._clock() if now is None else float(now)
        self.hud_controller.tick(current_time)
        self.action_executor.tick(current_time)
        if (
            self._last_telemetry_at is None
            or (current_time - self._last_telemetry_at)
            >= self.config.hud.telemetry_poll_seconds
        ):
            self.poll_telemetry(now=current_time)

    # ------------------------------------------------------------------
    # Audio, Barge-In, Brain & Speech Pipeline
    # ------------------------------------------------------------------

    def handle_barge_in(self, trigger_frame: np.ndarray | None = None) -> None:
        """Atomically halt TTS playback and switch back to LISTENING with pre-roll."""
        if self._use_stt_wake_word and not self._is_unlocked:
            with self._playback_gate_lock:
                with self._state_lock:
                    self._speaking_generation += 1
                    old_state = self._state
                    self._state = AssistantState.IDLE
                self.playback.stop()
            self.vad.start_capturing_utterance(preserve_pre_roll=False)
            if old_state != AssistantState.IDLE:
                self.event_bus.emit_state_changed(old_state, AssistantState.IDLE)
                if self.rgb_controller is not None:
                    self.rgb_controller.on_assistant_state_changed(AssistantState.IDLE)
            self._emit_idle_waveform()
            return

        with self._playback_gate_lock:
            with self._state_lock:
                self._speaking_generation += 1
                old_state = self._state
                self._state = AssistantState.LISTENING
            self.playback.stop()
        self.event_bus.emit_barge_in_triggered()
        self.vad.start_capturing_utterance(preserve_pre_roll=True)
        if old_state != AssistantState.LISTENING:
            self.event_bus.emit_state_changed(old_state, AssistantState.LISTENING)
            if self.rgb_controller is not None:
                self.rgb_controller.on_assistant_state_changed(AssistantState.LISTENING)
        if trigger_frame is not None:
            self.event_bus.emit_waveform_updated(
                compute_waveform_frame(trigger_frame, source="mic")
            )

    def _post_speech_state(self) -> AssistantState:
        """Return LISTENING in continuous mode, or IDLE when returning to standby."""
        if self.config.wake_word.continuous_listening:
            return AssistantState.LISTENING
        return AssistantState.IDLE

    def _finish_speaking_transition(self, gen: int, *, force_idle: bool = False) -> None:
        target = AssistantState.IDLE if force_idle else self._post_speech_state()
        if self._transition_state_if_generation(gen, AssistantState.SPEAKING, target):
            if target == AssistantState.LISTENING:
                self.vad.start_capturing_utterance(preserve_pre_roll=False)
            else:
                self._emit_idle_waveform()

    def _speak_text(
        self,
        text: str,
        *,
        blocking: bool = False,
        now: float | None = None,
        force_idle: bool = False,
    ) -> None:
        if self._stop_event.is_set():
            return

        spoken = text.strip()
        if not spoken:
            self._set_state(AssistantState.IDLE)
            self._emit_idle_waveform()
            return

        self.vad.start_monitoring_barge_in()

        with self._state_lock:
            if self._stop_event.is_set():
                return
            self._speaking_generation += 1
            gen = self._speaking_generation
            old_state = self._state
            self._state = AssistantState.SPEAKING

        if old_state != AssistantState.SPEAKING:
            self.event_bus.emit_state_changed(old_state, AssistantState.SPEAKING)
            if self.rgb_controller is not None:
                self.rgb_controller.on_assistant_state_changed(AssistantState.SPEAKING)

        try:
            speech_audio = self._tts_cache.get(spoken)
            if speech_audio is None:
                speech_audio = self.tts_router.synthesize(spoken)
        except Exception as exc:
            _logger.exception("TTS synthesis failed: %s", exc)
            self._emit_card(
                title="TTS Error",
                detail=str(exc),
                status=CardStatus.ERROR,
                now=now,
            )
            self._finish_speaking_transition(gen, force_idle=force_idle)
            return

        if speech_audio.samples.size == 0:
            self._finish_speaking_transition(gen, force_idle=force_idle)
            return

        done_event = threading.Event() if blocking else None

        def _on_complete(interrupted: bool) -> None:
            try:
                if interrupted:
                    return
                self._finish_speaking_transition(gen, force_idle=force_idle)
            finally:
                if done_event is not None:
                    done_event.set()

        # Serialize playback launch against stop()/handle_barge_in() so stale audio
        # cannot begin playing after the generation/state check succeeds. Keep
        # blocking wait() outside _playback_gate_lock and _state_lock to avoid
        # deadlocking with _on_complete() or barge-in/stop().
        with self._playback_gate_lock:
            with self._state_lock:
                if (
                    self._speaking_generation != gen
                    or self._state != AssistantState.SPEAKING
                    or self._stop_event.is_set()
                ):
                    return
            self.playback.play(speech_audio, blocking=False, on_complete=_on_complete)

        if blocking:
            self.playback.wait()
            if done_event is not None:
                done_event.wait(timeout=1.0)

    def process_text(
        self,
        text: str,
        *,
        image: ScreenFrame | None = None,
        now: float | None = None,
        speak_async: bool = True,
    ) -> BrainResponse | None:
        """Process a transcribed or typed user utterance through safety/Brain/TTS."""
        if self._stop_event.is_set():
            return None

        current_time = self._clock() if now is None else float(now)
        cleaned = text.strip()
        if not cleaned:
            self._set_state(AssistantState.IDLE)
            self._emit_idle_waveform()
            return None

        if cleaned.lower().strip(".!?") in {"go to sleep", "lock", "stop listening", "sleep"}:
            self._is_unlocked = False
            self._set_state(AssistantState.IDLE)
            self._emit_idle_waveform()
            return BrainResponse(text="Locked.")

        if self._use_stt_wake_word and not self._is_unlocked:
            matched, remainder = self._extract_wake_command(cleaned)
            if not matched:
                self._reject_wrong_password(now=current_time, speak_async=speak_async)
                return BrainResponse(text="Wrong pass.")
            self._is_unlocked = True
            if not remainder:
                self.vad.start_capturing_utterance(preserve_pre_roll=False)
                self._set_state(AssistantState.LISTENING)
                self._speak_text(
                    "Ready, Tobi.",
                    blocking=not speak_async,
                    now=current_time,
                )
                return BrainResponse(text="Ready, Tobi.")
            cleaned = remainder

        # Pending confirmation voice fast-path before querying Gemini
        if self.action_executor.has_pending_confirmation():
            decision = SafetyPolicy.parse_confirmation_utterance(cleaned)
            pending = self.action_executor.active_confirmation()
            if pending is not None:
                if decision == "approve":
                    res = self.action_executor.resolve_confirmation(
                        pending.token, True, now=current_time
                    )
                    if res is not None and res.status == "executed":
                        msg = f"Confirmed and completed: {pending.description}."
                    elif res is not None and res.status == "rejected":
                        msg = "That confirmation expired before it could be executed."
                    else:
                        err_detail = (res.output.get("error") if res else None) or "Action failed."
                        msg = f"Action failed: {err_detail}"
                    self._speak_text(msg, blocking=not speak_async, now=current_time)
                    return BrainResponse(
                        text=msg,
                        tool_calls=[pending.tool_call],
                        tool_results=[res] if res is not None else [],
                    )

                if decision == "reject":
                    res = self.action_executor.resolve_confirmation(
                        pending.token, False, now=current_time
                    )
                    msg = f"Cancelled: {pending.description}."
                    self._speak_text(msg, blocking=not speak_async, now=current_time)
                    return BrainResponse(
                        text=msg,
                        tool_calls=[pending.tool_call],
                        tool_results=[res] if res is not None else [],
                    )

                # "unknown": keep pending confirmation intact and re-prompt concisely
                reprompt = (
                    f"Confirmation still pending to {pending.description}. "
                    "Please say yes to confirm or no to cancel."
                )
                self._speak_text(reprompt, blocking=not speak_async, now=current_time)
                return BrainResponse(
                    text=reprompt,
                    pending_confirmation_token=pending.token,
                    prompt_message=reprompt,
                )

        if self._use_stt_wake_word:
            fast_resp = self._try_local_fast_path(
                cleaned, now=current_time, speak_async=speak_async
            )
            if fast_resp is not None:
                return fast_resp

        self._set_state(AssistantState.THINKING)

        def _exec_tool(tool_call: ToolCall) -> Any:
            return self.action_executor.execute(tool_call, now=current_time)

        try:
            response = self.brain.generate(
                prompt=cleaned,
                image=image,
                history=list(self._history),
                tool_executor=_exec_tool,
            )
        except BrainError as err:
            if getattr(self.brain, "event_bus", None) is not self.event_bus:
                self._emit_card(
                    title="Brain Error",
                    detail=err.user_message,
                    status=CardStatus.ERROR,
                    now=current_time,
                )
            self._set_state(AssistantState.IDLE)
            self._emit_idle_waveform()
            return BrainResponse(text=err.user_message, error=err)
        except Exception as exc:
            err = BrainError(
                f"Unexpected Brain failure: {exc}",
                code="unexpected_error",
                user_message="I encountered an unexpected error processing that request.",
            )
            self._emit_card(
                title="Brain Error",
                detail=err.user_message,
                status=CardStatus.ERROR,
                now=current_time,
            )
            self._set_state(AssistantState.IDLE)
            self._emit_idle_waveform()
            return BrainResponse(text=err.user_message, error=err)

        if response.error is not None:
            if getattr(self.brain, "event_bus", None) is not self.event_bus:
                self._emit_card(
                    title="Brain Unavailable",
                    detail=response.error.user_message,
                    status=CardStatus.ERROR,
                    now=current_time,
                )
            self._set_state(AssistantState.IDLE)
            self._emit_idle_waveform()
            return response

        if self._stop_event.is_set():
            self._set_state(AssistantState.IDLE)
            self._emit_idle_waveform()
            return response

        spoken = (response.prompt_message or response.text or "").strip()
        self._history.append({"role": "user", "text": cleaned})
        if spoken:
            self._history.append({"role": "model", "text": spoken})
            self._speak_text(spoken, blocking=not speak_async, now=current_time)
        else:
            self._set_state(AssistantState.IDLE)
            self._emit_idle_waveform()

        return response

    def process_utterance(
        self,
        audio: np.ndarray,
        *,
        now: float | None = None,
        speak_async: bool = True,
    ) -> BrainResponse | None:
        """Transcribe a captured utterance via `WhisperSTT` and process it."""
        current_time = self._clock() if now is None else float(now)
        try:
            transcript = self.stt.transcribe(audio)
        except Exception as exc:
            _logger.exception("STT transcription failed: %s", exc)
            self._emit_card(
                title="STT Error",
                detail=str(exc) or "Speech transcription failed.",
                status=CardStatus.ERROR,
                now=current_time,
            )
            self._set_state(AssistantState.IDLE)
            self._emit_idle_waveform()
            return None

        text = transcript.text.strip()
        if not text:
            self._set_state(AssistantState.IDLE)
            self._emit_idle_waveform()
            return None
        return self.process_text(text, now=current_time, speak_async=speak_async)

    def _extract_wake_command(self, transcript: str) -> tuple[bool, str]:
        """Return `(True, remainder)` if transcript contains the configured Noah wake phrase."""
        cleaned = transcript.strip()
        if not cleaned:
            return False, ""
        pattern = r"\bhey[\s,]+noah?\b[\s,.:!?-]*"
        if self.config.wake_word.model_name.strip().lower() == "noah":
            pattern = r"\b(?:hey[\s,]+)?noah?\b[\s,.:!?-]*"
        match = re.search(pattern, cleaned, flags=re.IGNORECASE)
        if match is None:
            return False, ""
        remainder = cleaned[match.end() :].strip()
        return True, remainder

    def _try_local_fast_path(
        self,
        cleaned: str,
        *,
        now: float,
        speak_async: bool,
    ) -> BrainResponse | None:
        """Execute simple unambiguous local commands immediately without Gemini RTT."""
        low = re.sub(r"[.!?]+$", "", cleaned.strip().lower()).strip()
        if not low:
            return None

        # 1. Instant app launch: "open brave", "launch notepad", etc. (single app only)
        launch_match = re.match(r"^(?:open|launch|start)\s+([a-z0-9 ._+-]{1,40})$", low)
        if launch_match and " and " not in low and "http" not in low:
            app_name = launch_match.group(1).strip()
            tc = ToolCall(
                call_id=f"fast-{int(now * 1000)}",
                name="launch_app",
                arguments={"app_name": app_name},
            )
            res = self.action_executor.execute(tc, now=now)
            msg = (
                f"Opening {app_name}."
                if res.status == "executed"
                else f"Couldn't open {app_name}."
            )
            self._speak_text(msg, blocking=not speak_async, now=now)
            return BrainResponse(text=msg, tool_calls=[tc], tool_results=[res])

        # 2. Instant volume / media controls
        vol_map: dict[str, tuple[str, dict[str, Any], str]] = {
            "mute": ("control_volume", {"action": "mute"}, "Muted."),
            "unmute": ("control_volume", {"action": "unmute"}, "Unmuted."),
            "volume up": ("control_volume", {"action": "up"}, "Volume up."),
            "volume down": ("control_volume", {"action": "down"}, "Volume down."),
            "pause": ("control_media", {"command": "play_pause"}, "Paused."),
            "play": ("control_media", {"command": "play_pause"}, "Playing."),
            "next": ("control_media", {"command": "next"}, "Next track."),
            "next song": ("control_media", {"command": "next"}, "Next track."),
            "previous": ("control_media", {"command": "previous"}, "Previous track."),
            "previous song": ("control_media", {"command": "previous"}, "Previous track."),
        }
        if low in vol_map:
            tool_name, args, spoken = vol_map[low]
            tc = ToolCall(
                call_id=f"fast-{int(now * 1000)}",
                name=tool_name,
                arguments=args,
            )
            res = self.action_executor.execute(tc, now=now)
            self._speak_text(spoken, blocking=not speak_async, now=now)
            return BrainResponse(text=spoken, tool_calls=[tc], tool_results=[res])

        # 3. Instant system telemetry
        if low in {
            "cpu",
            "ram",
            "gpu",
            "gpu temp",
            "system status",
            "telemetry",
            "what is my cpu usage",
            "what is my gpu temp",
        }:
            tc = ToolCall(
                call_id=f"fast-{int(now * 1000)}",
                name="get_system_telemetry",
                arguments={},
            )
            res = self.action_executor.execute(tc, now=now)
            out = res.output if isinstance(res.output, dict) else {}
            cpu = out.get("cpu_percent")
            ram = out.get("ram_percent")
            gpu = out.get("gpu_util_percent")
            temp = out.get("gpu_temp_c")
            parts = []
            if cpu is not None:
                parts.append(f"CPU {float(cpu):.0f}%")
            if ram is not None:
                parts.append(f"RAM {float(ram):.0f}%")
            if gpu is not None and temp is not None:
                parts.append(f"GPU {float(gpu):.0f}% at {float(temp):.0f}°C")
            msg = ", ".join(parts) + "." if parts else "Telemetry updated."
            self._speak_text(msg, blocking=not speak_async, now=now)
            return BrainResponse(text=msg, tool_calls=[tc], tool_results=[res])

        return None

    def _reject_wrong_password(
        self,
        *,
        now: float | None = None,
        speak_async: bool = True,
    ) -> None:
        """Emit an access-denied card, speak 'Wrong pass', and stay locked in IDLE."""
        self._emit_card(
            title="Access Denied",
            detail="Wrong pass. Say 'Hey Noah' to unlock.",
            status=CardStatus.ERROR,
            now=now,
        )
        self._speak_text(
            "Wrong pass.",
            blocking=not speak_async,
            now=now,
            force_idle=True,
        )

    def step_audio_frame(
        self,
        frame: np.ndarray | None = None,
        *,
        now: float | None = None,
        speak_async: bool = True,
    ) -> AssistantState:
        """Advance the orchestrator by one audio frame (or poll `audio_source`)."""
        current_time = self._clock() if now is None else float(now)
        self.hud_controller.tick(current_time)
        self.action_executor.tick(current_time)

        if frame is None:
            frame = self.audio_source.read_frame()
        if frame is None:
            return self.state

        frame_arr = normalize_audio_frame(
            frame, frame_samples=self.config.audio.frame_samples
        )
        current_state = self.state

        if current_state == AssistantState.IDLE:
            self.event_bus.emit_waveform_updated(
                compute_waveform_frame(frame_arr, source="idle")
            )
            if self.config.wake_word.enabled:
                if self._use_stt_wake_word:
                    vad_res = self.vad.process_frame(frame_arr)
                    if vad_res.event == VADEvent.NO_SPEECH_TIMEOUT:
                        self.vad.start_capturing_utterance(preserve_pre_roll=False)
                    elif vad_res.event == VADEvent.UTTERANCE_COMPLETE:
                        audio_buf = (
                            vad_res.audio
                            if vad_res.audio is not None
                            else np.empty(0, dtype=np.float32)
                        )
                        try:
                            stt_res = self.stt.transcribe(audio_buf)
                            transcript = stt_res.text
                        except Exception:
                            _logger.debug("Keyword wake STT failed", exc_info=True)
                            transcript = ""
                        matched, remainder = self._extract_wake_command(transcript)
                        if matched:
                            self._is_unlocked = True
                            if remainder:
                                self.process_text(
                                    remainder,
                                    now=current_time,
                                    speak_async=speak_async,
                                )
                            else:
                                self.vad.start_capturing_utterance(preserve_pre_roll=False)
                                self._set_state(AssistantState.LISTENING)
                        else:
                            if transcript.strip():
                                self._reject_wrong_password(
                                    now=current_time, speak_async=speak_async
                                )
                            else:
                                self.vad.start_capturing_utterance(preserve_pre_roll=False)
                else:
                    detection = self.wake_word_detector.process_frame(
                        frame_arr, now=current_time
                    )
                    if detection.detected:
                        self.vad.start_capturing_utterance(preserve_pre_roll=False)
                        self._set_state(AssistantState.LISTENING)
        elif current_state == AssistantState.LISTENING:
            self.event_bus.emit_waveform_updated(
                compute_waveform_frame(frame_arr, source="mic")
            )
            vad_res = self.vad.process_frame(frame_arr)
            if vad_res.event == VADEvent.NO_SPEECH_TIMEOUT:
                self._set_state(AssistantState.IDLE)
                self._emit_idle_waveform()
            elif vad_res.event == VADEvent.UTTERANCE_COMPLETE:
                audio_buf = (
                    vad_res.audio
                    if vad_res.audio is not None
                    else np.empty(0, dtype=np.float32)
                )
                self.process_utterance(
                    audio_buf, now=current_time, speak_async=speak_async
                )
        elif current_state == AssistantState.SPEAKING:
            vad_res = self.vad.process_frame(frame_arr)
            if vad_res.event == VADEvent.BARGE_IN:
                self.handle_barge_in(frame_arr)
        elif current_state == AssistantState.THINKING:
            pass

        return self.state

    def _extract_wake_command(self, transcript: str) -> tuple[bool, str]:
        """Return `(True, remainder)` if transcript contains the configured Noah wake phrase."""
        cleaned = transcript.strip()
        if not cleaned:
            return False, ""
        pattern = r"\bhey[\s,]+noah?\b[\s,.:!?-]*"
        if self.config.wake_word.model_name.strip().lower() == "noah":
            pattern = r"\b(?:hey[\s,]+)?noah?\b[\s,.:!?-]*"
        match = re.search(pattern, cleaned, flags=re.IGNORECASE)
        if match is None:
            return False, ""
        remainder = cleaned[match.end() :].strip()
        return True, remainder

    def _try_local_fast_path(
        self,
        cleaned: str,
        *,
        now: float,
        speak_async: bool,
    ) -> BrainResponse | None:
        """Execute simple unambiguous local commands immediately without Gemini RTT."""
        low = re.sub(r"[.!?]+$", "", cleaned.strip().lower()).strip()
        if not low:
            return None

        # 1. Instant app launch: "open brave", "launch notepad", etc. (single app only)
        launch_match = re.match(r"^(?:open|launch|start)\s+([a-z0-9 ._+-]{1,40})$", low)
        if launch_match and " and " not in low and "http" not in low:
            app_name = launch_match.group(1).strip()
            tc = ToolCall(
                call_id=f"fast-{int(now * 1000)}",
                name="launch_app",
                arguments={"app_name": app_name},
            )
            res = self.action_executor.execute(tc, now=now)
            msg = (
                f"Opening {app_name}."
                if res.status == "executed"
                else f"Couldn't open {app_name}."
            )
            self._speak_text(msg, blocking=not speak_async, now=now)
            return BrainResponse(text=msg, tool_calls=[tc], tool_results=[res])

        # 2. Instant volume / media controls
        vol_map: dict[str, tuple[str, dict[str, Any], str]] = {
            "mute": ("control_volume", {"action": "mute"}, "Muted."),
            "unmute": ("control_volume", {"action": "unmute"}, "Unmuted."),
            "volume up": ("control_volume", {"action": "up"}, "Volume up."),
            "volume down": ("control_volume", {"action": "down"}, "Volume down."),
            "pause": ("control_media", {"command": "play_pause"}, "Paused."),
            "play": ("control_media", {"command": "play_pause"}, "Playing."),
            "next": ("control_media", {"command": "next"}, "Next track."),
            "next song": ("control_media", {"command": "next"}, "Next track."),
            "previous": ("control_media", {"command": "previous"}, "Previous track."),
            "previous song": ("control_media", {"command": "previous"}, "Previous track."),
        }
        if low in vol_map:
            tool_name, args, spoken = vol_map[low]
            tc = ToolCall(
                call_id=f"fast-{int(now * 1000)}",
                name=tool_name,
                arguments=args,
            )
            res = self.action_executor.execute(tc, now=now)
            self._speak_text(spoken, blocking=not speak_async, now=now)
            return BrainResponse(text=spoken, tool_calls=[tc], tool_results=[res])

        # 3. Instant system telemetry
        if low in {
            "cpu",
            "ram",
            "gpu",
            "gpu temp",
            "system status",
            "telemetry",
            "what is my cpu usage",
            "what is my gpu temp",
        }:
            tc = ToolCall(
                call_id=f"fast-{int(now * 1000)}",
                name="get_system_telemetry",
                arguments={},
            )
            res = self.action_executor.execute(tc, now=now)
            out = res.output if isinstance(res.output, dict) else {}
            cpu = out.get("cpu_percent")
            ram = out.get("ram_percent")
            gpu = out.get("gpu_util_percent")
            temp = out.get("gpu_temp_c")
            parts = []
            if cpu is not None:
                parts.append(f"CPU {float(cpu):.0f}%")
            if ram is not None:
                parts.append(f"RAM {float(ram):.0f}%")
            if gpu is not None and temp is not None:
                parts.append(f"GPU {float(gpu):.0f}% at {float(temp):.0f}°C")
            msg = ", ".join(parts) + "." if parts else "Telemetry updated."
            self._speak_text(msg, blocking=not speak_async, now=now)
            return BrainResponse(text=msg, tool_calls=[tc], tool_results=[res])

        return None

    def _reject_wrong_password(
        self,
        *,
        now: float | None = None,
        speak_async: bool = True,
    ) -> None:
        """Emit an access-denied card, speak 'Wrong pass', and stay locked in IDLE."""
        self._emit_card(
            title="Access Denied",
            detail="Wrong pass. Say 'Hey Noah' to unlock.",
            status=CardStatus.ERROR,
            now=now,
        )
        self._speak_text(
            "Wrong pass.",
            blocking=not speak_async,
            now=now,
            force_idle=True,
        )

    def run_forever(
        self,
        *,
        max_steps: int | None = None,
        idle_sleep_seconds: float = 0.005,
        speak_async: bool = True,
    ) -> None:
        """Run the main orchestration loop until `stop()` is called or `max_steps` reached."""
        if not self._started:
            self.start()

        steps = 0
        try:
            while not self._stop_event.is_set():
                if max_steps is not None and steps >= max_steps:
                    break
                now = self._clock()
                self.tick(now=now)
                frame = self.audio_source.read_frame()
                if frame is not None:
                    self.step_audio_frame(frame, now=now, speak_async=speak_async)
                elif idle_sleep_seconds > 0.0:
                    self._stop_event.wait(idle_sleep_seconds)
                steps += 1
        finally:
            if max_steps is None:
                self.stop()


def build_orchestrator(
    config: VoiceNoahConfig | None = None,
    **overrides: Any,
) -> VoiceNoahOrchestrator:
    """Factory constructing a `VoiceNoahOrchestrator` from config and optional overrides."""
    resolved = config or load_config()
    return VoiceNoahOrchestrator(config=resolved, **overrides)


__all__ = [
    "VoiceNoahOrchestrator",
    "build_orchestrator",
]
