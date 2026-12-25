"""CLI and GUI entry point for Voice Noah (`python -m voice_noah.main` / `voice-noah`)."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from typing import Sequence

from voice_noah.actions.telemetry import TelemetryProvider
from voice_noah.audio.capture import SimulatedAudioSource, compute_waveform_frame
from voice_noah.config import ConfigError, VoiceNoahConfig, load_config
from voice_noah.events import (
    ActionCard,
    AssistantState,
    CardStatus,
    EventBus,
)
from voice_noah.hud.controller import HUDStateController

_logger = logging.getLogger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for Voice Noah."""
    parser = argparse.ArgumentParser(
        prog="voice-noah",
        description="Voice Noah — 100% free, local-first JARVIS/Ultron AI voice companion.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the PySide6 Dynamic Island HUD window.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML or JSON configuration file.",
    )
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Path to a .env file with GEMINI_API_KEY / VOICE_NOAH_* overrides.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single telemetry/tick or demo pass and exit cleanly.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run an offline simulated HUD/telemetry/card demonstration.",
    )
    return parser


def _run_headless_demo(config: VoiceNoahConfig) -> int:
    bus = EventBus()
    hud = HUDStateController(
        event_bus=bus,
        default_card_ttl_seconds=config.hud.action_card_ttl_seconds,
    )
    telemetry = TelemetryProvider(event_bus=bus)
    snap = telemetry.poll_once()

    sim_audio = SimulatedAudioSource(
        sample_rate=config.audio.sample_rate,
        frame_samples=config.audio.frame_samples,
    )
    sim_audio.push_sine(2, amplitude=0.45, freq_hz=440.0)
    sim_audio.start()

    for state in (
        AssistantState.LISTENING,
        AssistantState.THINKING,
        AssistantState.SPEAKING,
    ):
        old = hud.state
        bus.emit_state_changed(old, state)
        frame = sim_audio.read_frame()
        if frame is not None:
            bus.emit_waveform_updated(compute_waveform_frame(frame, source="mic"))

    t0 = time.monotonic()
    card = ActionCard(
        card_id="demo-card-1",
        title="Voice Noah Demo",
        detail="Telemetry & HUD pipeline online (zero local LLM VRAM).",
        status=CardStatus.SUCCESS,
        created_at=t0,
        ttl_seconds=config.hud.action_card_ttl_seconds,
    )
    bus.emit_card_emitted(card)
    hud.tick(t0 + config.hud.action_card_ttl_seconds + 0.1)
    bus.emit_state_changed(hud.state, AssistantState.IDLE)
    sim_audio.stop()
    telemetry.shutdown()

    print(
        f"Voice Noah demo complete: state={hud.state.value} "
        f"cpu={snap.cpu_percent:.1f}% ram={snap.ram_percent:.1f}% gpu={snap.gpu_name}"
    )
    return 0


def _run_headless(config: VoiceNoahConfig, *, once: bool) -> int:
    from voice_noah.app import build_orchestrator

    orchestrator = build_orchestrator(config)
    if once:
        snap = orchestrator.poll_telemetry()
        orchestrator.tick()
        orchestrator.telemetry.shutdown()
        print(
            f"Voice Noah headless check OK: state={orchestrator.state.value} "
            f"cpu={snap.cpu_percent:.1f}% ram={snap.ram_percent:.1f}% gpu={snap.gpu_name}"
        )
        return 0

    def _handle_sigint(_signum: int, _frame: object) -> None:
        orchestrator.stop()

    prev_handler = signal.signal(signal.SIGINT, _handle_sigint)
    try:
        orchestrator.start()
        orchestrator.run_forever()
    except KeyboardInterrupt:
        orchestrator.stop()
    finally:
        signal.signal(signal.SIGINT, prev_handler)
    return 0


def _run_gui(config: VoiceNoahConfig, *, once: bool, demo: bool) -> int:
    try:
        from PySide6 import QtCore, QtWidgets
    except ImportError:
        _logger.warning("PySide6 is not installed; falling back to headless mode.")
        if demo:
            return _run_headless_demo(config)
        return _run_headless(config, once=once)

    from voice_noah.app import build_orchestrator
    from voice_noah.hud.island_window import DynamicIslandWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    if demo:
        bus = EventBus()
        hud = HUDStateController(
            event_bus=bus,
            default_card_ttl_seconds=config.hud.action_card_ttl_seconds,
        )
        telemetry = TelemetryProvider(event_bus=bus)
        window = DynamicIslandWindow(
            hud,
            telemetry_provider=telemetry,
            hud_config=config.hud,
        )
        window.show()

        telemetry.poll_once()
        bus.emit_state_changed(AssistantState.IDLE, AssistantState.LISTENING)
        bus.emit_card_emitted(
            ActionCard(
                card_id="gui-demo-1",
                title="Voice Noah Ready",
                detail="Tactical Dynamic Island HUD active (0 MB local LLM VRAM).",
                status=CardStatus.INFO,
                created_at=time.monotonic(),
                ttl_seconds=config.hud.action_card_ttl_seconds,
            )
        )
        if once:
            QtCore.QTimer.singleShot(150, app.quit)
        exit_code = int(app.exec())
        window.close()
        telemetry.shutdown()
        return exit_code

    orchestrator = build_orchestrator(config)

    def _submit_text(prompt: str) -> None:
        threading.Thread(
            target=orchestrator.process_text,
            args=(prompt,),
            name="voice-noah-text-turn",
            daemon=True,
        ).start()

    window = DynamicIslandWindow(
        orchestrator.hud_controller,
        action_executor=orchestrator.action_executor,
        telemetry_provider=orchestrator.telemetry,
        hud_config=config.hud,
        on_text_submitted=_submit_text,
    )
    window.show()

    worker: threading.Thread | None = None
    if once:
        orchestrator.poll_telemetry()
        orchestrator.tick()
        QtCore.QTimer.singleShot(150, app.quit)
    else:
        orchestrator.start()
        worker = threading.Thread(
            target=orchestrator.run_forever,
            name="voice-noah-orchestrator",
            daemon=True,
        )
        worker.start()

    app.aboutToQuit.connect(orchestrator.stop)
    try:
        exit_code = int(app.exec())
    finally:
        window.close()
        orchestrator.stop()
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `voice-noah` CLI and Dynamic Island HUD."""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        config = load_config(config_path=args.config, env_path=args.env)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    logging.basicConfig(
        level=getattr(logging, config.log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.headless or not config.hud.enabled:
        if args.demo:
            return _run_headless_demo(config)
        return _run_headless(config, once=bool(args.once))

    return _run_gui(config, once=bool(args.once), demo=bool(args.demo))


if __name__ == "__main__":
    raise SystemExit(main())
