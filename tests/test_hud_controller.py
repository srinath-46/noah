"""Unit & offscreen GUI tests for M5 Tactical Dynamic Island HUD (AC1)."""

from __future__ import annotations

import importlib
import os
import sys
import threading
import time
from typing import Any

import pytest

from voice_noah.actions.executor import ActionExecutor
from voice_noah.actions.policy import SafetyPolicy
from voice_noah.events import (
    ActionCard,
    ActionCategory,
    AssistantState,
    CardStatus,
    EventBus,
    PendingConfirmation,
    TelemetrySnapshot,
    ToolCall,
    WaveformFrame,
)
from voice_noah.hud import HUDSnapshot, HUDStateController


def test_hud_package_import_does_not_require_or_load_pyside6() -> None:
    sys.modules.pop("PySide6", None)
    import voice_noah.hud as hud_pkg

    importlib.reload(hud_pkg)
    assert "PySide6" not in sys.modules
    from voice_noah.hud.controller import HUDStateController as ReloadedController

    assert hud_pkg.HUDStateController is ReloadedController


def test_hud_state_transitions_via_direct_and_event_bus() -> None:
    # Arrange
    bus = EventBus()
    hud = HUDStateController(event_bus=bus)
    events: list[tuple[str, Any]] = []
    hud.add_listener(lambda name, payload: events.append((name, payload)))

    assert hud.state == AssistantState.IDLE

    # Act
    bus.emit_state_changed(AssistantState.IDLE, AssistantState.LISTENING)
    bus.emit_state_changed(AssistantState.LISTENING, AssistantState.THINKING)
    bus.emit_state_changed(AssistantState.THINKING, AssistantState.SPEAKING)
    # Duplicate state is a no-op
    assert hud.set_state(AssistantState.SPEAKING) is False
    bus.emit_state_changed(AssistantState.SPEAKING, AssistantState.IDLE)

    # Assert
    assert hud.state == AssistantState.IDLE
    state_events = [payload for name, payload in events if name == "state_changed"]
    assert state_events == [
        (AssistantState.IDLE, AssistantState.LISTENING),
        (AssistantState.LISTENING, AssistantState.THINKING),
        (AssistantState.THINKING, AssistantState.SPEAKING),
        (AssistantState.SPEAKING, AssistantState.IDLE),
    ]


def test_hud_waveform_clamping_and_length_normalization() -> None:
    # Arrange
    bus = EventBus()
    hud = HUDStateController(event_bus=bus, num_waveform_bars=32)

    # Act: short list with out-of-range and NaN values
    raw = WaveformFrame(
        samples=[-0.5, 0.25, 2.5, float("nan"), float("inf")],
        rms=1.8,
        source="mic",
    )
    bus.emit_waveform_updated(raw)

    # Assert
    wf = hud.waveform
    assert wf.source == "mic"
    assert len(wf.samples) == 32
    assert wf.samples[0] == 0.0
    assert wf.samples[1] == pytest.approx(0.25)
    assert wf.samples[2] == 1.0
    assert wf.samples[3] == 0.0
    assert wf.samples[4] == 0.0
    assert all(0.0 <= s <= 1.0 for s in wf.samples)
    assert wf.rms == 1.0

    # Oversized list truncates to 32 bars
    oversized = WaveformFrame(samples=[0.4] * 48, rms=0.4, source="tts")
    hud.update_waveform(oversized)
    assert len(hud.waveform.samples) == 32
    assert hud.waveform.source == "tts"

    # Reset restores idle zeroed baseline
    hud.reset_waveform()
    assert hud.waveform.source == "idle"
    assert hud.waveform.rms == 0.0
    assert hud.waveform.samples == [0.0] * 32


def test_hud_telemetry_readout_propagation() -> None:
    # Arrange
    bus = EventBus()
    hud = HUDStateController(event_bus=bus)
    seen: list[TelemetrySnapshot] = []
    hud.add_listener(
        lambda name, payload: seen.append(payload) if name == "telemetry_updated" else None
    )

    snap = TelemetrySnapshot(
        cpu_percent=23.5,
        ram_percent=46.2,
        ram_used_gb=14.8,
        ram_total_gb=32.0,
        gpu_name="NVIDIA GeForce RTX 3060 Ti",
        gpu_util_percent=38.0,
        vram_used_mb=1024.0,
        vram_total_mb=8192.0,
        gpu_temp_c=52.0,
        timestamp=1234.5,
    )

    # Act
    bus.emit_telemetry_updated(snap)

    # Assert
    assert hud.telemetry == snap
    assert seen == [snap]
    view = hud.snapshot()
    assert isinstance(view, HUDSnapshot)
    assert view.telemetry == snap


def test_hud_action_card_three_second_ttl_and_pinned_pending_confirm() -> None:
    # Arrange
    bus = EventBus()
    hud = HUDStateController(event_bus=bus, default_card_ttl_seconds=3.0)
    bus_dismissed: list[str] = []
    listener_events: list[tuple[str, Any]] = []
    bus.subscribe("card_dismissed", bus_dismissed.append)
    hud.add_listener(lambda name, payload: listener_events.append((name, payload)))

    transient = ActionCard(
        card_id="card-transient",
        title="Volume Up",
        detail="Master volume increased",
        status=CardStatus.SUCCESS,
        created_at=0.0,
        ttl_seconds=3.0,
    )
    pinned = ActionCard(
        card_id="card-confirm",
        title="Confirm Action",
        detail="Close application 'notepad.exe'",
        status=CardStatus.PENDING_CONFIRM,
        created_at=0.0,
        ttl_seconds=None,
        confirmation_token="tok-abc",
    )

    # Act & Assert: t=0.0 emitted
    bus.emit_card_emitted(transient)
    bus.emit_card_emitted(pinned)
    assert [c.card_id for c in hud.cards] == ["card-transient", "card-confirm"]

    # t=2.9 -> transient still active
    assert hud.tick(2.9) == []
    assert [c.card_id for c in hud.cards] == ["card-transient", "card-confirm"]

    # t=3.0 -> transient expires; pinned PENDING_CONFIRM remains
    expired = hud.tick(3.0)
    assert expired == ["card-transient"]
    assert [c.card_id for c in hud.cards] == ["card-confirm"]
    assert bus_dismissed == ["card-transient"]
    assert ("card_dismissed", "card-transient") in listener_events

    # Even far into the future, PENDING_CONFIRM never expires via HUD tick
    assert hud.tick(500.0) == []
    assert [c.card_id for c in hud.cards] == ["card-confirm"]

    # Resolving confirmation + dismissing removes pinned card cleanly
    bus.emit_confirmation_resolved("tok-abc", True)
    bus.emit_card_dismissed("card-confirm")
    assert hud.cards == []
    assert hud.pending_confirmation is None


def test_hud_pending_confirm_card_not_evicted_by_max_cards() -> None:
    # Arrange
    hud = HUDStateController(max_cards=2)
    pinned = ActionCard(
        card_id="pinned",
        title="Confirm",
        detail="Run shell",
        status=CardStatus.PENDING_CONFIRM,
        created_at=0.0,
        confirmation_token="tok-1",
    )
    hud.add_card(pinned)

    # Act: emit 3 transient cards exceeding max_cards=2
    for idx in range(3):
        hud.add_card(
            ActionCard(
                card_id=f"info-{idx}",
                title="Info",
                detail=f"Msg {idx}",
                status=CardStatus.INFO,
                created_at=float(idx),
                ttl_seconds=3.0,
            )
        )

    # Assert: pinned card survived eviction
    ids = [c.card_id for c in hud.cards]
    assert "pinned" in ids
    assert len(ids) == 2


def test_hud_listener_invoked_outside_lock_and_thread_safe() -> None:
    # Arrange
    hud = HUDStateController()
    snapshots_inside_callback: list[HUDSnapshot] = []

    def _reentrant_listener(_event_name: str, _payload: Any) -> None:
        # Calling snapshot() inside listener would deadlock if _lock were held
        snapshots_inside_callback.append(hud.snapshot())

    hud.add_listener(_reentrant_listener)

    def _worker(worker_id: int) -> None:
        for step in range(20):
            hud.update_waveform(
                WaveformFrame(samples=[0.1 * (worker_id + 1)] * 32, rms=0.3, source="mic")
            )
            hud.add_card(
                ActionCard(
                    card_id=f"w{worker_id}-{step}",
                    title="Update",
                    detail="ok",
                    status=CardStatus.INFO,
                    created_at=float(step),
                )
            )

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert len(snapshots_inside_callback) > 0


def test_pyside6_offscreen_signal_bridge_qtimer_and_confirm_buttons() -> None:
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6 import QtWidgets
    from voice_noah.hud.island_window import DynamicIslandWindow

    class _FakeController:
        def __init__(self) -> None:
            self.closed: list[str] = []

        def launch_app(self, app_name: str, args: Any = None) -> dict[str, Any]:
            return {"launched": app_name}

        def control_media(self, command: str) -> dict[str, Any]:
            return {"command": command}

        def control_volume(self, action: str, level: int | None = None) -> dict[str, Any]:
            return {"action": action, "level": level}

        def close_app(self, app_name: str) -> dict[str, Any]:
            self.closed.append(app_name)
            return {"target": app_name, "count": 1}

        def modify_file(self, path: str, operation: str, content: str | None = None) -> dict[str, Any]:
            return {}

        def run_shell(self, command: str, cwd: str | None = None, timeout_seconds: float | None = None) -> dict[str, Any]:
            return {}

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    bus = EventBus()
    hud = HUDStateController(event_bus=bus, default_card_ttl_seconds=3.0)
    fake_ctrl = _FakeController()
    executor = ActionExecutor(policy=SafetyPolicy(), controller=fake_ctrl, event_bus=bus)

    window = DynamicIslandWindow(
        hud,
        action_executor=executor,
        telemetry_provider=None,
    )
    assert window._tick_timer.isActive()

    # Background thread updates state and emits a gated close_app confirmation
    def _bg_emit() -> None:
        bus.emit_state_changed(AssistantState.IDLE, AssistantState.LISTENING)
        bus.emit_waveform_updated(WaveformFrame(samples=[0.7] * 32, rms=0.7, source="mic"))
        executor.execute(
            ToolCall(call_id="c1", name="close_app", arguments={"app_name": "notepad.exe"})
        )

    bg = threading.Thread(target=_bg_emit)
    bg.start()
    bg.join(timeout=2.0)

    # Flush queued Qt signals
    deadline = time.monotonic() + 1.0
    approve_btns: list[QtWidgets.QPushButton] = []
    while time.monotonic() < deadline:
        app.processEvents()
        buttons = window.findChildren(QtWidgets.QPushButton)
        approve_btns = [b for b in buttons if b.text() == "Approve"]
        if window._state_label.text() == "LISTENING" and len(approve_btns) == 1:
            break
        time.sleep(0.01)

    assert window._state_label.text() == "LISTENING"
    assert len(approve_btns) == 1

    approve_btns[0].click()
    for _ in range(10):
        app.processEvents()

    assert fake_ctrl.closed == ["notepad.exe"]
    assert executor.has_pending_confirmation() is False
    window.close()
