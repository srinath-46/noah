"""PySide6 Tactical Dynamic Island HUD window and thread-safe signal bridge."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

from voice_noah.config import HUDConfig
from voice_noah.events import (
    ActionCard,
    AssistantState,
    CardStatus,
    PendingConfirmation,
    TelemetrySnapshot,
    WaveformFrame,
)
from voice_noah.hud.controller import HUDStateController

if TYPE_CHECKING:
    from voice_noah.actions.executor import ActionExecutor
    from voice_noah.actions.telemetry import TelemetryProvider

_logger = logging.getLogger(__name__)

try:
    from PySide6 import QtCore, QtGui, QtWidgets

    PYSIDE6_AVAILABLE = True
except ImportError:  # pragma: no cover - headless fallback when PySide6 not installed
    QtCore = None  # type: ignore[assignment]
    QtGui = None  # type: ignore[assignment]
    QtWidgets = None  # type: ignore[assignment]
    PYSIDE6_AVAILABLE = False


_STATE_VISUALS: dict[AssistantState, tuple[str, str]] = {
    AssistantState.IDLE: ("IDLE", "#60A5FA"),
    AssistantState.LISTENING: ("LISTENING", "#22D3EE"),
    AssistantState.THINKING: ("THINKING", "#F59E0B"),
    AssistantState.SPEAKING: ("SPEAKING", "#10B981"),
}

_CARD_STATUS_COLORS: dict[CardStatus, str] = {
    CardStatus.INFO: "#38BDF8",
    CardStatus.SUCCESS: "#10B981",
    CardStatus.WARNING: "#F59E0B",
    CardStatus.ERROR: "#EF4444",
    CardStatus.PENDING_CONFIRM: "#F59E0B",
}


if PYSIDE6_AVAILABLE:

    class HUDSignalBridge(QtCore.QObject):
        """Bridges `HUDStateController` events to Qt signals for thread-safe UI updates."""

        state_changed = QtCore.Signal(object)
        waveform_updated = QtCore.Signal(object)
        telemetry_updated = QtCore.Signal(object)
        cards_changed = QtCore.Signal(object)
        pending_confirmation_changed = QtCore.Signal(object)

        def __init__(
            self,
            hud_controller: HUDStateController,
            parent: QtCore.QObject | None = None,
        ) -> None:
            super().__init__(parent)
            self._hud_controller = hud_controller
            self._unsub = self._hud_controller.add_listener(self._on_hud_event)

        def _on_hud_event(self, event_name: str, payload: Any) -> None:
            if event_name == "state_changed":
                _old, new_state = payload
                self.state_changed.emit(new_state)
            elif event_name == "waveform_updated":
                self.waveform_updated.emit(payload)
            elif event_name == "telemetry_updated":
                self.telemetry_updated.emit(payload)
            elif event_name in ("card_emitted", "card_dismissed"):
                self.cards_changed.emit(self._hud_controller.cards)
            elif event_name == "pending_confirmation_changed":
                self.pending_confirmation_changed.emit(payload)

        def detach(self) -> None:
            """Unsubscribe from `HUDStateController`."""
            unsub = self._unsub
            if unsub is not None:
                self._unsub = None  # type: ignore[assignment]
                unsub()

    class _WaveformWidget(QtWidgets.QWidget):
        """Compact live audio bar visualizer painted with `QPainter`."""

        def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
            super().__init__(parent)
            self._samples: list[float] = [0.0] * 32
            self._accent_color = QtGui.QColor("#60A5FA")
            self._state = AssistantState.IDLE
            self._idle_phase = 0.0
            self.setMinimumSize(124, 28)
            self.setMaximumHeight(32)
            self.setAccessibleName("Live audio waveform")

        def set_state(self, state: AssistantState) -> None:
            self._state = state
            _, hex_color = _STATE_VISUALS.get(state, ("IDLE", "#60A5FA"))
            self._accent_color = QtGui.QColor(hex_color)
            self.update()

        def set_waveform(self, frame: WaveformFrame) -> None:
            self._samples = list(frame.samples) if frame.samples else [0.0] * 32
            self.update()

        def step_idle_pulse(self) -> None:
            self._idle_phase = (self._idle_phase + 0.18) % 6.28318
            if self._state == AssistantState.IDLE:
                self.update()

        def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
            del event
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

            rect = self.rect()
            bars = self._samples or [0.0] * 32
            count = len(bars)
            if count == 0 or rect.width() <= 4 or rect.height() <= 4:
                return

            avail_w = float(rect.width() - 4)
            step_w = avail_w / float(count)
            bar_w = max(2.0, min(4.0, step_w * 0.58))
            center_y = rect.height() / 2.0
            max_half_h = max(3.0, (rect.height() - 6.0) / 2.0)

            for idx, raw_val in enumerate(bars):
                val = max(0.0, min(1.0, float(raw_val)))
                if self._state == AssistantState.IDLE and val < 0.04:
                    # Subtle tactical standby shimmer without distracting motion.
                    val = 0.08
                half_h = max(2.0, val * max_half_h)
                x = 2.0 + idx * step_w + (step_w - bar_w) / 2.0
                bar_rect = QtCore.QRectF(x, center_y - half_h, bar_w, half_h * 2.0)

                color = QtGui.QColor(self._accent_color)
                alpha = 140 if self._state == AssistantState.IDLE else 235
                color.setAlpha(alpha)
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                painter.setBrush(color)
                painter.drawRoundedRect(bar_rect, bar_w / 2.0, bar_w / 2.0)

    class _GlassPillFrame(QtWidgets.QFrame):
        """Translucent dark obsidian container with state-reactive glowing border."""

        def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
            super().__init__(parent)
            self._border_color = QtGui.QColor("#60A5FA")

        def set_border_color(self, hex_color: str) -> None:
            self._border_color = QtGui.QColor(hex_color)
            self.update()

        def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
            del event
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

            rect = QtCore.QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
            radius = 22.0

            bg = QtGui.QColor(11, 17, 32, 236)
            painter.setBrush(bg)

            border = QtGui.QColor(self._border_color)
            border.setAlpha(195)
            pen = QtGui.QPen(border, 1.5)
            painter.setPen(pen)
            painter.drawRoundedRect(rect, radius, radius)

    class DynamicIslandWindow(QtWidgets.QWidget):
        """Translucent, frameless, always-on-top Tactical Dynamic Island HUD."""

        def __init__(
            self,
            hud_controller: HUDStateController,
            *,
            action_executor: ActionExecutor | None = None,
            telemetry_provider: TelemetryProvider | None = None,
            hud_config: HUDConfig | None = None,
            on_text_submitted: Any | None = None,
            parent: QtWidgets.QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            self._hud_controller = hud_controller
            self._action_executor = action_executor
            self._telemetry_provider = telemetry_provider
            self._hud_config = hud_config or HUDConfig()
            self._on_text_submitted = on_text_submitted
            self._last_telemetry_at = 0.0

            self.setWindowTitle("Voice Noah HUD")
            self.setAccessibleName("Voice Noah Tactical Dynamic Island HUD")
            self.setWindowFlags(
                QtCore.Qt.WindowType.FramelessWindowHint
                | QtCore.Qt.WindowType.WindowStaysOnTopHint
                | QtCore.Qt.WindowType.Tool
            )
            self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
            self.setWindowOpacity(self._hud_config.opacity)

            root_layout = QtWidgets.QVBoxLayout(self)
            root_layout.setContentsMargins(8, 8, 8, 8)
            root_layout.setSpacing(0)

            self._container = _GlassPillFrame(self)
            self._container.setMinimumWidth(520)
            self._container.setMaximumWidth(640)
            root_layout.addWidget(self._container)

            container_layout = QtWidgets.QVBoxLayout(self._container)
            container_layout.setContentsMargins(16, 10, 16, 10)
            container_layout.setSpacing(8)

            # Top tactical status bar: State Badge | Live Waveform | Telemetry Pills
            top_row = QtWidgets.QHBoxLayout()
            top_row.setContentsMargins(0, 0, 0, 0)
            top_row.setSpacing(10)
            container_layout.addLayout(top_row)

            self._state_dot = QtWidgets.QLabel(self._container)
            self._state_dot.setFixedSize(10, 10)
            top_row.addWidget(self._state_dot)

            self._state_label = QtWidgets.QLabel("IDLE", self._container)
            self._state_label.setMinimumWidth(78)
            self._state_label.setStyleSheet(
                "color: #F8FAFC; font-weight: 700; font-size: 12px; letter-spacing: 1px;"
            )
            self._state_label.setAccessibleName("Assistant state")
            top_row.addWidget(self._state_label)

            self._waveform_widget = _WaveformWidget(self._container)
            top_row.addWidget(self._waveform_widget, stretch=1)

            telemetry_row = QtWidgets.QHBoxLayout()
            telemetry_row.setContentsMargins(0, 0, 0, 0)
            telemetry_row.setSpacing(6)
            top_row.addLayout(telemetry_row)

            self._cpu_pill = self._make_telemetry_pill("CPU --%")
            self._ram_pill = self._make_telemetry_pill("RAM --%")
            self._gpu_pill = self._make_telemetry_pill("GPU --")
            telemetry_row.addWidget(self._cpu_pill)
            telemetry_row.addWidget(self._ram_pill)
            telemetry_row.addWidget(self._gpu_pill)

            # Quick type-to-talk bar (works even when mic hardware is unavailable)
            if self._on_text_submitted is not None:
                input_row = QtWidgets.QHBoxLayout()
                input_row.setContentsMargins(0, 0, 0, 0)
                input_row.setSpacing(6)
                self._prompt_input = QtWidgets.QLineEdit(self._container)
                self._prompt_input.setPlaceholderText("Ask Noah... (Enter to send)")
                self._prompt_input.setStyleSheet(
                    "QLineEdit {"
                    "  background-color: #0F172A;"
                    "  color: #F8FAFC;"
                    "  border: 1px solid #334155;"
                    "  border-radius: 10px;"
                    "  padding: 5px 10px;"
                    "  font-size: 12px;"
                    "}"
                    "QLineEdit:focus { border-color: #38BDF8; }"
                )
                self._prompt_input.returnPressed.connect(self._submit_prompt)
                input_row.addWidget(self._prompt_input, stretch=1)

                send_btn = QtWidgets.QPushButton("Send", self._container)
                send_btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
                send_btn.setStyleSheet(
                    "QPushButton {"
                    "  background-color: #0284C7;"
                    "  color: #F8FAFC;"
                    "  border: none;"
                    "  border-radius: 10px;"
                    "  padding: 5px 12px;"
                    "  font-size: 12px;"
                    "  font-weight: 600;"
                    "}"
                    "QPushButton:hover { background-color: #0EA5E9; }"
                )
                send_btn.clicked.connect(self._submit_prompt)
                input_row.addWidget(send_btn)
                container_layout.addLayout(input_row)
            else:
                self._prompt_input = None

            # Floating Action Cards stack
            self._cards_host = QtWidgets.QWidget(self._container)
            self._cards_layout = QtWidgets.QVBoxLayout(self._cards_host)
            self._cards_layout.setContentsMargins(0, 2, 0, 0)
            self._cards_layout.setSpacing(8)
            self._cards_host.setVisible(False)
            container_layout.addWidget(self._cards_host)

            # Thread-safe signal bridge using QueuedConnection
            self.bridge = HUDSignalBridge(self._hud_controller, parent=self)
            queued = QtCore.Qt.ConnectionType.QueuedConnection
            self.bridge.state_changed.connect(self._on_state_changed, queued)
            self.bridge.waveform_updated.connect(self._on_waveform_updated, queued)
            self.bridge.telemetry_updated.connect(self._on_telemetry_updated, queued)
            self.bridge.cards_changed.connect(self._on_cards_changed, queued)

            # 100ms timer driving ActionCard 3s TTL expiry & confirmation timeout ticks
            self._tick_timer = QtCore.QTimer(self)
            self._tick_timer.setInterval(100)
            self._tick_timer.timeout.connect(self._on_tick)
            self._tick_timer.start()

            self._apply_snapshot()
            self._reposition_top_center()

        def _submit_prompt(self) -> None:
            if self._prompt_input is None or self._on_text_submitted is None:
                return
            text = self._prompt_input.text().strip()
            if not text:
                return
            self._prompt_input.clear()
            self._on_text_submitted(text)

        def _make_telemetry_pill(self, text: str) -> QtWidgets.QLabel:
            lbl = QtWidgets.QLabel(text, self._container)
            lbl.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Fixed,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
            lbl.setStyleSheet(
                "QLabel {"
                "  background-color: #1E293B;"
                "  color: #E2E8F0;"
                "  border: 1px solid #334155;"
                "  border-radius: 9px;"
                "  padding: 3px 8px;"
                "  font-size: 11px;"
                "  font-weight: 600;"
                "}"
            )
            return lbl

        def _apply_snapshot(self) -> None:
            snap = self._hud_controller.snapshot()
            self._on_state_changed(snap.state)
            self._on_waveform_updated(snap.waveform)
            if snap.telemetry is not None:
                self._on_telemetry_updated(snap.telemetry)
            self._on_cards_changed(list(snap.cards))

        @QtCore.Slot(object)
        def _on_state_changed(self, state: AssistantState) -> None:
            label, hex_color = _STATE_VISUALS.get(state, ("IDLE", "#60A5FA"))
            self._state_label.setText(label)
            self._state_dot.setStyleSheet(
                f"background-color: {hex_color}; border-radius: 5px;"
            )
            self._container.set_border_color(hex_color)
            self._waveform_widget.set_state(state)

            target_min_w = 460 if state == AssistantState.IDLE else 520
            self._container.setMinimumWidth(target_min_w)
            self.adjustSize()
            self._reposition_top_center()

        @QtCore.Slot(object)
        def _on_waveform_updated(self, frame: WaveformFrame) -> None:
            self._waveform_widget.set_waveform(frame)

        @QtCore.Slot(object)
        def _on_telemetry_updated(self, snapshot: TelemetrySnapshot) -> None:
            self._cpu_pill.setText(f"CPU {snapshot.cpu_percent:.0f}%")
            self._ram_pill.setText(f"RAM {snapshot.ram_percent:.0f}%")
            if snapshot.gpu_util_percent is not None:
                if snapshot.gpu_temp_c is not None:
                    self._gpu_pill.setText(
                        f"GPU {snapshot.gpu_util_percent:.0f}% · {snapshot.gpu_temp_c:.0f}°C"
                    )
                else:
                    self._gpu_pill.setText(f"GPU {snapshot.gpu_util_percent:.0f}%")
            elif snapshot.gpu_temp_c is not None:
                self._gpu_pill.setText(f"GPU {snapshot.gpu_temp_c:.0f}°C")
            else:
                self._gpu_pill.setText("GPU --")
            self.adjustSize()

            tooltip_parts = [
                f"CPU: {snapshot.cpu_percent:.1f}%",
                f"RAM: {snapshot.ram_used_gb:.1f}/{snapshot.ram_total_gb:.1f} GB ({snapshot.ram_percent:.1f}%)",
                f"GPU: {snapshot.gpu_name}",
            ]
            if snapshot.vram_used_mb is not None and snapshot.vram_total_mb is not None:
                tooltip_parts.append(
                    f"VRAM: {snapshot.vram_used_mb:.0f}/{snapshot.vram_total_mb:.0f} MB"
                )
            if snapshot.gpu_temp_c is not None:
                tooltip_parts.append(f"Temp: {snapshot.gpu_temp_c:.0f} C")
            tip = "\n".join(tooltip_parts)
            self._cpu_pill.setToolTip(tip)
            self._ram_pill.setToolTip(tip)
            self._gpu_pill.setToolTip(tip)

        @QtCore.Slot(object)
        def _on_cards_changed(self, cards: list[ActionCard]) -> None:
            while self._cards_layout.count():
                item = self._cards_layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.setParent(None)
                    widget.deleteLater()

            for card in cards:
                self._cards_layout.addWidget(self._build_card_widget(card))

            self._cards_host.setVisible(bool(cards))
            self.adjustSize()
            self._reposition_top_center()

        def _build_card_widget(self, card: ActionCard) -> QtWidgets.QFrame:
            accent = _CARD_STATUS_COLORS.get(card.status, "#38BDF8")
            frame = QtWidgets.QFrame(self._cards_host)
            frame.setObjectName(f"action-card-{card.card_id}")
            frame.setStyleSheet(
                "QFrame {"
                "  background-color: #111827;"
                f"  border: 1px solid #1F2937;"
                f"  border-left: 3px solid {accent};"
                "  border-radius: 10px;"
                "}"
            )

            layout = QtWidgets.QVBoxLayout(frame)
            layout.setContentsMargins(12, 8, 12, 8)
            layout.setSpacing(6)

            title_lbl = QtWidgets.QLabel(card.title, frame)
            title_lbl.setStyleSheet(
                f"color: {accent}; font-weight: 700; font-size: 12px; border: none;"
            )
            detail_lbl = QtWidgets.QLabel(card.detail, frame)
            detail_lbl.setWordWrap(True)
            detail_lbl.setStyleSheet(
                "color: #E2E8F0; font-size: 12px; font-weight: 400; border: none;"
            )

            layout.addWidget(title_lbl)
            layout.addWidget(detail_lbl)

            if card.status == CardStatus.PENDING_CONFIRM and card.confirmation_token:
                token = card.confirmation_token
                btn_row = QtWidgets.QHBoxLayout()
                btn_row.setContentsMargins(0, 2, 0, 0)
                btn_row.setSpacing(8)

                approve_btn = QtWidgets.QPushButton("Approve", frame)
                approve_btn.setMinimumHeight(32)
                approve_btn.setAccessibleName(f"Approve {card.detail}")
                approve_btn.setToolTip("Approve and execute this pending action")
                approve_btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
                approve_btn.setStyleSheet(
                    "QPushButton {"
                    "  background-color: #059669;"
                    "  color: #FFFFFF;"
                    "  font-weight: 700;"
                    "  font-size: 12px;"
                    "  border: none;"
                    "  border-radius: 8px;"
                    "  padding: 6px 14px;"
                    "}"
                    "QPushButton:hover { background-color: #10B981; }"
                    "QPushButton:disabled { background-color: #064E3B; color: #94A3B8; }"
                )

                cancel_btn = QtWidgets.QPushButton("Cancel", frame)
                cancel_btn.setMinimumHeight(32)
                cancel_btn.setAccessibleName(f"Cancel {card.detail}")
                cancel_btn.setToolTip("Cancel and reject this pending action")
                cancel_btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
                cancel_btn.setStyleSheet(
                    "QPushButton {"
                    "  background-color: #334155;"
                    "  color: #F8FAFC;"
                    "  font-weight: 600;"
                    "  font-size: 12px;"
                    "  border: 1px solid #475569;"
                    "  border-radius: 8px;"
                    "  padding: 6px 14px;"
                    "}"
                    "QPushButton:hover { background-color: #DC2626; border-color: #EF4444; }"
                    "QPushButton:disabled { background-color: #1E293B; color: #64748B; }"
                )

                def _resolve(approved: bool) -> None:
                    approve_btn.setEnabled(False)
                    cancel_btn.setEnabled(False)
                    if self._action_executor is not None:
                        self._action_executor.resolve_confirmation(token, approved)

                approve_btn.clicked.connect(lambda _checked=False: _resolve(True))
                cancel_btn.clicked.connect(lambda _checked=False: _resolve(False))

                btn_row.addWidget(approve_btn)
                btn_row.addWidget(cancel_btn)
                btn_row.addStretch(1)
                layout.addLayout(btn_row)

            return frame

        @QtCore.Slot()
        def _on_tick(self) -> None:
            now = time.monotonic()
            self._hud_controller.tick(now)
            if self._action_executor is not None:
                self._action_executor.tick(now)
            if (
                self._telemetry_provider is not None
                and (now - self._last_telemetry_at) >= self._hud_config.telemetry_poll_seconds
            ):
                self._last_telemetry_at = now
                try:
                    self._telemetry_provider.poll_once()
                except Exception:
                    _logger.debug("Telemetry poll failed inside HUD tick", exc_info=True)
            self._waveform_widget.step_idle_pulse()

        def _reposition_top_center(self) -> None:
            screen = QtGui.QGuiApplication.primaryScreen()
            if screen is None:
                return
            geo = screen.availableGeometry()
            x = geo.x() + max(0, (geo.width() - self.width()) // 2)
            y = geo.y() + 12
            self.move(x, y)

        def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
            self._tick_timer.stop()
            self.bridge.detach()
            super().closeEvent(event)

else:

    class HUDSignalBridge:  # type: ignore[no-redef]
        """Placeholder raising an informative error when PySide6 is unavailable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "PySide6 is required for HUDSignalBridge. "
                "Install optional UI extra with: pip install -e \".[ui]\""
            )

    class DynamicIslandWindow:  # type: ignore[no-redef]
        """Placeholder raising an informative error when PySide6 is unavailable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "PySide6 is required for DynamicIslandWindow. "
                "Install optional UI extra with: pip install -e \".[ui]\""
            )


__all__ = [
    "DynamicIslandWindow",
    "HUDSignalBridge",
    "PYSIDE6_AVAILABLE",
]
