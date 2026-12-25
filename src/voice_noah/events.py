"""Core shared event contracts, state enums, data models, and EventBus."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
import math
import threading
import time
from typing import Any, Callable, Literal

_logger = logging.getLogger(__name__)


class AssistantState(str, Enum):
    """Lifecycle states displayed in the Dynamic Island HUD and synced to RGB."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


class ActionCategory(str, Enum):
    """Action classification for direct execution vs confirmation-gated safety."""

    # Direct execution categories
    TELEMETRY = "telemetry"
    SCREEN_READ = "screen_read"
    LAUNCH_APP = "launch_app"
    MEDIA_CONTROL = "media_control"
    VOLUME_CONTROL = "volume_control"
    RGB_CONTROL = "rgb_control"

    # Confirmation-gated categories
    CLOSE_APP = "close_app"
    MODIFY_FILE = "modify_file"
    RUN_SHELL = "run_shell"


class CardStatus(str, Enum):
    """Visual status for floating Action Cards."""

    INFO = "info"
    SUCCESS = "success"
    WARNING = "warning"
    ERROR = "error"
    PENDING_CONFIRM = "pending_confirm"


@dataclass(slots=True)
class ActionCard:
    """Floating notification or confirmation card rendered by the HUD."""

    card_id: str
    title: str
    detail: str
    status: CardStatus
    created_at: float = field(default_factory=time.monotonic)
    ttl_seconds: float | None = 3.0
    confirmation_token: str | None = None

    def is_expired(self, now: float) -> bool:
        """Return True when a non-pending card has reached or passed its TTL."""
        if self.status == CardStatus.PENDING_CONFIRM or self.ttl_seconds is None:
            return False
        return (now - self.created_at) >= self.ttl_seconds


@dataclass(slots=True)
class TelemetrySnapshot:
    """Point-in-time CPU, RAM, and GPU telemetry readout."""

    cpu_percent: float
    ram_percent: float
    ram_used_gb: float
    ram_total_gb: float
    gpu_name: str
    gpu_util_percent: float | None = None
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None
    gpu_temp_c: float | None = None
    timestamp: float = field(default_factory=time.time)


def _clamp_unit(value: float) -> float:
    fval = float(value)
    if math.isnan(fval) or math.isinf(fval):
        return 0.0
    if fval < 0.0:
        return 0.0
    if fval > 1.0:
        return 1.0
    return fval


@dataclass(slots=True)
class WaveformFrame:
    """Normalized audio waveform bars + RMS amplitude for the HUD."""

    samples: list[float]
    rms: float
    source: Literal["mic", "tts", "idle"] = "idle"

    def __post_init__(self) -> None:
        self.samples = [_clamp_unit(s) for s in self.samples]
        self.rms = _clamp_unit(self.rms)


@dataclass(slots=True)
class ScreenFrame:
    """Captured screen image bytes shared between capture, Brain Vision, and tools."""

    data: bytes
    mime_type: str = "image/jpeg"
    width: int = 0
    height: int = 0


@dataclass(slots=True)
class ToolCall:
    """Structured tool invocation requested by the Brain."""

    call_id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ToolResult:
    """Structured outcome of executing or gating a ToolCall."""

    call_id: str
    name: str
    status: Literal["executed", "confirmation_required", "rejected", "error"]
    output: dict[str, Any] = field(default_factory=dict)
    confirmation_token: str | None = None
    prompt_message: str | None = None
    image: ScreenFrame | None = None


@dataclass(slots=True)
class PendingConfirmation:
    """Pending confirmation record awaiting user voice or HUD approval."""

    token: str
    category: ActionCategory
    description: str
    tool_call: ToolCall
    created_at: float
    expires_at: float

    def is_expired(self, now: float) -> bool:
        """Return True when the confirmation window has elapsed."""
        return now >= self.expires_at


KNOWN_EVENTS: frozenset[str] = frozenset(
    {
        "state_changed",
        "waveform_updated",
        "telemetry_updated",
        "card_emitted",
        "card_dismissed",
        "barge_in_triggered",
        "confirmation_requested",
        "confirmation_resolved",
    }
)


class EventBus:
    """Thread-safe callback-dispatching pub-sub hub for Voice Noah."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: dict[str, list[Callable[..., Any]]] = {}

    def subscribe(
        self,
        event_name: str,
        callback: Callable[..., Any],
    ) -> Callable[[], None]:
        """Register a callback for `event_name` and return an unsubscribe handle."""
        if not event_name or not isinstance(event_name, str):
            raise ValueError("event_name must be a non-empty string")
        if not callable(callback):
            raise TypeError("callback must be callable")

        with self._lock:
            callbacks = self._subscribers.setdefault(event_name, [])
            if callback not in callbacks:
                callbacks.append(callback)

        def _unsub() -> None:
            self.unsubscribe(event_name, callback)

        return _unsub

    def unsubscribe(self, event_name: str, callback: Callable[..., Any]) -> bool:
        """Remove `callback` from `event_name` subscribers. Returns True if removed."""
        with self._lock:
            callbacks = self._subscribers.get(event_name)
            if not callbacks or callback not in callbacks:
                return False
            callbacks.remove(callback)
            if not callbacks:
                self._subscribers.pop(event_name, None)
            return True

    def emit(self, event_name: str, *args: Any, **kwargs: Any) -> int:
        """Invoke all callbacks registered for `event_name` outside the lock."""
        with self._lock:
            callbacks = list(self._subscribers.get(event_name, ()))

        invoked = 0
        for cb in callbacks:
            invoked += 1
            try:
                cb(*args, **kwargs)
            except Exception:
                _logger.exception("EventBus subscriber failed for event %r", event_name)
        return invoked

    def subscriber_count(self, event_name: str) -> int:
        """Return current number of subscribers for `event_name`."""
        with self._lock:
            return len(self._subscribers.get(event_name, ()))

    def clear(self, event_name: str | None = None) -> None:
        """Remove all subscribers for `event_name`, or all events when None."""
        with self._lock:
            if event_name is None:
                self._subscribers.clear()
            else:
                self._subscribers.pop(event_name, None)

    # Convenience typed emitters matching SPEC.md event signatures
    def emit_state_changed(self, old: AssistantState, new: AssistantState) -> int:
        return self.emit("state_changed", old, new)

    def emit_waveform_updated(self, frame: WaveformFrame) -> int:
        return self.emit("waveform_updated", frame)

    def emit_telemetry_updated(self, snapshot: TelemetrySnapshot) -> int:
        return self.emit("telemetry_updated", snapshot)

    def emit_card_emitted(self, card: ActionCard) -> int:
        return self.emit("card_emitted", card)

    def emit_card_dismissed(self, card_id: str) -> int:
        return self.emit("card_dismissed", card_id)

    def emit_barge_in_triggered(self) -> int:
        return self.emit("barge_in_triggered")

    def emit_confirmation_requested(self, pending: PendingConfirmation) -> int:
        return self.emit("confirmation_requested", pending)

    def emit_confirmation_resolved(self, token: str, approved: bool) -> int:
        return self.emit("confirmation_resolved", token, approved)


__all__ = [
    "ActionCard",
    "ActionCategory",
    "AssistantState",
    "CardStatus",
    "EventBus",
    "KNOWN_EVENTS",
    "PendingConfirmation",
    "ScreenFrame",
    "TelemetrySnapshot",
    "ToolCall",
    "ToolResult",
    "WaveformFrame",
]
