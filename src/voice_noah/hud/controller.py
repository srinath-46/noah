"""Pure-Python, thread-safe HUD state controller for the Tactical Dynamic Island."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import logging
import threading
import time
from typing import Any, Callable

from voice_noah.events import (
    ActionCard,
    AssistantState,
    CardStatus,
    EventBus,
    PendingConfirmation,
    TelemetrySnapshot,
    WaveformFrame,
)

_logger = logging.getLogger(__name__)

HUDListener = Callable[[str, Any], None]


@dataclass(frozen=True, slots=True)
class HUDSnapshot:
    """Immutable point-in-time view of all HUD state for rendering or testing."""

    state: AssistantState
    waveform: WaveformFrame
    telemetry: TelemetrySnapshot | None
    cards: tuple[ActionCard, ...]
    pending_confirmation: PendingConfirmation | None


def _default_waveform(num_bars: int) -> WaveformFrame:
    return WaveformFrame(samples=[0.0] * num_bars, rms=0.0, source="idle")


class HUDStateController:
    """Thread-safe, Qt-free state manager for the Dynamic Island HUD.

    Subscribes to `EventBus` (if supplied) or accepts direct updates for assistant
    state, live waveform frames, system telemetry, floating Action Cards, and
    pending confirmations. Listener callbacks are always invoked outside the
    internal lock so Qt signal bridges or UI subscribers cannot deadlock.
    """

    def __init__(
        self,
        *,
        event_bus: EventBus | None = None,
        num_waveform_bars: int = 32,
        max_cards: int = 6,
        default_card_ttl_seconds: float = 3.0,
    ) -> None:
        if num_waveform_bars <= 0:
            raise ValueError("num_waveform_bars must be > 0")
        if max_cards <= 0:
            raise ValueError("max_cards must be > 0")
        if default_card_ttl_seconds <= 0.0:
            raise ValueError("default_card_ttl_seconds must be > 0.0")

        self._lock = threading.Lock()
        self._num_waveform_bars = int(num_waveform_bars)
        self._max_cards = int(max_cards)
        self._default_card_ttl_seconds = float(default_card_ttl_seconds)

        self._state: AssistantState = AssistantState.IDLE
        self._waveform: WaveformFrame = _default_waveform(self._num_waveform_bars)
        self._telemetry: TelemetrySnapshot | None = None
        self._cards: list[ActionCard] = []
        self._pending_confirmations: OrderedDict[str, PendingConfirmation] = OrderedDict()

        self._listeners: list[HUDListener] = []
        self._event_bus: EventBus | None = None
        self._bus_unsubs: list[Callable[[], None]] = []

        if event_bus is not None:
            self.attach_event_bus(event_bus)

    # ------------------------------------------------------------------
    # Properties & Snapshots
    # ------------------------------------------------------------------

    @property
    def state(self) -> AssistantState:
        with self._lock:
            return self._state

    @property
    def waveform(self) -> WaveformFrame:
        with self._lock:
            return WaveformFrame(
                samples=list(self._waveform.samples),
                rms=self._waveform.rms,
                source=self._waveform.source,
            )

    @property
    def telemetry(self) -> TelemetrySnapshot | None:
        with self._lock:
            return self._telemetry

    @property
    def cards(self) -> list[ActionCard]:
        with self._lock:
            return list(self._cards)

    @property
    def pending_confirmation(self) -> PendingConfirmation | None:
        with self._lock:
            if not self._pending_confirmations:
                return None
            first_key = next(iter(self._pending_confirmations))
            return self._pending_confirmations[first_key]

    def snapshot(self) -> HUDSnapshot:
        """Return a consistent point-in-time `HUDSnapshot` under the lock."""
        with self._lock:
            pending = (
                self._pending_confirmations[next(iter(self._pending_confirmations))]
                if self._pending_confirmations
                else None
            )
            wf = WaveformFrame(
                samples=list(self._waveform.samples),
                rms=self._waveform.rms,
                source=self._waveform.source,
            )
            return HUDSnapshot(
                state=self._state,
                waveform=wf,
                telemetry=self._telemetry,
                cards=tuple(self._cards),
                pending_confirmation=pending,
            )

    # ------------------------------------------------------------------
    # Listener & EventBus Management
    # ------------------------------------------------------------------

    def add_listener(self, listener: HUDListener) -> Callable[[], None]:
        """Register a `(event_name, payload)` listener and return an unsubscribe handle."""
        if not callable(listener):
            raise TypeError("listener must be callable")
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

        def _unsub() -> None:
            self.remove_listener(listener)

        return _unsub

    def remove_listener(self, listener: HUDListener) -> bool:
        with self._lock:
            if listener not in self._listeners:
                return False
            self._listeners.remove(listener)
            return True

    def _notify(self, event_name: str, payload: Any) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(event_name, payload)
            except Exception:
                _logger.exception("HUDStateController listener failed on %r", event_name)

    def attach_event_bus(self, event_bus: EventBus) -> None:
        """Attach to an `EventBus` (detaching any previous bus first)."""
        self.detach_event_bus()
        unsubs = [
            event_bus.subscribe("state_changed", self._on_bus_state_changed),
            event_bus.subscribe("waveform_updated", self.update_waveform),
            event_bus.subscribe("telemetry_updated", self.update_telemetry),
            event_bus.subscribe("card_emitted", self.add_card),
            event_bus.subscribe("card_dismissed", self.dismiss_card),
            event_bus.subscribe("confirmation_requested", self.set_pending_confirmation),
            event_bus.subscribe("confirmation_resolved", self._on_bus_confirmation_resolved),
        ]
        with self._lock:
            self._event_bus = event_bus
            self._bus_unsubs = unsubs

    def detach_event_bus(self) -> None:
        """Unsubscribe from any attached `EventBus`."""
        with self._lock:
            unsubs = list(self._bus_unsubs)
            self._bus_unsubs.clear()
            self._event_bus = None
        for unsub in unsubs:
            try:
                unsub()
            except Exception:
                _logger.exception("Failed unsubscribing HUDStateController from EventBus")

    def _on_bus_state_changed(self, _old: AssistantState, new: AssistantState) -> None:
        self.set_state(new)

    def _on_bus_confirmation_resolved(self, token: str, _approved: bool) -> None:
        self.clear_pending_confirmation(token)

    # ------------------------------------------------------------------
    # State Mutations
    # ------------------------------------------------------------------

    def set_state(self, new_state: AssistantState) -> bool:
        """Update current `AssistantState`. Returns True if the state changed."""
        if not isinstance(new_state, AssistantState):
            new_state = AssistantState(new_state)

        with self._lock:
            old_state = self._state
            if old_state == new_state:
                return False
            self._state = new_state

        self._notify("state_changed", (old_state, new_state))
        return True

    def update_waveform(self, frame: WaveformFrame) -> WaveformFrame:
        """Update the live waveform buffer, normalizing length to `num_waveform_bars`."""
        samples = list(frame.samples)
        if len(samples) < self._num_waveform_bars:
            samples.extend([0.0] * (self._num_waveform_bars - len(samples)))
        elif len(samples) > self._num_waveform_bars:
            samples = samples[: self._num_waveform_bars]

        normalized = WaveformFrame(
            samples=samples,
            rms=frame.rms,
            source=frame.source,
        )
        with self._lock:
            self._waveform = normalized

        self._notify("waveform_updated", normalized)
        return normalized

    def reset_waveform(self) -> WaveformFrame:
        """Reset waveform bars to zeroed idle baseline."""
        return self.update_waveform(_default_waveform(self._num_waveform_bars))

    def update_telemetry(self, snapshot: TelemetrySnapshot) -> TelemetrySnapshot:
        """Store the latest PC CPU/RAM/GPU telemetry snapshot."""
        with self._lock:
            self._telemetry = snapshot

        self._notify("telemetry_updated", snapshot)
        return snapshot

    def add_card(self, card: ActionCard) -> ActionCard:
        """Add or update a floating Action Card (pinned if `PENDING_CONFIRM`)."""
        ttl = (
            None
            if card.status == CardStatus.PENDING_CONFIRM
            else (
                self._default_card_ttl_seconds
                if card.ttl_seconds is None
                else float(card.ttl_seconds)
            )
        )
        stored = ActionCard(
            card_id=card.card_id,
            title=card.title,
            detail=card.detail,
            status=card.status,
            created_at=float(card.created_at),
            ttl_seconds=ttl,
            confirmation_token=card.confirmation_token,
        )

        evicted_ids: list[str] = []
        with self._lock:
            replaced = False
            for idx, existing in enumerate(self._cards):
                if existing.card_id == stored.card_id:
                    self._cards[idx] = stored
                    replaced = True
                    break
            if not replaced:
                self._cards.append(stored)

            # Bound total cards without ever evicting pinned PENDING_CONFIRM cards.
            while len(self._cards) > self._max_cards:
                evict_idx = next(
                    (
                        i
                        for i, c in enumerate(self._cards)
                        if c.status != CardStatus.PENDING_CONFIRM
                    ),
                    None,
                )
                if evict_idx is None:
                    break
                evicted = self._cards.pop(evict_idx)
                evicted_ids.append(evicted.card_id)

            bus = self._event_bus

        for eid in evicted_ids:
            if bus is not None:
                bus.emit_card_dismissed(eid)
            self._notify("card_dismissed", eid)

        self._notify("card_emitted", stored)
        return stored

    def dismiss_card(self, card_id: str) -> bool:
        """Remove an Action Card by ID. Returns True if found and removed."""
        with self._lock:
            idx = next(
                (i for i, c in enumerate(self._cards) if c.card_id == card_id),
                None,
            )
            if idx is None:
                return False
            self._cards.pop(idx)

        self._notify("card_dismissed", card_id)
        return True

    def set_pending_confirmation(self, pending: PendingConfirmation) -> None:
        """Record an active `PendingConfirmation` awaiting voice or HUD button response."""
        with self._lock:
            self._pending_confirmations[pending.token] = pending
            first_key = next(iter(self._pending_confirmations))
            current = self._pending_confirmations[first_key]

        self._notify("pending_confirmation_changed", current)

    def clear_pending_confirmation(self, token: str) -> bool:
        """Remove a resolved or expired `PendingConfirmation` by token."""
        with self._lock:
            removed = self._pending_confirmations.pop(token, None)
            if removed is None:
                return False
            current = (
                self._pending_confirmations[next(iter(self._pending_confirmations))]
                if self._pending_confirmations
                else None
            )

        self._notify("pending_confirmation_changed", current)
        return True

    def tick(self, now: float | None = None) -> list[str]:
        """Expire non-`PENDING_CONFIRM` Action Cards whose TTL has elapsed.

        Returns the list of dismissed `card_id`s.
        """
        current_time = time.monotonic() if now is None else float(now)
        expired_ids: list[str] = []

        with self._lock:
            remaining: list[ActionCard] = []
            for card in self._cards:
                if card.is_expired(current_time):
                    expired_ids.append(card.card_id)
                else:
                    remaining.append(card)
            if expired_ids:
                self._cards = remaining
            bus = self._event_bus

        for card_id in expired_ids:
            if bus is not None:
                bus.emit_card_dismissed(card_id)
            self._notify("card_dismissed", card_id)

        return expired_ids


__all__ = [
    "HUDListener",
    "HUDSnapshot",
    "HUDStateController",
]
