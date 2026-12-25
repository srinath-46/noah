"""RGBSyncController: 20Hz LumenRig/OpenRGB sync loop, state sync, and voice commands."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Callable
import urllib.request
import uuid

from voice_noah.config import RGBConfig
from voice_noah.events import ActionCard, AssistantState, CardStatus, EventBus
from voice_noah.rgb.lumenrig_presets import (
    ASSISTANT_STATE_LIGHTING,
    VIRTUAL_LED_COUNT,
    LightingConfig,
    LightingMode,
    RGBColor,
    generate_frame_colors,
    parse_color,
    resolve_preset,
)
from voice_noah.rgb.openrgb_client import OpenRGBClient

_logger = logging.getLogger(__name__)


def _default_bridge_poster(url: str, payload: dict[str, Any]) -> None:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=1.0):
        pass


class RGBSyncController:
    """Coordinates assistant-state RGB sync, voice lighting commands, and 20Hz animations."""

    def __init__(
        self,
        *,
        config: RGBConfig | None = None,
        client: OpenRGBClient | None = None,
        event_bus: EventBus | None = None,
        bridge_poster: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config or RGBConfig()
        self.client = client or OpenRGBClient(
            host=self.config.host,
            port=self.config.port,
            client_name=self.config.client_name,
        )
        self.event_bus = event_bus
        self._bridge_poster = bridge_poster or _default_bridge_poster

        self._lock = threading.Lock()
        self._lighting_config = ASSISTANT_STATE_LIGHTING[AssistantState.IDLE].copy()
        self._last_state = AssistantState.IDLE
        self._active_preset: str | None = "midnight-dev"
        self._manual_override = False
        self._start_time = time.monotonic()

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def current_config(self) -> LightingConfig:
        with self._lock:
            return self._lighting_config.copy()

    @property
    def manual_override_active(self) -> bool:
        with self._lock:
            return self._manual_override

    @property
    def last_state(self) -> AssistantState:
        with self._lock:
            return self._last_state

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def _target_led_count(self) -> int:
        devices = self.client.devices
        if not devices:
            return VIRTUAL_LED_COUNT
        return max((d.led_count for d in devices if d.enabled and d.led_count > 0), default=VIRTUAL_LED_COUNT)

    def _post_bridge(self, event_type: str, cfg: LightingConfig, state: AssistantState, preset: str | None) -> None:
        url = self.config.lumenrig_bridge_url
        if not url:
            return
        payload = {
            "event": event_type,
            "assistant_state": state.value,
            "preset": preset,
            "manual_override": self.manual_override_active,
            "config": {
                "mode": cfg.mode.value,
                "brightness": cfg.brightness,
                "speed": cfg.speed,
                "primaryColor": cfg.primary_color.to_dict(),
                "secondaryColor": cfg.secondary_color.to_dict(),
            },
        }
        try:
            self._bridge_poster(url, payload)
        except Exception as exc:
            _logger.debug("LumenRig bridge post to %s failed: %s", url, exc)

    def step_once(self, now: float | None = None) -> list[RGBColor]:
        """Compute one animation frame and push it to OpenRGB if connected."""
        current_time = time.monotonic() if now is None else float(now)
        with self._lock:
            cfg = self._lighting_config.copy()
            elapsed = max(0.0, current_time - self._start_time)

        led_count = self._target_led_count()
        colors = generate_frame_colors(cfg, elapsed, led_count=led_count)
        if self.config.enabled and self.client.is_connected:
            self.client.update_all_devices(colors)
        return colors

    def _loop(self) -> None:
        interval = 1.0 / max(1.0, float(self.config.update_hz))
        backoff = 0.5
        next_reconnect_at = 0.0

        while not self._stop_event.is_set():
            now = time.monotonic()
            if not self.client.is_connected:
                if now >= next_reconnect_at:
                    status = self.client.connect(self.config.host, self.config.port)
                    if status.connected:
                        backoff = 0.5
                        self.step_once(now)
                    else:
                        next_reconnect_at = time.monotonic() + backoff
                        backoff = min(30.0, backoff * 2.0)
            else:
                self.step_once(now)

            self._stop_event.wait(interval)

    def start(self) -> None:
        """Start the 20Hz OpenRGB animation/reconnect background loop."""
        if not self.config.enabled:
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._start_time = time.monotonic()
            self._thread = threading.Thread(
                target=self._loop,
                name="voice-noah-rgb-sync",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the background sync loop and disconnect OpenRGB cleanly."""
        self._stop_event.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self.client.disconnect()

    def on_assistant_state_changed(self, state: AssistantState) -> None:
        """Update lighting config for assistant state unless paused by manual override."""
        if not self.config.enabled or not self.config.sync_with_assistant_state:
            with self._lock:
                self._last_state = state
            return

        with self._lock:
            self._last_state = state
            if self._manual_override:
                return
            self._lighting_config = ASSISTANT_STATE_LIGHTING[state].copy()
            self._active_preset = None
            cfg = self._lighting_config.copy()

        self.step_once()
        self._post_bridge("assistant_state_changed", cfg, state, None)

    def _emit_rgb_card(self, title: str, detail: str) -> None:
        if self.event_bus is None:
            return
        self.event_bus.emit_card_emitted(
            ActionCard(
                card_id=f"card-{uuid.uuid4().hex[:10]}",
                title=title,
                detail=detail,
                status=CardStatus.SUCCESS,
                created_at=time.monotonic(),
                ttl_seconds=3.0,
            )
        )

    def apply_voice_command(
        self,
        *,
        mode: str | None = None,
        preset: str | None = None,
        primary_hex: str | None = None,
        secondary_hex: str | None = None,
        brightness: int | float | None = None,
        speed: int | float | None = None,
        resume_assistant_sync: bool = False,
        emit_card: bool = True,
    ) -> dict[str, Any]:
        """Apply an explicit lighting voice command or restore assistant-state auto-sync."""
        if resume_assistant_sync:
            with self._lock:
                self._manual_override = False
                state = self._last_state
                self._lighting_config = ASSISTANT_STATE_LIGHTING[state].copy()
                self._active_preset = None
                cfg = self._lighting_config.copy()

            self.step_once()
            self._post_bridge("resume_assistant_sync", cfg, state, None)
            if emit_card:
                self._emit_rgb_card(
                    "RGB Sync Resumed",
                    f"Synced to assistant state ({state.value})",
                )
            return {
                "manual_override": False,
                "assistant_state": state.value,
                "mode": cfg.mode.value,
                "brightness": cfg.brightness,
                "speed": cfg.speed,
                "primary_hex": cfg.primary_color.to_hex(),
                "secondary_hex": cfg.secondary_color.to_hex(),
            }

        with self._lock:
            next_cfg = self._lighting_config.copy()
            applied_preset = self._active_preset
            state = self._last_state

        if preset is not None:
            found = resolve_preset(preset)
            if found is None:
                raise ValueError(f"Unknown LumenRig preset: {preset!r}")
            next_cfg = found.config.copy()
            applied_preset = found.id

        if mode is not None:
            if not isinstance(mode, str) or not mode.strip():
                raise ValueError("mode must be a non-empty string")
            try:
                next_cfg.mode = LightingMode(mode.strip().lower())
            except ValueError as exc:
                valid = [m.value for m in LightingMode]
                raise ValueError(f"Unsupported lighting mode {mode!r}; expected {valid}") from exc
            if preset is None:
                applied_preset = None

        if primary_hex is not None:
            next_cfg.primary_color = parse_color(primary_hex)
            if preset is None:
                applied_preset = None

        if secondary_hex is not None:
            next_cfg.secondary_color = parse_color(secondary_hex)
            if preset is None:
                applied_preset = None

        if brightness is not None:
            if isinstance(brightness, bool) or not isinstance(brightness, (int, float)):
                raise ValueError("brightness must be a number between 0 and 100")
            next_cfg.brightness = max(0.0, min(100.0, float(brightness)))

        if speed is not None:
            if isinstance(speed, bool) or not isinstance(speed, (int, float)):
                raise ValueError("speed must be a number between 1 and 100")
            next_cfg.speed = max(1.0, min(100.0, float(speed)))

        with self._lock:
            self._lighting_config = next_cfg
            self._active_preset = applied_preset
            self._manual_override = True
            cfg = self._lighting_config.copy()

        self.step_once()
        self._post_bridge("voice_command", cfg, state, applied_preset)

        summary_detail = (
            f"Preset: {applied_preset}"
            if applied_preset
            else f"{cfg.mode.value} ({cfg.primary_color.to_hex()}, {int(round(cfg.brightness))}%)"
        )
        if emit_card:
            self._emit_rgb_card("RGB Updated", summary_detail)

        return {
            "manual_override": True,
            "preset": applied_preset,
            "mode": cfg.mode.value,
            "brightness": cfg.brightness,
            "speed": cfg.speed,
            "primary_hex": cfg.primary_color.to_hex(),
            "secondary_hex": cfg.secondary_color.to_hex(),
        }


__all__ = ["RGBSyncController"]
