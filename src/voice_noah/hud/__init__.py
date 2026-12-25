"""Tactical Dynamic Island HUD package.

Re-exports `HUDStateController` and `HUDSnapshot` without importing PySide6 so
headless environments and unit tests stay lightweight. `DynamicIslandWindow`
and `HUDSignalBridge` are resolved lazily on attribute access.
"""

from __future__ import annotations

from typing import Any

from voice_noah.hud.controller import HUDListener, HUDSnapshot, HUDStateController

__all__ = [
    "DynamicIslandWindow",
    "HUDListener",
    "HUDSignalBridge",
    "HUDSnapshot",
    "HUDStateController",
]


def __getattr__(name: str) -> Any:
    if name in ("DynamicIslandWindow", "HUDSignalBridge"):
        from voice_noah.hud import island_window

        return getattr(island_window, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
