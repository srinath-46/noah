"""LumenRig / OpenRGB synchronization package for Voice Noah."""

from voice_noah.rgb.controller import RGBSyncController
from voice_noah.rgb.lumenrig_presets import (
    ASSISTANT_STATE_LIGHTING,
    LIGHTING_PRESETS,
    LightingConfig,
    LightingMode,
    LightingPreset,
    RGBColor,
    generate_frame_colors,
    hex_to_rgb,
    parse_color,
    resolve_preset,
)
from voice_noah.rgb.openrgb_client import (
    OpenRGBClient,
    OpenRGBStatus,
    RGBDevice,
    RGBZone,
)

__all__ = [
    "ASSISTANT_STATE_LIGHTING",
    "LIGHTING_PRESETS",
    "LightingConfig",
    "LightingMode",
    "LightingPreset",
    "OpenRGBClient",
    "OpenRGBStatus",
    "RGBColor",
    "RGBDevice",
    "RGBSyncController",
    "RGBZone",
    "generate_frame_colors",
    "hex_to_rgb",
    "parse_color",
    "resolve_preset",
]
