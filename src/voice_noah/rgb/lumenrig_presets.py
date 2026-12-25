"""LumenRig lighting types, presets, color math, and assistant state mappings."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import math
import re
from typing import Sequence

from voice_noah.events import AssistantState

VIRTUAL_LED_COUNT = 24


def _clamp_u8(value: float | int) -> int:
    return max(0, min(255, int(round(float(value)))))


@dataclass(frozen=True, slots=True)
class RGBColor:
    """8-bit RGB color triplet clamped to [0, 255]."""

    r: int
    g: int
    b: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "r", _clamp_u8(self.r))
        object.__setattr__(self, "g", _clamp_u8(self.g))
        object.__setattr__(self, "b", _clamp_u8(self.b))

    def to_tuple(self) -> tuple[int, int, int]:
        return (self.r, self.g, self.b)

    def to_hex(self) -> str:
        return f"#{self.r:02X}{self.g:02X}{self.b:02X}"

    def to_dict(self) -> dict[str, int]:
        return {"r": self.r, "g": self.g, "b": self.b}


class LightingMode(str, Enum):
    """LumenRig lighting animation modes."""

    STATIC = "static"
    BREATHING = "breathing"
    SPECTRUM = "spectrum"
    WAVE = "wave"
    MUSIC = "music"
    AMBILIGHT = "ambilight"


@dataclass(slots=True)
class LightingConfig:
    """Active RGB lighting configuration matching LumenRig's LightingConfig."""

    mode: LightingMode = LightingMode.WAVE
    brightness: float = 82.0
    speed: float = 35.0
    primary_color: RGBColor = field(default_factory=lambda: RGBColor(37, 99, 235))
    secondary_color: RGBColor = field(default_factory=lambda: RGBColor(56, 189, 248))
    music_style: str = "pulse"
    music_sensitivity: float = 1.2

    def __post_init__(self) -> None:
        if isinstance(self.mode, str) and not isinstance(self.mode, LightingMode):
            self.mode = LightingMode(self.mode.strip().lower())
        self.brightness = max(0.0, min(100.0, float(self.brightness)))
        self.speed = max(1.0, min(100.0, float(self.speed)))
        self.music_sensitivity = max(0.5, min(3.0, float(self.music_sensitivity)))

    def copy(self) -> LightingConfig:
        return replace(self)


@dataclass(frozen=True, slots=True)
class LightingPreset:
    """Named LumenRig preset definition."""

    id: str
    name: str
    description: str
    config: LightingConfig


NAMED_COLORS: dict[str, RGBColor] = {
    "red": RGBColor(239, 68, 68),
    "crimson": RGBColor(220, 38, 38),
    "orange": RGBColor(249, 115, 22),
    "amber": RGBColor(245, 158, 11),
    "gold": RGBColor(234, 179, 8),
    "yellow": RGBColor(250, 204, 21),
    "green": RGBColor(34, 197, 94),
    "emerald": RGBColor(16, 185, 129),
    "teal": RGBColor(20, 184, 166),
    "cyan": RGBColor(34, 211, 238),
    "sky": RGBColor(56, 189, 248),
    "blue": RGBColor(37, 99, 235),
    "indigo": RGBColor(99, 102, 241),
    "purple": RGBColor(168, 85, 247),
    "violet": RGBColor(139, 92, 246),
    "magenta": RGBColor(236, 72, 153),
    "pink": RGBColor(244, 114, 182),
    "white": RGBColor(255, 255, 255),
    "ice": RGBColor(203, 213, 225),
    "warm_white": RGBColor(255, 214, 170),
    "black": RGBColor(0, 0, 0),
    "off": RGBColor(0, 0, 0),
}


def hsv_to_rgb(h: float, s: float, v: float) -> RGBColor:
    """Convert HSV (hue in [0, 360), s & v in [0, 1]) to `RGBColor`."""
    hue = ((float(h) % 360.0) + 360.0) % 360.0
    sat = max(0.0, min(1.0, float(s)))
    val = max(0.0, min(1.0, float(v)))

    c = val * sat
    x = c * (1.0 - abs(((hue / 60.0) % 2.0) - 1.0))
    m = val - c

    if hue < 60.0:
        r, g, b = c, x, 0.0
    elif hue < 120.0:
        r, g, b = x, c, 0.0
    elif hue < 180.0:
        r, g, b = 0.0, c, x
    elif hue < 240.0:
        r, g, b = 0.0, x, c
    elif hue < 300.0:
        r, g, b = x, 0.0, c
    else:
        r, g, b = c, 0.0, x

    return RGBColor(
        round((r + m) * 255.0),
        round((g + m) * 255.0),
        round((b + m) * 255.0),
    )


def lerp_color(a: RGBColor, b: RGBColor, t: float) -> RGBColor:
    """Linearly interpolate between two RGB colors."""
    clamped = max(0.0, min(1.0, float(t)))
    return RGBColor(
        round(a.r + (b.r - a.r) * clamped),
        round(a.g + (b.g - a.g) * clamped),
        round(a.b + (b.b - a.b) * clamped),
    )


def scale_brightness(c: RGBColor, brightness_pct: float) -> RGBColor:
    """Scale an RGB color by brightness percentage [0, 100]."""
    factor = max(0.0, min(1.0, float(brightness_pct) / 100.0))
    return RGBColor(
        round(c.r * factor),
        round(c.g * factor),
        round(c.b * factor),
    )


def hex_to_rgb(hex_str: str) -> RGBColor:
    """Parse `#RRGGBB` or `#RGB` hex string into `RGBColor`."""
    if not isinstance(hex_str, str):
        raise ValueError(f"Expected hex color string, got {hex_str!r}")
    clean = hex_str.strip().lstrip("#")
    if re.fullmatch(r"[0-9a-fA-F]{3}", clean):
        clean = "".join(ch * 2 for ch in clean)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", clean):
        raise ValueError(f"Invalid hex color {hex_str!r}; expected #RRGGBB or #RGB")
    num = int(clean, 16)
    return RGBColor((num >> 16) & 0xFF, (num >> 8) & 0xFF, num & 0xFF)


def parse_color(value: str) -> RGBColor:
    """Parse a hex code (`#22D3EE`) or named color (`cyan`, `warm white`) to `RGBColor`."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Color string must be non-empty")
    stripped = value.strip()
    norm_name = stripped.lower().replace("-", "_").replace(" ", "_")
    if norm_name in NAMED_COLORS:
        return NAMED_COLORS[norm_name]
    return hex_to_rgb(stripped)


LIGHTING_PRESETS: dict[str, LightingPreset] = {
    "midnight-dev": LightingPreset(
        id="midnight-dev",
        name="Midnight Workstation",
        description="Deep electric blue and crisp cyan glow for late-night coding.",
        config=LightingConfig(
            mode=LightingMode.WAVE,
            brightness=82.0,
            speed=35.0,
            primary_color=RGBColor(37, 99, 235),
            secondary_color=RGBColor(56, 189, 248),
        ),
    ),
    "cyber-pulse": LightingPreset(
        id="cyber-pulse",
        name="Cyberpunk Bass",
        description="High-contrast magenta & electric cyan tuned for electronic music.",
        config=LightingConfig(
            mode=LightingMode.MUSIC,
            brightness=95.0,
            speed=50.0,
            primary_color=RGBColor(236, 72, 153),
            secondary_color=RGBColor(34, 211, 238),
            music_style="dual-tone",
            music_sensitivity=1.45,
        ),
    ),
    "solar-ember": LightingPreset(
        id="solar-ember",
        name="Solar Ember",
        description="Warm amber breathing pulse with low eye-strain.",
        config=LightingConfig(
            mode=LightingMode.BREATHING,
            brightness=70.0,
            speed=28.0,
            primary_color=RGBColor(249, 115, 22),
            secondary_color=RGBColor(239, 68, 68),
        ),
    ),
    "cinema-ambilight": LightingPreset(
        id="cinema-ambilight",
        name="Cinema Ambilight",
        description="Smooth screen-edge color matching for movies and AAA games.",
        config=LightingConfig(
            mode=LightingMode.AMBILIGHT,
            brightness=90.0,
            speed=40.0,
            primary_color=RGBColor(99, 102, 241),
            secondary_color=RGBColor(16, 185, 129),
        ),
    ),
    "aurora-spectrum": LightingPreset(
        id="aurora-spectrum",
        name="Aurora Spectrum",
        description="Smooth continuous RGB spectrum flow across all PC zones.",
        config=LightingConfig(
            mode=LightingMode.SPECTRUM,
            brightness=85.0,
            speed=45.0,
            primary_color=RGBColor(16, 185, 129),
            secondary_color=RGBColor(168, 85, 247),
        ),
    ),
    "stealth-ice": LightingPreset(
        id="stealth-ice",
        name="Stealth Ice",
        description="Clean static frost-white illumination at balanced brightness.",
        config=LightingConfig(
            mode=LightingMode.STATIC,
            brightness=55.0,
            speed=25.0,
            primary_color=RGBColor(203, 213, 225),
            secondary_color=RGBColor(148, 163, 184),
        ),
    ),
}

ASSISTANT_STATE_LIGHTING: dict[AssistantState, LightingConfig] = {
    AssistantState.IDLE: LightingConfig(
        mode=LightingMode.WAVE,
        brightness=55.0,
        speed=30.0,
        primary_color=hex_to_rgb("#2563EB"),
        secondary_color=hex_to_rgb("#38BDF8"),
    ),
    AssistantState.LISTENING: LightingConfig(
        mode=LightingMode.STATIC,
        brightness=90.0,
        speed=50.0,
        primary_color=hex_to_rgb("#22D3EE"),
        secondary_color=hex_to_rgb("#38BDF8"),
    ),
    AssistantState.THINKING: LightingConfig(
        mode=LightingMode.BREATHING,
        brightness=85.0,
        speed=65.0,
        primary_color=hex_to_rgb("#F59E0B"),
        secondary_color=hex_to_rgb("#A855F7"),
    ),
    AssistantState.SPEAKING: LightingConfig(
        mode=LightingMode.WAVE,
        brightness=90.0,
        speed=55.0,
        primary_color=hex_to_rgb("#10B981"),
        secondary_color=hex_to_rgb("#38BDF8"),
    ),
}


def resolve_preset(preset_query: str) -> LightingPreset | None:
    """Resolve a preset by ID or display name (case-insensitive, flexible punctuation)."""
    if not isinstance(preset_query, str) or not preset_query.strip():
        return None
    norm = re.sub(r"[\s_]+", "-", preset_query.strip().lower())
    if norm in LIGHTING_PRESETS:
        return LIGHTING_PRESETS[norm]
    raw_lower = preset_query.strip().lower()
    for preset in LIGHTING_PRESETS.values():
        if preset.name.lower() == raw_lower or preset.id.lower() == raw_lower:
            return preset
    return None


def generate_frame_colors(
    config: LightingConfig,
    time_sec: float,
    led_count: int = VIRTUAL_LED_COUNT,
    *,
    audio_level: float = 0.35,
    screen_colors: Sequence[RGBColor] | None = None,
) -> list[RGBColor]:
    """Generate per-LED colors for one animation frame, matching LumenRig's lightingEngine.ts."""
    if led_count <= 0:
        return []

    speed_factor = 0.25 + (config.speed / 100.0) * 2.5

    if config.mode == LightingMode.STATIC:
        c = scale_brightness(config.primary_color, config.brightness)
        return [c] * led_count

    if config.mode == LightingMode.BREATHING:
        wave = 0.12 + 0.88 * (0.5 + 0.5 * math.sin(time_sec * speed_factor * 2.2))
        c = scale_brightness(config.primary_color, config.brightness * wave)
        return [c] * led_count

    if config.mode == LightingMode.SPECTRUM:
        base_hue = (time_sec * speed_factor * 48.0) % 360.0
        return [
            scale_brightness(
                hsv_to_rgb((base_hue + (i / led_count) * 180.0) % 360.0, 0.92, 1.0),
                config.brightness,
            )
            for i in range(led_count)
        ]

    if config.mode == LightingMode.WAVE:
        colors: list[RGBColor] = []
        for i in range(led_count):
            t = 0.5 + 0.5 * math.sin(
                (i / led_count) * math.pi * 2.0 - time_sec * speed_factor * 3.0
            )
            mixed = lerp_color(config.primary_color, config.secondary_color, t)
            colors.append(scale_brightness(mixed, config.brightness))
        return colors

    if config.mode == LightingMode.MUSIC:
        level = max(0.08, min(1.0, float(audio_level) * config.music_sensitivity))
        if config.music_style == "dual-tone":
            colors = []
            for i in range(led_count):
                base = config.primary_color if i % 2 == 0 else config.secondary_color
                colors.append(scale_brightness(base, config.brightness * level))
            return colors
        base = lerp_color(config.primary_color, config.secondary_color, level)
        c = scale_brightness(base, config.brightness * level)
        return [c] * led_count

    # LightingMode.AMBILIGHT
    if screen_colors:
        return [
            scale_brightness(screen_colors[i % len(screen_colors)], config.brightness)
            for i in range(led_count)
        ]
    c = scale_brightness(config.primary_color, config.brightness)
    return [c] * led_count


__all__ = [
    "ASSISTANT_STATE_LIGHTING",
    "LIGHTING_PRESETS",
    "LightingConfig",
    "LightingMode",
    "LightingPreset",
    "NAMED_COLORS",
    "RGBColor",
    "VIRTUAL_LED_COUNT",
    "generate_frame_colors",
    "hex_to_rgb",
    "hsv_to_rgb",
    "lerp_color",
    "parse_color",
    "resolve_preset",
    "scale_brightness",
]
