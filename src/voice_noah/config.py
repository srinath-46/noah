"""Typed configuration schema, validation, and YAML/JSON/.env loader for Voice Noah."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
import math
import os
from pathlib import Path
from typing import Any, Literal, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when configuration values or files are invalid or violate invariants."""


def _parse_bool(value: Any, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "1", "yes", "on"}:
            return True
        if norm in {"false", "0", "no", "off"}:
            return False
    raise ConfigError(f"Invalid boolean value for {field_name!r}: {value!r}")


def _parse_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"Invalid integer value for {field_name!r}: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text)
        except ValueError as exc:
            raise ConfigError(f"Invalid integer value for {field_name!r}: {value!r}") from exc
    raise ConfigError(f"Invalid integer value for {field_name!r}: {value!r}")


def _validate_finite_float(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{field_name} must be a finite float, got {value!r}")
    try:
        parsed = float(value)
    except OverflowError as exc:
        raise ConfigError(f"Non-finite float value for {field_name!r}: {value!r}") from exc
    if math.isnan(parsed) or math.isinf(parsed):
        raise ConfigError(f"{field_name} must be finite (not NaN or Inf), got {value!r}")
    return parsed


def _parse_float(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool):
        raise ConfigError(f"Invalid float value for {field_name!r}: {value!r}")
    if isinstance(value, (int, float)):
        try:
            parsed = float(value)
        except OverflowError as exc:
            raise ConfigError(f"Non-finite float value for {field_name!r}: {value!r}") from exc
    elif isinstance(value, str):
        text = value.strip()
        try:
            parsed = float(text)
        except ValueError as exc:
            raise ConfigError(f"Invalid float value for {field_name!r}: {value!r}") from exc
    else:
        raise ConfigError(f"Invalid float value for {field_name!r}: {value!r}")

    if math.isnan(parsed) or math.isinf(parsed):
        raise ConfigError(f"Non-finite float value for {field_name!r}: {value!r}")
    return parsed


def _parse_optional_str(value: Any, *, field_name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    raise ConfigError(f"Invalid string value for {field_name!r}: {value!r}")


def _parse_required_str(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field_name!r} must be a non-empty string, got {value!r}")
    return value.strip()


def _parse_device(value: Any, *, field_name: str) -> int | str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ConfigError(f"Invalid device identifier for {field_name!r}: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return int(stripped)
        except ValueError:
            return stripped
    raise ConfigError(f"Invalid device identifier for {field_name!r}: {value!r}")


def _parse_str_list(value: Any, *, field_name: str) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ConfigError(
                    f"All entries in {field_name!r} must be non-empty strings, got {item!r}"
                )
            out.append(item.strip())
        return out
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ConfigError(f"Invalid JSON list for {field_name!r}: {value!r}") from exc
            return _parse_str_list(parsed, field_name=field_name)
        return [part.strip() for part in stripped.split(",") if part.strip()]
    raise ConfigError(f"Invalid list value for {field_name!r}: {value!r}")


@dataclass(slots=True)
class AudioConfig:
    sample_rate: int = 16000
    frame_samples: int = 512
    input_device: int | str | None = None
    output_device: int | str | None = None

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ConfigError("audio.sample_rate must be > 0")
        if self.frame_samples <= 0:
            raise ConfigError("audio.frame_samples must be > 0")


@dataclass(slots=True)
class WakeWordConfig:
    enabled: bool = True
    model_name: str = "hey_jarvis"
    custom_model_path: str | None = None
    inference_framework: Literal["onnx", "tflite"] = "onnx"
    threshold: float = 0.5
    cooldown_seconds: float = 1.5
    continuous_listening: bool = False

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ConfigError("wake_word.model_name must be non-empty")
        if self.inference_framework not in ("onnx", "tflite"):
            raise ConfigError(
                f"wake_word.inference_framework must be 'onnx' or 'tflite', got {self.inference_framework!r}"
            )
        self.threshold = _validate_finite_float(self.threshold, field_name="wake_word.threshold")
        self.cooldown_seconds = _validate_finite_float(
            self.cooldown_seconds, field_name="wake_word.cooldown_seconds"
        )
        if not (0.0 <= self.threshold <= 1.0):
            raise ConfigError("wake_word.threshold must be between 0.0 and 1.0")
        if self.cooldown_seconds < 0.0:
            raise ConfigError("wake_word.cooldown_seconds must be >= 0.0")


@dataclass(slots=True)
class VADConfig:
    threshold: float = 0.5
    barge_in_threshold: float = 0.6
    barge_in_min_frames: int = 3
    no_speech_timeout_seconds: float = 4.0
    silence_end_seconds: float = 0.8
    max_utterance_seconds: float = 15.0

    def __post_init__(self) -> None:
        self.threshold = _validate_finite_float(self.threshold, field_name="vad.threshold")
        self.barge_in_threshold = _validate_finite_float(
            self.barge_in_threshold, field_name="vad.barge_in_threshold"
        )
        self.no_speech_timeout_seconds = _validate_finite_float(
            self.no_speech_timeout_seconds, field_name="vad.no_speech_timeout_seconds"
        )
        self.silence_end_seconds = _validate_finite_float(
            self.silence_end_seconds, field_name="vad.silence_end_seconds"
        )
        self.max_utterance_seconds = _validate_finite_float(
            self.max_utterance_seconds, field_name="vad.max_utterance_seconds"
        )
        if not (0.0 <= self.threshold <= 1.0):
            raise ConfigError("vad.threshold must be between 0.0 and 1.0")
        if not (0.0 <= self.barge_in_threshold <= 1.0):
            raise ConfigError("vad.barge_in_threshold must be between 0.0 and 1.0")
        if self.barge_in_min_frames < 1:
            raise ConfigError("vad.barge_in_min_frames must be >= 1")
        if self.no_speech_timeout_seconds <= 0.0:
            raise ConfigError("vad.no_speech_timeout_seconds must be > 0.0")
        if self.silence_end_seconds <= 0.0:
            raise ConfigError("vad.silence_end_seconds must be > 0.0")
        if self.max_utterance_seconds <= 0.0:
            raise ConfigError("vad.max_utterance_seconds must be > 0.0")


@dataclass(slots=True)
class STTConfig:
    model_size: str = "small.en"
    device: str = "cuda"
    compute_type: str = "float16"
    language: str = "en"

    def __post_init__(self) -> None:
        if not self.model_size.strip():
            raise ConfigError("stt.model_size must be non-empty")
        if not self.device.strip():
            raise ConfigError("stt.device must be non-empty")
        if not self.compute_type.strip():
            raise ConfigError("stt.compute_type must be non-empty")
        if not self.language.strip():
            raise ConfigError("stt.language must be non-empty")


@dataclass(slots=True)
class BrainConfig:
    api_key: str | None = None
    model: str = "gemini-2.5-flash"
    max_tool_turns: int = 5
    temperature: float = 0.4
    vision_max_width: int = 1280
    vision_jpeg_quality: int = 80
    local_llm_enabled: Literal[False] = False

    def __post_init__(self) -> None:
        if self.local_llm_enabled is not False:
            raise ConfigError(
                "brain.local_llm_enabled=True is forbidden; Voice Noah requires zero local LLM VRAM usage."
            )
        if not self.model.strip():
            raise ConfigError("brain.model must be non-empty")
        if self.max_tool_turns < 1:
            raise ConfigError("brain.max_tool_turns must be >= 1")
        self.temperature = _validate_finite_float(self.temperature, field_name="brain.temperature")
        if not (0.0 <= self.temperature <= 2.0):
            raise ConfigError("brain.temperature must be between 0.0 and 2.0")
        if self.vision_max_width < 64:
            raise ConfigError("brain.vision_max_width must be >= 64")
        if not (1 <= self.vision_jpeg_quality <= 100):
            raise ConfigError("brain.vision_jpeg_quality must be between 1 and 100")


@dataclass(slots=True)
class TTSConfig:
    default_engine: Literal["kokoro", "xtts", "edge"] = "kokoro"
    kokoro_voice: str = "am_michael"
    kokoro_speed: float = 1.0
    voice_clone_enabled: bool = False
    voice_clone_consent_confirmed: bool = False
    voice_clone_reference_wav: str | None = None
    xtts_language: str = "en"
    xtts_device: str = "cuda"

    def __post_init__(self) -> None:
        if self.default_engine not in ("kokoro", "xtts", "edge"):
            raise ConfigError(
                f"tts.default_engine must be 'kokoro', 'xtts', or 'edge', got {self.default_engine!r}"
            )
        if not self.kokoro_voice.strip():
            raise ConfigError("tts.kokoro_voice must be non-empty")
        self.kokoro_speed = _validate_finite_float(
            self.kokoro_speed, field_name="tts.kokoro_speed"
        )
        if self.kokoro_speed <= 0.0:
            raise ConfigError("tts.kokoro_speed must be > 0.0")
        if not self.xtts_language.strip():
            raise ConfigError("tts.xtts_language must be non-empty")
        if not self.xtts_device.strip():
            raise ConfigError("tts.xtts_device must be non-empty")


@dataclass(slots=True)
class RGBConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 6742
    client_name: str = "VoiceNoah"
    lumenrig_bridge_url: str | None = None
    sync_with_assistant_state: bool = True
    update_hz: float = 20.0

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ConfigError("rgb.host must be non-empty")
        if not (1 <= self.port <= 65535):
            raise ConfigError("rgb.port must be between 1 and 65535")
        if not self.client_name.strip():
            raise ConfigError("rgb.client_name must be non-empty")
        self.update_hz = _validate_finite_float(self.update_hz, field_name="rgb.update_hz")
        if self.update_hz <= 0.0:
            raise ConfigError("rgb.update_hz must be > 0.0")


@dataclass(slots=True)
class HUDConfig:
    enabled: bool = True
    action_card_ttl_seconds: float = 3.0
    telemetry_poll_seconds: float = 1.0
    opacity: float = 0.92

    def __post_init__(self) -> None:
        self.action_card_ttl_seconds = _validate_finite_float(
            self.action_card_ttl_seconds, field_name="hud.action_card_ttl_seconds"
        )
        self.telemetry_poll_seconds = _validate_finite_float(
            self.telemetry_poll_seconds, field_name="hud.telemetry_poll_seconds"
        )
        self.opacity = _validate_finite_float(self.opacity, field_name="hud.opacity")
        if self.action_card_ttl_seconds <= 0.0:
            raise ConfigError("hud.action_card_ttl_seconds must be > 0.0")
        if self.telemetry_poll_seconds <= 0.0:
            raise ConfigError("hud.telemetry_poll_seconds must be > 0.0")
        if not (0.1 <= self.opacity <= 1.0):
            raise ConfigError("hud.opacity must be between 0.1 and 1.0")


@dataclass(slots=True)
class SafetyConfig:
    confirmation_timeout_seconds: float = 20.0
    allowed_shell_cwd: str | None = None
    allowed_file_roots: list[str] | None = None
    confirm_destructive_only: bool = False

    def __post_init__(self) -> None:
        self.confirmation_timeout_seconds = _validate_finite_float(
            self.confirmation_timeout_seconds,
            field_name="safety.confirmation_timeout_seconds",
        )
        if self.confirmation_timeout_seconds <= 0.0:
            raise ConfigError("safety.confirmation_timeout_seconds must be > 0.0")


@dataclass(slots=True)
class VoiceNoahConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    wake_word: WakeWordConfig = field(default_factory=WakeWordConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    brain: BrainConfig = field(default_factory=BrainConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    rgb: RGBConfig = field(default_factory=RGBConfig)
    hud: HUDConfig = field(default_factory=HUDConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    log_level: str = "INFO"


_SECTION_TYPES: dict[str, type[Any]] = {
    "audio": AudioConfig,
    "wake_word": WakeWordConfig,
    "vad": VADConfig,
    "stt": STTConfig,
    "brain": BrainConfig,
    "tts": TTSConfig,
    "rgb": RGBConfig,
    "hud": HUDConfig,
    "safety": SafetyConfig,
}

_FIELD_PARSERS: dict[tuple[str, str], Any] = {
    ("audio", "sample_rate"): _parse_int,
    ("audio", "frame_samples"): _parse_int,
    ("audio", "input_device"): _parse_device,
    ("audio", "output_device"): _parse_device,
    ("wake_word", "enabled"): _parse_bool,
    ("wake_word", "model_name"): _parse_required_str,
    ("wake_word", "custom_model_path"): _parse_optional_str,
    ("wake_word", "inference_framework"): _parse_required_str,
    ("wake_word", "threshold"): _parse_float,
    ("wake_word", "cooldown_seconds"): _parse_float,
    ("wake_word", "continuous_listening"): _parse_bool,
    ("vad", "threshold"): _parse_float,
    ("vad", "barge_in_threshold"): _parse_float,
    ("vad", "barge_in_min_frames"): _parse_int,
    ("vad", "no_speech_timeout_seconds"): _parse_float,
    ("vad", "silence_end_seconds"): _parse_float,
    ("vad", "max_utterance_seconds"): _parse_float,
    ("stt", "model_size"): _parse_required_str,
    ("stt", "device"): _parse_required_str,
    ("stt", "compute_type"): _parse_required_str,
    ("stt", "language"): _parse_required_str,
    ("brain", "api_key"): _parse_optional_str,
    ("brain", "model"): _parse_required_str,
    ("brain", "max_tool_turns"): _parse_int,
    ("brain", "temperature"): _parse_float,
    ("brain", "vision_max_width"): _parse_int,
    ("brain", "vision_jpeg_quality"): _parse_int,
    ("brain", "local_llm_enabled"): _parse_bool,
    ("tts", "default_engine"): _parse_required_str,
    ("tts", "kokoro_voice"): _parse_required_str,
    ("tts", "kokoro_speed"): _parse_float,
    ("tts", "voice_clone_enabled"): _parse_bool,
    ("tts", "voice_clone_consent_confirmed"): _parse_bool,
    ("tts", "voice_clone_reference_wav"): _parse_optional_str,
    ("tts", "xtts_language"): _parse_required_str,
    ("tts", "xtts_device"): _parse_required_str,
    ("rgb", "enabled"): _parse_bool,
    ("rgb", "host"): _parse_required_str,
    ("rgb", "port"): _parse_int,
    ("rgb", "client_name"): _parse_required_str,
    ("rgb", "lumenrig_bridge_url"): _parse_optional_str,
    ("rgb", "sync_with_assistant_state"): _parse_bool,
    ("rgb", "update_hz"): _parse_float,
    ("hud", "enabled"): _parse_bool,
    ("hud", "action_card_ttl_seconds"): _parse_float,
    ("hud", "telemetry_poll_seconds"): _parse_float,
    ("hud", "opacity"): _parse_float,
    ("safety", "confirmation_timeout_seconds"): _parse_float,
    ("safety", "allowed_shell_cwd"): _parse_optional_str,
    ("safety", "allowed_file_roots"): _parse_str_list,
    ("safety", "confirm_destructive_only"): _parse_bool,
}


def parse_dotenv(path: Path) -> dict[str, str]:
    """Parse a `.env` file into key/value pairs without mutating `os.environ`."""
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Failed to read .env file {path}: {exc}") from exc

    parsed: dict[str, str] = {}
    for lineno, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            raise ConfigError(f"Malformed line {lineno} in .env file {path}: expected KEY=VALUE")
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            raise ConfigError(f"Empty key on line {lineno} in .env file {path}")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        parsed[key] = value
    return parsed


def _load_structured_file(path: Path) -> dict[str, Any]:
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Failed to read config file {path}: {exc}") from exc

    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            data = json.loads(raw_text) if raw_text.strip() else {}
        except json.JSONDecodeError as exc:
            raise ConfigError(f"Invalid JSON in config file {path}: {exc}") from exc
    elif suffix in (".yaml", ".yml"):
        try:
            data = yaml.safe_load(raw_text) if raw_text.strip() else {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML in config file {path}: {exc}") from exc
    else:
        raise ConfigError(
            f"Unsupported config file extension {path.suffix!r} for {path}; expected .yaml, .yml, or .json"
        )

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Root of config file {path} must be a mapping/object")
    return data


def _build_section(section_name: str, raw_section: Any) -> Any:
    cls = _SECTION_TYPES[section_name]
    if raw_section is None:
        return cls()
    if not isinstance(raw_section, dict):
        raise ConfigError(f"Config section {section_name!r} must be a mapping/object")

    valid_fields = {f.name for f in fields(cls)}
    unknown = set(raw_section.keys()) - valid_fields
    if unknown:
        raise ConfigError(
            f"Unknown keys in config section {section_name!r}: {sorted(unknown)}"
        )

    kwargs: dict[str, Any] = {}
    for key, val in raw_section.items():
        parser = _FIELD_PARSERS[(section_name, key)]
        kwargs[key] = parser(val, field_name=f"{section_name}.{key}")

    return cls(**kwargs)


def _apply_env_overrides(
    raw_sections: dict[str, dict[str, Any]],
    raw_top: dict[str, Any],
    env_map: Mapping[str, str],
) -> None:
    # Standard aliases
    gemini_key = env_map.get("GEMINI_API_KEY") or env_map.get("GOOGLE_API_KEY")
    if gemini_key is not None and gemini_key.strip():
        raw_sections.setdefault("brain", {})["api_key"] = gemini_key.strip()

    openrgb_host = env_map.get("OPENRGB_HOST")
    if openrgb_host is not None and openrgb_host.strip():
        raw_sections.setdefault("rgb", {})["host"] = openrgb_host.strip()

    openrgb_port = env_map.get("OPENRGB_PORT")
    if openrgb_port is not None and openrgb_port.strip():
        raw_sections.setdefault("rgb", {})["port"] = openrgb_port.strip()

    log_level = env_map.get("VOICE_NOAH_LOG_LEVEL")
    if log_level is not None and log_level.strip():
        raw_top["log_level"] = log_level.strip()

    # Structured VOICE_NOAH_<SECTION>__<FIELD> overrides
    prefix = "VOICE_NOAH_"
    for env_key, env_val in env_map.items():
        if not env_key.startswith(prefix) or env_key == "VOICE_NOAH_LOG_LEVEL":
            continue
        remainder = env_key[len(prefix) :]
        if "__" not in remainder:
            continue
        section_part, field_part = remainder.split("__", 1)
        section_name = section_part.lower()
        field_name = field_part.lower()
        if section_name not in _SECTION_TYPES:
            raise ConfigError(
                f"Unknown config section {section_name!r} in environment variable {env_key!r}"
            )
        cls = _SECTION_TYPES[section_name]
        valid_fields = {f.name for f in fields(cls)}
        if field_name not in valid_fields:
            raise ConfigError(
                f"Unknown config field {section_name}.{field_name} in environment variable {env_key!r}"
            )
        raw_sections.setdefault(section_name, {})[field_name] = env_val


def load_config(
    config_path: str | Path | None = None,
    *,
    env_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    auto_discover: bool = True,
) -> VoiceNoahConfig:
    """Load `VoiceNoahConfig` from YAML/JSON, `.env`, and environment variables.

    Precedence (lowest -> highest):
      1. Dataclass defaults
      2. Config file (`config_path` or auto-discovered `config.yaml`/`config.yml`/`config.json`)
      3. `.env` file (`env_path` or auto-discovered `.env` in cwd)
      4. Process environment (`environ` or `os.environ`)
    """
    resolved_config_path: Path | None = None
    if config_path is not None:
        resolved_config_path = Path(config_path)
        if not resolved_config_path.is_file():
            raise ConfigError(f"Config file not found: {resolved_config_path}")
    elif auto_discover:
        for candidate in ("config.yaml", "config.yml", "config.json"):
            cand_path = Path.cwd() / candidate
            if cand_path.is_file():
                resolved_config_path = cand_path
                break

    raw_data: dict[str, Any] = (
        _load_structured_file(resolved_config_path) if resolved_config_path else {}
    )

    valid_top_keys = set(_SECTION_TYPES.keys()) | {"log_level"}
    unknown_top = set(raw_data.keys()) - valid_top_keys
    if unknown_top:
        raise ConfigError(f"Unknown top-level config keys: {sorted(unknown_top)}")

    raw_sections: dict[str, dict[str, Any]] = {}
    for sec in _SECTION_TYPES:
        if sec in raw_data:
            sec_val = raw_data[sec]
            if sec_val is None:
                raw_sections[sec] = {}
            elif isinstance(sec_val, dict):
                raw_sections[sec] = dict(sec_val)
            else:
                raise ConfigError(f"Config section {sec!r} must be a mapping/object")

    raw_top: dict[str, Any] = {}
    if "log_level" in raw_data:
        raw_top["log_level"] = raw_data["log_level"]

    # Merge .env + os.environ
    merged_env: dict[str, str] = {}
    if env_path is not None:
        resolved_env_path = Path(env_path)
        if not resolved_env_path.is_file():
            raise ConfigError(f".env file not found: {resolved_env_path}")
        merged_env.update(parse_dotenv(resolved_env_path))
    elif auto_discover:
        default_env = Path.cwd() / ".env"
        if default_env.is_file():
            merged_env.update(parse_dotenv(default_env))

    active_environ = os.environ if environ is None else environ
    merged_env.update({k: v for k, v in active_environ.items()})

    _apply_env_overrides(raw_sections, raw_top, merged_env)

    built_sections = {
        sec: _build_section(sec, raw_sections.get(sec)) for sec in _SECTION_TYPES
    }
    log_level = _parse_required_str(
        raw_top.get("log_level", "INFO"), field_name="log_level"
    ).upper()

    return VoiceNoahConfig(**built_sections, log_level=log_level)


__all__ = [
    "AudioConfig",
    "BrainConfig",
    "ConfigError",
    "HUDConfig",
    "RGBConfig",
    "STTConfig",
    "SafetyConfig",
    "TTSConfig",
    "VADConfig",
    "VoiceNoahConfig",
    "WakeWordConfig",
    "load_config",
    "parse_dotenv",
]
