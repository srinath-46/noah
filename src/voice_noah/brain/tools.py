"""Gemini-compatible tool declarations, schema builders, and ToolCall extraction helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
import uuid

from voice_noah.events import ScreenFrame, ToolCall, ToolResult


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Declarative metadata and JSON schema for a Voice Noah assistant tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    requires_confirmation: bool = False

    def to_schema_dict(self) -> dict[str, Any]:
        """Return a JSON-schema-compatible function declaration dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="get_system_telemetry",
        description=(
            "Read live Windows PC system telemetry including CPU usage, RAM usage, "
            "and NVIDIA RTX GPU utilization, VRAM usage, and temperature."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        requires_confirmation=False,
    ),
    ToolSpec(
        name="capture_screen",
        description=(
            "Capture the primary desktop monitor as an image so you can read on-screen "
            "errors, code, UI elements, or visual context."
        ),
        parameters={
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Brief reason for capturing the screen (e.g., 'read terminal error').",
                },
            },
            "required": ["reason"],
        },
        requires_confirmation=False,
    ),
    ToolSpec(
        name="launch_app",
        description=(
            "Launch a desktop application or utility directly (for example: notepad, calc, "
            "chrome, vscode, spotify). Shell/script interpreters require confirmation."
        ),
        parameters={
            "type": "object",
            "properties": {
                "app_name": {
                    "type": "string",
                    "description": "Application executable name, alias, or full path to launch.",
                },
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional command-line arguments passed to the application.",
                },
            },
            "required": ["app_name"],
        },
        requires_confirmation=False,
    ),
    ToolSpec(
        name="control_media",
        description="Control active Windows media playback (play/pause, next, previous, stop).",
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "enum": ["play_pause", "next", "previous", "stop"],
                    "description": "Media playback command to send.",
                },
            },
            "required": ["command"],
        },
        requires_confirmation=False,
    ),
    ToolSpec(
        name="control_volume",
        description="Adjust or mute/unmute the Windows master audio volume.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["set", "up", "down", "mute", "unmute"],
                    "description": "Volume action to perform.",
                },
                "level": {
                    "type": "integer",
                    "description": "Target volume percentage (0 to 100) when action is 'set'.",
                },
            },
            "required": ["action"],
        },
        requires_confirmation=False,
    ),
    ToolSpec(
        name="close_app",
        description=(
            "Terminate a running desktop application by name or PID. "
            "Requires explicit user confirmation before execution."
        ),
        parameters={
            "type": "object",
            "properties": {
                "app_name": {
                    "type": "string",
                    "description": "Process name (e.g. 'notepad.exe') or PID string to close.",
                },
            },
            "required": ["app_name"],
        },
        requires_confirmation=True,
    ),
    ToolSpec(
        name="modify_file",
        description=(
            "Write, append, or delete a file on disk. "
            "Requires explicit user confirmation before execution."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Target file path to modify or delete.",
                },
                "operation": {
                    "type": "string",
                    "enum": ["write", "append", "delete"],
                    "description": "File operation to perform.",
                },
                "content": {
                    "type": "string",
                    "description": "Text content for 'write' or 'append' operations.",
                },
            },
            "required": ["path", "operation"],
        },
        requires_confirmation=True,
    ),
    ToolSpec(
        name="run_shell_command",
        description=(
            "Execute a PowerShell command on Windows. "
            "Requires explicit user confirmation before execution."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "PowerShell command line to run after confirmation.",
                },
            },
            "required": ["command"],
        },
        requires_confirmation=True,
    ),
    ToolSpec(
        name="set_rgb_lighting",
        description=(
            "Control LumenRig / OpenRGB ambient PC lighting via presets, modes, colors, "
            "brightness, speed, or resume automatic assistant-state RGB sync."
        ),
        parameters={
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["static", "breathing", "spectrum", "wave", "music", "ambilight"],
                    "description": "Lighting effect mode.",
                },
                "preset": {
                    "type": "string",
                    "description": (
                        "LumenRig preset name (e.g., 'midnight-dev', 'cyber-pulse', "
                        "'solar-ember', 'cinema-ambilight', 'aurora-spectrum', 'stealth-ice')."
                    ),
                },
                "primary_hex": {
                    "type": "string",
                    "description": "Primary RGB color in #RRGGBB hex format.",
                },
                "secondary_hex": {
                    "type": "string",
                    "description": "Secondary RGB color in #RRGGBB hex format.",
                },
                "brightness": {
                    "type": "integer",
                    "description": "Brightness level from 0 to 100.",
                },
                "speed": {
                    "type": "integer",
                    "description": "Animation speed from 1 to 100.",
                },
                "resume_assistant_sync": {
                    "type": "boolean",
                    "description": "When true, resume automatic RGB sync with assistant state.",
                },
            },
            "required": [],
        },
        requires_confirmation=False,
    ),
)

TOOL_SPEC_BY_NAME: dict[str, ToolSpec] = {spec.name: spec for spec in TOOL_SPECS}
KNOWN_TOOL_NAMES: frozenset[str] = frozenset(TOOL_SPEC_BY_NAME.keys())


def get_tool_schemas(specs: tuple[ToolSpec, ...] = TOOL_SPECS) -> list[dict[str, Any]]:
    """Return raw Gemini-compatible JSON-schema function declaration dicts."""
    return [spec.to_schema_dict() for spec in specs]


def build_function_declarations(
    genai_types: Any | None = None,
    specs: tuple[ToolSpec, ...] = TOOL_SPECS,
) -> list[Any]:
    """Build `google.genai.types.FunctionDeclaration` objects (or raw dicts if unavailable)."""
    if genai_types is None:
        try:
            from google.genai import types as imported_types  # type: ignore[import-not-found]

            genai_types = imported_types
        except ImportError:
            return get_tool_schemas(specs)

    fn_decl_cls = getattr(genai_types, "FunctionDeclaration", None)
    if fn_decl_cls is None:
        return get_tool_schemas(specs)

    declarations: list[Any] = []
    for spec in specs:
        try:
            declarations.append(
                fn_decl_cls(
                    name=spec.name,
                    description=spec.description,
                    parameters=spec.parameters,
                )
            )
        except TypeError:
            declarations.append(
                fn_decl_cls(
                    name=spec.name,
                    description=spec.description,
                    parameters_json_schema=spec.parameters,
                )
            )
    return declarations


def build_gemini_tools(
    genai_types: Any | None = None,
    specs: tuple[ToolSpec, ...] = TOOL_SPECS,
) -> list[Any]:
    """Build `google.genai.types.Tool` list (or dict fallback when SDK types are absent)."""
    if genai_types is None:
        try:
            from google.genai import types as imported_types  # type: ignore[import-not-found]

            genai_types = imported_types
        except ImportError:
            return [{"function_declarations": get_tool_schemas(specs)}]

    declarations = build_function_declarations(genai_types=genai_types, specs=specs)
    tool_cls = getattr(genai_types, "Tool", None)
    if tool_cls is None:
        return [{"function_declarations": declarations}]
    return [tool_cls(function_declarations=declarations)]


def _normalize_call_args(raw_args: Any) -> dict[str, Any]:
    if raw_args is None:
        return {}
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if hasattr(raw_args, "to_dict") and callable(raw_args.to_dict):
        converted = raw_args.to_dict()
        if isinstance(converted, Mapping):
            return dict(converted)
    if hasattr(raw_args, "model_dump") and callable(raw_args.model_dump):
        converted = raw_args.model_dump()
        if isinstance(converted, Mapping):
            return dict(converted)
    return {}


def _coerce_single_function_call(raw_fc: Any, index: int) -> ToolCall | None:
    if raw_fc is None:
        return None
    if isinstance(raw_fc, ToolCall):
        return raw_fc

    if isinstance(raw_fc, Mapping):
        name = raw_fc.get("name")
        args = raw_fc.get("args") if "args" in raw_fc else raw_fc.get("arguments")
        call_id = raw_fc.get("id") or raw_fc.get("call_id")
    else:
        name = getattr(raw_fc, "name", None)
        args = getattr(raw_fc, "args", None)
        if args is None:
            args = getattr(raw_fc, "arguments", None)
        call_id = getattr(raw_fc, "id", None) or getattr(raw_fc, "call_id", None)

    if not name or not isinstance(name, str):
        return None

    resolved_id = (
        str(call_id).strip()
        if call_id is not None and str(call_id).strip()
        else f"call_{index}_{uuid.uuid4().hex[:8]}"
    )
    return ToolCall(
        call_id=resolved_id,
        name=name.strip(),
        arguments=_normalize_call_args(args),
    )


def extract_tool_calls(response: Any) -> list[ToolCall]:
    """Extract structured `ToolCall` instances from a Gemini response object."""
    if response is None:
        return []

    raw_calls: list[Any] = []

    # Prefer candidate content parts when available to avoid duplicating response.function_calls.
    candidates = getattr(response, "candidates", None)
    if candidates:
        first_candidate = candidates[0]
        content = getattr(first_candidate, "content", None)
        parts = getattr(content, "parts", None) if content is not None else None
        if parts:
            for part in parts:
                fc = part.get("function_call") if isinstance(part, Mapping) else getattr(part, "function_call", None)
                if fc is not None:
                    raw_calls.append(fc)

    if not raw_calls:
        top_level_calls = (
            response.get("function_calls")
            if isinstance(response, Mapping)
            else getattr(response, "function_calls", None)
        )
        if top_level_calls:
            raw_calls.extend(top_level_calls)

    parsed: list[ToolCall] = []
    for idx, raw_fc in enumerate(raw_calls):
        call = _coerce_single_function_call(raw_fc, idx)
        if call is not None:
            parsed.append(call)
    return parsed


def extract_response_text(response: Any) -> str:
    """Safely extract text from a Gemini response without crashing on function-call turns."""
    if response is None:
        return ""

    if isinstance(response, Mapping):
        text_val = response.get("text")
        if isinstance(text_val, str) and text_val.strip():
            return text_val.strip()

    try:
        direct_text = getattr(response, "text", None)
        if isinstance(direct_text, str) and direct_text.strip():
            return direct_text.strip()
    except (ValueError, AttributeError):
        pass

    candidates = getattr(response, "candidates", None)
    if candidates:
        first_candidate = candidates[0]
        content = getattr(first_candidate, "content", None)
        parts = getattr(content, "parts", None) if content is not None else None
        if parts:
            chunks: list[str] = []
            for part in parts:
                part_text = part.get("text") if isinstance(part, Mapping) else getattr(part, "text", None)
                if isinstance(part_text, str) and part_text.strip():
                    chunks.append(part_text.strip())
            if chunks:
                return "\n".join(chunks)

    return ""


def tool_result_to_function_response_payload(result: ToolResult) -> dict[str, Any]:
    """Convert `ToolResult` into a JSON-serializable payload for Gemini `FunctionResponse`."""
    payload: dict[str, Any] = {
        "call_id": result.call_id,
        "name": result.name,
        "status": result.status,
        "output": dict(result.output) if isinstance(result.output, Mapping) else {},
    }
    if result.prompt_message:
        payload["prompt_message"] = result.prompt_message
    if isinstance(result.image, ScreenFrame):
        payload["image_attached"] = True
        payload["image_metadata"] = {
            "mime_type": result.image.mime_type,
            "width": result.image.width,
            "height": result.image.height,
            "byte_length": len(result.image.data),
        }
    return payload


__all__ = [
    "KNOWN_TOOL_NAMES",
    "TOOL_SPECS",
    "TOOL_SPEC_BY_NAME",
    "ToolSpec",
    "build_function_declarations",
    "build_gemini_tools",
    "extract_response_text",
    "extract_tool_calls",
    "get_tool_schemas",
    "tool_result_to_function_response_payload",
]
