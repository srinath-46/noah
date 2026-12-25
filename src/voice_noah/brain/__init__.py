"""Brain package: Gemini Flash client, Vision screen capture, and tool declarations."""

from voice_noah.brain.gemini_client import (
    DEFAULT_SYSTEM_INSTRUCTION,
    FORBIDDEN_LOCAL_LLM_MODULES,
    BrainError,
    BrainResponse,
    GeminiFlashBrain,
    LLMClientProtocol,
    assert_zero_local_llm_vram,
)
from voice_noah.brain.screen_capture import (
    MSSScreenCapturer,
    ScreenCaptureError,
    ScreenCapturerProtocol,
)
from voice_noah.brain.tools import (
    KNOWN_TOOL_NAMES,
    TOOL_SPECS,
    TOOL_SPEC_BY_NAME,
    ToolSpec,
    build_function_declarations,
    build_gemini_tools,
    extract_response_text,
    extract_tool_calls,
    get_tool_schemas,
    tool_result_to_function_response_payload,
)

__all__ = [
    "BrainError",
    "BrainResponse",
    "DEFAULT_SYSTEM_INSTRUCTION",
    "FORBIDDEN_LOCAL_LLM_MODULES",
    "GeminiFlashBrain",
    "KNOWN_TOOL_NAMES",
    "LLMClientProtocol",
    "MSSScreenCapturer",
    "ScreenCaptureError",
    "ScreenCapturerProtocol",
    "TOOL_SPECS",
    "TOOL_SPEC_BY_NAME",
    "ToolSpec",
    "assert_zero_local_llm_vram",
    "build_function_declarations",
    "build_gemini_tools",
    "extract_response_text",
    "extract_tool_calls",
    "get_tool_schemas",
    "tool_result_to_function_response_payload",
]
