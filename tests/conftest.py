"""Shared pytest configuration and fixtures for Voice Noah."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

# Ensure `src/` is importable even if `voice-noah` is not editable-installed.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from voice_noah.actions.policy import SafetyPolicy  # noqa: E402
from voice_noah.config import SafetyConfig, VoiceNoahConfig  # noqa: E402
from voice_noah.events import EventBus, ToolCall  # noqa: E402


@pytest.fixture
def project_root() -> Path:
    return _PROJECT_ROOT


@pytest.fixture
def fresh_event_bus() -> EventBus:
    return EventBus()


@pytest.fixture
def default_config() -> VoiceNoahConfig:
    return VoiceNoahConfig()


@pytest.fixture
def safety_policy() -> SafetyPolicy:
    return SafetyPolicy(SafetyConfig())


@pytest.fixture
def sample_tool_call() -> ToolCall:
    return ToolCall(
        call_id="call-001",
        name="close_app",
        arguments={"app_name": "notepad.exe"},
    )
