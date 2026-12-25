"""Unit tests for M3: Gemini Flash Brain, Vision screen capture, tools, and zero local LLM."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from voice_noah.brain import (
    FORBIDDEN_LOCAL_LLM_MODULES,
    KNOWN_TOOL_NAMES,
    TOOL_SPEC_BY_NAME,
    BrainError,
    BrainResponse,
    GeminiFlashBrain,
    LLMClientProtocol,
    MSSScreenCapturer,
    ScreenCaptureError,
    ScreenCapturerProtocol,
    assert_zero_local_llm_vram,
    build_gemini_tools,
    extract_response_text,
    extract_tool_calls,
    get_tool_schemas,
    tool_result_to_function_response_payload,
)
from voice_noah.config import BrainConfig, VoiceNoahConfig
from voice_noah.events import CardStatus, EventBus, ScreenFrame, ToolCall, ToolResult


# ---------------------------------------------------------------------------
# Lightweight fake google.genai / mss / PIL helpers for offline testing
# ---------------------------------------------------------------------------


@dataclass
class _FakePart:
    text: str | None = None
    inline_data: Any | None = None
    function_call: Any | None = None
    function_response: Any | None = None

    @classmethod
    def from_text(cls, *, text: str) -> _FakePart:
        return cls(text=text)

    @classmethod
    def from_bytes(cls, *, data: bytes, mime_type: str) -> _FakePart:
        return cls(inline_data=SimpleNamespace(data=data, mime_type=mime_type))

    @classmethod
    def from_function_response(cls, *, name: str, response: dict[str, Any]) -> _FakePart:
        return cls(function_response=SimpleNamespace(name=name, response=response))

    @classmethod
    def from_function_call(cls, *, name: str, args: dict[str, Any]) -> _FakePart:
        return cls(function_call=SimpleNamespace(name=name, args=args))


@dataclass
class _FakeContent:
    role: str
    parts: list[Any]


class _FakeFunctionDeclaration:
    def __init__(self, *, name: str, description: str, parameters: dict[str, Any]) -> None:
        self.name = name
        self.description = description
        self.parameters = parameters


class _FakeTool:
    def __init__(self, *, function_declarations: list[Any]) -> None:
        self.function_declarations = function_declarations


class _FakeGenerateContentConfig:
    def __init__(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)


def _make_fake_genai_types() -> SimpleNamespace:
    return SimpleNamespace(
        Part=_FakePart,
        Content=_FakeContent,
        FunctionDeclaration=_FakeFunctionDeclaration,
        Tool=_FakeTool,
        GenerateContentConfig=_FakeGenerateContentConfig,
    )


class _FakeModels:
    def __init__(self, scripted_outcomes: list[Any]) -> None:
        self._outcomes = list(scripted_outcomes)
        self.calls: list[dict[str, Any]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: list[Any],
        config: Any,
    ) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._outcomes:
            raise AssertionError("Unexpected extra generate_content call in test.")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _FakeGenAIClient:
    def __init__(self, scripted_outcomes: list[Any]) -> None:
        self.models = _FakeModels(scripted_outcomes)


def _text_response(text: str) -> SimpleNamespace:
    part = _FakePart(text=text)
    content = _FakeContent(role="model", parts=[part])
    return SimpleNamespace(
        text=text,
        function_calls=[],
        candidates=[SimpleNamespace(content=content)],
    )


def _function_call_response(*calls: tuple[str, dict[str, Any], str | None]) -> SimpleNamespace:
    parts = []
    fn_calls = []
    for name, args, call_id in calls:
        fc = SimpleNamespace(id=call_id, name=name, args=args)
        fn_calls.append(fc)
        parts.append(_FakePart(function_call=fc))
    content = _FakeContent(role="model", parts=parts)

    class _NoTextResponse:
        def __init__(self) -> None:
            self.function_calls = fn_calls
            self.candidates = [SimpleNamespace(content=content)]

        @property
        def text(self) -> str:
            raise ValueError("Response contains function_call, not text")

    return _NoTextResponse()


# ---------------------------------------------------------------------------
# Tool schemas & helpers tests
# ---------------------------------------------------------------------------


def test_tool_declarations_cover_all_canonical_tools_and_safety_flags() -> None:
    expected_direct = {
        "get_system_telemetry",
        "capture_screen",
        "launch_app",
        "control_media",
        "control_volume",
        "set_rgb_lighting",
    }
    expected_gated = {"close_app", "modify_file", "run_shell_command"}

    assert KNOWN_TOOL_NAMES == (expected_direct | expected_gated)
    for name in expected_direct:
        assert TOOL_SPEC_BY_NAME[name].requires_confirmation is False
    for name in expected_gated:
        assert TOOL_SPEC_BY_NAME[name].requires_confirmation is True

    schemas = get_tool_schemas()
    assert len(schemas) == 9
    assert {s["name"] for s in schemas} == KNOWN_TOOL_NAMES

    fake_types = _make_fake_genai_types()
    built = build_gemini_tools(fake_types)
    assert len(built) == 1
    assert isinstance(built[0], _FakeTool)
    assert len(built[0].function_declarations) == 9


def test_extract_tool_calls_avoids_duplication_and_payload_strips_raw_bytes() -> None:
    response = _function_call_response(
        ("capture_screen", {"reason": "check error"}, "fc-1"),
        ("get_system_telemetry", {}, None),
    )
    extracted = extract_tool_calls(response)
    assert len(extracted) == 2
    assert extracted[0] == ToolCall(
        call_id="fc-1",
        name="capture_screen",
        arguments={"reason": "check error"},
    )
    assert extracted[1].name == "get_system_telemetry"
    assert extracted[1].call_id.startswith("call_1_")
    assert extract_response_text(response) == ""

    frame = ScreenFrame(data=b"\xff\xd8\xff\xe0fake-jpeg", mime_type="image/jpeg", width=1280, height=720)
    result = ToolResult(
        call_id="fc-1",
        name="capture_screen",
        status="executed",
        output={"captured": True},
        image=frame,
    )
    payload = tool_result_to_function_response_payload(result)
    assert payload["image_attached"] is True
    assert payload["image_metadata"]["width"] == 1280
    assert payload["image_metadata"]["byte_length"] == len(frame.data)
    assert b"fake-jpeg" not in repr(payload).encode("utf-8")


# ---------------------------------------------------------------------------
# Screen capture tests (lazy mss + PIL.Image)
# ---------------------------------------------------------------------------


def test_mss_screen_capturer_resizes_proportionally_and_encodes(monkeypatch: pytest.MonkeyPatch) -> None:
    saved_calls: list[dict[str, Any]] = []

    class _FakePILImageObj:
        def __init__(self, width: int, height: int, mode: str = "RGB") -> None:
            self.width = width
            self.height = height
            self.mode = mode

        def resize(self, size: tuple[int, int], _resample: Any) -> _FakePILImageObj:
            return _FakePILImageObj(size[0], size[1], self.mode)

        def convert(self, mode: str) -> _FakePILImageObj:
            return _FakePILImageObj(self.width, self.height, mode)

        def save(self, buf: Any, *, format: str, **kwargs: Any) -> None:
            saved_calls.append({"format": format, "kwargs": kwargs, "size": (self.width, self.height)})
            buf.write(b"ENCODED_JPEG_BYTES")

    class _FakeImageModule:
        class Resampling:
            LANCZOS = 1

        @staticmethod
        def frombytes(mode: str, size: tuple[int, int], data: bytes, *args: Any) -> _FakePILImageObj:
            assert mode == "RGB"
            assert size == (2560, 1440)
            assert data == b"\x00" * 16
            return _FakePILImageObj(size[0], size[1], mode)

    class _FakeMSSContext:
        monitors = [
            {"left": 0, "top": 0, "width": 2560, "height": 1440},
            {"left": 0, "top": 0, "width": 2560, "height": 1440},
        ]

        def __enter__(self) -> _FakeMSSContext:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def grab(self, monitor: dict[str, int]) -> SimpleNamespace:
            assert monitor["width"] == 2560
            return SimpleNamespace(size=(2560, 1440), bgra=b"\x00" * 16)

    fake_mss_mod = ModuleType("mss")
    fake_mss_mod.mss = lambda: _FakeMSSContext()  # type: ignore[attr-defined]

    fake_pil_pkg = ModuleType("PIL")
    fake_pil_pkg.Image = _FakeImageModule  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mss", fake_mss_mod)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil_pkg)
    monkeypatch.setitem(sys.modules, "PIL.Image", _FakeImageModule)

    capturer = MSSScreenCapturer()
    assert isinstance(capturer, ScreenCapturerProtocol)

    frame = capturer.capture_png_or_jpeg(max_width=1280, quality=85)
    assert frame.mime_type == "image/jpeg"
    assert frame.width == 1280
    assert frame.height == 720
    assert frame.data == b"ENCODED_JPEG_BYTES"
    assert saved_calls[0]["format"] == "JPEG"
    assert saved_calls[0]["kwargs"]["quality"] == 85


def test_mss_screen_capturer_missing_dependency_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "mss", None)
    capturer = MSSScreenCapturer()
    with pytest.raises(ScreenCaptureError, match="mss"):
        capturer.capture_png_or_jpeg()


# ---------------------------------------------------------------------------
# GeminiFlashBrain tests (AC3)
# ---------------------------------------------------------------------------


def test_gemini_brain_text_response_via_lazy_google_genai_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_types = _make_fake_genai_types()
    fake_client = _FakeGenAIClient([_text_response("All systems nominal, Tobi.")])
    captured_keys: list[str] = []

    fake_genai_mod = ModuleType("google.genai")
    fake_genai_mod.types = fake_types  # type: ignore[attr-defined]

    def _make_client(*, api_key: str) -> _FakeGenAIClient:
        captured_keys.append(api_key)
        return fake_client

    fake_genai_mod.Client = _make_client  # type: ignore[attr-defined]
    fake_google_pkg = ModuleType("google")
    fake_google_pkg.genai = fake_genai_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google_pkg)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
    monkeypatch.setenv("GEMINI_API_KEY", "test-free-tier-key")

    brain = GeminiFlashBrain(BrainConfig())
    assert isinstance(brain, LLMClientProtocol)

    resp = brain.generate(
        "Status report?",
        history=[{"role": "user", "text": "Hey Noah"}, {"role": "model", "text": "Online."}],
    )

    assert isinstance(resp, BrainResponse)
    assert resp.text == "All systems nominal, Tobi."
    assert resp.tool_calls == []
    assert resp.used_vision is False
    assert resp.pending_confirmation_token is None
    assert resp.error is None
    assert captured_keys == ["test-free-tier-key"]
    assert fake_client.models.calls[0]["model"] == "gemini-2.5-flash"
    assert len(fake_client.models.calls[0]["contents"]) == 3


def test_gemini_brain_direct_vision_screen_capture_input() -> None:
    fake_types = _make_fake_genai_types()
    fake_client = _FakeGenAIClient(
        [_text_response("Your terminal shows ModuleNotFoundError for psutil.")]
    )
    brain = GeminiFlashBrain(
        BrainConfig(api_key="test-key"),
        client=fake_client,
        genai_types=fake_types,
    )
    frame = ScreenFrame(data=b"\xff\xd8\xffSCREEN", mime_type="image/jpeg", width=1280, height=720)

    resp = brain.generate("What error is on my screen?", image=frame)

    assert resp.used_vision is True
    assert "ModuleNotFoundError" in resp.text
    sent_parts = fake_client.models.calls[0]["contents"][0].parts
    assert any(
        getattr(p, "inline_data", None) is not None
        and p.inline_data.data == b"\xff\xd8\xffSCREEN"
        and p.inline_data.mime_type == "image/jpeg"
        for p in sent_parts
    )


def test_gemini_brain_mid_turn_capture_screen_attaches_vision_bytes() -> None:
    fake_types = _make_fake_genai_types()
    captured_frame = ScreenFrame(
        data=b"\x89PNG\r\nSCREEN_BYTES",
        mime_type="image/png",
        width=1280,
        height=720,
    )
    fake_client = _FakeGenAIClient(
        [
            _function_call_response(
                ("capture_screen", {"reason": "inspect build failure"}, "call-screen-1")
            ),
            _text_response("Line 42 has a missing colon in app.py."),
        ]
    )
    brain = GeminiFlashBrain(
        BrainConfig(api_key="test-key"),
        client=fake_client,
        genai_types=fake_types,
    )

    def executor(call: ToolCall) -> ToolResult:
        assert call.name == "capture_screen"
        assert call.arguments == {"reason": "inspect build failure"}
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            status="executed",
            output={"captured": True},
            image=captured_frame,
        )

    resp = brain.generate("Can you check what broke on my screen?", tool_executor=executor)

    assert resp.text == "Line 42 has a missing colon in app.py."
    assert resp.used_vision is True
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "capture_screen"
    assert len(fake_client.models.calls) == 2

    # Second turn contents must include both the function_response and the ScreenFrame image bytes.
    second_turn_contents = fake_client.models.calls[1]["contents"]
    tool_reply_parts = second_turn_contents[-1].parts
    assert any(
        getattr(p, "function_response", None) is not None
        and p.function_response.name == "capture_screen"
        for p in tool_reply_parts
    )
    assert any(
        getattr(p, "inline_data", None) is not None
        and p.inline_data.data == b"\x89PNG\r\nSCREEN_BYTES"
        and p.inline_data.mime_type == "image/png"
        for p in tool_reply_parts
    )


def test_gemini_brain_multi_turn_tool_calling_loop() -> None:
    fake_types = _make_fake_genai_types()
    fake_client = _FakeGenAIClient(
        [
            _function_call_response(("get_system_telemetry", {}, "c1")),
            _function_call_response(("set_rgb_lighting", {"preset": "cyber-pulse"}, "c2")),
            _text_response("CPU is at 18% and LumenRig is now set to cyber-pulse."),
        ]
    )
    brain = GeminiFlashBrain(
        BrainConfig(api_key="test-key", max_tool_turns=5),
        client=fake_client,
        genai_types=fake_types,
    )
    executed_names: list[str] = []

    def executor(call: ToolCall) -> ToolResult:
        executed_names.append(call.name)
        if call.name == "get_system_telemetry":
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                status="executed",
                output={"cpu_percent": 18.0, "vram_used_mb": 420.0},
            )
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            status="executed",
            output={"preset": "cyber-pulse"},
        )

    resp = brain.generate("Check telemetry and switch lights to cyber pulse.", tool_executor=executor)

    assert executed_names == ["get_system_telemetry", "set_rgb_lighting"]
    assert len(resp.tool_calls) == 2
    assert len(resp.tool_results) == 2
    assert resp.used_vision is False
    assert resp.pending_confirmation_token is None
    assert "cyber-pulse" in resp.text
    assert len(fake_client.models.calls) == 3


def test_gemini_brain_exits_immediately_on_confirmation_required() -> None:
    fake_types = _make_fake_genai_types()
    # Even if a second response is queued, GeminiFlashBrain must NOT call Gemini again.
    fake_client = _FakeGenAIClient(
        [
            _function_call_response(
                ("close_app", {"app_name": "notepad.exe"}, "c-close"),
                ("set_rgb_lighting", {"preset": "stealth-ice"}, "c-after"),
            ),
            _text_response("Should never be reached."),
        ]
    )
    brain = GeminiFlashBrain(
        BrainConfig(api_key="test-key"),
        client=fake_client,
        genai_types=fake_types,
    )
    executed_names: list[str] = []

    def executor(call: ToolCall) -> ToolResult:
        executed_names.append(call.name)
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            status="confirmation_required",
            confirmation_token="confirm-tok-42",
            prompt_message="Confirm closing notepad.exe?",
        )

    resp = brain.generate("Close Notepad.", tool_executor=executor)

    assert executed_names == ["close_app"]
    assert len(fake_client.models.calls) == 1
    assert resp.pending_confirmation_token == "confirm-tok-42"
    assert resp.prompt_message == "Confirm closing notepad.exe?"
    assert resp.text == "Confirm closing notepad.exe?"


def test_gemini_brain_max_tool_turns_exceeded_recovers_or_raises() -> None:
    fake_types = _make_fake_genai_types()
    looping_client = _FakeGenAIClient(
        [
            _function_call_response(("get_system_telemetry", {}, "c1")),
            _function_call_response(("get_system_telemetry", {}, "c2")),
        ]
    )
    bus = EventBus()
    cards: list[Any] = []
    bus.subscribe("card_emitted", cards.append)

    brain = GeminiFlashBrain(
        BrainConfig(api_key="test-key", max_tool_turns=2),
        client=looping_client,
        genai_types=fake_types,
        event_bus=bus,
    )

    resp = brain.generate(
        "Keep checking.",
        tool_executor=lambda c: ToolResult(c.call_id, c.name, "executed", {"ok": True}),
    )
    assert resp.error is not None
    assert resp.error.code == "tool_loop_exceeded"
    assert len(cards) == 1
    assert cards[0].status == CardStatus.ERROR

    fresh_loop = _FakeGenAIClient([_function_call_response(("get_system_telemetry", {}, "c1"))])
    strict_brain = GeminiFlashBrain(
        BrainConfig(api_key="test-key", max_tool_turns=1),
        client=fresh_loop,
        genai_types=fake_types,
        raise_on_error=True,
    )
    with pytest.raises(BrainError) as strict_exc:
        strict_brain.generate(
            "Keep checking.",
            tool_executor=lambda c: ToolResult(c.call_id, c.name, "executed", {"ok": True}),
        )
    assert strict_exc.value.code == "tool_loop_exceeded"


def test_gemini_brain_handles_missing_key_429_and_network_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    bus = EventBus()
    emitted_cards: list[Any] = []
    bus.subscribe("card_emitted", emitted_cards.append)

    # 1. Missing API key does NOT crash startup and recovers cleanly on generate()
    no_key_brain = GeminiFlashBrain(BrainConfig(api_key=None), event_bus=bus)
    missing_resp = no_key_brain.generate("Hello")
    assert missing_resp.error is not None
    assert missing_resp.error.code == "missing_api_key"
    assert emitted_cards[-1].status == CardStatus.ERROR

    with pytest.raises(BrainError) as missing_exc:
        no_key_brain.generate("Hello", raise_on_error=True)
    assert missing_exc.value.code == "missing_api_key"

    # 2. HTTP 429 rate-limit recovery
    class _RateLimitAPIError(Exception):
        def __init__(self) -> None:
            super().__init__("429 RESOURCE_EXHAUSTED: Quota exceeded")
            self.code = 429

    rate_client = _FakeGenAIClient([_RateLimitAPIError()])
    rate_brain = GeminiFlashBrain(
        BrainConfig(api_key="test-key"),
        client=rate_client,
        genai_types=_make_fake_genai_types(),
        event_bus=bus,
    )
    rate_resp = rate_brain.generate("Hello")
    assert rate_resp.error is not None
    assert rate_resp.error.code == "rate_limited"
    assert rate_resp.error.status_code == 429
    assert rate_resp.error.retryable is True
    assert emitted_cards[-1].status == CardStatus.ERROR

    # 3. Network failure recovery
    net_client = _FakeGenAIClient([ConnectionError("DNS resolution failed")])
    net_brain = GeminiFlashBrain(
        BrainConfig(api_key="test-key"),
        client=net_client,
        genai_types=_make_fake_genai_types(),
        event_bus=bus,
    )
    net_resp = net_brain.generate("Hello")
    assert net_resp.error is not None
    assert net_resp.error.code == "network_error"
    assert net_resp.error.retryable is True
    assert emitted_cards[-1].status == CardStatus.ERROR


def test_zero_local_llm_vram_and_lazy_import_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = VoiceNoahConfig()
    assert cfg.brain.local_llm_enabled is False
    assert_zero_local_llm_vram(cfg)

    # Importing/reloading voice_noah.brain must not eagerly import heavy SDKs or local LLM modules
    import voice_noah.brain as brain_pkg

    for optional_mod in ("google.genai", "mss", "PIL", *FORBIDDEN_LOCAL_LLM_MODULES):
        monkeypatch.delitem(sys.modules, optional_mod, raising=False)
    importlib.reload(brain_pkg)
    for optional_mod in ("google.genai", "mss", "PIL", *FORBIDDEN_LOCAL_LLM_MODULES):
        assert optional_mod not in sys.modules

    # Forged BrainConfig with local_llm_enabled=True must be rejected by invariant check
    forged = SimpleNamespace(local_llm_enabled=True)
    with pytest.raises(BrainError) as forged_exc:
        assert_zero_local_llm_vram(forged)  # type: ignore[arg-type]
    assert forged_exc.value.code == "local_llm_forbidden"

    # Injecting any forbidden local LLM module into sys.modules must fail Brain execution
    for forbidden in ("ollama", "llama_cpp", "vllm", "ctransformers", "AutoModelForCausalLM"):
        monkeypatch.setitem(sys.modules, forbidden, ModuleType(forbidden))
        with pytest.raises(BrainError) as mod_exc:
            assert_zero_local_llm_vram(cfg)
        assert mod_exc.value.code == "local_llm_forbidden"
        monkeypatch.delitem(sys.modules, forbidden, raising=False)
