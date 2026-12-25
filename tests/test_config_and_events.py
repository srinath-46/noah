"""Unit tests for M1: Config, EventBus, shared contracts, and SafetyPolicy."""

from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import sys
import threading

import pytest

from voice_noah.actions.policy import (
    CONFIRMATION_REQUIRED_CATEGORIES,
    DIRECT_CATEGORIES,
    SafetyPolicy,
    is_protected_process,
    is_shell_or_script_interpreter,
)
from voice_noah.config import (
    BrainConfig,
    ConfigError,
    SafetyConfig,
    VoiceNoahConfig,
    load_config,
)
from voice_noah.events import (
    ActionCard,
    ActionCategory,
    AssistantState,
    CardStatus,
    EventBus,
    PendingConfirmation,
    ScreenFrame,
    TelemetrySnapshot,
    ToolCall,
    ToolResult,
    WaveformFrame,
)


def test_no_local_llm_dependencies_in_manifests(project_root: Path) -> None:
    forbidden = ("ollama", "llama_cpp", "llama-cpp", "vllm", "ctransformers", "AutoModelForCausalLM")
    for manifest_name in ("pyproject.toml", "requirements.txt"):
        content = (project_root / manifest_name).read_text(encoding="utf-8").lower()
        for pkg in forbidden:
            assert pkg.lower() not in content, f"Forbidden local LLM package {pkg!r} found in {manifest_name}"


def test_m1_init_files_do_not_eagerly_import_m2_to_m5() -> None:
    forbidden_submodules = (
        "voice_noah.audio",
        "voice_noah.brain",
        "voice_noah.tts",
        "voice_noah.rgb",
        "voice_noah.hud",
        "voice_noah.app",
        "voice_noah.main",
        "voice_noah.actions.telemetry",
        "voice_noah.actions.pc_control",
        "voice_noah.actions.executor",
    )
    # Remove any accidentally preloaded modules before importing M1 packages
    for mod in list(sys.modules):
        if mod in forbidden_submodules or any(mod.startswith(f"{s}.") for s in forbidden_submodules):
            del sys.modules[mod]

    import voice_noah
    import voice_noah.actions

    importlib.reload(voice_noah)
    importlib.reload(voice_noah.actions)

    for mod in forbidden_submodules:
        assert mod not in sys.modules, f"{mod} should not be eagerly imported by M1 __init__.py"


def test_config_defaults_and_zero_local_llm_invariant() -> None:
    cfg = load_config(environ={}, auto_discover=False)
    assert isinstance(cfg, VoiceNoahConfig)
    assert cfg.audio.sample_rate == 16000
    assert cfg.audio.frame_samples == 512
    assert cfg.wake_word.model_name == "hey_jarvis"
    assert cfg.wake_word.inference_framework == "onnx"
    assert cfg.brain.model == "gemini-2.5-flash"
    assert cfg.brain.local_llm_enabled is False
    assert cfg.tts.default_engine == "kokoro"
    assert cfg.tts.voice_clone_enabled is False
    assert cfg.tts.voice_clone_consent_confirmed is False
    assert cfg.rgb.host == "127.0.0.1"
    assert cfg.rgb.port == 6742
    assert cfg.hud.action_card_ttl_seconds == 3.0
    assert cfg.safety.confirmation_timeout_seconds == 20.0


@pytest.mark.parametrize("bad_value", [True, 1, "true", "yes"])
def test_config_rejects_local_llm_enabled(tmp_path: Path, bad_value: object) -> None:
    with pytest.raises(ConfigError):
        BrainConfig(local_llm_enabled=bad_value)  # type: ignore[arg-type]

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(f"brain:\n  local_llm_enabled: {json.dumps(bad_value)}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(config_path=cfg_file, environ={}, auto_discover=False)

    with pytest.raises(ConfigError):
        load_config(
            environ={"VOICE_NOAH_BRAIN__LOCAL_LLM_ENABLED": str(bad_value)},
            auto_discover=False,
        )


def test_config_loads_yaml_json_dotenv_and_env_precedence(tmp_path: Path) -> None:
    cfg_yaml = tmp_path / "config.yaml"
    cfg_yaml.write_text(
        """
log_level: debug
wake_word:
  model_name: alexa
  custom_model_path: C:/models/noah.onnx
  inference_framework: onnx
rgb:
  host: 127.0.0.1
  port: 6743
tts:
  default_engine: kokoro
  kokoro_voice: af_heart
""",
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text(
        """
# Comment line
GEMINI_API_KEY=from-dotenv-key
OPENRGB_PORT=6744
VOICE_NOAH_HUD__OPACITY=0.85
""",
        encoding="utf-8",
    )

    cfg = load_config(
        config_path=cfg_yaml,
        env_path=env_file,
        environ={"OPENRGB_PORT": "6745", "VOICE_NOAH_TTS__KOKORO_SPEED": "1.15"},
        auto_discover=False,
    )
    assert cfg.log_level == "DEBUG"
    assert cfg.wake_word.model_name == "alexa"
    assert cfg.wake_word.custom_model_path == "C:/models/noah.onnx"
    assert cfg.brain.api_key == "from-dotenv-key"
    assert cfg.rgb.port == 6745  # process env overrides .env and yaml
    assert cfg.hud.opacity == pytest.approx(0.85)
    assert cfg.tts.kokoro_voice == "af_heart"
    assert cfg.tts.kokoro_speed == pytest.approx(1.15)

    # Also verify JSON support and empty GEMINI_API_KEY remaining None
    cfg_json = tmp_path / "config.json"
    cfg_json.write_text(json.dumps({"brain": {"max_tool_turns": 3}}), encoding="utf-8")
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("GEMINI_API_KEY=\n", encoding="utf-8")

    cfg2 = load_config(config_path=cfg_json, env_path=empty_env, environ={}, auto_discover=False)
    assert cfg2.brain.max_tool_turns == 3
    assert cfg2.brain.api_key is None


def test_config_rejects_typos_and_invalid_ranges(tmp_path: Path) -> None:
    # Boolean typo should not silently become True
    with pytest.raises(ConfigError):
        load_config(
            environ={"VOICE_NOAH_WAKE_WORD__ENABLED": "fasle"},
            auto_discover=False,
        )

    # Unknown config key should fail loudly
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("brain:\n  local_llm_enable: true\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(config_path=bad_yaml, environ={}, auto_discover=False)

    # Out-of-range port
    with pytest.raises(ConfigError):
        load_config(environ={"OPENRGB_PORT": "70000"}, auto_discover=False)


def test_event_dataclasses_and_action_card_expiry() -> None:
    card = ActionCard(
        card_id="c1",
        title="Volume",
        detail="Set to 50%",
        status=CardStatus.SUCCESS,
        created_at=10.0,
        ttl_seconds=3.0,
    )
    assert card.is_expired(12.99) is False
    assert card.is_expired(13.0) is True

    pending_card = ActionCard(
        card_id="c2",
        title="Confirm",
        detail="Close Notepad?",
        status=CardStatus.PENDING_CONFIRM,
        created_at=10.0,
        ttl_seconds=3.0,
        confirmation_token="tok-1",
    )
    assert pending_card.is_expired(1000.0) is False

    wf = WaveformFrame(
        samples=[-0.5, 0.25, 1.8, math.nan, math.inf],
        rms=2.5,
        source="mic",
    )
    assert wf.samples == [0.0, 0.25, 1.0, 0.0, 0.0]
    assert wf.rms == 1.0

    frame = ScreenFrame(data=b"\xff\xd8\xff", mime_type="image/jpeg", width=1280, height=720)
    call = ToolCall(call_id="tc1", name="capture_screen", arguments={"reason": "read error"})
    result = ToolResult(call_id="tc1", name="capture_screen", status="executed", image=frame)
    snap = TelemetrySnapshot(
        cpu_percent=18.5,
        ram_percent=42.0,
        ram_used_gb=13.4,
        ram_total_gb=32.0,
        gpu_name="NVIDIA GeForce RTX 3060 Ti",
        gpu_util_percent=12.0,
        vram_used_mb=512.0,
        vram_total_mb=8192.0,
        gpu_temp_c=45.0,
    )
    assert result.image is frame
    assert call.name == "capture_screen"
    assert snap.vram_total_mb == 8192.0


def test_event_bus_pubsub_isolation_and_thread_safety(fresh_event_bus: EventBus) -> None:
    seen: list[tuple[object, ...]] = []

    def bad_listener(*_args: object) -> None:
        raise RuntimeError("listener boom")

    def good_listener(old: AssistantState, new: AssistantState) -> None:
        seen.append((old, new))

    fresh_event_bus.subscribe("state_changed", bad_listener)
    unsub = fresh_event_bus.subscribe("state_changed", good_listener)

    invoked = fresh_event_bus.emit_state_changed(AssistantState.IDLE, AssistantState.LISTENING)
    assert invoked == 2
    assert seen == [(AssistantState.IDLE, AssistantState.LISTENING)]

    unsub()
    fresh_event_bus.emit_state_changed(AssistantState.LISTENING, AssistantState.THINKING)
    assert len(seen) == 1

    # Verify all remaining typed emitters work and support concurrent emissions
    events_log: list[str] = []
    lock = threading.Lock()

    def record(tag: str) -> None:
        with lock:
            events_log.append(tag)

    fresh_event_bus.subscribe("waveform_updated", lambda _f: record("wf"))
    fresh_event_bus.subscribe("telemetry_updated", lambda _s: record("tel"))
    fresh_event_bus.subscribe("card_emitted", lambda _c: record("card_emit"))
    fresh_event_bus.subscribe("card_dismissed", lambda _id: record("card_dim"))
    fresh_event_bus.subscribe("barge_in_triggered", lambda: record("barge"))
    fresh_event_bus.subscribe("confirmation_requested", lambda _p: record("conf_req"))
    fresh_event_bus.subscribe("confirmation_resolved", lambda _t, _a: record("conf_res"))

    pending = PendingConfirmation(
        token="t1",
        category=ActionCategory.CLOSE_APP,
        description="Close notepad",
        tool_call=ToolCall(call_id="1", name="close_app", arguments={"app_name": "notepad"}),
        created_at=1.0,
        expires_at=21.0,
    )
    assert pending.is_expired(20.9) is False
    assert pending.is_expired(21.0) is True

    fresh_event_bus.emit_waveform_updated(WaveformFrame(samples=[0.1], rms=0.1))
    fresh_event_bus.emit_telemetry_updated(
        TelemetrySnapshot(10.0, 20.0, 6.4, 32.0, "RTX 3060 Ti")
    )
    fresh_event_bus.emit_card_emitted(ActionCard("1", "t", "d", CardStatus.INFO))
    fresh_event_bus.emit_card_dismissed("1")
    fresh_event_bus.emit_barge_in_triggered()
    fresh_event_bus.emit_confirmation_requested(pending)
    fresh_event_bus.emit_confirmation_resolved("t1", True)

    assert set(events_log) == {
        "wf",
        "tel",
        "card_emit",
        "card_dim",
        "barge",
        "conf_req",
        "conf_res",
    }

    # Concurrent emit + subscribe stress check (no deadlock when callback subscribes)
    def reentrant_listener() -> None:
        fresh_event_bus.subscribe("barge_in_triggered", lambda: None)

    fresh_event_bus.subscribe("barge_in_triggered", reentrant_listener)
    fresh_event_bus.emit_barge_in_triggered()


def test_safety_policy_categories_and_pending_builder(
    safety_policy: SafetyPolicy,
    sample_tool_call: ToolCall,
) -> None:
    assert DIRECT_CATEGORIES.isdisjoint(CONFIRMATION_REQUIRED_CATEGORIES)
    assert DIRECT_CATEGORIES | CONFIRMATION_REQUIRED_CATEGORIES == set(ActionCategory)

    for cat in DIRECT_CATEGORIES:
        assert safety_policy.is_direct(cat) is True
        assert safety_policy.requires_confirmation(cat) is False

    for cat in CONFIRMATION_REQUIRED_CATEGORIES:
        assert safety_policy.requires_confirmation(cat) is True
        assert safety_policy.is_direct(cat) is False

    pending = safety_policy.build_pending_confirmation(
        category=ActionCategory.CLOSE_APP,
        description="Close notepad.exe",
        tool_call=sample_tool_call,
        now=100.0,
        token="abc123",
    )
    assert pending.token == "abc123"
    assert pending.created_at == 100.0
    assert pending.expires_at == 120.0
    assert pending.is_expired(119.9) is False
    assert pending.is_expired(120.0) is True


@pytest.mark.parametrize(
    ("app_name", "args", "expected"),
    [
        ("cmd", None, True),
        ("cmd.exe", ["/c", "whoami"], True),
        ("C:\\Windows\\System32\\cmd.exe", None, True),
        ("powershell", ["-Command", "Get-Process"], True),
        ("powershell.exe", None, True),
        ("pwsh", None, True),
        ("pwsh.exe", None, True),
        ("wscript", ["evil.vbs"], True),
        ("cscript.exe", None, True),
        ("mshta", ["http://example.invalid"], True),
        ("wsl", ["-e", "ls"], True),
        ("bash", ["-c", "ls"], True),
        ("powershell -NoProfile -Command dir", None, True),
        ("python", ["-c", "import os; os.system('dir')"], True),
        ("python.exe", ["-m", "http.server"], True),
        ("py", ["-3", "-c", "print(1)"], True),
        ("python -c print(1)", None, True),
        ("notepad", None, False),
        ("notepad.exe", ["notes.txt"], False),
        ("calc", None, False),
        ("chrome", ["https://example.com"], False),
        ("C:\\Program Files\\Microsoft VS Code\\Code.exe", ["--new-window"], False),
        ("python", ["C:\\scripts\\my_tool.py"], False),
    ],
)
def test_shell_and_script_interpreter_guard(
    safety_policy: SafetyPolicy,
    app_name: str,
    args: list[str] | None,
    expected: bool,
) -> None:
    assert is_shell_or_script_interpreter(app_name, args) is expected
    assert safety_policy.is_shell_or_script_launch(app_name, args) is expected


def test_protected_process_denylist(safety_policy: SafetyPolicy) -> None:
    for proc in (
        "csrss.exe",
        "CSRSS.EXE",
        "wininit.exe",
        "lsass.exe",
        "svchost.exe",
        "winlogon.exe",
        "services.exe",
        "smss.exe",
        "dwm.exe",
        "explorer.exe",
        "System",
        "C:\\Windows\\System32\\lsass.exe",
        os.getpid(),
        str(os.getpid()),
        0,
        4,
    ):
        assert is_protected_process(proc) is True
        assert safety_policy.is_protected_process(proc) is True

    for benign in ("notepad.exe", "chrome.exe", "spotify.exe", 999999):
        assert is_protected_process(benign, current_pid=12345) is False


def test_modify_file_path_normalization_and_system_dir_guard(tmp_path: Path) -> None:
    policy = SafetyPolicy(SafetyConfig())

    for denied_path in (
        "C:\\Windows\\System32\\drivers\\etc\\hosts",
        "C:/Windows/win.ini",
        "c:\\program files\\SomeApp\\config.json",
        "C:\\Program Files (x86)\\SomeApp\\config.json",
        "C:\\ProgramData\\SomeApp\\state.json",
        "\\\\?\\C:\\Windows\\System32\\cmd.exe",
        "C:\\Users\\demo\\..\\..\\Windows\\win.ini",
        "",
        "   ",
        "foo\x00bar.txt",
    ):
        allowed, reason = policy.is_path_allowed_for_modification(denied_path)
        assert allowed is False, f"Expected {denied_path!r} to be denied"
        assert reason

    user_file = tmp_path / "notes.txt"
    allowed, reason = policy.is_path_allowed_for_modification(user_file)
    assert allowed is True
    assert reason is None

    # Allowlist restricts writes AND still blocks system dirs even if C:\ were listed
    restricted_policy = SafetyPolicy(
        SafetyConfig(allowed_file_roots=[str(tmp_path), "C:\\"])
    )
    assert restricted_policy.is_path_allowed_for_modification(user_file)[0] is True
    assert (
        restricted_policy.is_path_allowed_for_modification("C:\\Windows\\win.ini")[0]
        is False
    )

    strict_policy = SafetyPolicy(SafetyConfig(allowed_file_roots=[str(tmp_path / "sandbox")]))
    assert strict_policy.is_path_allowed_for_modification(user_file)[0] is False
    assert (
        strict_policy.is_path_allowed_for_modification(tmp_path / "sandbox" / "ok.txt")[0]
        is True
    )

    # Shell cwd validation
    assert policy.validate_shell_cwd("C:\\Windows\\System32")[0] is False
    assert policy.validate_shell_cwd(tmp_path)[0] is True


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        ("yes", "approve"),
        ("Yes, go ahead!", "approve"),
        ("confirm", "approve"),
        ("Approved, proceed.", "approve"),
        ("okay do it", "approve"),
        ("sure", "approve"),
        ("no", "reject"),
        ("cancel", "reject"),
        ("Abort!", "reject"),
        ("stop", "reject"),
        ("don't proceed", "reject"),
        ("do not confirm", "reject"),
        ("no, don't do it", "reject"),
        ("I'm not sure", "reject"),
        ("never mind", "reject"),
        ("", "unknown"),
        ("   ", "unknown"),
        ("yesterday", "unknown"),
        ("knowledge", "unknown"),
        ("what is my CPU usage?", "unknown"),
        ("yes cancel", "unknown"),
    ],
)
def test_parse_confirmation_utterance(
    safety_policy: SafetyPolicy,
    utterance: str,
    expected: str,
) -> None:
    assert safety_policy.parse_confirmation_utterance(utterance) == expected
    assert SafetyPolicy.parse_confirmation_utterance(utterance) == expected
