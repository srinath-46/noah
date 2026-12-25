"""Unit & integration tests for M4: Telemetry, PC Actions, Safety Executor, and LumenRig/OpenRGB Sync (AC5)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import struct
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from voice_noah.actions.executor import ActionExecutor
from voice_noah.actions.pc_control import (
    ActionSafetyError,
    WindowsSystemController,
)
from voice_noah.actions.policy import SafetyPolicy
from voice_noah.actions.telemetry import TelemetryProvider
from voice_noah.config import RGBConfig, SafetyConfig
from voice_noah.events import (
    ActionCard,
    ActionCategory,
    AssistantState,
    CardStatus,
    EventBus,
    PendingConfirmation,
    ScreenFrame,
    ToolCall,
)
from voice_noah.rgb.controller import RGBSyncController
from voice_noah.rgb.lumenrig_presets import (
    ASSISTANT_STATE_LIGHTING,
    LIGHTING_PRESETS,
    LightingConfig,
    LightingMode,
    RGBColor,
    generate_frame_colors,
    hex_to_rgb,
    parse_color,
)
from voice_noah.rgb.openrgb_client import (
    ORGB_MAGIC,
    OpenRGBClient,
    PACKET_REQUEST_CONTROLLER_COUNT,
    PACKET_REQUEST_CONTROLLER_DATA,
    PACKET_REQUEST_PROTOCOL_VERSION,
    PACKET_SET_CLIENT_NAME,
    PACKET_SET_CUSTOM_MODE,
    PACKET_UPDATE_LEDS,
)


# ---------------------------------------------------------------------------
# Helpers & Fakes
# ---------------------------------------------------------------------------


class FakeWindowsController:
    """In-memory spy implementing `WindowsControllerProtocol` without touching OS state."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail_on: str | None = None

    def launch_app(self, app_name: str, args: list[str] | None = None) -> dict[str, Any]:
        self.calls.append(("launch_app", {"app_name": app_name, "args": args}))
        if self.fail_on == "launch_app":
            raise RuntimeError("launch failed")
        return {"launched": app_name, "args": list(args or []), "pid": 4242}

    def control_media(self, command: str) -> dict[str, Any]:
        self.calls.append(("control_media", {"command": command}))
        return {"command": command, "vk_code": 0xB3}

    def control_volume(self, action: str, level: int | None = None) -> dict[str, Any]:
        self.calls.append(("control_volume", {"action": action, "level": level}))
        return {"action": action, "level": level}

    def close_app(self, app_name: str) -> dict[str, Any]:
        self.calls.append(("close_app", {"app_name": app_name}))
        return {"target": app_name, "terminated_pids": [777], "count": 1, "found": True}

    def modify_file(
        self, path: str, operation: str, content: str | None = None
    ) -> dict[str, Any]:
        self.calls.append(
            ("modify_file", {"path": path, "operation": operation, "content": content})
        )
        return {"path": path, "operation": operation}

    def run_shell(
        self,
        command: str,
        cwd: str | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        self.calls.append(
            ("run_shell", {"command": command, "cwd": cwd, "timeout_seconds": timeout_seconds})
        )
        return {"command": command, "returncode": 0, "stdout": "ok", "stderr": ""}


class FakeScreenCapturer:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def capture_png_or_jpeg(self, max_width: int = 1280, quality: int = 80) -> ScreenFrame:
        self.calls.append((max_width, quality))
        return ScreenFrame(
            data=b"\xff\xd8\xff\xe0fake-jpeg",
            mime_type="image/jpeg",
            width=1280,
            height=720,
        )


def _pack_orgb_str(text: str) -> bytes:
    raw = text.encode("utf-8") + b"\x00"
    return struct.pack("<H", len(raw)) + raw


def _build_controller_data_v3(
    *,
    name: str,
    vendor: str,
    type_id: int,
    zones: list[tuple[str, int]],
    exact_led_count: int,
) -> bytes:
    """Build a valid OpenRGB v3 `REQUEST_CONTROLLER_DATA` payload matching `openrgb.ts`."""
    body = bytearray()
    body.extend(struct.pack("<i", type_id))
    body.extend(_pack_orgb_str(name))
    body.extend(_pack_orgb_str(vendor))
    body.extend(_pack_orgb_str("Mock OpenRGB Device"))  # description
    body.extend(_pack_orgb_str("1.0"))  # version
    body.extend(_pack_orgb_str("SN-001"))  # serial
    body.extend(_pack_orgb_str("USB0"))  # location

    # 1 mode (v3 layout)
    body.extend(struct.pack("<Hi", 1, 0))  # num_modes=1, active_mode=0
    body.extend(_pack_orgb_str("Direct"))
    body.extend(
        struct.pack(
            "<iIIIIIIIIII",
            0,      # mode_value
            0x01,   # mode_flags
            1,      # speed_min
            100,    # speed_max
            0,      # brightness_min (v3)
            100,    # brightness_max (v3)
            0,      # colors_min
            1,      # colors_max
            50,     # speed
            100,    # brightness (v3)
            0,      # direction
        )
    )
    body.extend(struct.pack("<IH", 1, 1))  # color_mode=1, num_colors=1
    body.extend(bytes((255, 255, 255, 0)))  # 1 mode color

    # Zones
    body.extend(struct.pack("<H", len(zones)))
    for z_name, z_leds in zones:
        body.extend(_pack_orgb_str(z_name))
        body.extend(struct.pack("<iIIIH", 1, 1, z_leds, z_leds, 0))  # matrix_len=0

    # Trailing exact LED count
    body.extend(struct.pack("<H", exact_led_count))

    total_len = 4 + len(body)
    return struct.pack("<I", total_len) + bytes(body)


class MockOpenRGBTCPServer:
    """In-process loopback TCP mock server speaking the exact `ORGB` binary protocol."""

    def __init__(self, *, chunked_responses: bool = False) -> None:
        self._chunked = chunked_responses
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(4)
        self._sock.settimeout(0.2)
        self.host, self.port = self._sock.getsockname()

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.received_packets: list[tuple[int, int, bytes]] = []
        self._lock = threading.Lock()
        self.leds_updated_event = threading.Event()

        self.controller_payloads = [
            _build_controller_data_v3(
                name="MSI Mystic Light",
                vendor="MSI",
                type_id=0,  # motherboard
                zones=[("JRAINBOW1", 12), ("Onboard", 4)],
                exact_led_count=16,
            )
        ]

    def start(self) -> None:
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._sock.close()
        except OSError:
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _recv_exact(self, conn: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise EOFError("client disconnected")
            buf.extend(chunk)
        return bytes(buf)

    def _send_packet(
        self, conn: socket.socket, device_idx: int, packet_id: int, payload: bytes
    ) -> None:
        pkt = struct.pack("<4sIII", ORGB_MAGIC, device_idx, packet_id, len(payload)) + payload
        if not self._chunked:
            conn.sendall(pkt)
            return
        # Deliberately split header and payload into tiny chunks to test partial TCP reads
        step = 3
        for idx in range(0, len(pkt), step):
            conn.sendall(pkt[idx : idx + step])
            time.sleep(0.001)

    def _serve(self) -> None:
        while not self._stop_event.is_set():
            try:
                conn, _ = self._sock.accept()
            except (TimeoutError, OSError):
                continue
            threading.Thread(
                target=self._handle_client, args=(conn,), daemon=True
            ).start()

    def _handle_client(self, conn: socket.socket) -> None:
        conn.settimeout(1.0)
        try:
            while not self._stop_event.is_set():
                try:
                    header = self._recv_exact(conn, 16)
                except (TimeoutError, EOFError, OSError):
                    break
                magic, dev_idx, pkt_id, data_size = struct.unpack("<4sIII", header)
                assert magic == ORGB_MAGIC
                payload = self._recv_exact(conn, data_size) if data_size > 0 else b""
                with self._lock:
                    self.received_packets.append((dev_idx, pkt_id, payload))

                if pkt_id == PACKET_REQUEST_PROTOCOL_VERSION:
                    self._send_packet(conn, 0, pkt_id, struct.pack("<I", 3))
                elif pkt_id == PACKET_REQUEST_CONTROLLER_COUNT:
                    self._send_packet(
                        conn, 0, pkt_id, struct.pack("<I", len(self.controller_payloads))
                    )
                elif pkt_id == PACKET_REQUEST_CONTROLLER_DATA:
                    resp = self.controller_payloads[dev_idx]
                    self._send_packet(conn, dev_idx, pkt_id, resp)
                elif pkt_id == PACKET_UPDATE_LEDS:
                    self.leds_updated_event.set()
        finally:
            try:
                conn.close()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# 1. TelemetryProvider Tests
# ---------------------------------------------------------------------------


def test_telemetry_provider_collects_cpu_ram_and_mocked_nvml() -> None:
    fake_psutil = SimpleNamespace(
        cpu_percent=lambda interval=None: 23.4,
        virtual_memory=lambda: SimpleNamespace(
            percent=41.5,
            used=int(13.28 * 1024**3),
            total=32 * 1024**3,
        ),
    )

    shutdown_called = []
    fake_nvml = SimpleNamespace(
        NVML_TEMPERATURE_GPU=0,
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: shutdown_called.append(True),
        nvmlDeviceGetHandleByIndex=lambda idx: f"handle-{idx}",
        nvmlDeviceGetName=lambda _h: b"NVIDIA GeForce RTX 3060 Ti",
        nvmlDeviceGetUtilizationRates=lambda _h: SimpleNamespace(gpu=37),
        nvmlDeviceGetMemoryInfo=lambda _h: SimpleNamespace(
            used=1024 * 1024 * 1024,
            total=8192 * 1024 * 1024,
        ),
        nvmlDeviceGetTemperature=lambda _h, _flag: 54,
    )

    bus = EventBus()
    snapshots = []
    bus.subscribe("telemetry_updated", snapshots.append)

    provider = TelemetryProvider(
        psutil_module=fake_psutil,
        nvml_loader=lambda: fake_nvml,
        event_bus=bus,
    )
    snap = provider.poll_once(now=1234.5)

    assert snap.cpu_percent == pytest.approx(23.4)
    assert snap.ram_percent == pytest.approx(41.5)
    assert snap.ram_total_gb == pytest.approx(32.0)
    assert snap.gpu_name == "NVIDIA GeForce RTX 3060 Ti"
    assert snap.gpu_util_percent == pytest.approx(37.0)
    assert snap.vram_used_mb == pytest.approx(1024.0)
    assert snap.vram_total_mb == pytest.approx(8192.0)
    assert snap.gpu_temp_c == pytest.approx(54.0)
    assert snap.timestamp == pytest.approx(1234.5)
    assert len(snapshots) == 1

    provider.shutdown()
    assert shutdown_called == [True]


def test_telemetry_provider_falls_back_gracefully_when_nvml_unavailable() -> None:
    def failing_nvml() -> Any:
        raise ImportError("No module named 'pynvml'")

    provider = TelemetryProvider(nvml_loader=failing_nvml)
    snap = provider.collect()

    assert snap.cpu_percent >= 0.0
    assert snap.ram_total_gb > 0.0
    assert snap.gpu_name == "Unavailable"
    assert snap.gpu_util_percent is None
    assert snap.vram_used_mb is None
    assert snap.vram_total_mb is None
    assert snap.gpu_temp_c is None


# ---------------------------------------------------------------------------
# 2. WindowsSystemController Guard Tests
# ---------------------------------------------------------------------------


def test_windows_system_controller_launch_and_shell_guards(tmp_path: Path) -> None:
    popen_calls: list[tuple[Any, dict[str, Any]]] = []

    def fake_popen(cmd: Any, **kwargs: Any) -> Any:
        popen_calls.append((cmd, kwargs))
        return SimpleNamespace(pid=999)

    run_calls: list[tuple[Any, dict[str, Any]]] = []

    def fake_run(cmd: Any, **kwargs: Any) -> Any:
        run_calls.append((cmd, kwargs))
        return SimpleNamespace(returncode=0, stdout="hello\n", stderr="")

    controller = WindowsSystemController(
        policy=SafetyPolicy(SafetyConfig(allowed_shell_cwd=str(tmp_path))),
        popen_fn=fake_popen,
        run_fn=fake_run,
    )

    # Benign app uses shell=False
    res = controller.launch_app("notepad", ["notes.txt"])
    assert res["launched"] == "notepad.exe"
    assert res["pid"] == 999
    assert popen_calls[-1][0] == ["notepad.exe", "notes.txt"]
    assert popen_calls[-1][1]["shell"] is False

    # Shell/script interpreters and script extensions must be blocked from direct launch_app
    for dangerous in (
        ("powershell.exe", ["-Command", "whoami"]),
        ("cmd", ["/c", "dir"]),
        ("pwsh", None),
        ("wscript", ["bad.vbs"]),
        ("python", ["-c", "print(1)"]),
        ("script.ps1", None),
    ):
        with pytest.raises(ActionSafetyError):
            controller.launch_app(dangerous[0], dangerous[1])

    # Protected process denylist & self PID
    for protected in ("lsass.exe", "csrss.exe", "explorer.exe", str(os.getpid())):
        with pytest.raises(ActionSafetyError):
            controller.close_app(protected)

    # File system directory guard + valid file write/append/delete
    with pytest.raises(ActionSafetyError):
        controller.modify_file("C:\\Windows\\System32\\drivers\\etc\\hosts", "write", "x")

    target = tmp_path / "sub" / "note.txt"
    controller.modify_file(str(target), "write", "hello")
    controller.modify_file(str(target), "append", " world")
    assert target.read_text(encoding="utf-8") == "hello world"
    del_res = controller.modify_file(str(target), "delete")
    assert del_res["deleted"] is True
    assert not target.exists()

    # Shell cwd guard and timeout forwarding
    with pytest.raises(ActionSafetyError):
        controller.run_shell("Get-Date", cwd="C:\\Windows\\System32")

    shell_res = controller.run_shell("Get-Date")
    assert shell_res["returncode"] == 0
    assert run_calls[-1][0][:3] == ["powershell.exe", "-NoProfile", "-Command"]
    assert run_calls[-1][1]["shell"] is False
    assert run_calls[-1][1]["cwd"] == str(tmp_path.resolve())


def test_windows_system_controller_media_and_volume_controls() -> None:
    sent_keys: list[int] = []

    class FakeEndpoint:
        def __init__(self) -> None:
            self.level = 0.5
            self.muted = 0

        def SetMasterVolumeLevelScalar(self, val: float, _ctx: Any) -> None:
            self.level = val

        def GetMasterVolumeLevelScalar(self) -> float:
            return self.level

        def SetMute(self, val: int, _ctx: Any) -> None:
            self.muted = val

    endpoint = FakeEndpoint()
    controller = WindowsSystemController(
        key_sender=sent_keys.append,
        endpoint_volume_loader=lambda: endpoint,
    )

    media_res = controller.control_media("play_pause")
    assert media_res["vk_code"] == 0xB3
    assert sent_keys == [0xB3]

    vol_set = controller.control_volume("set", level=75)
    assert vol_set["level"] == 75
    assert endpoint.level == pytest.approx(0.75)

    controller.control_volume("mute")
    assert endpoint.muted == 1

    with pytest.raises(ValueError):
        controller.control_volume("set", level=150)

    # Fallback to Win32 VK_VOLUME_* when pycaw endpoint unavailable
    fallback_keys: list[int] = []
    fallback_ctrl = WindowsSystemController(
        key_sender=fallback_keys.append,
        endpoint_volume_loader=lambda: None,
    )
    fallback_res = fallback_ctrl.control_volume("up")
    assert fallback_res["backend"] == "win32_vk"
    assert fallback_keys == [0xAF]


# ---------------------------------------------------------------------------
# 3. ActionExecutor Direct vs Gated, Escalation, Expiry & Concurrency Tests
# ---------------------------------------------------------------------------


def test_action_executor_direct_tools_and_vision_handoff() -> None:
    bus = EventBus()
    cards: list[ActionCard] = []
    bus.subscribe("card_emitted", cards.append)

    fake_ctrl = FakeWindowsController()
    fake_screen = FakeScreenCapturer()
    fake_telemetry = TelemetryProvider(
        psutil_module=SimpleNamespace(
            cpu_percent=lambda interval=None: 15.0,
            virtual_memory=lambda: SimpleNamespace(
                percent=30.0, used=9 * 1024**3, total=32 * 1024**3
            ),
        ),
        nvml_loader=lambda: None,
    )

    executor = ActionExecutor(
        controller=fake_ctrl,
        telemetry=fake_telemetry,
        screen_capturer=fake_screen,
        event_bus=bus,
    )

    # Direct: telemetry
    t_res = executor.execute(ToolCall("c1", "get_system_telemetry", {}), now=10.0)
    assert t_res.status == "executed"
    assert t_res.output["cpu_percent"] == pytest.approx(15.0)

    # Direct: screen_read -> attaches ScreenFrame for Vision handoff
    s_res = executor.execute(ToolCall("c2", "capture_screen", {"reason": "inspect"}), now=11.0)
    assert s_res.status == "executed"
    assert s_res.image is not None
    assert s_res.image.width == 1280
    assert s_res.image.mime_type == "image/jpeg"

    # Direct: benign launch_app, media, volume
    l_res = executor.execute(ToolCall("c3", "launch_app", {"app_name": "notepad"}), now=12.0)
    m_res = executor.execute(ToolCall("c4", "control_media", {"command": "next"}), now=13.0)
    v_res = executor.execute(
        ToolCall("c5", "control_volume", {"action": "set", "level": 40}), now=14.0
    )
    assert l_res.status == "executed"
    assert m_res.status == "executed"
    assert v_res.status == "executed"
    assert not executor.has_pending_confirmation()
    assert len(cards) == 5
    assert all(c.status == CardStatus.SUCCESS and c.ttl_seconds == 3.0 for c in cards)


def test_action_executor_escalates_launch_app_shell_bypass() -> None:
    bus = EventBus()
    confirmations: list[PendingConfirmation] = []
    bus.subscribe("confirmation_requested", confirmations.append)

    fake_ctrl = FakeWindowsController()
    executor = ActionExecutor(controller=fake_ctrl, event_bus=bus)

    res = executor.execute(
        ToolCall(
            "c-esc",
            "launch_app",
            {"app_name": "powershell.exe", "args": ["-Command", "Get-Process"]},
        ),
        now=50.0,
    )

    assert res.status == "confirmation_required"
    assert res.confirmation_token is not None
    assert fake_ctrl.calls == []  # Did NOT execute directly!
    assert len(confirmations) == 1
    assert confirmations[0].category == ActionCategory.RUN_SHELL

    # Approving executes via run_shell, never via launch_app
    approved_res = executor.resolve_confirmation(res.confirmation_token, True, now=51.0)
    assert approved_res is not None
    assert approved_res.status == "executed"
    assert fake_ctrl.calls[0][0] == "run_shell"


def test_action_executor_gated_confirm_reject_expiry_and_idempotency() -> None:
    bus = EventBus()
    emitted_cards: list[ActionCard] = []
    dismissed_ids: list[str] = []
    resolved_events: list[tuple[str, bool]] = []
    bus.subscribe("card_emitted", emitted_cards.append)
    bus.subscribe("card_dismissed", dismissed_ids.append)
    bus.subscribe("confirmation_resolved", lambda tok, ok: resolved_events.append((tok, ok)))

    fake_ctrl = FakeWindowsController()
    policy = SafetyPolicy(SafetyConfig(confirmation_timeout_seconds=20.0))
    executor = ActionExecutor(policy=policy, controller=fake_ctrl, event_bus=bus)

    # 1. Protected process & system path blocked immediately without prompting
    blocked_proc = executor.execute(ToolCall("b1", "close_app", {"app_name": "lsass.exe"}), now=1.0)
    blocked_path = executor.execute(
        ToolCall(
            "b2",
            "modify_file",
            {"path": "C:\\Windows\\win.ini", "operation": "write", "content": "bad"},
        ),
        now=1.5,
    )
    assert blocked_proc.status == "error"
    assert blocked_path.status == "error"
    assert fake_ctrl.calls == []

    # 2. Rejection leaves OS state untouched and emits WARNING card
    rej_call = executor.execute(ToolCall("g1", "close_app", {"app_name": "notepad.exe"}), now=10.0)
    assert rej_call.status == "confirmation_required"
    tok1 = rej_call.confirmation_token
    assert tok1 is not None
    assert emitted_cards[-1].status == CardStatus.PENDING_CONFIRM
    assert emitted_cards[-1].ttl_seconds is None

    rej_res = executor.resolve_confirmation(tok1, False, now=12.0)
    assert rej_res is not None
    assert rej_res.status == "rejected"
    assert fake_ctrl.calls == []
    assert resolved_events[-1] == (tok1, False)
    assert emitted_cards[-1].status == CardStatus.WARNING
    assert emitted_cards[-1].ttl_seconds == 3.0

    # 3. Approval executes once; second call is idempotent no-op
    app_call = executor.execute(
        ToolCall(
            "g2",
            "modify_file",
            {"path": "C:\\Users\\demo\\notes.txt", "operation": "write", "content": "hi"},
        ),
        now=20.0,
    )
    tok2 = app_call.confirmation_token
    assert tok2 is not None

    r1 = executor.resolve_confirmation(tok2, True, now=25.0)
    r2 = executor.resolve_confirmation(tok2, True, now=26.0)
    r3 = executor.resolve_confirmation(tok2, False, now=27.0)
    assert r1 is not None and r1.status == "executed"
    assert r2 == r1
    assert r3 == r1
    assert len(fake_ctrl.calls) == 1
    assert fake_ctrl.calls[0][0] == "modify_file"

    # 4. Timeout expiry via tick(now) dismisses pinned card, emits 3s WARNING, blocks late approval
    exp_call = executor.execute(
        ToolCall("g3", "run_shell_command", {"command": "Get-ChildItem"}), now=100.0
    )
    tok3 = exp_call.confirmation_token
    assert tok3 is not None
    pending_card_id = emitted_cards[-1].card_id

    assert executor.tick(119.9) == []
    expired = executor.tick(120.0)
    assert len(expired) == 1
    assert expired[0].token == tok3
    assert pending_card_id in dismissed_ids
    assert resolved_events[-1] == (tok3, False)
    assert emitted_cards[-1].status == CardStatus.WARNING
    assert emitted_cards[-1].ttl_seconds == 3.0

    late_res = executor.resolve_confirmation(tok3, True, now=121.0)
    assert late_res is not None
    assert late_res.status == "rejected"
    assert len(fake_ctrl.calls) == 1  # Still only the earlier modify_file


def test_action_executor_resolve_confirmation_is_thread_safe() -> None:
    exec_count = 0
    count_lock = threading.Lock()

    class SlowCloseController(FakeWindowsController):
        def close_app(self, app_name: str) -> dict[str, Any]:
            nonlocal exec_count
            time.sleep(0.03)
            with count_lock:
                exec_count += 1
            return super().close_app(app_name)

    executor = ActionExecutor(controller=SlowCloseController())
    res = executor.execute(ToolCall("t1", "close_app", {"app_name": "notepad.exe"}), now=1.0)
    tok = res.confirmation_token
    assert tok is not None

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(executor.resolve_confirmation, tok, True, now=2.0)
            for _ in range(8)
        ]
        results = [f.result() for f in futures]

    assert exec_count == 1
    assert all(r is not None and r.status == "executed" for r in results)


# ---------------------------------------------------------------------------
# 4. OpenRGBClient Binary TCP Protocol Tests
# ---------------------------------------------------------------------------


def test_openrgb_client_binary_handshake_partial_reads_and_update_leds() -> None:
    server = MockOpenRGBTCPServer(chunked_responses=True)
    server.start()
    client = OpenRGBClient(host=server.host, port=server.port, client_name="VoiceNoah")
    try:
        status = client.connect()
        assert status.connected is True
        assert status.protocol_version == 3
        assert status.error is None
        assert len(status.devices) == 1

        dev = status.devices[0]
        assert dev.id == 0
        assert dev.name == "MSI Mystic Light"
        assert dev.vendor == "MSI"
        assert dev.type == "motherboard"
        assert dev.led_count == 16
        assert [(z.name, z.led_count) for z in dev.zones] == [("JRAINBOW1", 12), ("Onboard", 4)]

        # Verify exact binary packets sent by client during handshake
        time.sleep(0.05)
        packet_ids = [pkt_id for _, pkt_id, _ in server.received_packets]
        assert packet_ids == [
            PACKET_REQUEST_PROTOCOL_VERSION,
            PACKET_SET_CLIENT_NAME,
            PACKET_REQUEST_CONTROLLER_COUNT,
            PACKET_REQUEST_CONTROLLER_DATA,
            PACKET_SET_CUSTOM_MODE,
        ]
        assert server.received_packets[0][2] == struct.pack("<I", 3)
        assert server.received_packets[1][2] == b"VoiceNoah\x00"
        assert server.received_packets[3][2] == struct.pack("<I", 3)  # protocol_version payload

        # Send UPDATE_LEDS and verify exact binary layout
        ok = client.update_all_devices([RGBColor(10, 20, 30), RGBColor(40, 50, 60)])
        assert ok is True
        assert server.leds_updated_event.wait(timeout=1.5)

        update_pkts = [p for p in server.received_packets if p[1] == PACKET_UPDATE_LEDS]
        assert len(update_pkts) == 1
        u_dev, _, u_payload = update_pkts[0]
        assert u_dev == 0
        pkt_size, led_count = struct.unpack_from("<IH", u_payload, 0)
        assert led_count == 16
        assert pkt_size == 4 + 2 + 16 * 4
        assert len(u_payload) == pkt_size
        assert list(u_payload[6:10]) == [10, 20, 30, 0]
        assert list(u_payload[10:14]) == [40, 50, 60, 0]
    finally:
        client.disconnect()
        server.stop()


def test_openrgb_client_handles_unreachable_server_without_crashing() -> None:
    # Bind and immediately close an ephemeral port so connection is reliably refused
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    _, unused_port = probe.getsockname()
    probe.close()

    client = OpenRGBClient(host="127.0.0.1", port=unused_port, timeout_seconds=0.5)
    status = client.connect()
    assert status.connected is False
    assert status.devices == []
    assert status.error is not None
    assert client.update_all_devices([RGBColor(255, 0, 0)]) is False


# ---------------------------------------------------------------------------
# 5. LumenRig Presets & RGBSyncController Tests
# ---------------------------------------------------------------------------


def test_lumenrig_presets_and_color_generation() -> None:
    assert set(LIGHTING_PRESETS.keys()) >= {
        "midnight-dev",
        "cyber-pulse",
        "solar-ember",
        "cinema-ambilight",
        "aurora-spectrum",
        "stealth-ice",
    }
    assert set(ASSISTANT_STATE_LIGHTING.keys()) == set(AssistantState)
    assert parse_color("#22D3EE") == hex_to_rgb("#22D3EE")
    assert parse_color("cyan") == RGBColor(34, 211, 238)

    for mode in (
        LightingMode.STATIC,
        LightingMode.BREATHING,
        LightingMode.SPECTRUM,
        LightingMode.WAVE,
        LightingMode.MUSIC,
        LightingMode.AMBILIGHT,
    ):
        cfg = LightingConfig(mode=mode, brightness=80, speed=50)
        colors = generate_frame_colors(cfg, time_sec=1.25, led_count=12)
        assert len(colors) == 12
        assert all(isinstance(c, RGBColor) for c in colors)


def test_rgb_sync_controller_state_transitions_voice_commands_and_20hz_loop() -> None:
    server = MockOpenRGBTCPServer()
    server.start()
    bus = EventBus()
    cards: list[ActionCard] = []
    bus.subscribe("card_emitted", cards.append)

    bridge_posts: list[tuple[str, dict[str, Any]]] = []
    cfg = RGBConfig(
        host=server.host,
        port=server.port,
        lumenrig_bridge_url="http://127.0.0.1:49999/rgb",
        update_hz=20.0,
    )
    client = OpenRGBClient(host=server.host, port=server.port)
    rgb = RGBSyncController(
        config=cfg,
        client=client,
        event_bus=bus,
        bridge_poster=lambda url, payload: bridge_posts.append((url, payload)),
    )

    try:
        assert client.connect().connected is True

        # State sync transitions
        rgb.on_assistant_state_changed(AssistantState.LISTENING)
        assert rgb.current_config.primary_color == ASSISTANT_STATE_LIGHTING[AssistantState.LISTENING].primary_color
        rgb.on_assistant_state_changed(AssistantState.THINKING)
        assert rgb.current_config.mode == ASSISTANT_STATE_LIGHTING[AssistantState.THINKING].mode
        rgb.on_assistant_state_changed(AssistantState.SPEAKING)
        assert rgb.current_config.primary_color == ASSISTANT_STATE_LIGHTING[AssistantState.SPEAKING].primary_color

        # Explicit voice command sets manual override and emits ActionCard
        cmd_res = rgb.apply_voice_command(preset="solar-ember")
        assert cmd_res["manual_override"] is True
        assert cmd_res["preset"] == "solar-ember"
        assert rgb.manual_override_active is True
        assert cards[-1].status == CardStatus.SUCCESS

        # Assistant state changes do NOT overwrite active manual override
        rgb.on_assistant_state_changed(AssistantState.IDLE)
        assert rgb.current_config.primary_color == LIGHTING_PRESETS["solar-ember"].config.primary_color

        # Explicit color & brightness voice command via ActionExecutor
        executor = ActionExecutor(rgb_controller=rgb, event_bus=bus)
        tool_res = executor.execute(
            ToolCall(
                "rgb-1",
                "set_rgb_lighting",
                {"mode": "static", "primary_hex": "#FF00AA", "brightness": 75},
            ),
            now=10.0,
        )
        assert tool_res.status == "executed"
        assert rgb.current_config.mode == LightingMode.STATIC
        assert rgb.current_config.primary_color == RGBColor(255, 0, 170)
        assert rgb.current_config.brightness == pytest.approx(75.0)

        # Resume assistant sync restores state lighting
        resume_res = rgb.apply_voice_command(resume_assistant_sync=True)
        assert resume_res["manual_override"] is False
        assert rgb.manual_override_active is False
        assert rgb.current_config.primary_color == ASSISTANT_STATE_LIGHTING[AssistantState.IDLE].primary_color
        assert len(bridge_posts) >= 4

        # Start and cleanly stop the 20Hz animation loop
        server.leds_updated_event.clear()
        rgb.start()
        assert rgb.is_running is True
        assert server.leds_updated_event.wait(timeout=1.5)
    finally:
        rgb.stop(timeout=2.0)
        server.stop()

    assert rgb.is_running is False
    assert client.is_connected is False


def test_windows_controller_and_executor_handle_string_typed_launch_args() -> None:
    """String-typed `args` must be tokenized via shlex rather than iterated char-by-char."""
    popen_calls: list[list[str]] = []

    def fake_popen(cmd: list[str], **_kwargs: Any) -> Any:
        popen_calls.append(cmd)
        return SimpleNamespace(pid=1234)

    controller = WindowsSystemController(popen_fn=fake_popen)

    # Benign string args on alias or direct executable should be tokenized cleanly
    res = controller.launch_app("notepad", args="--new-window notes.txt")
    assert res["args"] == ["--new-window", "notes.txt"]
    assert popen_calls[-1] == ["notepad.exe", "--new-window", "notes.txt"]

    # Inline python string args must be blocked by WindowsSystemController and escalated by ActionExecutor
    with pytest.raises(ActionSafetyError):
        controller.launch_app("python", args="-c \"import os; print(1)\"")

    executor = ActionExecutor(controller=controller)
    esc = executor.execute(
        ToolCall(
            "esc-str",
            "launch_app",
            {"app_name": "python", "args": "-c \"print(1)\""},
        ),
        now=1.0,
    )
    assert esc.status == "confirmation_required"
    assert len(popen_calls) == 1  # Still only the benign notepad launch


def test_openrgb_client_status_and_state_sync_do_not_block_during_slow_connect() -> None:
    """Slow/hanging `connect()` I/O must not block `devices`, `get_status()`, or `on_assistant_state_changed()`."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(2)
    host, port = listener.getsockname()

    accepted_conns: list[socket.socket] = []
    accept_event = threading.Event()
    stop_accept = threading.Event()

    def _silent_accept() -> None:
        listener.settimeout(0.2)
        while not stop_accept.is_set():
            try:
                conn, _ = listener.accept()
                accepted_conns.append(conn)
                accept_event.set()
            except (TimeoutError, OSError):
                continue

    accept_thread = threading.Thread(target=_silent_accept, daemon=True)
    accept_thread.start()

    client = OpenRGBClient(host=host, port=port, timeout_seconds=0.8)
    rgb = RGBSyncController(
        config=RGBConfig(host=host, port=port, update_hz=20.0),
        client=client,
    )

    connect_thread = threading.Thread(target=client.connect, daemon=True)
    try:
        connect_thread.start()
        assert accept_event.wait(timeout=1.0)

        t0 = time.monotonic()
        assert client.is_connected is False
        assert client.devices == []
        status = client.get_status()
        assert status.connected is False
        rgb.on_assistant_state_changed(AssistantState.LISTENING)
        elapsed = time.monotonic() - t0

        # Must return virtually instantaneously (< 0.15s), well under the 0.8s socket timeout
        assert elapsed < 0.15
    finally:
        stop_accept.set()
        client.disconnect()
        connect_thread.join(timeout=1.5)
        for conn in accepted_conns:
            try:
                conn.close()
            except OSError:
                pass
        listener.close()
        accept_thread.join(timeout=1.0)

