"""Pure-Python OpenRGB SDK TCP binary protocol client (`127.0.0.1:6742`).

Matches the wire protocol in `LIGHT RGB/electron/openrgb.ts`:
- 16-byte header: `ORGB` (4B) + `device_idx` (u32 LE) + `packet_id` (u32 LE) + `data_size` (u32 LE)
- Packet IDs:
  - 0: REQUEST_CONTROLLER_COUNT
  - 1: REQUEST_CONTROLLER_DATA (payload: uint32 LE protocol_version)
  - 40: REQUEST_PROTOCOL_VERSION (negotiate up to v3, fallback to v2)
  - 50: SET_CLIENT_NAME (UTF-8 + NUL)
  - 1050: UPDATE_LEDS (pkt_size: u32, led_count: u16, followed by led_count * [r, g, b, 0])
  - 1100: SET_CUSTOM_MODE (empty payload)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import socket
import struct
import threading
from typing import Sequence

from voice_noah.rgb.lumenrig_presets import RGBColor

_logger = logging.getLogger(__name__)

ORGB_MAGIC = b"ORGB"
_HEADER_STRUCT = struct.Struct("<4sIII")
_MAX_PACKET_BYTES = 16 * 1024 * 1024  # 16 MiB defensive upper bound

PACKET_REQUEST_CONTROLLER_COUNT = 0
PACKET_REQUEST_CONTROLLER_DATA = 1
PACKET_REQUEST_PROTOCOL_VERSION = 40
PACKET_SET_CLIENT_NAME = 50
PACKET_UPDATE_LEDS = 1050
PACKET_SET_CUSTOM_MODE = 1100

DEVICE_TYPE_MAP: dict[int, str] = {
    0: "motherboard",
    1: "dram",
    2: "gpu",
    3: "cooler",
    4: "ledstrip",
    5: "keyboard",
    6: "mouse",
    7: "mousemat",
    8: "headset",
    10: "gamepad",
    12: "speaker",
    13: "virtual",
}


@dataclass(frozen=True, slots=True)
class RGBZone:
    """Zone metadata parsed from an OpenRGB controller descriptor."""

    name: str
    led_count: int


@dataclass(slots=True)
class RGBDevice:
    """OpenRGB controller device descriptor."""

    id: int
    name: str
    vendor: str
    type: str
    led_count: int
    zones: list[RGBZone] = field(default_factory=list)
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class OpenRGBStatus:
    """Current connection and device status of `OpenRGBClient`."""

    connected: bool
    host: str
    port: int
    protocol_version: int | None
    devices: list[RGBDevice]
    error: str | None = None


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    """Read exactly `size` bytes from `sock`, handling partial TCP chunks."""
    if size == 0:
        return b""
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("OpenRGB connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def parse_controller_data(
    device_id: int,
    buf: bytes,
    *,
    protocol_version: int = 3,
) -> RGBDevice:
    """Parse OpenRGB SDK `REQUEST_CONTROLLER_DATA` response (v0-v3/v4 layout)."""
    try:
        offset = 4  # skip data_size uint32
        (type_id,) = struct.unpack_from("<i", buf, offset)
        offset += 4

        def read_string() -> str:
            nonlocal offset
            (str_len,) = struct.unpack_from("<H", buf, offset)
            offset += 2
            end = offset + str_len
            if end > len(buf):
                raise IndexError("String extends beyond controller data buffer")
            text_bytes = buf[offset : offset + max(0, str_len - 1)]
            offset = end
            return text_bytes.decode("utf-8", errors="replace")

        name = read_string()
        vendor = read_string() if protocol_version >= 1 else ""
        read_string()  # description
        read_string()  # version
        read_string()  # serial
        read_string()  # location

        (num_modes,) = struct.unpack_from("<H", buf, offset)
        offset += 2
        offset += 4  # active_mode (int32)

        for _ in range(num_modes):
            read_string()  # mode name
            offset += 16  # mode_value, mode_flags, speed_min, speed_max
            if protocol_version >= 3:
                offset += 8  # brightness_min, brightness_max
            offset += 12  # colors_min, colors_max, speed
            if protocol_version >= 3:
                offset += 4  # brightness
            offset += 8  # direction, color_mode
            (num_colors,) = struct.unpack_from("<H", buf, offset)
            offset += 2 + num_colors * 4

        (num_zones,) = struct.unpack_from("<H", buf, offset)
        offset += 2
        zones: list[RGBZone] = []
        zone_total_leds = 0

        for _ in range(num_zones):
            z_name = read_string()
            offset += 12  # zone_type (i32), leds_min (u32), leds_max (u32)
            (leds_count,) = struct.unpack_from("<I", buf, offset)
            offset += 4
            (matrix_len,) = struct.unpack_from("<H", buf, offset)
            offset += 2 + matrix_len
            if protocol_version >= 4:
                (num_segments,) = struct.unpack_from("<H", buf, offset)
                offset += 2
                for _ in range(num_segments):
                    read_string()  # segment name
                    offset += 12  # type, start_idx, leds_count
            zones.append(RGBZone(name=z_name, led_count=int(leds_count)))
            zone_total_leds += int(leds_count)

        exact_led_count = zone_total_leds
        if offset + 2 <= len(buf):
            (exact_led_count,) = struct.unpack_from("<H", buf, offset)

        return RGBDevice(
            id=device_id,
            name=name or f"Device #{device_id + 1}",
            vendor=vendor or "Unknown",
            type=DEVICE_TYPE_MAP.get(type_id, "unknown"),
            led_count=int(exact_led_count) if exact_led_count > 0 else zone_total_leds,
            zones=zones,
            enabled=True,
        )
    except Exception as exc:
        _logger.debug("Fallback controller parse for device %s: %s", device_id, exc)
        return RGBDevice(
            id=device_id,
            name=f"RGB Controller #{device_id + 1}",
            vendor="OpenRGB",
            type="unknown",
            led_count=16,
            zones=[RGBZone(name="Main Zone", led_count=16)],
            enabled=True,
        )


class OpenRGBClient:
    """Thread-safe pure-Python OpenRGB SDK TCP binary client."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 6742,
        client_name: str = "VoiceNoah",
        timeout_seconds: float = 2.5,
    ) -> None:
        self._host = host
        self._port = int(port)
        self._client_name = client_name
        self._timeout_seconds = float(timeout_seconds)

        self._io_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._disconnect_gen = 0
        self._protocol_version = 3
        self._devices: list[RGBDevice] = []
        self._connected = False
        self._last_error: str | None = None

    @property
    def is_connected(self) -> bool:
        with self._state_lock:
            return self._connected and self._sock is not None

    @property
    def devices(self) -> list[RGBDevice]:
        with self._state_lock:
            return list(self._devices)

    @property
    def last_error(self) -> str | None:
        with self._state_lock:
            return self._last_error

    def get_status(self) -> OpenRGBStatus:
        with self._state_lock:
            return OpenRGBStatus(
                connected=self._connected,
                host=self._host,
                port=self._port,
                protocol_version=self._protocol_version if self._connected else None,
                devices=list(self._devices),
                error=self._last_error,
            )

    def set_device_enabled(self, device_id: int, enabled: bool) -> list[RGBDevice]:
        with self._state_lock:
            for dev in self._devices:
                if dev.id == device_id:
                    dev.enabled = bool(enabled)
            return list(self._devices)

    @staticmethod
    def _close_socket_quietly(sock: socket.socket | None) -> None:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    @staticmethod
    def _send_packet_on_socket(
        sock: socket.socket, device_idx: int, packet_id: int, payload: bytes = b""
    ) -> None:
        header = _HEADER_STRUCT.pack(ORGB_MAGIC, device_idx, packet_id, len(payload))
        sock.sendall(header + payload)

    @staticmethod
    def _read_packet_on_socket(sock: socket.socket) -> tuple[int, int, bytes]:
        header = _recv_exact(sock, _HEADER_STRUCT.size)
        magic, device_idx, packet_id, data_size = _HEADER_STRUCT.unpack(header)
        if magic != ORGB_MAGIC:
            raise ValueError(f"Invalid OpenRGB packet magic: {magic!r}")
        if data_size > _MAX_PACKET_BYTES:
            raise ValueError(f"OpenRGB packet data_size exceeds limit: {data_size}")
        payload = _recv_exact(sock, data_size)
        return device_idx, packet_id, payload

    def _send_request_on_socket(
        self,
        sock: socket.socket,
        device_idx: int,
        packet_id: int,
        payload: bytes = b"",
    ) -> bytes:
        self._send_packet_on_socket(sock, device_idx, packet_id, payload)
        while True:
            resp_dev, resp_pkt, resp_payload = self._read_packet_on_socket(sock)
            if resp_pkt == packet_id and (
                packet_id == PACKET_REQUEST_PROTOCOL_VERSION or resp_dev == device_idx
            ):
                return resp_payload

    def connect(
        self, host: str | None = None, port: int | None = None
    ) -> OpenRGBStatus:
        """Connect to the OpenRGB SDK server and enumerate controllers safely."""
        with self._io_lock:
            with self._state_lock:
                if host is not None:
                    self._host = host
                if port is not None:
                    self._port = int(port)
                target_host = self._host
                target_port = self._port
                client_name = self._client_name
                old_sock = self._sock
                self._sock = None
                self._connected = False
                self._last_error = None
                self._devices = []
                connect_gen = self._disconnect_gen

            self._close_socket_quietly(old_sock)

            try:
                sock = socket.create_connection(
                    (target_host, target_port),
                    timeout=self._timeout_seconds,
                )
                sock.settimeout(self._timeout_seconds)
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            except OSError as exc:
                err_msg = (
                    f"Cannot reach OpenRGB SDK at {target_host}:{target_port} ({exc})"
                )
                with self._state_lock:
                    self._last_error = err_msg
                    self._connected = False
                    self._devices = []
                    return OpenRGBStatus(
                        connected=False,
                        host=self._host,
                        port=self._port,
                        protocol_version=None,
                        devices=[],
                        error=self._last_error,
                    )

            with self._state_lock:
                if self._disconnect_gen != connect_gen:
                    aborted = True
                else:
                    aborted = False
                    self._sock = sock

            if aborted:
                self._close_socket_quietly(sock)
                return self.get_status()

            try:
                # 1. Negotiate protocol version (try v3, fallback to v2 on timeout)
                proto_ver = 3
                try:
                    ver_resp = self._send_request_on_socket(
                        sock, 0, PACKET_REQUEST_PROTOCOL_VERSION, struct.pack("<I", 3)
                    )
                    if len(ver_resp) >= 4:
                        (server_ver,) = struct.unpack_from("<I", ver_resp, 0)
                        proto_ver = min(3, int(server_ver))
                    else:
                        proto_ver = 2
                except TimeoutError:
                    proto_ver = 2

                # 2. Register client name
                client_bytes = client_name.encode("utf-8") + b"\x00"
                self._send_packet_on_socket(sock, 0, PACKET_SET_CLIENT_NAME, client_bytes)

                # 3. Query controller count
                count_buf = self._send_request_on_socket(
                    sock, 0, PACKET_REQUEST_CONTROLLER_COUNT, b""
                )
                count = (
                    struct.unpack_from("<I", count_buf, 0)[0]
                    if len(count_buf) >= 4
                    else 0
                )

                # 4. Query each controller's descriptor and switch to custom mode
                parsed: list[RGBDevice] = []
                ver_payload = struct.pack("<I", proto_ver)
                for idx in range(count):
                    raw = self._send_request_on_socket(
                        sock, idx, PACKET_REQUEST_CONTROLLER_DATA, ver_payload
                    )
                    self._send_packet_on_socket(sock, idx, PACKET_SET_CUSTOM_MODE, b"")
                    dev = parse_controller_data(
                        idx, raw, protocol_version=proto_ver
                    )
                    parsed.append(dev)
                    self._send_packet_on_socket(sock, idx, PACKET_SET_CUSTOM_MODE, b"")

                with self._state_lock:
                    if self._disconnect_gen != connect_gen or self._sock is not sock:
                        should_close = True
                        self._connected = False
                        self._devices = []
                    else:
                        should_close = False
                        self._protocol_version = proto_ver
                        self._devices = parsed
                        self._connected = True
                        self._last_error = None
                if should_close:
                    self._close_socket_quietly(sock)
            except Exception as exc:
                with self._state_lock:
                    if self._sock is sock:
                        self._sock = None
                    self._connected = False
                    self._devices = []
                    self._last_error = f"OpenRGB handshake failed: {exc}"
                self._close_socket_quietly(sock)

            return self.get_status()

    def disconnect(self) -> None:
        """Close the OpenRGB TCP socket cleanly without blocking on in-flight I/O."""
        with self._state_lock:
            self._disconnect_gen += 1
            sock = self._sock
            self._sock = None
            self._connected = False
        self._close_socket_quietly(sock)

    @staticmethod
    def _build_leds_payload(led_count: int, colors: Sequence[RGBColor]) -> bytes:
        pkt_size = 4 + 2 + led_count * 4
        payload = bytearray(pkt_size)
        struct.pack_into("<IH", payload, 0, pkt_size, led_count)

        num_colors = len(colors)
        offset = 6
        for i in range(led_count):
            c = colors[i % num_colors]
            payload[offset] = c.r
            payload[offset + 1] = c.g
            payload[offset + 2] = c.b
            payload[offset + 3] = 0
            offset += 4
        return bytes(payload)

    def update_device_leds(
        self,
        device_id: int,
        led_count: int,
        colors: Sequence[RGBColor],
    ) -> bool:
        """Send an `UPDATE_LEDS` packet for one controller."""
        if led_count <= 0 or not colors:
            return False

        with self._state_lock:
            if not self._connected or self._sock is None:
                return False

        payload = self._build_leds_payload(led_count, colors)

        with self._io_lock:
            with self._state_lock:
                sock = self._sock
                connected = self._connected
            if not connected or sock is None:
                return False
            try:
                self._send_packet_on_socket(sock, device_id, PACKET_UPDATE_LEDS, payload)
                return True
            except OSError as exc:
                with self._state_lock:
                    if self._sock is sock:
                        self._sock = None
                        self._connected = False
                        self._last_error = f"OpenRGB write failed: {exc}"
                self._close_socket_quietly(sock)
                return False

    def update_all_devices(self, colors: Sequence[RGBColor]) -> bool:
        """Send `UPDATE_LEDS` to every enabled connected OpenRGB device."""
        if not colors:
            return False

        with self._state_lock:
            if not self._connected or self._sock is None:
                return False
            targets = [
                (dev.id, dev.led_count)
                for dev in self._devices
                if dev.enabled and dev.led_count > 0
            ]

        if not targets:
            return False

        packets = [
            (dev_id, self._build_leds_payload(led_count, colors))
            for dev_id, led_count in targets
        ]

        with self._io_lock:
            with self._state_lock:
                sock = self._sock
                connected = self._connected
            if not connected or sock is None:
                return False
            try:
                for dev_id, payload in packets:
                    self._send_packet_on_socket(sock, dev_id, PACKET_UPDATE_LEDS, payload)
                return True
            except OSError as exc:
                with self._state_lock:
                    if self._sock is sock:
                        self._sock = None
                        self._connected = False
                        self._last_error = f"OpenRGB write failed: {exc}"
                self._close_socket_quietly(sock)
                return False


__all__ = [
    "DEVICE_TYPE_MAP",
    "ORGB_MAGIC",
    "OpenRGBClient",
    "OpenRGBStatus",
    "PACKET_REQUEST_CONTROLLER_COUNT",
    "PACKET_REQUEST_CONTROLLER_DATA",
    "PACKET_REQUEST_PROTOCOL_VERSION",
    "PACKET_SET_CLIENT_NAME",
    "PACKET_SET_CUSTOM_MODE",
    "PACKET_UPDATE_LEDS",
    "RGBDevice",
    "RGBZone",
    "parse_controller_data",
]
