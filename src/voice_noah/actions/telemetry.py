"""System telemetry collection (CPU, RAM via psutil; NVIDIA GPU via lazy pynvml)."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

import psutil

from voice_noah.events import EventBus, TelemetrySnapshot

_logger = logging.getLogger(__name__)


def _decode_nvml_name(raw_name: Any) -> str:
    if isinstance(raw_name, bytes):
        return raw_name.decode("utf-8", errors="replace").strip() or "NVIDIA GPU"
    text = str(raw_name).strip()
    return text or "NVIDIA GPU"


class TelemetryProvider:
    """Collects CPU, RAM, and optional NVIDIA GPU metrics with graceful fallback."""

    def __init__(
        self,
        *,
        psutil_module: Any | None = None,
        nvml_loader: Callable[[], Any] | None = None,
        device_index: int = 0,
        event_bus: EventBus | None = None,
        fallback_gpu_name: str = "Unavailable",
    ) -> None:
        if device_index < 0:
            raise ValueError("device_index must be >= 0")
        self._psutil = psutil_module or psutil
        self._nvml_loader = nvml_loader
        self._device_index = device_index
        self._event_bus = event_bus
        self._fallback_gpu_name = fallback_gpu_name

        self._nvml: Any | None = None
        self._nvml_initialized = False
        self._nvml_unavailable = False

        # Prime non-blocking CPU percentage baseline without failing if mocked minimally.
        try:
            self._psutil.cpu_percent(interval=None)
        except Exception:
            pass

    def _ensure_nvml(self) -> Any | None:
        if self._nvml_unavailable:
            return None
        if self._nvml_initialized and self._nvml is not None:
            return self._nvml

        try:
            if self._nvml_loader is not None:
                nvml = self._nvml_loader()
            else:
                import pynvml  # type: ignore[import-not-found]

                nvml = pynvml
            if nvml is None:
                self._nvml_unavailable = True
                return None
            nvml.nvmlInit()
            self._nvml = nvml
            self._nvml_initialized = True
            return nvml
        except Exception as exc:
            _logger.debug("NVML unavailable; falling back to CPU/RAM telemetry only: %s", exc)
            self._nvml = None
            self._nvml_initialized = False
            self._nvml_unavailable = True
            return None

    def _collect_gpu_metrics(
        self,
    ) -> tuple[str, float | None, float | None, float | None, float | None]:
        nvml = self._ensure_nvml()
        if nvml is None:
            return self._fallback_gpu_name, None, None, None, None

        try:
            handle = nvml.nvmlDeviceGetHandleByIndex(self._device_index)
            gpu_name = _decode_nvml_name(nvml.nvmlDeviceGetName(handle))
            util = nvml.nvmlDeviceGetUtilizationRates(handle)
            mem = nvml.nvmlDeviceGetMemoryInfo(handle)
            temp_flag = getattr(nvml, "NVML_TEMPERATURE_GPU", 0)
            temp_c = float(nvml.nvmlDeviceGetTemperature(handle, temp_flag))
            vram_used_mb = round(float(mem.used) / (1024.0 * 1024.0), 1)
            vram_total_mb = round(float(mem.total) / (1024.0 * 1024.0), 1)
            return (
                gpu_name,
                float(util.gpu),
                vram_used_mb,
                vram_total_mb,
                temp_c,
            )
        except Exception as exc:
            _logger.debug("NVML GPU query failed; returning None GPU metrics: %s", exc)
            return self._fallback_gpu_name, None, None, None, None

    def collect(self, *, now: float | None = None) -> TelemetrySnapshot:
        """Collect a point-in-time `TelemetrySnapshot`."""
        cpu_percent = round(float(self._psutil.cpu_percent(interval=None)), 1)
        vm = self._psutil.virtual_memory()
        ram_percent = round(float(vm.percent), 1)
        bytes_per_gb = 1024.0 * 1024.0 * 1024.0
        ram_used_gb = round(float(vm.used) / bytes_per_gb, 2)
        ram_total_gb = round(float(vm.total) / bytes_per_gb, 2)

        gpu_name, gpu_util, vram_used_mb, vram_total_mb, gpu_temp_c = self._collect_gpu_metrics()

        return TelemetrySnapshot(
            cpu_percent=cpu_percent,
            ram_percent=ram_percent,
            ram_used_gb=ram_used_gb,
            ram_total_gb=ram_total_gb,
            gpu_name=gpu_name,
            gpu_util_percent=gpu_util,
            vram_used_mb=vram_used_mb,
            vram_total_mb=vram_total_mb,
            gpu_temp_c=gpu_temp_c,
            timestamp=time.time() if now is None else float(now),
        )

    def poll_once(self, *, now: float | None = None) -> TelemetrySnapshot:
        """Collect telemetry and emit `telemetry_updated` if an EventBus is attached."""
        snap = self.collect(now=now)
        if self._event_bus is not None:
            self._event_bus.emit_telemetry_updated(snap)
        return snap

    def shutdown(self) -> None:
        """Release NVML resources if initialized."""
        if self._nvml_initialized and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        self._nvml_initialized = False
        self._nvml = None

    @staticmethod
    def to_dict(snapshot: TelemetrySnapshot) -> dict[str, Any]:
        """Serialize a `TelemetrySnapshot` into a JSON-safe dictionary."""
        return {
            "cpu_percent": snapshot.cpu_percent,
            "ram_percent": snapshot.ram_percent,
            "ram_used_gb": snapshot.ram_used_gb,
            "ram_total_gb": snapshot.ram_total_gb,
            "gpu_name": snapshot.gpu_name,
            "gpu_util_percent": snapshot.gpu_util_percent,
            "vram_used_mb": snapshot.vram_used_mb,
            "vram_total_mb": snapshot.vram_total_mb,
            "gpu_temp_c": snapshot.gpu_temp_c,
            "timestamp": snapshot.timestamp,
        }


__all__ = ["TelemetryProvider"]
