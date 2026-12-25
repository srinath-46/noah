"""Screen capture abstractions and lazy `mss` + `Pillow` implementation for Brain Vision."""

from __future__ import annotations

import io
from typing import Any, Literal, Protocol, runtime_checkable

from voice_noah.events import ScreenFrame


class ScreenCaptureError(RuntimeError):
    """Raised when screen capture fails or required capture libraries are missing."""


@runtime_checkable
class ScreenCapturerProtocol(Protocol):
    """Protocol for capturing the desktop screen into a `ScreenFrame`."""

    def capture_png_or_jpeg(
        self,
        max_width: int = 1280,
        quality: int = 80,
    ) -> ScreenFrame:
        """Capture the primary screen, resize proportionally, and encode bytes."""
        ...


class MSSScreenCapturer:
    """Primary-monitor screen capturer using lazy-imported `mss` and `PIL.Image`."""

    def __init__(
        self,
        *,
        monitor_index: int = 1,
        image_format: Literal["jpeg", "png"] = "jpeg",
    ) -> None:
        if monitor_index < 0:
            raise ValueError(f"monitor_index must be >= 0, got {monitor_index}")
        fmt = image_format.lower()
        if fmt not in ("jpeg", "png"):
            raise ValueError(f"image_format must be 'jpeg' or 'png', got {image_format!r}")
        self.monitor_index = monitor_index
        self.image_format: Literal["jpeg", "png"] = fmt  # type: ignore[assignment]

    def capture_png_or_jpeg(
        self,
        max_width: int = 1280,
        quality: int = 80,
    ) -> ScreenFrame:
        """Grab primary monitor, resize proportionally to `max_width`, and encode."""
        if max_width < 1:
            raise ValueError(f"max_width must be >= 1, got {max_width}")
        if not (1 <= quality <= 100):
            raise ValueError(f"quality must be between 1 and 100, got {quality}")

        try:
            import mss  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ScreenCaptureError(
                "The 'mss' package is required for screen capture. "
                "Install optional extra with: pip install -e \".[brain]\""
            ) from exc

        try:
            from PIL import Image  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ScreenCaptureError(
                "The 'Pillow' package is required for screen image resizing/encoding. "
                "Install optional extra with: pip install -e \".[brain]\""
            ) from exc

        try:
            with mss.mss() as sct:
                monitors = getattr(sct, "monitors", None)
                if not monitors:
                    raise ScreenCaptureError("No monitors reported by mss.")
                idx = self.monitor_index if self.monitor_index < len(monitors) else 0
                monitor = monitors[idx]
                raw = sct.grab(monitor)
        except ScreenCaptureError:
            raise
        except Exception as exc:
            raise ScreenCaptureError(f"Screen grab failed: {exc}") from exc

        try:
            img = self._raw_to_pil_image(Image, raw)
            if img.width > max_width:
                scale = max_width / float(img.width)
                new_height = max(1, round(img.height * scale))
                resampling = getattr(Image, "Resampling", Image)
                lanczos = getattr(resampling, "LANCZOS", getattr(Image, "BICUBIC", 3))
                img = img.resize((max_width, new_height), lanczos)

            buffer = io.BytesIO()
            if self.image_format == "png":
                img.save(buffer, format="PNG", optimize=True)
                mime_type = "image/png"
            else:
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
                img.save(buffer, format="JPEG", quality=quality, optimize=True)
                mime_type = "image/jpeg"

            return ScreenFrame(
                data=buffer.getvalue(),
                mime_type=mime_type,
                width=int(img.width),
                height=int(img.height),
            )
        except ScreenCaptureError:
            raise
        except Exception as exc:
            raise ScreenCaptureError(f"Screen image encoding failed: {exc}") from exc

    @staticmethod
    def _raw_to_pil_image(image_cls: Any, raw: Any) -> Any:
        size = getattr(raw, "size", None)
        if size is None:
            size = (int(getattr(raw, "width")), int(getattr(raw, "height")))

        bgra = getattr(raw, "bgra", None)
        if bgra is not None:
            return image_cls.frombytes("RGB", size, bgra, "raw", "BGRX")

        rgb = getattr(raw, "rgb", None)
        if rgb is not None:
            return image_cls.frombytes("RGB", size, rgb)

        raise ScreenCaptureError("Captured frame did not expose 'bgra' or 'rgb' pixel buffers.")


__all__ = [
    "MSSScreenCapturer",
    "ScreenCaptureError",
    "ScreenCapturerProtocol",
]
