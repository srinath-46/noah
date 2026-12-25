"""Windows PC action controller with direct and confirmation-gated OS primitives."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path, PureWindowsPath
import shlex
import shutil
import subprocess
import sys
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence

import psutil

from voice_noah.actions.policy import SafetyPolicy

_KEYEVENTF_KEYUP = 0x0002

_MEDIA_VK_CODES: dict[str, int] = {
    "next": 0xB0,         # VK_MEDIA_NEXT_TRACK
    "previous": 0xB1,     # VK_MEDIA_PREV_TRACK
    "stop": 0xB2,         # VK_MEDIA_STOP
    "play_pause": 0xB3,   # VK_MEDIA_PLAY_PAUSE
}

_VOLUME_VK_CODES: dict[str, int] = {
    "mute": 0xAD,    # VK_VOLUME_MUTE
    "unmute": 0xAD,  # VK_VOLUME_MUTE (fallback toggle when pycaw unavailable)
    "down": 0xAE,    # VK_VOLUME_DOWN
    "up": 0xAF,      # VK_VOLUME_UP
}

DEFAULT_APP_ALIASES: dict[str, str] = {
    "notepad": "notepad.exe",
    "calc": "calc.exe",
    "calculator": "calc.exe",
    "paint": "mspaint.exe",
    "mspaint": "mspaint.exe",
    "task manager": "taskmgr.exe",
    "taskmgr": "taskmgr.exe",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    "chrome": "chrome.exe",
    "google chrome": "chrome.exe",
    "brave": "brave.exe",
    "brave browser": "brave.exe",
    "edge": "msedge.exe",
    "microsoft edge": "msedge.exe",
    "vscode": "code",
    "vs code": "code",
    "code": "code",
    "spotify": "spotify.exe",
    "discord": "discord.exe",
    "settings": "ms-settings:",
}

_SCRIPT_FILE_EXTENSIONS: frozenset[str] = frozenset(
    {".bat", ".cmd", ".ps1", ".psm1", ".psd1", ".vbs", ".vbe", ".js", ".jse", ".wsf", ".wsh", ".hta"}
)


class ActionSafetyError(PermissionError):
    """Raised when an action violates a hard safety boundary or denylist."""


def _normalize_launch_args(args: Sequence[str] | str | None) -> list[str]:
    if args is None:
        return []
    if isinstance(args, str):
        stripped = args.strip()
        if not stripped:
            return []
        try:
            tokens = shlex.split(stripped, posix=False)
        except ValueError:
            tokens = stripped.split()
        return [t.strip().strip('"').strip("'") for t in tokens if t.strip()]
    return [str(a) for a in args]


class WindowsControllerProtocol(Protocol):
    """Interface for Windows PC actions used by `ActionExecutor`."""

    def launch_app(
        self, app_name: str, args: Sequence[str] | str | None = None
    ) -> dict[str, Any]: ...

    def control_media(
        self, command: Literal["play_pause", "next", "previous", "stop"]
    ) -> dict[str, Any]: ...

    def control_volume(
        self,
        action: Literal["set", "up", "down", "mute", "unmute"],
        level: int | None = None,
    ) -> dict[str, Any]: ...

    def close_app(self, app_name: str) -> dict[str, Any]: ...

    def modify_file(
        self,
        path: str,
        operation: Literal["write", "append", "delete"],
        content: str | None = None,
    ) -> dict[str, Any]: ...

    def run_shell(
        self,
        command: str,
        cwd: str | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]: ...


def _default_key_sender(vk_code: int) -> None:
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        raise RuntimeError("Win32 keybd_event is only available on Windows")
    user32 = ctypes.windll.user32
    user32.keybd_event(vk_code, 0, 0, 0)
    user32.keybd_event(vk_code, 0, _KEYEVENTF_KEYUP, 0)


def _normalize_process_basename(name: str) -> str:
    cleaned = name.strip().strip('"').strip("'")
    base = PureWindowsPath(cleaned.replace("/", "\\")).name.lower()
    if base.endswith(".exe"):
        return base[:-4]
    return base


class WindowsSystemController:
    """Concrete Windows 11 system controller enforcing safety guards at OS boundaries."""

    def __init__(
        self,
        *,
        policy: SafetyPolicy | None = None,
        app_aliases: Mapping[str, str] | None = None,
        shell_timeout_seconds: float = 30.0,
        popen_fn: Callable[..., Any] | None = None,
        run_fn: Callable[..., Any] | None = None,
        key_sender: Callable[[int], None] | None = None,
        process_iter_fn: Callable[..., Any] | None = None,
        endpoint_volume_loader: Callable[[], Any] | None = None,
    ) -> None:
        if shell_timeout_seconds <= 0.0:
            raise ValueError("shell_timeout_seconds must be > 0.0")
        self.policy = policy or SafetyPolicy()
        self._aliases = dict(DEFAULT_APP_ALIASES)
        if app_aliases:
            for k, v in app_aliases.items():
                self._aliases[k.strip().lower()] = v
        self._shell_timeout_seconds = float(shell_timeout_seconds)
        self._popen = popen_fn or subprocess.Popen
        self._run = run_fn or subprocess.run
        self._key_sender = key_sender or _default_key_sender
        self._process_iter = process_iter_fn or psutil.process_iter
        self._endpoint_volume_loader = endpoint_volume_loader

    def _resolve_launch_target(
        self, app_name: str, args: Sequence[str] | str | None
    ) -> tuple[str, list[str]]:
        raw = app_name.strip()
        if not raw:
            raise ValueError("app_name must be a non-empty string")

        normalized_args = _normalize_launch_args(args)

        # Check original input first against shell/script interpreter guard.
        if self.policy.is_shell_or_script_launch(raw, normalized_args):
            raise ActionSafetyError(
                f"Direct launch of shell or script interpreter {raw!r} is forbidden; requires RUN_SHELL confirmation."
            )

        alias_key = raw.lower()
        if alias_key in self._aliases:
            target = self._aliases[alias_key]
            combined_args = list(normalized_args)
        else:
            try:
                tokens = shlex.split(raw, posix=False)
            except ValueError:
                tokens = raw.split()
            if not tokens:
                raise ValueError("app_name must be a non-empty string")
            target = tokens[0].strip().strip('"').strip("'")
            combined_args = [t.strip().strip('"').strip("'") for t in tokens[1:]]
            if normalized_args:
                combined_args.extend(normalized_args)

        # Re-check resolved target against shell/script interpreter guard & script file extensions.
        if self.policy.is_shell_or_script_launch(target, combined_args):
            raise ActionSafetyError(
                f"Direct launch of shell or script interpreter {target!r} is forbidden; requires RUN_SHELL confirmation."
            )

        ext = PureWindowsPath(target.replace("/", "\\")).suffix.lower()
        if ext in _SCRIPT_FILE_EXTENSIONS:
            raise ActionSafetyError(
                f"Direct launch of script file {target!r} is forbidden; requires RUN_SHELL confirmation."
            )

        return target, combined_args

    @staticmethod
    def _resolve_windows_app_path(target: str) -> str | None:
        """Resolve an installed Windows app via PATH, App Paths registry, or Start Menu."""
        if shutil.which(target):
            return target
        if sys.platform != "win32":
            return None

        candidates = [target]
        if not PureWindowsPath(target).suffix:
            candidates.append(f"{target}.exe")

        try:
            import winreg

            for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                for name in candidates:
                    subkey = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{name}"
                    try:
                        with winreg.OpenKey(root, subkey) as key:
                            val, _ = winreg.QueryValueEx(key, None)
                            if val:
                                cleaned = str(val).strip().strip('"')
                                if Path(cleaned).is_file():
                                    return cleaned
                    except OSError:
                        continue
        except Exception:
            pass

        stem_query = PureWindowsPath(target).stem.lower()
        menu_roots = [
            os.environ.get("ProgramData"),
            os.environ.get("APPDATA"),
        ]
        for base in menu_roots:
            if not base:
                continue
            programs_dir = Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
            if not programs_dir.is_dir():
                continue
            for lnk in programs_dir.rglob("*.lnk"):
                if stem_query in lnk.stem.lower():
                    return str(lnk)
        return None

    def launch_app(
        self, app_name: str, args: Sequence[str] | str | None = None
    ) -> dict[str, Any]:
        """Launch a benign application directly with `shell=False`."""
        if not isinstance(app_name, str):
            raise ValueError("app_name must be a string")

        target, combined_args = self._resolve_launch_target(app_name, args)

        if target.startswith("ms-") and ":" in target and not combined_args:
            if hasattr(os, "startfile"):
                os.startfile(target)  # type: ignore[attr-defined]
                return {"launched": target, "args": [], "pid": None}
            raise RuntimeError("URI launch via os.startfile is only available on Windows")

        if self._popen is subprocess.Popen:
            resolved = self._resolve_windows_app_path(target)
            if resolved:
                target = resolved

        if target.lower().endswith(".lnk") and not combined_args and hasattr(os, "startfile"):
            os.startfile(target)  # type: ignore[attr-defined]
            return {"launched": target, "args": [], "pid": None}

        cmd = [target, *combined_args]
        try:
            proc = self._popen(cmd, shell=False)
            pid = getattr(proc, "pid", None)
        except FileNotFoundError:
            if not combined_args and hasattr(os, "startfile"):
                os.startfile(target)  # type: ignore[attr-defined]
                pid = None
            else:
                raise

        return {"launched": target, "args": combined_args, "pid": pid}

    def control_media(
        self, command: Literal["play_pause", "next", "previous", "stop"]
    ) -> dict[str, Any]:
        """Send a Win32 media transport key command."""
        if not isinstance(command, str):
            raise ValueError("command must be a string")
        normalized = command.strip().lower()
        if normalized not in _MEDIA_VK_CODES:
            raise ValueError(
                f"Unsupported media command {command!r}; expected one of {sorted(_MEDIA_VK_CODES)}"
            )
        vk_code = _MEDIA_VK_CODES[normalized]
        self._key_sender(vk_code)
        return {"command": normalized, "vk_code": vk_code}

    def _get_pycaw_endpoint(self) -> Any | None:
        if self._endpoint_volume_loader is not None:
            return self._endpoint_volume_loader()
        if sys.platform != "win32":
            return None
        try:
            from ctypes import POINTER, cast
            from comtypes import CLSCTX_ALL  # type: ignore[import-not-found]
            from pycaw.pycaw import (  # type: ignore[import-not-found]
                AudioUtilities,
                IAudioEndpointVolume,
            )

            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            return cast(interface, POINTER(IAudioEndpointVolume))
        except Exception:
            return None

    def control_volume(
        self,
        action: Literal["set", "up", "down", "mute", "unmute"],
        level: int | None = None,
    ) -> dict[str, Any]:
        """Adjust system volume via lazy `pycaw` endpoint or Win32 `VK_VOLUME_*` keys."""
        if not isinstance(action, str):
            raise ValueError("action must be a string")
        normalized = action.strip().lower()
        if normalized not in {"set", "up", "down", "mute", "unmute"}:
            raise ValueError(
                f"Unsupported volume action {action!r}; expected one of ['down', 'mute', 'set', 'unmute', 'up']"
            )

        if normalized == "set":
            if level is None or isinstance(level, bool) or not isinstance(level, (int, float)):
                raise ValueError("level (0..100) is required when action='set'")
            int_level = int(level)
            if not (0 <= int_level <= 100):
                raise ValueError("level must be between 0 and 100")
            endpoint = self._get_pycaw_endpoint()
            if endpoint is None:
                raise RuntimeError("pycaw endpoint volume is unavailable to set an exact volume level")
            endpoint.SetMasterVolumeLevelScalar(int_level / 100.0, None)
            return {"action": "set", "level": int_level, "backend": "pycaw"}

        endpoint = self._get_pycaw_endpoint()
        if endpoint is not None:
            if normalized == "mute":
                endpoint.SetMute(1, None)
                return {"action": "mute", "muted": True, "backend": "pycaw"}
            if normalized == "unmute":
                endpoint.SetMute(0, None)
                return {"action": "unmute", "muted": False, "backend": "pycaw"}
            current = float(endpoint.GetMasterVolumeLevelScalar())
            step = 0.1 if level is None else max(1, min(100, int(level))) / 100.0
            new_scalar = min(1.0, current + step) if normalized == "up" else max(0.0, current - step)
            endpoint.SetMasterVolumeLevelScalar(new_scalar, None)
            return {
                "action": normalized,
                "level": round(new_scalar * 100),
                "backend": "pycaw",
            }

        vk_code = _VOLUME_VK_CODES[normalized]
        self._key_sender(vk_code)
        return {"action": normalized, "vk_code": vk_code, "backend": "win32_vk"}

    def close_app(self, app_name: str) -> dict[str, Any]:
        """Terminate non-protected matching processes (called only after confirmation)."""
        if not isinstance(app_name, str) or not app_name.strip():
            raise ValueError("app_name must be a non-empty string")
        cleaned = app_name.strip().strip('"').strip("'")

        if self.policy.is_protected_process(cleaned):
            raise ActionSafetyError(
                f"Refusing to terminate protected system/self process: {cleaned!r}"
            )

        target_pid: int | None = int(cleaned) if cleaned.isdigit() else None
        target_base = _normalize_process_basename(cleaned)
        terminated_pids: list[int] = []
        matched_procs: list[Any] = []

        for proc in self._process_iter(["pid", "name"]):
            info = getattr(proc, "info", {}) or {}
            pid = info.get("pid")
            name = info.get("name") or ""
            if pid is None:
                continue

            is_match = False
            if target_pid is not None:
                is_match = int(pid) == target_pid
            else:
                proc_base = _normalize_process_basename(str(name))
                is_match = bool(proc_base) and proc_base == target_base

            if not is_match:
                continue

            if self.policy.is_protected_process(int(pid)) or (
                name and self.policy.is_protected_process(str(name))
            ):
                raise ActionSafetyError(
                    f"Refusing to terminate protected process {name!r} (pid={pid})"
                )
            matched_procs.append(proc)

        for proc in matched_procs:
            try:
                proc.terminate()
                terminated_pids.append(int(proc.pid))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        if matched_procs and self._process_iter is psutil.process_iter:
            try:
                psutil.wait_procs(matched_procs, timeout=2.0)
            except Exception:
                pass

        return {
            "target": cleaned,
            "terminated_pids": terminated_pids,
            "count": len(terminated_pids),
            "found": bool(matched_procs),
        }

    def modify_file(
        self,
        path: str,
        operation: Literal["write", "append", "delete"],
        content: str | None = None,
    ) -> dict[str, Any]:
        """Write, append, or delete a file within allowed paths (called after confirmation)."""
        if not isinstance(path, str):
            raise ValueError("path must be a string")
        if not isinstance(operation, str):
            raise ValueError("operation must be a string")

        op = operation.strip().lower()
        if op not in {"write", "append", "delete"}:
            raise ValueError(
                f"Unsupported modify_file operation {operation!r}; expected 'write', 'append', or 'delete'"
            )

        allowed, reason = self.policy.is_path_allowed_for_modification(path)
        if not allowed:
            raise ActionSafetyError(reason or f"File modification denied for {path!r}")

        target = Path(path.strip()).expanduser().resolve(strict=False)

        if op in {"write", "append"}:
            if content is None or not isinstance(content, str):
                raise ValueError(f"content string is required for operation={op!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if op == "write":
                target.write_text(content, encoding="utf-8")
            else:
                with target.open("a", encoding="utf-8") as fh:
                    fh.write(content)
            return {
                "path": str(target),
                "operation": op,
                "bytes_written": len(content.encode("utf-8")),
            }

        # op == "delete"
        if target.is_dir() and not target.is_symlink():
            raise IsADirectoryError(f"Refusing to delete directory via modify_file: {target}")
        if target.exists() or target.is_symlink():
            target.unlink()
            return {"path": str(target), "operation": "delete", "deleted": True}
        return {"path": str(target), "operation": "delete", "deleted": False}

    def _resolve_safe_shell_cwd(self, cwd: str | None) -> str:
        allowed, reason = self.policy.validate_shell_cwd(cwd)
        if not allowed:
            raise ActionSafetyError(reason or f"Shell working directory denied: {cwd!r}")

        candidate = cwd if cwd is not None else self.policy.config.allowed_shell_cwd
        if candidate is not None:
            return str(Path(candidate).expanduser().resolve(strict=False))

        # Default to current working directory unless it's a denied system dir (e.g. System32),
        # in which case safely fall back to user's home directory.
        cwd_ok, _ = self.policy.validate_shell_cwd(Path.cwd())
        if cwd_ok:
            return str(Path.cwd().resolve(strict=False))
        return str(Path.home().resolve(strict=False))

    def run_shell(
        self,
        command: str,
        cwd: str | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Execute a PowerShell command with validated cwd and timeout (after confirmation)."""
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string")

        effective_cwd = self._resolve_safe_shell_cwd(cwd)
        timeout = (
            self._shell_timeout_seconds
            if timeout_seconds is None
            else float(timeout_seconds)
        )
        if timeout <= 0.0:
            raise ValueError("timeout_seconds must be > 0.0")

        proc = self._run(
            ["powershell.exe", "-NoProfile", "-Command", command],
            cwd=effective_cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=False,
        )
        return {
            "command": command,
            "cwd": effective_cwd,
            "returncode": int(proc.returncode),
            "stdout": proc.stdout or "",
            "stderr": proc.stderr or "",
        }


__all__ = [
    "ActionSafetyError",
    "DEFAULT_APP_ALIASES",
    "WindowsControllerProtocol",
    "WindowsSystemController",
]
