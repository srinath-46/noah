"""Action safety classification, guards, and confirmation utterance parsing."""

from __future__ import annotations

import os
from pathlib import Path, PureWindowsPath
import re
import shlex
import time
from typing import Literal, Sequence
import uuid

from voice_noah.config import SafetyConfig
from voice_noah.events import ActionCategory, PendingConfirmation, ToolCall

CONFIRMATION_REQUIRED_CATEGORIES: frozenset[ActionCategory] = frozenset(
    {
        ActionCategory.CLOSE_APP,
        ActionCategory.MODIFY_FILE,
        ActionCategory.RUN_SHELL,
    }
)

DIRECT_CATEGORIES: frozenset[ActionCategory] = frozenset(
    {
        ActionCategory.TELEMETRY,
        ActionCategory.SCREEN_READ,
        ActionCategory.LAUNCH_APP,
        ActionCategory.MEDIA_CONTROL,
        ActionCategory.VOLUME_CONTROL,
        ActionCategory.RGB_CONTROL,
    }
)

# Critical Windows OS & desktop processes that `close_app` must never terminate.
PROTECTED_PROCESS_NAMES: frozenset[str] = frozenset(
    {
        "csrss.exe",
        "csrss",
        "wininit.exe",
        "wininit",
        "lsass.exe",
        "lsass",
        "svchost.exe",
        "svchost",
        "winlogon.exe",
        "winlogon",
        "services.exe",
        "services",
        "smss.exe",
        "smss",
        "dwm.exe",
        "dwm",
        "explorer.exe",
        "explorer",
        "system",
        "idle",
        "system idle process",
        "registry",
        "memory compression",
        "fontdrvhost.exe",
        "fontdrvhost",
    }
)

# Unconditional shell / script hosts blocked from direct `launch_app`.
SHELL_INTERPRETER_NAMES: frozenset[str] = frozenset(
    {
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "wscript",
        "wscript.exe",
        "cscript",
        "cscript.exe",
        "mshta",
        "mshta.exe",
        "wsl",
        "wsl.exe",
        "bash",
        "bash.exe",
        "sh",
        "sh.exe",
    }
)

# Python launchers require escalation when invoked with inline execution (-c / -m).
PYTHON_LAUNCHER_NAMES: frozenset[str] = frozenset(
    {
        "python",
        "python.exe",
        "python3",
        "python3.exe",
        "pythonw",
        "pythonw.exe",
        "py",
        "py.exe",
    }
)

_PYTHON_LAUNCHER_RE = re.compile(r"^python(?:w)?(?:\d+(?:\.\d+)*)?(?:\.exe)?$")
_PY_LAUNCHER_RE = re.compile(r"^py(?:\d+(?:\.\d+)*)?(?:\.exe)?$")

# Windows system directories always denied for `modify_file` even if allowlists are broad.
_DENIED_WINDOWS_SUBPATHS: tuple[str, ...] = (
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
    "system volume information",
    "$recycle.bin",
)

_APPROVE_PHRASES: tuple[str, ...] = (
    "go ahead",
    "do it",
    "yes",
    "yeah",
    "yep",
    "yup",
    "confirm",
    "confirmed",
    "approve",
    "approved",
    "proceed",
    "affirmative",
    "okay",
    "ok",
    "sure",
    "allow",
    "execute",
)

_REJECT_PHRASES: tuple[str, ...] = (
    "do not",
    "don't",
    "dont",
    "never mind",
    "nevermind",
    "hold on",
    "stop it",
    "not",
    "no",
    "nope",
    "nah",
    "cancel",
    "abort",
    "stop",
    "deny",
    "reject",
    "decline",
    "negative",
    "wait",
)


def _tokenize_launch_args(args: Sequence[str] | str | None) -> list[str]:
    if not args:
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


def _extract_executable_and_tokens(
    app_name: str, args: Sequence[str] | str | None = None
) -> tuple[str, list[str]]:
    raw = app_name.strip()
    extra_args = _tokenize_launch_args(args)
    if not raw:
        return "", extra_args

    # Tokenize command-like strings safely on Windows/POSIX without stripping backslashes
    # when quoted, falling back to whitespace split on unbalanced quotes.
    try:
        tokens = shlex.split(raw, posix=False)
    except ValueError:
        tokens = raw.split()

    if not tokens:
        return "", extra_args

    exe_token = tokens[0].strip().strip('"').strip("'")
    # Handle both Windows backslashes and POSIX forward slashes regardless of host OS.
    exe_name = PureWindowsPath(exe_token.replace("/", "\\")).name.lower()
    combined_args = [t.strip().strip('"').strip("'") for t in tokens[1:]]
    if extra_args:
        combined_args.extend(extra_args)
    return exe_name, combined_args


def _has_python_inline_flag(args: Sequence[str]) -> bool:
    for arg in args:
        stripped = arg.strip()
        if not stripped or stripped == "--":
            if stripped == "--":
                break
            continue
        if stripped in ("-c", "-m", "--command") or stripped.startswith(("-c", "-m")):
            return True
        # Combined short flags like `-uc` or `-Im`
        if stripped.startswith("-") and not stripped.startswith("--"):
            if "c" in stripped[1:] or "m" in stripped[1:]:
                return True
    return False


def _is_python_launcher_name(exe_name: str) -> bool:
    return (
        exe_name in PYTHON_LAUNCHER_NAMES
        or bool(_PYTHON_LAUNCHER_RE.match(exe_name))
        or bool(_PY_LAUNCHER_RE.match(exe_name))
    )


def is_shell_or_script_interpreter(
    app_name: str,
    args: Sequence[str] | str | None = None,
) -> bool:
    """Return True if `launch_app(app_name, args)` targets a shell or inline script host."""
    if not isinstance(app_name, str) or not app_name.strip():
        return False
    exe_name, combined_args = _extract_executable_and_tokens(app_name, args)
    if not exe_name:
        return False
    if exe_name in SHELL_INTERPRETER_NAMES:
        return True
    if _is_python_launcher_name(exe_name) and _has_python_inline_flag(combined_args):
        return True
    return False


def is_protected_process(
    target: str | int,
    *,
    current_pid: int | None = None,
) -> bool:
    """Return True if `target` refers to a protected OS process or Voice Noah itself."""
    self_pid = os.getpid() if current_pid is None else current_pid

    if isinstance(target, int) and not isinstance(target, bool):
        return target == self_pid or target in (0, 4)

    if not isinstance(target, str):
        return False

    cleaned = target.strip().strip('"').strip("'")
    if not cleaned:
        return False

    if cleaned.isdigit():
        pid = int(cleaned)
        return pid == self_pid or pid in (0, 4)

    exe_name = PureWindowsPath(cleaned.replace("/", "\\")).name.lower()
    return exe_name in PROTECTED_PROCESS_NAMES


def _strip_win32_device_namespace_prefix(raw_path: str) -> str:
    """Strip Win32 extended/device-namespace prefixes (`\\\\?\\`, `\\\\.\\`, `//?/`, `//./`, etc.)."""
    s = raw_path.strip()
    while s:
        norm = s.replace("/", "\\")
        lowered = norm.lower()
        if lowered.startswith("\\\\?\\unc\\") or lowered.startswith("\\\\.\\unc\\"):
            s = "\\\\" + norm[8:]
            continue
        if lowered.startswith("\\\\?\\globalroot\\") or lowered.startswith("\\\\.\\globalroot\\"):
            s = norm[15:]
            continue
        if lowered.startswith("\\\\?\\") or lowered.startswith("\\\\.\\"):
            s = norm[4:]
            continue
        if lowered.startswith("\\??\\"):
            s = norm[4:]
            continue
        if lowered.startswith("??\\"):
            s = norm[3:]
            continue
        if lowered.startswith("globalroot\\"):
            s = norm[11:]
            continue
        break
    return s


def _normalize_windows_or_local_path(raw_path: str | Path) -> tuple[Path, str]:
    text = _strip_win32_device_namespace_prefix(str(raw_path))
    resolved = Path(text).expanduser().resolve(strict=False)
    norm_str = os.path.normcase(str(resolved)).replace("/", "\\")
    norm_str = _strip_win32_device_namespace_prefix(norm_str).replace("/", "\\")
    return resolved, norm_str


def _is_under_denied_system_dir(norm_path_str: str) -> bool:
    stripped = _strip_win32_device_namespace_prefix(norm_path_str)
    lowered = stripped.replace("/", "\\").lower()

    # Check Windows drive-rooted system folders (e.g. c:\windows\..., d:\program files\...)
    drive_match = re.match(r"^[a-z]:\\(.*)$", lowered)
    if drive_match:
        rel = drive_match.group(1)
        for denied in _DENIED_WINDOWS_SUBPATHS:
            if rel == denied or rel.startswith(denied + "\\"):
                return True

    # Check UNC admin shares pointing to drive-rooted system folders (e.g. \\localhost\c$\windows\...)
    unc_drive_match = re.match(r"^\\\\[^\\]+\\[a-z]\$\\(.*)$", lowered)
    if unc_drive_match:
        rel = unc_drive_match.group(1)
        for denied in _DENIED_WINDOWS_SUBPATHS:
            if rel == denied or rel.startswith(denied + "\\"):
                return True

    # Also check Windows env-configured roots if present
    for env_var in ("SYSTEMROOT", "WINDIR", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA"):
        env_val = os.environ.get(env_var)
        if env_val:
            _, env_norm = _normalize_windows_or_local_path(env_val)
            env_norm = env_norm.lower()
            if lowered == env_norm or lowered.startswith(env_norm + "\\"):
                return True

    return False


class SafetyPolicy:
    """Enforces direct vs confirmation-gated boundaries and safety guards."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()

    @staticmethod
    def requires_confirmation(category: ActionCategory) -> bool:
        """Return True if actions in `category` require explicit user confirmation."""
        return category in CONFIRMATION_REQUIRED_CATEGORIES

    def requires_confirmation_for_call(
        self,
        category: ActionCategory,
        arguments: dict[str, Any] | None = None,
    ) -> bool:
        """Return True if this specific tool call requires confirmation under current config."""
        if category not in CONFIRMATION_REQUIRED_CATEGORIES:
            return False
        if not self.config.confirm_destructive_only:
            return True

        args = arguments or {}
        if category == ActionCategory.MODIFY_FILE:
            op = str(args.get("operation", "")).strip().lower()
            return op == "delete"
        if category == ActionCategory.RUN_SHELL:
            cmd = str(args.get("command", "")).lower()
            return bool(
                re.search(
                    r"\b(del|erase|rm|rmdir|rd|remove-item|format|shutdown|"
                    r"restart-computer|stop-computer|clear-content|taskkill)\b",
                    cmd,
                )
            )
        if category == ActionCategory.CLOSE_APP:
            return False
        return True

    @staticmethod
    def is_direct(category: ActionCategory) -> bool:
        """Return True if actions in `category` may execute without confirmation."""
        return category in DIRECT_CATEGORIES

    @staticmethod
    def is_shell_or_script_launch(
        app_name: str,
        args: Sequence[str] | str | None = None,
    ) -> bool:
        """Detect shell/script interpreters that must not bypass `RUN_SHELL` gating."""
        return is_shell_or_script_interpreter(app_name, args)

    @staticmethod
    def is_protected_process(
        target: str | int,
        *,
        current_pid: int | None = None,
    ) -> bool:
        """Check whether `target` is in the protected system/self process denylist."""
        return is_protected_process(target, current_pid=current_pid)

    def is_path_allowed_for_modification(
        self,
        path: str | Path,
    ) -> tuple[bool, str | None]:
        """Validate `modify_file` target path against system dirs and optional allowlist."""
        raw_str = str(path)
        if not raw_str.strip() or "\x00" in raw_str:
            return False, "File path is empty or contains invalid characters."
        if not _strip_win32_device_namespace_prefix(raw_str):
            return False, "File path is empty or contains invalid device prefix."

        resolved, norm_str = _normalize_windows_or_local_path(raw_str)
        if _is_under_denied_system_dir(norm_str):
            return False, f"Modifying protected system directory path is denied: {resolved}"

        if self.config.allowed_file_roots is not None:
            if not self.config.allowed_file_roots:
                return False, "No allowed_file_roots are configured for file modifications."
            for root in self.config.allowed_file_roots:
                root_resolved, _ = _normalize_windows_or_local_path(root)
                try:
                    resolved.relative_to(root_resolved)
                    return True, None
                except ValueError:
                    continue
            return False, f"Path {resolved} is outside configured allowed_file_roots."

        return True, None

    def validate_shell_cwd(
        self,
        cwd: str | Path | None = None,
    ) -> tuple[bool, str | None]:
        """Ensure confirmed shell commands never default to or target Windows system dirs."""
        candidate = cwd if cwd is not None else self.config.allowed_shell_cwd
        if candidate is None:
            return True, None
        raw_str = str(candidate)
        if not raw_str.strip() or "\x00" in raw_str:
            return False, "Shell working directory is empty or invalid."
        if not _strip_win32_device_namespace_prefix(raw_str):
            return False, "Shell working directory is empty or contains invalid device prefix."
        resolved, norm_str = _normalize_windows_or_local_path(raw_str)
        if _is_under_denied_system_dir(norm_str):
            return False, f"Shell working directory inside system folder is denied: {resolved}"
        return True, None

    @staticmethod
    def parse_confirmation_utterance(
        text: str,
    ) -> Literal["approve", "reject", "unknown"]:
        """Classify a spoken/typed confirmation response as approve, reject, or unknown."""
        if not isinstance(text, str):
            return "unknown"

        # Normalize contractions & punctuation while keeping apostrophes inside words cleanly
        lowered = text.lower().strip()
        if not lowered:
            return "unknown"

        # Replace punctuation (except apostrophe) with spaces and collapse whitespace
        cleaned = re.sub(r"[^a-z0-9'\s]", " ", lowered)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            return "unknown"

        has_reject = False
        for phrase in _REJECT_PHRASES:
            pattern = rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])"
            if re.search(pattern, cleaned):
                has_reject = True
                break

        has_approve = False
        for phrase in _APPROVE_PHRASES:
            pattern = rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])"
            if re.search(pattern, cleaned):
                has_approve = True
                break

        # Negation like "don't proceed" or "no, confirm nothing" must never approve.
        if has_reject and not has_approve:
            return "reject"
        if has_reject and has_approve:
            # Explicit negation phrases ("don't", "do not", "no", "cancel", "abort", "stop")
            # combined with an action verb ("proceed", "confirm", "do it") mean reject,
            # whereas contradictory "yes cancel" stays safe by rejecting or unknown.
            negation_prefix = re.search(
                r"\b(don't|dont|do not|no|not|never)\b", cleaned
            )
            if negation_prefix:
                return "reject"
            return "unknown"
        if has_approve:
            return "approve"
        return "unknown"

    def build_pending_confirmation(
        self,
        *,
        category: ActionCategory,
        description: str,
        tool_call: ToolCall,
        now: float | None = None,
        token: str | None = None,
    ) -> PendingConfirmation:
        """Construct a `PendingConfirmation` with configured timeout expiry."""
        created_at = time.monotonic() if now is None else now
        expires_at = created_at + self.config.confirmation_timeout_seconds
        return PendingConfirmation(
            token=token or uuid.uuid4().hex[:12],
            category=category,
            description=description,
            tool_call=tool_call,
            created_at=created_at,
            expires_at=expires_at,
        )


__all__ = [
    "CONFIRMATION_REQUIRED_CATEGORIES",
    "DIRECT_CATEGORIES",
    "PROTECTED_PROCESS_NAMES",
    "PYTHON_LAUNCHER_NAMES",
    "PendingConfirmation",
    "SHELL_INTERPRETER_NAMES",
    "SafetyPolicy",
    "is_protected_process",
    "is_shell_or_script_interpreter",
]
