"""Action safety policy and execution subpackage.

Note: M4 modules (`telemetry`, `pc_control`, `executor`) are intentionally NOT
imported eagerly here to keep M1 isolated from M4 dependencies.
"""

from voice_noah.actions.policy import (
    CONFIRMATION_REQUIRED_CATEGORIES,
    DIRECT_CATEGORIES,
    PendingConfirmation,
    SafetyPolicy,
    is_protected_process,
    is_shell_or_script_interpreter,
)

__all__ = [
    "CONFIRMATION_REQUIRED_CATEGORIES",
    "DIRECT_CATEGORIES",
    "PendingConfirmation",
    "SafetyPolicy",
    "is_protected_process",
    "is_shell_or_script_interpreter",
]
