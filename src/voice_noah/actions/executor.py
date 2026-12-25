"""Single-entry-point ActionExecutor enforcing direct vs confirmation-gated safety."""

from __future__ import annotations

from collections import OrderedDict
import subprocess
import threading
import time
from typing import Any
import uuid

from voice_noah.actions.pc_control import (
    ActionSafetyError,
    WindowsControllerProtocol,
    WindowsSystemController,
    _normalize_launch_args,
)
from voice_noah.actions.policy import SafetyPolicy
from voice_noah.actions.telemetry import TelemetryProvider
from voice_noah.events import (
    ActionCard,
    ActionCategory,
    CardStatus,
    EventBus,
    PendingConfirmation,
    ScreenFrame,
    ToolCall,
    ToolResult,
)

_MAX_RESOLVED_HISTORY = 128

_TOOL_CATEGORIES: dict[str, ActionCategory] = {
    "get_system_telemetry": ActionCategory.TELEMETRY,
    "capture_screen": ActionCategory.SCREEN_READ,
    "launch_app": ActionCategory.LAUNCH_APP,
    "control_media": ActionCategory.MEDIA_CONTROL,
    "control_volume": ActionCategory.VOLUME_CONTROL,
    "set_rgb_lighting": ActionCategory.RGB_CONTROL,
    "close_app": ActionCategory.CLOSE_APP,
    "modify_file": ActionCategory.MODIFY_FILE,
    "run_shell_command": ActionCategory.RUN_SHELL,
    "run_shell": ActionCategory.RUN_SHELL,
}


class ActionExecutor:
    """Thread-safe tool executor enforcing confirmation gates and emitting HUD ActionCards."""

    def __init__(
        self,
        *,
        policy: SafetyPolicy | None = None,
        controller: WindowsControllerProtocol | None = None,
        telemetry: TelemetryProvider | None = None,
        screen_capturer: Any | None = None,
        rgb_controller: Any | None = None,
        event_bus: EventBus | None = None,
        vision_max_width: int = 1280,
        vision_jpeg_quality: int = 80,
        action_card_ttl_seconds: float = 3.0,
    ) -> None:
        if action_card_ttl_seconds <= 0.0:
            raise ValueError("action_card_ttl_seconds must be > 0.0")
        self.policy = policy or SafetyPolicy()
        self.controller: WindowsControllerProtocol = controller or WindowsSystemController(
            policy=self.policy
        )
        self.telemetry = telemetry or TelemetryProvider()
        self.screen_capturer = screen_capturer
        self.rgb_controller = rgb_controller
        self.event_bus = event_bus
        self._vision_max_width = vision_max_width
        self._vision_jpeg_quality = vision_jpeg_quality
        self._card_ttl = float(action_card_ttl_seconds)

        self._lock = threading.Lock()
        self._pending: OrderedDict[str, PendingConfirmation] = OrderedDict()
        self._pending_cards: dict[str, str] = {}
        self._in_flight: dict[str, threading.Event] = {}
        self._resolved_history: OrderedDict[str, ToolResult] = OrderedDict()

    def has_pending_confirmation(self) -> bool:
        """Return True when at least one confirmation is waiting for user approval."""
        with self._lock:
            return bool(self._pending)

    def get_pending_confirmations(self) -> list[PendingConfirmation]:
        """Return a snapshot list of active pending confirmations in FIFO order."""
        with self._lock:
            return list(self._pending.values())

    def active_confirmation(self) -> PendingConfirmation | None:
        """Return the oldest pending confirmation waiting for resolution, if any."""
        with self._lock:
            if not self._pending:
                return None
            first_token = next(iter(self._pending))
            return self._pending[first_token]

    def _record_resolved_locked(self, token: str, result: ToolResult) -> None:
        self._resolved_history[token] = result
        while len(self._resolved_history) > _MAX_RESOLVED_HISTORY:
            self._resolved_history.popitem(last=False)

    def _emit_card(
        self,
        *,
        title: str,
        detail: str,
        status: CardStatus,
        now: float,
        ttl_seconds: float | None = None,
        confirmation_token: str | None = None,
    ) -> ActionCard:
        card = ActionCard(
            card_id=f"card-{uuid.uuid4().hex[:10]}",
            title=title,
            detail=detail,
            status=status,
            created_at=now,
            ttl_seconds=ttl_seconds,
            confirmation_token=confirmation_token,
        )
        if self.event_bus is not None:
            self.event_bus.emit_card_emitted(card)
        return card

    def _validate_gated_preconditions(
        self, category: ActionCategory, tool_call: ToolCall
    ) -> str | None:
        args = tool_call.arguments
        if category == ActionCategory.CLOSE_APP:
            app_name = args.get("app_name")
            if not isinstance(app_name, str) or not app_name.strip():
                return "close_app requires a non-empty 'app_name'."
            if self.policy.is_protected_process(app_name):
                return f"Refusing to terminate protected system/self process: {app_name!r}"
        elif category == ActionCategory.MODIFY_FILE:
            path = args.get("path")
            operation = args.get("operation")
            if not isinstance(path, str) or not path.strip():
                return "modify_file requires a non-empty 'path'."
            if not isinstance(operation, str) or operation.strip().lower() not in {
                "write",
                "append",
                "delete",
            }:
                return f"Unsupported modify_file operation: {operation!r}"
            allowed, reason = self.policy.is_path_allowed_for_modification(path)
            if not allowed:
                return reason or f"File modification denied for {path!r}"
            if operation.strip().lower() in {"write", "append"} and not isinstance(
                args.get("content"), str
            ):
                return f"modify_file operation {operation!r} requires string 'content'."
        elif category == ActionCategory.RUN_SHELL:
            if tool_call.name == "launch_app":
                app_name = args.get("app_name")
                if not isinstance(app_name, str) or not app_name.strip():
                    return "launch_app requires a non-empty 'app_name'."
            else:
                cmd = args.get("command")
                if not isinstance(cmd, str) or not cmd.strip():
                    return "run_shell_command requires a non-empty 'command'."
            cwd = args.get("cwd")
            allowed, reason = self.policy.validate_shell_cwd(cwd)
            if not allowed:
                return reason or f"Shell working directory denied: {cwd!r}"
        return None

    @staticmethod
    def _describe_gated_action(category: ActionCategory, tool_call: ToolCall) -> str:
        args = tool_call.arguments
        if category == ActionCategory.CLOSE_APP:
            return f"Close application {args.get('app_name', '')!r}"
        if category == ActionCategory.MODIFY_FILE:
            return f"{str(args.get('operation', 'modify')).capitalize()} file {args.get('path', '')!r}"
        if tool_call.name == "launch_app":
            app_name = str(args.get("app_name", "")).strip()
            extra = _normalize_launch_args(args.get("args"))
            cmd_preview = " ".join([app_name, *extra]).strip()
            return f"Run escalated shell/script command: {cmd_preview!r}"
        return f"Run shell command: {args.get('command', '')!r}"

    def _run_direct_tool(self, tool_call: ToolCall) -> ToolResult:
        name = tool_call.name
        args = tool_call.arguments

        if name == "get_system_telemetry":
            snap = self.telemetry.collect()
            return ToolResult(
                call_id=tool_call.call_id,
                name=name,
                status="executed",
                output=TelemetryProvider.to_dict(snap),
            )

        if name == "capture_screen":
            if self.screen_capturer is None:
                return ToolResult(
                    call_id=tool_call.call_id,
                    name=name,
                    status="error",
                    output={"error": "Screen capturer is not configured."},
                )
            frame: ScreenFrame = self.screen_capturer.capture_png_or_jpeg(
                max_width=self._vision_max_width,
                quality=self._vision_jpeg_quality,
            )
            return ToolResult(
                call_id=tool_call.call_id,
                name=name,
                status="executed",
                output={
                    "width": frame.width,
                    "height": frame.height,
                    "mime_type": frame.mime_type,
                    "bytes": len(frame.data),
                },
                image=frame,
            )

        if name == "launch_app":
            app_name = args.get("app_name", "")
            app_args = _normalize_launch_args(args.get("args"))
            output = self.controller.launch_app(app_name=app_name, args=app_args)
            return ToolResult(
                call_id=tool_call.call_id,
                name=name,
                status="executed",
                output=output,
            )

        if name == "control_media":
            output = self.controller.control_media(command=args.get("command", ""))
            return ToolResult(
                call_id=tool_call.call_id,
                name=name,
                status="executed",
                output=output,
            )

        if name == "control_volume":
            output = self.controller.control_volume(
                action=args.get("action", ""),
                level=args.get("level"),
            )
            return ToolResult(
                call_id=tool_call.call_id,
                name=name,
                status="executed",
                output=output,
            )

        if name == "set_rgb_lighting":
            if self.rgb_controller is None:
                return ToolResult(
                    call_id=tool_call.call_id,
                    name=name,
                    status="error",
                    output={"error": "RGB controller is not configured."},
                )
            output = self.rgb_controller.apply_voice_command(
                mode=args.get("mode"),
                preset=args.get("preset"),
                primary_hex=args.get("primary_hex"),
                secondary_hex=args.get("secondary_hex"),
                brightness=args.get("brightness"),
                speed=args.get("speed"),
                resume_assistant_sync=bool(args.get("resume_assistant_sync", False)),
                emit_card=False,
            )
            return ToolResult(
                call_id=tool_call.call_id,
                name=name,
                status="executed",
                output=output,
            )

        return ToolResult(
            call_id=tool_call.call_id,
            name=name,
            status="error",
            output={"error": f"Unhandled direct tool {name!r}"},
        )

    def _run_gated_tool(self, tool_call: ToolCall) -> ToolResult:
        name = tool_call.name
        args = tool_call.arguments

        if name == "close_app":
            output = self.controller.close_app(app_name=args.get("app_name", ""))
            return ToolResult(
                call_id=tool_call.call_id,
                name=name,
                status="executed",
                output=output,
            )

        if name == "modify_file":
            output = self.controller.modify_file(
                path=args.get("path", ""),
                operation=args.get("operation", ""),
                content=args.get("content"),
            )
            return ToolResult(
                call_id=tool_call.call_id,
                name=name,
                status="executed",
                output=output,
            )

        if name in {"run_shell_command", "run_shell"}:
            output = self.controller.run_shell(
                command=args.get("command", ""),
                cwd=args.get("cwd"),
                timeout_seconds=args.get("timeout_seconds"),
            )
            return ToolResult(
                call_id=tool_call.call_id,
                name=name,
                status="executed",
                output=output,
            )

        if name == "launch_app":
            # Escalated shell/script launch runs via `run_shell`, never direct `launch_app`.
            app_name = str(args.get("app_name", "")).strip()
            extra = _normalize_launch_args(args.get("args"))
            command = subprocess.list2cmdline([app_name, *extra]) if extra else app_name
            output = self.controller.run_shell(
                command=command,
                cwd=args.get("cwd"),
                timeout_seconds=args.get("timeout_seconds"),
            )
            return ToolResult(
                call_id=tool_call.call_id,
                name=name,
                status="executed",
                output=output,
            )

        return ToolResult(
            call_id=tool_call.call_id,
            name=name,
            status="error",
            output={"error": f"Unhandled gated tool {name!r}"},
        )

    def execute(
        self,
        tool_call: ToolCall,
        *,
        now: float | None = None,
    ) -> ToolResult:
        """Execute a direct tool immediately or enqueue a `PendingConfirmation` for gated tools."""
        current_time = time.monotonic() if now is None else float(now)
        category = _TOOL_CATEGORIES.get(tool_call.name)
        if category is None:
            result = ToolResult(
                call_id=tool_call.call_id,
                name=tool_call.name,
                status="error",
                output={"error": f"Unknown tool: {tool_call.name}"},
            )
            self._emit_card(
                title="Unknown Tool",
                detail=tool_call.name,
                status=CardStatus.ERROR,
                now=current_time,
                ttl_seconds=self._card_ttl,
            )
            return result

        # Escalate shell/script interpreter launches from direct `launch_app` to gated `RUN_SHELL`.
        if category == ActionCategory.LAUNCH_APP:
            app_name = tool_call.arguments.get("app_name")
            app_args = _normalize_launch_args(tool_call.arguments.get("args"))
            if isinstance(app_name, str) and self.policy.is_shell_or_script_launch(
                app_name, app_args
            ):
                category = ActionCategory.RUN_SHELL

        if not self.policy.requires_confirmation_for_call(category, tool_call.arguments):
            try:
                result = self._run_direct_tool(tool_call)
            except Exception as exc:
                result = ToolResult(
                    call_id=tool_call.call_id,
                    name=tool_call.name,
                    status="error",
                    output={"error": str(exc)},
                )

            card_status = CardStatus.SUCCESS if result.status == "executed" else CardStatus.ERROR
            detail = (
                result.output.get("error")
                if result.status == "error"
                else f"Executed {tool_call.name}"
            )
            self._emit_card(
                title=tool_call.name.replace("_", " ").title(),
                detail=str(detail),
                status=card_status,
                now=current_time,
                ttl_seconds=self._card_ttl,
            )
            return result

        # Confirmation-gated path: check hard safety guards before prompting user.
        precondition_error = self._validate_gated_preconditions(category, tool_call)
        if precondition_error is not None:
            self._emit_card(
                title="Action Blocked",
                detail=precondition_error,
                status=CardStatus.ERROR,
                now=current_time,
                ttl_seconds=self._card_ttl,
            )
            return ToolResult(
                call_id=tool_call.call_id,
                name=tool_call.name,
                status="error",
                output={"error": precondition_error},
            )

        description = self._describe_gated_action(category, tool_call)
        pending = self.policy.build_pending_confirmation(
            category=category,
            description=description,
            tool_call=tool_call,
            now=current_time,
        )
        card = ActionCard(
            card_id=f"card-{uuid.uuid4().hex[:10]}",
            title="Confirm Action",
            detail=description,
            status=CardStatus.PENDING_CONFIRM,
            created_at=current_time,
            ttl_seconds=None,
            confirmation_token=pending.token,
        )

        with self._lock:
            self._pending[pending.token] = pending
            self._pending_cards[pending.token] = card.card_id

        if self.event_bus is not None:
            self.event_bus.emit_confirmation_requested(pending)
            self.event_bus.emit_card_emitted(card)

        return ToolResult(
            call_id=tool_call.call_id,
            name=tool_call.name,
            status="confirmation_required",
            output={"description": description},
            confirmation_token=pending.token,
            prompt_message=f"Please confirm: {description}",
        )

    def resolve_confirmation(
        self,
        token: str,
        approved: bool,
        *,
        now: float | None = None,
    ) -> ToolResult | None:
        """Thread-safely and idempotently resolve a pending confirmation token."""
        current_time = time.monotonic() if now is None else float(now)
        wait_event: threading.Event | None = None

        with self._lock:
            if token in self._resolved_history:
                return self._resolved_history[token]

            if token in self._in_flight:
                wait_event = self._in_flight[token]
            else:
                pending = self._pending.pop(token, None)
                if pending is None:
                    return None
                card_id = self._pending_cards.pop(token, None)
                done_event = threading.Event()
                self._in_flight[token] = done_event

        if wait_event is not None:
            wait_event.wait()
            with self._lock:
                return self._resolved_history.get(token)

        result: ToolResult
        card_title: str
        card_detail: str
        card_status: CardStatus
        resolved_approved = False

        try:
            if pending.is_expired(current_time):
                result = ToolResult(
                    call_id=pending.tool_call.call_id,
                    name=pending.tool_call.name,
                    status="rejected",
                    output={"reason": "expired"},
                    confirmation_token=token,
                )
                card_title = "Confirmation Expired"
                card_detail = pending.description
                card_status = CardStatus.WARNING
            elif not approved:
                result = ToolResult(
                    call_id=pending.tool_call.call_id,
                    name=pending.tool_call.name,
                    status="rejected",
                    output={"reason": "rejected"},
                    confirmation_token=token,
                )
                card_title = "Action Cancelled"
                card_detail = pending.description
                card_status = CardStatus.WARNING
            else:
                resolved_approved = True
                try:
                    result = self._run_gated_tool(pending.tool_call)
                    result.confirmation_token = token
                except ActionSafetyError as exc:
                    result = ToolResult(
                        call_id=pending.tool_call.call_id,
                        name=pending.tool_call.name,
                        status="error",
                        output={"error": str(exc)},
                        confirmation_token=token,
                    )
                except Exception as exc:
                    result = ToolResult(
                        call_id=pending.tool_call.call_id,
                        name=pending.tool_call.name,
                        status="error",
                        output={"error": str(exc)},
                        confirmation_token=token,
                    )

                if result.status == "executed":
                    card_title = "Action Completed"
                    card_detail = pending.description
                    card_status = CardStatus.SUCCESS
                else:
                    card_title = "Action Failed"
                    card_detail = str(result.output.get("error", pending.description))
                    card_status = CardStatus.ERROR
        finally:
            with self._lock:
                # Ensure result exists in history before waking waiting callers
                if "result" not in locals():
                    result = ToolResult(
                        call_id=pending.tool_call.call_id,
                        name=pending.tool_call.name,
                        status="error",
                        output={"error": "Unexpected resolution failure"},
                        confirmation_token=token,
                    )
                    card_title = "Action Failed"
                    card_detail = pending.description
                    card_status = CardStatus.ERROR
                self._record_resolved_locked(token, result)
                self._in_flight.pop(token, None)
                done_event.set()

        if self.event_bus is not None:
            if card_id is not None:
                self.event_bus.emit_card_dismissed(card_id)
            self.event_bus.emit_confirmation_resolved(token, resolved_approved)
        self._emit_card(
            title=card_title,
            detail=card_detail,
            status=card_status,
            now=current_time,
            ttl_seconds=self._card_ttl,
        )
        return result

    def tick(self, now: float | None = None) -> list[PendingConfirmation]:
        """Expire timed-out pending confirmations and replace pinned cards with 3s warnings."""
        current_time = time.monotonic() if now is None else float(now)
        expired_items: list[tuple[PendingConfirmation, str | None]] = []

        with self._lock:
            expired_tokens = [
                tok
                for tok, pend in self._pending.items()
                if pend.is_expired(current_time)
            ]
            for tok in expired_tokens:
                pend = self._pending.pop(tok)
                card_id = self._pending_cards.pop(tok, None)
                self._record_resolved_locked(
                    tok,
                    ToolResult(
                        call_id=pend.tool_call.call_id,
                        name=pend.tool_call.name,
                        status="rejected",
                        output={"reason": "expired"},
                        confirmation_token=tok,
                    ),
                )
                expired_items.append((pend, card_id))

        for pend, card_id in expired_items:
            if self.event_bus is not None:
                if card_id is not None:
                    self.event_bus.emit_card_dismissed(card_id)
                self.event_bus.emit_confirmation_resolved(pend.token, False)
            self._emit_card(
                title="Confirmation Expired",
                detail=pend.description,
                status=CardStatus.WARNING,
                now=current_time,
                ttl_seconds=self._card_ttl,
            )

        return [pend for pend, _ in expired_items]


__all__ = ["ActionExecutor"]
