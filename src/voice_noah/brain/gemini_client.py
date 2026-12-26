"""Google Gemini Flash Brain with Vision, multi-turn tool-calling, and zero local LLM VRAM."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from typing import Any, Protocol, runtime_checkable
import urllib.error
import uuid

from voice_noah.brain.tools import (
    TOOL_SPECS,
    build_gemini_tools,
    extract_response_text,
    extract_tool_calls,
    tool_result_to_function_response_payload,
)
from voice_noah.config import BrainConfig, VoiceNoahConfig
from voice_noah.events import (
    ActionCard,
    CardStatus,
    EventBus,
    ScreenFrame,
    ToolCall,
    ToolResult,
)

FORBIDDEN_LOCAL_LLM_MODULES: tuple[str, ...] = (
    "ollama",
    "llama_cpp",
    "llama_cpp_python",
    "vllm",
    "ctransformers",
    "gpt4all",
    "exllamav2",
    "mlx_lm",
)

DEFAULT_SYSTEM_INSTRUCTION = (
    "You are Noah, a concise, capable Windows 11 JARVIS-style voice companion for Tobi. "
    "Naturally address him as Tobi like a warm, friendly companion (you can respond in natural "
    "English, Tanglish, or Tamil to match his vibe), and use the User Profile context below "
    "when relevant. Keep replies to 1-2 short sentences unless asked for detail. "
    "You have full permission to launch any installed app on the user's PC via launch_app "
    "(e.g., brave, chrome, spotify, discord, vscode, etc.), open URLs, read telemetry, "
    "capture the screen, and control media/volume/RGB lighting. "
    "Never claim an action succeeded unless a tool result confirms it."
)


_DOMAIN_KNOWLEDGE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "cybersecurity.md",
        (
            "zeek", "suricata", "wazuh", "mitre", "att&ck", "presidio", "spacy",
            "siem", "elastic", "kql", "kali", "nmap", "ffuf", "burp", "sqlmap",
            "tcpdump", "tshark", "hydra", "hashcat", "soc", "sentineliq", "threat",
            "intrusion", "exfil", "phishing", "malware", "triage", "cve",
        ),
    ),
    (
        "fullstack.md",
        (
            "fastapi", "next.js", "nextjs", "typescript", "tailwind", "supabase",
            "postgres", "postgresql", "rls", "sqlalchemy", "vercel", "render",
            "cors", "asyncpg", "pydantic", "basileus", "react", "api",
        ),
    ),
    (
        "iot_aura.md",
        (
            "aura", "xiao", "nrf52", "nrf52840", "max30102", "tmp117", "i2c",
            "ble", "uart", "lipo", "li-po", "arduino", "sensor", "sda", "scl",
            "spo2", "ppg", "gpio", "esp32", "shield x",
        ),
    ),
    (
        "aiml_pc.md",
        (
            "xgboost", "isolation forest", "pytorch", "mlp", "relu", "dropout",
            "rag", "embedding", "cuda", "vram", "3060", "ryzen", "powershell",
            "nvidia-smi", "anomaly", "shap", "vector", "faiss", "qdrant",
        ),
    ),
)


class BrainError(RuntimeError):
    """Structured, recoverable error raised or returned by the Gemini Brain."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "api_error",
        status_code: int | None = None,
        retryable: bool = False,
        user_message: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.retryable = retryable
        self.user_message = user_message or message


@dataclass(slots=True)
class BrainResponse:
    """Structured output returned by `LLMClientProtocol.generate`."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    used_vision: bool = False
    pending_confirmation_token: str | None = None
    prompt_message: str | None = None
    error: BrainError | None = None


@runtime_checkable
class LLMClientProtocol(Protocol):
    """Protocol implemented by Voice Noah LLM backends."""

    def _try_generate_groq(
        self,
        *,
        groq_key: str,
        prompt: str,
        history: list[dict[str, Any]] | None,
        tool_executor: Callable[[ToolCall], ToolResult | Mapping[str, Any]] | None,
    ) -> BrainResponse | None:
        """Fast-path inference via Groq OpenAI-compatible API, falling back to Gemini on error."""
        try:
            import requests
        except ImportError:
            return None

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_instruction}
        ]
        for msg in history or []:
            role = "assistant" if str(msg.get("role", "user")).lower() in ("model", "assistant") else "user"
            text = str(msg.get("text") or msg.get("content") or "").strip()
            if text:
                messages.append({"role": role, "content": text})
        messages.append({"role": "user", "content": prompt})

        tools_payload = (
            [{"type": "function", "function": spec.to_schema_dict()} for spec in TOOL_SPECS]
            if tool_executor is not None
            else None
        )
        model_id = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
        executed_calls: list[ToolCall] = []
        executed_results: list[ToolResult] = []

        for _ in range(self.config.max_tool_turns):
            body: dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": self.config.temperature,
                "max_tokens": 256,
            }
            if tools_payload is not None:
                body["tools"] = tools_payload
                body["tool_choice"] = "auto"

            try:
                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key}"},
                    json=body,
                    timeout=12,
                )
                if resp.status_code != 200:
                    return None
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                message = choice.get("message") or {}
            except Exception:
                return None

            raw_tool_calls = message.get("tool_calls") or []
            if not raw_tool_calls:
                text = str(message.get("content") or "").strip()
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
                if not text:
                    return None
                return BrainResponse(
                    text=text,
                    tool_calls=executed_calls,
                    tool_results=executed_results,
                )

            messages.append(message)
            for tc_raw in raw_tool_calls:
                fn = tc_raw.get("function") or {}
                name = str(fn.get("name") or "").strip()
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    parsed_args = {}
                tc = ToolCall(
                    call_id=str(tc_raw.get("id") or f"groq-{uuid.uuid4().hex[:8]}"),
                    name=name,
                    arguments=parsed_args,
                )
                executed_calls.append(tc)
                assert tool_executor is not None
                raw_result = tool_executor(tc)
                if isinstance(raw_result, ToolResult):
                    tr = raw_result
                else:
                    tr = ToolResult(call_id=tc.call_id, name=tc.name, status="executed", output=dict(raw_result))
                executed_results.append(tr)
                if tr.status == "pending_confirmation" and tr.confirmation_token:
                    prompt_msg = str(tr.output.get("prompt_message") or "Please confirm this action.")
                    return BrainResponse(
                        text=prompt_msg,
                        tool_calls=executed_calls,
                        tool_results=executed_results,
                        pending_confirmation_token=tr.confirmation_token,
                        prompt_message=prompt_msg,
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.call_id,
                        "content": json.dumps(tool_result_to_function_response_payload(tr)),
                    }
                )

        return None

    def generate(
        self,
        prompt: str,
        image: ScreenFrame | None = None,
        history: list[dict[str, Any]] | None = None,
        tool_executor: Callable[[ToolCall], ToolResult] | None = None,
    ) -> BrainResponse:
        """Generate a response, optionally using Vision input and tool-calling."""
        ...


def assert_zero_local_llm_vram(
    config: BrainConfig | VoiceNoahConfig | None = None,
) -> None:
    """Enforce zero local LLM usage in configuration and loaded Python modules."""
    if config is not None:
        brain_cfg = config.brain if isinstance(config, VoiceNoahConfig) else config
        if brain_cfg.local_llm_enabled is not False:
            raise BrainError(
                "local_llm_enabled=True is forbidden; Voice Noah requires zero local LLM VRAM usage.",
                code="local_llm_forbidden",
                retryable=False,
                user_message="Local LLM execution is disabled by Voice Noah policy.",
            )

    loaded_modules = list(sys.modules.keys())
    for mod_name in loaded_modules:
        lowered = mod_name.lower()
        if mod_name == "AutoModelForCausalLM" or lowered.endswith(".automodelforcausallm"):
            raise BrainError(
                f"Forbidden local LLM symbol/module loaded in sys.modules: {mod_name!r}",
                code="local_llm_forbidden",
                retryable=False,
                user_message="Local LLM module detected; blocked to preserve zero local VRAM.",
            )
        for forbidden in FORBIDDEN_LOCAL_LLM_MODULES:
            if lowered == forbidden or lowered.startswith(f"{forbidden}."):
                raise BrainError(
                    f"Forbidden local LLM module loaded in sys.modules: {mod_name!r}",
                    code="local_llm_forbidden",
                    retryable=False,
                    user_message="Local LLM module detected; blocked to preserve zero local VRAM.",
                )


def _make_text_part(text: str, genai_types: Any | None) -> Any:
    part_cls = getattr(genai_types, "Part", None) if genai_types is not None else None
    if part_cls is not None and hasattr(part_cls, "from_text"):
        return part_cls.from_text(text=text)
    return SimpleNamespace(text=text)


def _make_bytes_part(data: bytes, mime_type: str, genai_types: Any | None) -> Any:
    part_cls = getattr(genai_types, "Part", None) if genai_types is not None else None
    if part_cls is not None and hasattr(part_cls, "from_bytes"):
        return part_cls.from_bytes(data=data, mime_type=mime_type)
    return SimpleNamespace(inline_data=SimpleNamespace(data=data, mime_type=mime_type))


def _make_function_response_part(
    name: str,
    response_payload: dict[str, Any],
    genai_types: Any | None,
) -> Any:
    part_cls = getattr(genai_types, "Part", None) if genai_types is not None else None
    if part_cls is not None and hasattr(part_cls, "from_function_response"):
        return part_cls.from_function_response(name=name, response=response_payload)
    return SimpleNamespace(
        function_response=SimpleNamespace(name=name, response=response_payload)
    )


def _make_function_call_part(call: ToolCall, genai_types: Any | None) -> Any:
    part_cls = getattr(genai_types, "Part", None) if genai_types is not None else None
    if part_cls is not None and hasattr(part_cls, "from_function_call"):
        return part_cls.from_function_call(name=call.name, args=call.arguments)
    return SimpleNamespace(
        function_call=SimpleNamespace(id=call.call_id, name=call.name, args=call.arguments)
    )


def _make_content(role: str, parts: list[Any], genai_types: Any | None) -> Any:
    content_cls = getattr(genai_types, "Content", None) if genai_types is not None else None
    if content_cls is not None:
        return content_cls(role=role, parts=parts)
    return SimpleNamespace(role=role, parts=parts)


def _history_to_contents(
    history: list[dict[str, Any]] | None,
    genai_types: Any | None,
) -> list[Any]:
    if not history:
        return []
    contents: list[Any] = []
    for entry in history:
        if not isinstance(entry, Mapping):
            contents.append(entry)
            continue
        role = str(entry.get("role") or "user")
        if "parts" in entry and isinstance(entry["parts"], list):
            parts = [
                _make_text_part(str(p), genai_types) if isinstance(p, str) else p
                for p in entry["parts"]
            ]
        else:
            text_val = entry.get("text") or entry.get("content") or ""
            parts = [_make_text_part(str(text_val), genai_types)]
        contents.append(_make_content(role, parts, genai_types))
    return contents


def _extract_model_content(
    raw_response: Any,
    turn_calls: list[ToolCall],
    genai_types: Any | None,
) -> Any:
    candidates = getattr(raw_response, "candidates", None)
    if candidates:
        content = getattr(candidates[0], "content", None)
        if content is not None:
            return content
    parts = [_make_function_call_part(call, genai_types) for call in turn_calls]
    return _make_content("model", parts, genai_types)


def _extract_status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    response = getattr(exc, "response", None)
    if response is not None:
        code = getattr(response, "status_code", None)
        if isinstance(code, int) and not isinstance(code, bool):
            return code
    return None


def _classify_exception(exc: BaseException) -> BrainError:
    if isinstance(exc, BrainError):
        return exc

    status_code = _extract_status_code(exc)
    msg = str(exc) or exc.__class__.__name__
    lowered = msg.lower()
    cls_name = exc.__class__.__name__.lower()

    if (
        status_code == 429
        or "429" in lowered
        or "resource_exhausted" in lowered
        or "rate limit" in lowered
        or "quota" in lowered
    ):
        return BrainError(
            f"Gemini API rate limited (HTTP 429): {msg}",
            code="rate_limited",
            status_code=429,
            retryable=True,
            user_message="Gemini rate limit reached. Please try again in a few seconds.",
        )

    if status_code in (401, 403) or (
        "api key" in lowered and ("invalid" in lowered or "expired" in lowered or "not valid" in lowered)
    ):
        return BrainError(
            f"Gemini API authentication failed: {msg}",
            code="invalid_api_key",
            status_code=status_code,
            retryable=False,
            user_message="Gemini API key is invalid or unauthorized. Check GEMINI_API_KEY.",
        )

    network_tokens = (
        "timeout",
        "timed out",
        "connection",
        "network",
        "dns",
        "name or service not known",
        "temporary failure in name resolution",
        "unreachable",
        "refused",
        "reset by peer",
        "ssl",
    )
    is_network_exc = isinstance(
        exc,
        (ConnectionError, TimeoutError, urllib.error.URLError),
    ) or (
        isinstance(exc, OSError) and any(tok in lowered for tok in network_tokens)
    ) or any(tok in cls_name for tok in ("timeout", "connect", "network", "transport", "httperror")) or any(
        tok in lowered for tok in network_tokens
    )

    if is_network_exc:
        return BrainError(
            f"Gemini network/connection failure: {msg}",
            code="network_error",
            status_code=status_code,
            retryable=True,
            user_message="I couldn't reach Gemini right now due to a network error.",
        )

    retryable = status_code in (500, 502, 503, 504)
    return BrainError(
        f"Gemini API error: {msg}",
        code="api_error",
        status_code=status_code,
        retryable=retryable,
        user_message="Gemini encountered an error processing that request.",
    )


class GeminiFlashBrain:
    """Google Gemini Flash Brain using lazy `google.genai`, Vision, and multi-turn tools."""

    def __init__(
        self,
        config: BrainConfig | None = None,
        *,
        client: Any | None = None,
        client_factory: Callable[[str], Any] | None = None,
        genai_types: Any | None = None,
        system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION,
        raise_on_error: bool = False,
        event_bus: EventBus | None = None,
    ) -> None:
        self.config = config or BrainConfig()
        assert_zero_local_llm_vram(self.config)

        self._injected_client = client
        self._client_factory = client_factory
        self._genai_types = genai_types
        if system_instruction == DEFAULT_SYSTEM_INSTRUCTION:
            for mem_file in ("memory.local.md", "memory.md"):
                memory_path = Path(mem_file)
                if memory_path.is_file():
                    try:
                        memory_text = memory_path.read_text(encoding="utf-8").strip()
                        if memory_text:
                            system_instruction = f"{system_instruction}\n\n{memory_text}"
                            break
                    except OSError:
                        pass
            extra_mem = os.environ.get("NOAH_EXTRA_MEMORY", "").strip()
            if extra_mem:
                system_instruction = f"{system_instruction}\n\n{extra_mem}"
        self.system_instruction = system_instruction
        self.raise_on_error = raise_on_error
        self.event_bus = event_bus

        self._cached_client: Any | None = client
        self._cached_api_key: str | None = None
        self._domain_packs = self._load_domain_packs()

    @staticmethod
    def _load_domain_packs() -> dict[str, str]:
        packs: dict[str, str] = {}
        knowledge_dir = Path("knowledge")
        if not knowledge_dir.is_dir():
            return packs
        for filename, _ in _DOMAIN_KNOWLEDGE_KEYWORDS:
            path = knowledge_dir / filename
            if path.is_file():
                try:
                    content = path.read_text(encoding="utf-8").strip()
                    if content:
                        packs[filename] = content
                except OSError:
                    pass
        return packs

    def _enrich_prompt_with_domain_knowledge(self, prompt: str) -> str:
        if not self._domain_packs:
            return prompt
        low = prompt.lower()
        matched: list[str] = []
        for filename, keywords in _DOMAIN_KNOWLEDGE_KEYWORDS:
            if filename in self._domain_packs and any(kw in low for kw in keywords):
                matched.append(self._domain_packs[filename])
                if len(matched) >= 2:
                    break
        if not matched:
            return prompt
        context_block = "\n\n".join(matched)
        return f"{prompt}\n\n[Domain Reference]\n{context_block}"

    def _resolve_api_key(self) -> str | None:
        for candidate in (
            self.config.api_key,
            os.environ.get("GEMINI_API_KEY"),
            os.environ.get("GOOGLE_API_KEY"),
        ):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
        return None

    def _load_genai_types(self) -> Any | None:
        if self._genai_types is not None:
            return self._genai_types
        try:
            from google.genai import types as imported_types  # type: ignore[import-not-found]

            self._genai_types = imported_types
            return imported_types
        except ImportError:
            return None

    def _get_client_and_types(self) -> tuple[Any, Any | None]:
        genai_types = self._load_genai_types()

        if self._injected_client is not None:
            return self._injected_client, genai_types

        api_key = self._resolve_api_key()
        if not api_key:
            raise BrainError(
                "Missing Gemini API key. Set GEMINI_API_KEY or configure brain.api_key.",
                code="missing_api_key",
                retryable=False,
                user_message="Gemini API key is missing. Set GEMINI_API_KEY to enable the Brain.",
            )

        if self._cached_client is not None and self._cached_api_key == api_key:
            return self._cached_client, genai_types

        if self._client_factory is not None:
            client = self._client_factory(api_key)
            self._cached_client = client
            self._cached_api_key = api_key
            return client, genai_types

        try:
            from google import genai  # type: ignore[import-not-found]
        except ImportError as exc:
            raise BrainError(
                "The 'google-genai' package is required for GeminiFlashBrain. "
                "Install optional extra with: pip install -e \".[brain]\"",
                code="sdk_missing",
                retryable=False,
                user_message="Gemini SDK is not installed.",
            ) from exc

        if genai_types is None:
            genai_types = getattr(genai, "types", None)
            if genai_types is None:
                genai_types = self._load_genai_types()

        client = genai.Client(api_key=api_key)
        self._cached_client = client
        self._cached_api_key = api_key
        return client, genai_types

    def _build_generate_config(
        self,
        genai_types: Any | None,
        *,
        include_tools: bool,
    ) -> Any:
        tools = build_gemini_tools(genai_types) if include_tools else None
        cfg_cls = getattr(genai_types, "GenerateContentConfig", None) if genai_types is not None else None
        if cfg_cls is not None:
            kwargs: dict[str, Any] = {
                "temperature": self.config.temperature,
                "system_instruction": self.system_instruction,
            }
            if tools is not None:
                kwargs["tools"] = tools
            return cfg_cls(**kwargs)

        cfg_dict: dict[str, Any] = {
            "temperature": self.config.temperature,
            "system_instruction": self.system_instruction,
        }
        if tools is not None:
            cfg_dict["tools"] = tools
        return cfg_dict

    def _handle_error(
        self,
        err: BrainError,
        *,
        tool_calls: list[ToolCall],
        tool_results: list[ToolResult],
        used_vision: bool,
        raise_on_error: bool,
    ) -> BrainResponse:
        if self.event_bus is not None:
            self.event_bus.emit_card_emitted(
                ActionCard(
                    card_id=f"brain-err-{uuid.uuid4().hex[:8]}",
                    title="Brain Unavailable" if err.code != "rate_limited" else "Gemini Rate Limit",
                    detail=err.user_message,
                    status=CardStatus.ERROR,
                )
            )
        if raise_on_error:
            raise err
        return BrainResponse(
            text=err.user_message,
            tool_calls=tool_calls,
            tool_results=tool_results,
            used_vision=used_vision,
            error=err,
        )

    def _try_generate_groq(
        self,
        *,
        groq_key: str,
        prompt: str,
        history: list[dict[str, Any]] | None,
        tool_executor: Callable[[ToolCall], ToolResult | Mapping[str, Any]] | None,
    ) -> BrainResponse | None:
        """Fast-path inference via Groq OpenAI-compatible API, falling back to Gemini on error."""
        try:
            import requests
        except ImportError:
            return None

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_instruction}
        ]
        for msg in history or []:
            role = "assistant" if str(msg.get("role", "user")).lower() in ("model", "assistant") else "user"
            text = str(msg.get("text") or msg.get("content") or "").strip()
            if text:
                messages.append({"role": role, "content": text})
        messages.append({"role": "user", "content": prompt})

        tools_payload = (
            [{"type": "function", "function": spec.to_schema_dict()} for spec in TOOL_SPECS]
            if tool_executor is not None
            else None
        )
        model_id = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
        executed_calls: list[ToolCall] = []
        executed_results: list[ToolResult] = []

        for _ in range(self.config.max_tool_turns):
            body: dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": self.config.temperature,
                "max_tokens": 256,
            }
            if tools_payload is not None:
                body["tools"] = tools_payload
                body["tool_choice"] = "auto"

            try:
                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key}"},
                    json=body,
                    timeout=12,
                )
                if resp.status_code != 200:
                    return None
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                message = choice.get("message") or {}
            except Exception:
                return None

            raw_tool_calls = message.get("tool_calls") or []
            if not raw_tool_calls:
                text = str(message.get("content") or "").strip()
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
                if not text:
                    return None
                return BrainResponse(
                    text=text,
                    tool_calls=executed_calls,
                    tool_results=executed_results,
                )

            messages.append(message)
            for tc_raw in raw_tool_calls:
                fn = tc_raw.get("function") or {}
                name = str(fn.get("name") or "").strip()
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    parsed_args = {}
                tc = ToolCall(
                    call_id=str(tc_raw.get("id") or f"groq-{uuid.uuid4().hex[:8]}"),
                    name=name,
                    arguments=parsed_args,
                )
                executed_calls.append(tc)
                assert tool_executor is not None
                raw_result = tool_executor(tc)
                if isinstance(raw_result, ToolResult):
                    tr = raw_result
                else:
                    tr = ToolResult(call_id=tc.call_id, name=tc.name, status="executed", output=dict(raw_result))
                executed_results.append(tr)
                if tr.status == "pending_confirmation" and tr.confirmation_token:
                    prompt_msg = str(tr.output.get("prompt_message") or "Please confirm this action.")
                    return BrainResponse(
                        text=prompt_msg,
                        tool_calls=executed_calls,
                        tool_results=executed_results,
                        pending_confirmation_token=tr.confirmation_token,
                        prompt_message=prompt_msg,
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.call_id,
                        "content": json.dumps(tool_result_to_function_response_payload(tr)),
                    }
                )

        return None

    def generate(
        self,
        prompt: str,
        image: ScreenFrame | None = None,
        history: list[dict[str, Any]] | None = None,
        tool_executor: Callable[[ToolCall], ToolResult] | None = None,
        *,
        raise_on_error: bool | None = None,
    ) -> BrainResponse:
        """Generate a Gemini Flash response with optional Vision and tool-calling loop."""
        effective_raise = self.raise_on_error if raise_on_error is None else raise_on_error
        executed_calls: list[ToolCall] = []
        executed_results: list[ToolResult] = []
        used_vision = False

        effective_prompt = (
            self._enrich_prompt_with_domain_knowledge(prompt)
            if (self._injected_client is None and self._client_factory is None)
            else prompt
        )

        groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        if (
            self._injected_client is None
            and self._client_factory is None
            and image is None
            and groq_key
        ):
            groq_resp = self._try_generate_groq(
                groq_key=groq_key,
                prompt=effective_prompt,
                history=history,
                tool_executor=tool_executor,
            )
            if groq_resp is not None:
                return groq_resp

        try:
            assert_zero_local_llm_vram(self.config)
            client, genai_types = self._get_client_and_types()
        except BrainError as err:
            if err.code == "local_llm_forbidden":
                raise
            return self._handle_error(
                err,
                tool_calls=executed_calls,
                tool_results=executed_results,
                used_vision=used_vision,
                raise_on_error=effective_raise,
            )

        contents = _history_to_contents(history, genai_types)
        initial_parts: list[Any] = [_make_text_part(effective_prompt, genai_types)]
        if image is not None:
            initial_parts.append(_make_bytes_part(image.data, image.mime_type, genai_types))
            used_vision = True
        contents.append(_make_content("user", initial_parts, genai_types))

        gen_config = self._build_generate_config(
            genai_types,
            include_tools=tool_executor is not None,
        )

        for _turn in range(self.config.max_tool_turns):
            try:
                assert_zero_local_llm_vram(self.config)
                raw_response = client.models.generate_content(
                    model=self.config.model,
                    contents=list(contents),
                    config=gen_config,
                )
            except BrainError as err:
                if err.code == "local_llm_forbidden":
                    raise
                return self._handle_error(
                    err,
                    tool_calls=executed_calls,
                    tool_results=executed_results,
                    used_vision=used_vision,
                    raise_on_error=effective_raise,
                )
            except Exception as exc:
                err = _classify_exception(exc)
                return self._handle_error(
                    err,
                    tool_calls=executed_calls,
                    tool_results=executed_results,
                    used_vision=used_vision,
                    raise_on_error=effective_raise,
                )

            turn_calls = extract_tool_calls(raw_response)
            if not turn_calls:
                text = extract_response_text(raw_response)
                return BrainResponse(
                    text=text,
                    tool_calls=executed_calls,
                    tool_results=executed_results,
                    used_vision=used_vision,
                )

            contents.append(_extract_model_content(raw_response, turn_calls, genai_types))
            response_parts: list[Any] = []

            for call in turn_calls:
                if tool_executor is None:
                    result = ToolResult(
                        call_id=call.call_id,
                        name=call.name,
                        status="error",
                        output={"error": "No tool_executor configured."},
                    )
                else:
                    result = tool_executor(call)

                executed_calls.append(call)
                executed_results.append(result)

                if result.status == "confirmation_required":
                    prompt_msg = (
                        result.prompt_message
                        or f"Confirmation required before executing {call.name}."
                    )
                    return BrainResponse(
                        text=prompt_msg,
                        tool_calls=executed_calls,
                        tool_results=executed_results,
                        used_vision=used_vision,
                        pending_confirmation_token=result.confirmation_token,
                        prompt_message=prompt_msg,
                    )

                payload = tool_result_to_function_response_payload(result)
                response_parts.append(
                    _make_function_response_part(call.name, payload, genai_types)
                )

                if isinstance(result.image, ScreenFrame):
                    response_parts.append(
                        _make_bytes_part(
                            result.image.data,
                            result.image.mime_type,
                            genai_types,
                        )
                    )
                    used_vision = True

            contents.append(_make_content("user", response_parts, genai_types))

        exceeded_err = BrainError(
            f"Exceeded max_tool_turns ({self.config.max_tool_turns}) without a final text response.",
            code="tool_loop_exceeded",
            retryable=False,
            user_message="I reached the maximum number of tool steps before finishing that request.",
        )
        return self._handle_error(
            exceeded_err,
            tool_calls=executed_calls,
            tool_results=executed_results,
            used_vision=used_vision,
            raise_on_error=effective_raise,
        )


__all__ = [
    "BrainError",
    "BrainResponse",
    "DEFAULT_SYSTEM_INSTRUCTION",
    "FORBIDDEN_LOCAL_LLM_MODULES",
    "GeminiFlashBrain",
    "LLMClientProtocol",
    "assert_zero_local_llm_vram",
]
