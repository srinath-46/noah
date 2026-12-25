# Voice Noah

100% free, local-first **JARVIS / Ultron-style AI voice companion** for Windows 11 (tuned for Ryzen 5 5500, 32GB RAM, NVIDIA RTX 3060 Ti 8GB VRAM) — plus **Noah Web Mode** for Mobile & any laptop browser.

### Launch Noah Web (Mobile & Any Laptop)
- **Live Web App:** **[Launch Noah Web](https://voice-noah-web.onrender.com)** (`https://voice-noah-web.onrender.com`)
- [![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy)
- Run Web Mode locally: `uvicorn voice_noah.web:app --host 0.0.0.0 --port 8000`

### One-Click Windows Laptop Setup
```powershell
.\install.ps1
```

Voice Noah runs wake-word detection, interruptible barge-in VAD, CUDA speech-to-text, TTS voice synthesis, PC automation, LumenRig/OpenRGB SDK lighting sync, and a Tactical Dynamic Island HUD locally—while routing reasoning, Vision, and tool-calling to the **Google Gemini API Free Tier (`gemini-2.5-flash`)** so **local LLM VRAM usage stays at zero**.

---

## Architecture Overview

| Layer | Module | Technology & Behavior |
|---|---|---|
| **Tactical Dynamic Island HUD** | `voice_noah.hud` | Translucent, frameless, always-on-top `PySide6` pill (`DynamicIslandWindow`) backed by pure-Python `HUDStateController` & thread-safe `HUDSignalBridge`. Shows `IDLE` / `LISTENING` / `THINKING` / `SPEAKING`, live 32-bar waveform, CPU/RAM/GPU telemetry, and 3.0s floating Action Cards (with persistent `PENDING_CONFIRM` cards + Approve/Cancel buttons). |
| **Audio & Wake Word** | `voice_noah.audio` | `sounddevice` 16kHz / 512-sample mono frames -> `openWakeWord` (`hey_jarvis` built-in default, configurable `custom_model_path` for `.onnx`/`.tflite`) -> `Silero VAD v5` barge-in (`BargeInVAD` with pre-roll preservation) -> `faster-whisper` (`small.en`, CUDA `float16` default, automatic CPU `int8` fallback). |
| **Brain (Zero Local LLM)** | `voice_noah.brain` | `google-genai` Free Tier (`gemini-2.5-flash`), `mss` + `Pillow` primary-screen Vision capture, multi-turn tool calling, and strict `local_llm_enabled=False` enforcement. |
| **Voice Output (TTS)** | `voice_noah.tts` | `Kokoro-82M` (`am_michael`, 24kHz) enabled by default at startup so RTX 3060 Ti VRAM stays free. Optional Coqui `XTTS-v2` activates **only** when `voice_clone_enabled=True`, `voice_clone_consent_confirmed=True`, and a valid `.wav` path exists (falls back cleanly to `Kokoro-82M`). |
| **PC Actions & Safety** | `voice_noah.actions` | `ActionExecutor` + `SafetyPolicy` + `TelemetryProvider` (`psutil` + lazy `pynvml`). Direct execution for telemetry, screen reading, benign app launches, media/volume, and RGB control; mandatory voice or HUD confirmation before closing apps, modifying files, or running PowerShell commands. |
| **LumenRig / OpenRGB Sync** | `voice_noah.rgb` | Pure-Python `OpenRGBClient` (`ORGB` TCP binary protocol on `127.0.0.1:6742`) + `RGBSyncController` (20Hz animation loop, LumenRig presets & assistant state sync). |
| **Orchestrator & CLI/GUI** | `voice_noah.app`, `voice_noah.main` | `VoiceNoahOrchestrator` coordinating the full audio -> STT -> Brain -> tool/confirm -> TTS -> barge-in -> HUD/RGB lifecycle. |

---

## Setup & Installation

Requires **Python 3.11+**.

1. **Core + offline test suite (`pytest`, `pyyaml`, `numpy`, `psutil`):**
   ```powershell
   python -m pip install -e ".[dev]"
   ```

2. **Optional runtime extras (for live Windows 11 desktop usage):**
   ```powershell
   # Install all runtime capabilities (UI, audio, Kokoro TTS, Gemini + Vision, Windows volume/NVML)
   python -m pip install -e ".[all]"

   # Or install specific feature groups:
   python -m pip install -e ".[ui,brain,windows]"
   python -m pip install -e ".[audio,tts]"
   python -m pip install -e ".[xtts]"   # Optional: Coqui XTTS-v2 for consented voice cloning
   ```

---

## Configuration (`.env` and `config.yaml`)

Copy the provided example files into the project root:

```powershell
Copy-Item .env.example .env
Copy-Item config.example.yaml config.yaml
```

### Key Environment Variables (`.env`)

- `GEMINI_API_KEY` — Google Gemini API Free Tier key (`google-genai`).
- `OPENRGB_HOST` / `OPENRGB_PORT` — OpenRGB SDK TCP endpoint (default `127.0.0.1:6742`).
- `VOICE_NOAH_LOG_LEVEL` — Logging verbosity (`INFO`, `DEBUG`, etc.).
- Nested overrides follow `VOICE_NOAH_<SECTION>__<FIELD>`:
  - `VOICE_NOAH_WAKE_WORD__MODEL_NAME=hey_jarvis`
  - `VOICE_NOAH_WAKE_WORD__CUSTOM_MODEL_PATH=path\to\custom_wakeword.onnx`
  - `VOICE_NOAH_TTS__VOICE_CLONE_ENABLED=true`
  - `VOICE_NOAH_TTS__VOICE_CLONE_CONSENT_CONFIRMED=true`
  - `VOICE_NOAH_TTS__VOICE_CLONE_REFERENCE_WAV=path\to\consented_voice.wav`

> **Zero Local LLM Policy:** Setting `brain.local_llm_enabled: true` is rejected with `ConfigError`. No local causal LLM weights are loaded.

---

## LumenRig / OpenRGB SDK Sync

Voice Noah mirrors LumenRig's lighting modes (`static`, `breathing`, `spectrum`, `wave`, `music`, `ambilight`) and built-in presets (`midnight-dev`, `cyber-pulse`, `solar-ember`, `cinema-ambilight`, `aurora-spectrum`, `stealth-ice`), speaking the `ORGB` TCP binary protocol directly on `127.0.0.1:6742`:

- **Assistant-state sync:** Automatically maps `IDLE`, `LISTENING`, `THINKING`, and `SPEAKING` to distinct lighting profiles.
- **Voice overrides:** Explicit `set_rgb_lighting` commands pause assistant-state sync until `resume_assistant_sync=True` is requested.
- **Coexistence note:** When LumenRig's Electron UI is actively connected to OpenRGB, its renderer streams `UPDATE_LEDS` at ~30Hz and will overwrite external OpenRGB frames. Disconnect or close LumenRig while Voice Noah drives OpenRGB directly (or configure `rgb.lumenrig_bridge_url` if using an external HTTP bridge).

---

## Action Safety Boundaries

| Category | Examples | Gate |
|---|---|---|
| **Direct** | `get_system_telemetry`, `capture_screen`, `launch_app` (benign apps), `control_media`, `control_volume`, `set_rgb_lighting` | Executes immediately and emits a 3.0s HUD Action Card. |
| **Confirmation-Gated** | `close_app`, `modify_file`, `run_shell_command`, and any `launch_app` targeting shell/script interpreters (`cmd`, `powershell`, `pwsh`, `wscript`, `cscript`, `mshta`, `wsl`, `python -c`) | Pinned `PENDING_CONFIRM` Action Card + voice prompt. Executes **only** on explicit approval (`"yes"` / `"confirm"` or HUD **Approve** button) before `confirmation_timeout_seconds` (default `20.0s`). |
| **Hard Denylists** | Critical Windows processes (`csrss.exe`, `lsass.exe`, `explorer.exe`, `dwm.exe`, self PID) and system paths (`C:\Windows`, `Program Files`, `ProgramData`) | Blocked unconditionally before confirmation or execution. |

---

## Running & Testing

```powershell
# Run the full offline test suite (no mic, GPU, OpenRGB server, or API key needed)
python -m pytest -q

# Launch live Dynamic Island HUD + Voice Noah orchestrator
python -m voice_noah.main
# (or if installed as console script)
voice-noah

# Headless smoke check / offline demo
python -m voice_noah.main --headless --once
python -m voice_noah.main --headless --demo --once

# Custom config / env paths
python -m voice_noah.main --config config.yaml --env .env
```
