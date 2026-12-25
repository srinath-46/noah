"""Lightweight FastAPI Web UI server for Voice Noah (Mobile & Any Laptop Browser)."""

from __future__ import annotations

import asyncio
import base64
from collections import deque
import os
from pathlib import Path
import re
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from voice_noah.brain.gemini_client import GeminiFlashBrain
from voice_noah.config import load_config
from voice_noah.tts.edge_engine import EdgeTTSEngine

_UI_PATH = Path(__file__).with_name("web_ui.html")
_MAX_HISTORY = 12


class ChatRequest(BaseModel):
    text: str
    session_id: str = "default"
    speak: bool = True


def _extract_wake_phrase(text: str) -> tuple[bool, str]:
    cleaned = text.strip()
    if not cleaned:
        return False, ""
    match = re.search(r"\bhey[\s,]+noah?\b[\s,.:!?-]*", cleaned, flags=re.IGNORECASE)
    if match is None:
        return False, ""
    return True, cleaned[match.end() :].strip()


def create_app() -> FastAPI:
    cfg = load_config()
    brain = GeminiFlashBrain(cfg.brain)
    tts = EdgeTTSEngine()

    sessions: dict[str, dict[str, Any]] = {}
    app = FastAPI(title="Voice Noah Web", version="0.1.0")

    def _get_session(sid: str) -> dict[str, Any]:
        if sid not in sessions:
            sessions[sid] = {
                "unlocked": False,
                "history": deque(maxlen=_MAX_HISTORY),
            }
        return sessions[sid]

    async def _tts_b64(text: str) -> str | None:
        if not text.strip() or not tts.is_available():
            return None
        try:
            voice_name = tts._select_voice(text)
            mp3_bytes = await tts._synthesize_bytes(text, voice_name)
            return base64.b64encode(mp3_bytes).decode("ascii") if mp3_bytes else None
        except Exception:
            return None

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(_UI_PATH.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "voice-noah-web"}

    @app.post("/api/chat")
    async def chat(req: ChatRequest) -> JSONResponse:
        sess = _get_session(req.session_id)
        cleaned = req.text.strip()
        if not cleaned:
            return JSONResponse({"reply": "", "unlocked": sess["unlocked"], "audio_b64": None})

        low = cleaned.lower().strip(".!?")
        if low in {"go to sleep", "lock", "stop listening", "sleep"}:
            sess["unlocked"] = False
            reply = "Locked."
            audio = await _tts_b64(reply) if req.speak else None
            return JSONResponse({"reply": reply, "unlocked": False, "audio_b64": audio})

        if not sess["unlocked"]:
            matched, remainder = _extract_wake_phrase(cleaned)
            if not matched:
                reply = "Wrong pass."
                audio = await _tts_b64(reply) if req.speak else None
                return JSONResponse({"reply": reply, "unlocked": False, "audio_b64": audio, "denied": True})
            sess["unlocked"] = True
            if not remainder:
                reply = "Ready, Tobi."
                audio = await _tts_b64(reply) if req.speak else None
                return JSONResponse({"reply": reply, "unlocked": True, "audio_b64": audio})
            cleaned = remainder

        history = list(sess["history"])
        resp = await asyncio.to_thread(
            brain.generate,
            cleaned,
            history=history,
            tool_executor=None,
        )
        reply = (resp.text or "").strip() or "I couldn't process that right now."
        sess["history"].append({"role": "user", "text": cleaned})
        sess["history"].append({"role": "model", "text": reply})

        audio = await _tts_b64(reply) if req.speak else None
        return JSONResponse({"reply": reply, "unlocked": True, "audio_b64": audio})

    return app


app = create_app()


def main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
