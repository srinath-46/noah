# One-step Windows setup for Voice Noah
$ErrorActionPreference = "Stop"

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example — add your GROQ_API_KEY / GEMINI_API_KEY in .env"
}
if (-not (Test-Path "config.yaml")) {
    Copy-Item "config.example.yaml" "config.yaml"
    Write-Host "Created config.yaml from config.example.yaml"
}

if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv venv --python 3.11 .venv
    uv pip install --python .venv\Scripts\python.exe -e ".[all]" edge-tts fastapi uvicorn
} else {
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -e ".[all]" edge-tts fastapi uvicorn
}

Write-Host "Setup complete! Run: .\.venv\Scripts\python.exe -m voice_noah.main"
