import os
from pathlib import Path

# --- Ollama / LLM connection settings -------------------------------------
# The pipeline talks to Ollama's OpenAI-compatible endpoint.
BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
API_KEY = os.environ.get("OLLAMA_API_KEY", "ollama")  # Ollama ignores the key

# Model used for every agent. Override with OLLAMA_MODEL env var.
# Pull a small/fast model first, e.g.:  ollama pull qwen2.5:7b
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b")

# Temperature per agent role (lower = more deterministic extraction).
TEMP_EXTRACTOR = 0.0
TEMP_SUMMARIZER = 0.3
TEMP_ANALYST = 0.4
TEMP_PLANNER = 0.4

# --- Paths ----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

# --- App-level persistent disclaimer --------------------------------------
APP_DISCLAIMER = (
    "╔══════════════════════════════════════════════════════════════════════╗\n"
    "║  PROTOTYPE / DECISION-SUPPORT TOOL — NOT A CERTIFIED MEDICAL DEVICE    ║\n"
    "║  This system assists clinicians; it does NOT diagnose or prescribe.    ║\n"
    "║  All output must be reviewed by a licensed physician before use.        ║\n"
    "╚══════════════════════════════════════════════════════════════════════╝"
)
