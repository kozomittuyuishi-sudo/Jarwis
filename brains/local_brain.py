import json
import os
from pathlib import Path
import re
import subprocess

# Compiled ANSI escape sequence pattern.
# Matches ESC[ followed by optional parameters and a final command letter.
_ANSI_ESCAPE = re.compile(r"\x1B\[[0-9;]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    """Remove ANSI cursor-control and color escape sequences from text."""
    return _ANSI_ESCAPE.sub("", text)


def ask_local_brain(message) -> str:
    model = os.environ.get("JARWIS_OLLAMA_MODEL", "").strip()
    if not model:
        registry_path = Path(__file__).resolve().parents[1] / "configuration" / "brain_registry.json"
        try:
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
            model = next(
                (
                    brain.get("model")
                    for brain in registry.get("brains", [])
                    if brain.get("provider") == "local"
                    and brain.get("enabled")
                    and brain.get("model")
                ),
                "",
            )
        except (OSError, ValueError, TypeError):
            model = ""
    if not model:
        raise RuntimeError(
            "No local Ollama model is configured; set JARWIS_OLLAMA_MODEL."
        )
    try:
        timeout = max(1, min(300, int(os.environ.get("JARWIS_OLLAMA_TIMEOUT", "60"))))
    except ValueError:
        timeout = 60
    result = subprocess.run(
        ["ollama", "run", model, str(message)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Ollama model request failed for {model} (exit {result.returncode})."
        )

    reply = _strip_ansi(result.stdout).strip()

    if not reply:
        raise RuntimeError("Local brain returned an empty response.")

    return reply