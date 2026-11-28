from __future__ import annotations

from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[3]
OFFICIAL_TEXT = ROOT / "data" / "official_independence_speech.txt"
OFFICIAL_METADATA = ROOT / "data" / "official_independence_speech.json"


def load_official_speech() -> tuple[str, dict]:
    if not OFFICIAL_TEXT.exists():
        raise FileNotFoundError(
            "Official Independence Day speech text is missing: "
            f"{OFFICIAL_TEXT.relative_to(ROOT)}"
        )
    text = OFFICIAL_TEXT.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("Official speech text is empty.")

    metadata = {}
    if OFFICIAL_METADATA.exists():
        metadata = json.loads(OFFICIAL_METADATA.read_text(encoding="utf-8"))
    return text, metadata
