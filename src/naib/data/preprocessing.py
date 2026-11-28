from __future__ import annotations

import unicodedata


def normalize_text_for_preview(text: str) -> str:
    """Conservative NFC preview normalization; original text is never changed."""
    return unicodedata.normalize("NFC", str(text)).strip()
