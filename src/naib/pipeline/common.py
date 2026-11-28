"""Shared utilities for the NAIB Hassaniya TTS corpus pipeline.

All functions are deterministic and preserve original data. Processed copies are
written only under data/processed or data/manifests.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
MANIFESTS = DATA / "manifests"
REVIEW = DATA / "review"
LOGS = ROOT / "logs"
REPORTS = ROOT / "reports"

for p in (PROCESSED / "audio", PROCESSED / "metadata", MANIFESTS, REVIEW / "suspicious_audio",
          REVIEW / "transcript_review", LOGS, REPORTS):
    p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Text handling
# ---------------------------------------------------------------------------
ARABIC_LETTER = re.compile(r"[\u0621-\u064A\u066E-\u06D3\u06FA-\u06FF]")
LATIN_LETTER = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
DIGIT = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]")
TATWEEL = "\u0640"
DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
PUNCT = re.compile(r"[^\w\s\u0600-\u06FF]", flags=re.UNICODE)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text))


def normalize_text(text: str) -> str:
    """Conservative TTS-facing normalization.

    Keeps Hassaniya spelling, letters and meaningful distinctions. Removes only
    tatweel, collapses whitespace, normalizes Arabic punctuation spacing and
    strips control characters. Original text is always stored separately.
    """
    s = nfc(text)
    s = s.replace("\u200f", "").replace("\u200e", "").replace("\ufeff", "")
    s = s.replace(TATWEEL, "")
    s = re.sub(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f]", " ", s)
    s = s.replace("،", "، ").replace("؛", "؛ ").replace("؟", "؟ ")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([،؛؟!.,:])", r"\1", s)
    return s


def match_key(text: str) -> str:
    """Aggressive key used only for duplicate detection / matching."""
    s = nfc(text).lower()
    s = DIACRITICS.sub("", s)
    s = s.replace(TATWEEL, "")
    s = re.sub(r"[إأآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه")
    s = PUNCT.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def text_stats(text: str) -> dict[str, Any]:
    s = nfc(text)
    letters = len(ARABIC_LETTER.findall(s))
    latin = len(LATIN_LETTER.findall(s))
    digits = len(DIGIT.findall(s))
    diacritics = len(DIACRITICS.findall(s))
    words = len([w for w in re.split(r"\s+", s.strip()) if w])
    return {
        "char_count": len(s),
        "word_count": words,
        "arabic_letter_count": letters,
        "latin_letter_count": latin,
        "digit_count": digits,
        "diacritic_count": diacritics,
        "arabic_ratio": letters / max(1, letters + latin),
        "has_latin": latin > 0,
        "has_digits": digits > 0,
        "has_diacritics": diacritics > 0,
        "has_punctuation": bool(re.search(r"[،؛؟!.,:;\"'()\[\]{}«»…\-]", s)),
    }


# Hashing / IO

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def audio_bytes(audio: Any) -> bytes:
    if isinstance(audio, dict):
        return audio["bytes"]
    if isinstance(audio, (bytes, bytearray)):
        return bytes(audio)
    if isinstance(audio, dict) and "path" in audio:
        return Path(audio["path"]).read_bytes()
    raise TypeError(f"Unsupported audio cell type: {type(audio)}")


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Audio analysis
# ---------------------------------------------------------------------------
def _frame_rms(x: np.ndarray, frame: int) -> np.ndarray:
    if len(x) == 0:
        return np.array([0.0])
    n = max(1, len(x) // frame)
    trimmed = x[: n * frame].reshape(n, frame)
    return np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1) + 1e-12)


def analyze_audio(path: str | Path, max_seconds: float | None = None) -> dict[str, Any]:
    """Decode one audio file and return descriptive / quality measurements.

    Files are decoded sequentially, never all at once. `max_seconds` can cap
    analysis for very long files; duration still comes from the header.
    """
    path = Path(path)
    out: dict[str, Any] = {"audio_path": str(path), "decode_ok": False, "error": ""}
    try:
        info = sf.info(path)
        out.update({
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "frames": int(info.frames),
            "duration_seconds": float(info.duration),
            "audio_format": info.format,
            "subtype": info.subtype,
        })
        read_frames = -1
        if max_seconds is not None:
            read_frames = int(min(info.frames, max_seconds * info.samplerate))
        x, sr = sf.read(path, frames=read_frames, always_2d=True, dtype="float32")
        out["decode_ok"] = True
    except Exception as exc:  # corrupted / unreadable
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out

    mono = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    if mono.size == 0:
        out.update({"empty": True, "peak_dbfs": None, "rms_dbfs": None,
                    "clipping_fraction": None, "silence_fraction": None})
        return out

    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2) + 1e-12))
    out.update({
        "empty": False,
        "peak": peak,
        "peak_dbfs": 20 * math.log10(max(peak, 1e-9)),
        "rms": rms,
        "rms_dbfs": 20 * math.log10(max(rms, 1e-9)),
        "dc_offset": float(np.mean(mono)),
        "clipping_fraction": float(np.mean(np.abs(mono) >= 0.999)),
        "zero_crossing_rate": float(np.mean(np.abs(np.diff(np.signbit(mono).astype(np.int8))))),
    })

    frame = max(1, int(0.02 * sr))
    fr = _frame_rms(mono, frame)
    out["frame_count"] = int(len(fr))
    out["silence_fraction"] = float(np.mean(fr < 10 ** (-40 / 20)))
    out["loud_frame_fraction"] = float(np.mean(fr > 10 ** (-6 / 20)))
    # leading / trailing silence in seconds
    silent = fr < 10 ** (-40 / 20)
    lead = 0
    while lead < len(silent) and silent[lead]:
        lead += 1
    trail = 0
    while trail < len(silent) and silent[len(silent) - 1 - trail]:
        trail += 1
    out["leading_silence_seconds"] = lead * frame / sr
    out["trailing_silence_seconds"] = trail * frame / sr
    out["speech_frame_fraction"] = float(1 - np.mean(silent))
    return out


def quality_flags(row: dict[str, Any]) -> tuple[str, str]:
    """Return (quality_status, quality_reason) from analyze_audio output."""
    if not row.get("decode_ok"):
        return "FAIL", "decode_error"
    if row.get("empty"):
        return "FAIL", "empty_audio"
    reasons: list[str] = []
    peak = row.get("peak_dbfs") or -99
    rms = row.get("rms_dbfs") or -99
    speech_frac = row.get("speech_frame_fraction")
    if peak < -30 and rms < -45:
        return "FAIL", "near_silent_peak<-30dBFS_rms<-45dBFS"
    if speech_frac is not None and speech_frac < 0.05:
        return "FAIL", "no_speech_frames_detected"
    if row.get("duration_seconds", 0) < 1.0:
        reasons.append("very_short_<1s")
    if row.get("duration_seconds", 0) > 60:
        reasons.append("long_>60s")
    if (row.get("clipping_fraction") or 0) > 0.01:
        reasons.append("clipping_>1%")
    if (row.get("silence_fraction") or 0) > 0.60:
        reasons.append("silence_>60%")
    if rms < -40:
        reasons.append("very_quiet_<-40dBFS")
    if peak > -0.05:
        reasons.append("near_full_scale")
    if abs(row.get("dc_offset") or 0) > 0.01:
        reasons.append("dc_offset_>1%")
    if reasons:
        return "REVIEW", ";".join(reasons)
    return "PASS", ""


def simhash64(values: Iterable[float], bits: int = 64) -> int:
    """Deterministic SimHash over numeric features."""
    acc = np.zeros(bits, dtype=np.float64)
    for i, v in enumerate(values):
        h = hashlib.blake2b(f"{i}:{v:.6f}".encode(), digest_size=8).digest()
        hv = int.from_bytes(h, "little")
        for b in range(bits):
            acc[b] += 1.0 if (hv >> b) & 1 else -1.0
    out = 0
    for b in range(bits):
        if acc[b] > 0:
            out |= (1 << b)
    return out


def text_simhash(text: str, n: int = 4, bits: int = 64) -> int:
    """SimHash of character n-grams for near-duplicate transcript screening."""
    s = match_key(text)
    if len(s) < n:
        grams = [s] if s else [""]
    else:
        grams = [s[i:i + n] for i in range(len(s) - n + 1)]
    acc = np.zeros(bits, dtype=np.float64)
    for g in grams:
        hv = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little")
        for b in range(bits):
            acc[b] += 1.0 if (hv >> b) & 1 else -1.0
    out = 0
    for b in range(bits):
        if acc[b] > 0:
            out |= (1 << b)
    return out


def audio_fingerprint(path: str | Path, sr_target: int = 8000, n_frames: int = 48) -> dict[str, Any]:
    """Lightweight content fingerprint for probable-duplicate screening.

    Computes log band energies on a fixed grid, then a 64-bit SimHash. This is
    not a cryptographic hash and is used only to rank candidate duplicates.
    """
    try:
        x, sr = sf.read(path, always_2d=True, dtype="float32")
        mono = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
        if mono.size < sr_target // 2:
            return {"fingerprint": None, "fingerprint_ok": False}
        # decimate by simple block mean (adequate for coarse fingerprint)
        step = max(1, int(round(sr / sr_target)))
        n = (len(mono) // step) * step
        y = mono[:n].reshape(-1, step).mean(axis=1)
        # fixed number of frames; average band energy per frame
        frame = max(64, len(y) // n_frames)
        m = len(y) // frame
        feats: list[float] = []
        for i in range(m):
            seg = y[i * frame:(i + 1) * frame]
            spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            bands = np.array_split(spec, 8)
            feats.extend(float(np.log1p(b.mean())) for b in bands)
        # pad/truncate to n_frames*8
        target = n_frames * 8
        if len(feats) < target:
            feats.extend([0.0] * (target - len(feats)))
        feats = feats[:target]
        return {"fingerprint": simhash64(feats), "fingerprint_ok": True}
    except Exception:
        return {"fingerprint": None, "fingerprint_ok": False}


def hamming(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def read_jsonl(path: str | Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True)


def df_to_markdown_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"
