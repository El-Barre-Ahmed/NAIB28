"""Download authorized sources and extract embedded audio losslessly.

Usage:
    naib-download-data [--skip-casablanca]

The script is idempotent. Original parquet files remain untouched; extracted
audio is written under data/raw/<source>/audio/ with the original encoded bytes.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pandas as pd
import soundfile as sf
from huggingface_hub import snapshot_download

from naib.pipeline.common import RAW, MANIFESTS, sha256_bytes, write_json

MAMADOU = {
    "Mamadou-Aw/hassaniya-parler-tts": RAW / "mamadou_aw" / "hassaniya-parler-tts",
    "Mamadou-Aw/Hassaniya-speech-dataset": RAW / "mamadou_aw" / "Hassaniya-speech-dataset",
    "Mamadou-Aw/hassaniya-french-speech-translation": RAW / "mamadou_aw" / "hassaniya-french-speech-translation",
}
MAURIAI = {
    "MauriAI-lab/hassaniya-read-speech-v1": RAW / "hassaniya-read-speech",
    "MauriAI-lab/hassaniya-speech-test-v1": RAW / "hassaniya-speech-test",
}
CASABLANCA_DIR = RAW / "other_sources" / "casablanca"


def download_mamadou() -> None:
    for repo, dest in MAMADOU.items():
        dest.mkdir(parents=True, exist_ok=True)
        print(f"[download] {repo} -> {dest}")
        snapshot_download(
            repo_id=repo, repo_type="dataset", local_dir=str(dest),
            allow_patterns=["*.md", "*.json", "*.jsonl", "*.parquet", "*.csv", "*.txt", "*.gitattributes"],
        )


def download_mauriai() -> None:
    for repo, dest in MAURIAI.items():
        if dest.exists() and any(dest.rglob("*.flac")):
            print(f"[skip] {repo} already present")
            continue
        dest.mkdir(parents=True, exist_ok=True)
        print(f"[download] {repo} -> {dest}")
        snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dest))


def download_casablanca() -> None:
    CASABLANCA_DIR.mkdir(parents=True, exist_ok=True)
    print("[download] UBC-NLP/Casablanca (Mauritania config only)")
    snapshot_download(
        repo_id="UBC-NLP/Casablanca", repo_type="dataset", local_dir=str(CASABLANCA_DIR),
        allow_patterns=["README.md", "Mauritania/*"],
    )


def extract_embedded_audio(source_dir: Path, out_subdir: str, id_prefix: str) -> pd.DataFrame:
    """Write each parquet audio cell to its own file using the exact encoded bytes."""
    out_dir = source_dir / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for parquet in sorted(source_dir.rglob("*.parquet")):
        df = pd.read_parquet(parquet)
        if "audio" not in df.columns:
            continue
        split = parquet.stem.split("-")[0]
        for i, rec in df.iterrows():
            cell = rec["audio"]
            if not isinstance(cell, dict) or "bytes" not in cell:
                continue
            data = cell["bytes"]
            try:
                info = sf.info(io.BytesIO(data))
                ext = ".flac" if info.format == "FLAC" else (".wav" if info.format == "WAV" else "." + info.format.lower())
                duration = float(info.duration)
                sr = int(info.samplerate)
                ch = int(info.channels)
            except Exception as exc:
                ext, duration, sr, ch = ".bin", None, None, None
                print(f"[warn] unreadable audio {parquet.name}:{i}: {exc}")
            original_id = str(rec.get("seg_id") or rec.get("id") or f"{id_prefix}_{split}_{i:05d}")
            name = f"{original_id}{ext}"
            path = out_dir / name
            if not path.exists():
                path.write_bytes(data)
            rows.append({
                "dataset_source": source_dir.name,
                "parquet_file": str(parquet.relative_to(source_dir)),
                "split": split,
                "row_index": int(i),
                "original_id": original_id,
                "audio_path": str(path),
                "sha256": sha256_bytes(data),
                "duration_seconds": duration,
                "sample_rate": sr,
                "channels": ch,
                "audio_format": ext.lstrip("."),
            })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-casablanca", action="store_true")
    args = ap.parse_args()

    download_mauriai()
    download_mamadou()
    if not args.skip_casablanca:
        download_casablanca()

    manifests = []
    for repo, dest in MAMADOU.items():
        if not dest.exists():
            continue
        slug = repo.split("/")[-1].lower()
        print(f"[extract] {repo}")
        m = extract_embedded_audio(dest, slug, slug)
        m["source_repo"] = repo
        manifests.append(m)
    if manifests:
        allm = pd.concat(manifests, ignore_index=True)
        allm.to_csv(MANIFESTS / "mamadou_audio_extraction.csv", index=False)
        print(f"[ok] extracted {len(allm)} audio files")

    # Casablanca uses the same parquet layout.
    cas = CASABLANCA_DIR / "Mauritania"
    if cas.exists() and any(cas.rglob("*.parquet")):
        print("[extract] Casablanca Mauritania")
        m = extract_embedded_audio(cas, "casablanca_mauritania", "casa_mr")
        m["source_repo"] = "UBC-NLP/Casablanca"
        m.to_csv(MANIFESTS / "casablanca_audio_extraction.csv", index=False)
        print(f"[ok] extracted {len(m)} Casablanca clips")
    else:
        print("[warn] Casablanca Mauritania parquet not found; skipping extraction")

    write_json(MANIFESTS / "download_status.json", {
        "mauriai_read_speech": str(RAW / "hassaniya-read-speech"),
        "mauriai_speech_test": str(RAW / "hassaniya-speech-test"),
        "mamadou_aw": {k: str(v) for k, v in MAMADOU.items()},
        "casablanca_mauritania": str(CASABLANCA_DIR / "Mauritania"),
    })


if __name__ == "__main__":
    main()
