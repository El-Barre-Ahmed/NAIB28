#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import soundfile as sf

from naib.training.trainer import prepare_splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifests/training_manifest.csv")
    parser.add_argument("--output-dir", default="data/manifests/splits")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    manifest = pd.read_csv(manifest_path)
    required = {"audio_path", "text", "speaker_id", "source", "sha256"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise SystemExit(f"Missing manifest columns: {missing}")

    root = Path.cwd()
    missing_paths = []
    wrong_format = []
    unreadable = []
    for relative in manifest["audio_path"].astype(str).unique():
        path = root / relative
        if not path.exists():
            missing_paths.append(relative)
            continue
        try:
            info = sf.info(path)
            if info.samplerate != 16000 or info.channels != 1:
                wrong_format.append(relative)
        except Exception:
            unreadable.append(relative)

    if manifest["text"].fillna("").astype(str).str.strip().eq("").any():
        raise SystemExit("Training manifest contains empty transcripts")
    if manifest["sha256"].duplicated().any():
        raise SystemExit("Training manifest contains duplicate SHA-256 values")
    if missing_paths or wrong_format or unreadable:
        raise SystemExit(json.dumps({
            "missing_paths": missing_paths[:20],
            "missing_count": len(missing_paths),
            "wrong_format_count": len(wrong_format),
            "unreadable_count": len(unreadable),
        }, indent=2))

    splits = prepare_splits(manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)

    summary = {
        "rows": len(manifest),
        "hours": round(float(manifest["duration_seconds"].sum()) / 3600, 4),
        "splits": {
            name: {
                "rows": len(frame),
                "hours": round(float(frame["duration_seconds"].sum()) / 3600, 4),
            }
            for name, frame in splits.items()
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
