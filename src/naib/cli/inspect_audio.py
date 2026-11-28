"""Audio inventory and quality analysis.

Reads data/processed/metadata/samples_raw.csv, decodes each file once (plus a
lightweight fingerprint pass), and writes:
  data/processed/metadata/audio_inventory.csv
  data/processed/metadata/audio_summary_by_source.csv
  data/processed/metadata/audio_quality_summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from naib.pipeline.common import (
    ROOT,
    PROCESSED,
    MANIFESTS,
    analyze_audio,
    audio_fingerprint,
    quality_flags,
    hamming,
    write_json,
    sha256_file,
)

IN = PROCESSED / "metadata" / "samples_raw.csv"
OUT = PROCESSED / "metadata" / "audio_inventory.csv"
SUMMARY = PROCESSED / "metadata" / "audio_summary_by_source.csv"


def main() -> None:
    df = pd.read_csv(IN)
    rows = []
    for rec in tqdm(df.to_dict("records"), desc="audio"):
        path = ROOT / rec["audio_path"] if rec["audio_path"] else None
        if not path or not path.exists():
            rows.append({
                **{k: rec.get(k) for k in ("sample_uid", "dataset_source", "original_id")},
                "audio_path": rec.get("audio_path", ""), "decode_ok": False,
                "error": "missing_file", "quality_status": "FAIL", "quality_reason": "missing_file",
                "fingerprint": None, "fingerprint_ok": False,
            })
            continue
        a = analyze_audio(path)
        fp = audio_fingerprint(path)
        qs, qr = quality_flags(a)
        row = {
            "sample_uid": rec["sample_uid"],
            "dataset_source": rec["dataset_source"],
            "original_id": rec["original_id"],
            "file_size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            **a,
            **fp,
            "duration_metadata": rec.get("duration_metadata"),
            "duration_diff_seconds": (a.get("duration_seconds") or 0) - (rec.get("duration_metadata") or 0),
            "quality_status": qs,
            "quality_reason": qr,
        }
        rows.append(row)
    inv = pd.DataFrame(rows)
    inv["audio_path"] = inv["audio_path"].map(lambda p: str(Path(p).resolve().relative_to(ROOT)) if p else "")
    inv.to_csv(OUT, index=False)

    # Summary by source
    summaries = []
    for src, g in inv.groupby("dataset_source"):
        ok = g[g["decode_ok"] == True]  # noqa: E712
        d = ok["duration_seconds"].dropna()
        summaries.append({
            "dataset_source": src,
            "clips": len(g),
            "decoded_clips": len(ok),
            "total_hours": round(float(d.sum()) / 3600, 4),
            "mean_seconds": round(float(d.mean()), 3) if len(d) else None,
            "median_seconds": round(float(d.median()), 3) if len(d) else None,
            "min_seconds": round(float(d.min()), 3) if len(d) else None,
            "max_seconds": round(float(d.max()), 3) if len(d) else None,
            "sample_rates": ",".join(f"{k}:{v}" for k, v in ok["sample_rate"].value_counts().sort_index().items()),
            "channels": ",".join(f"{k}:{v}" for k, v in ok["channels"].value_counts().sort_index().items()),
            "formats": ",".join(f"{k}:{v}" for k, v in ok["audio_format"].value_counts().items()),
            "quality_pass": int((g["quality_status"] == "PASS").sum()),
            "quality_review": int((g["quality_status"] == "REVIEW").sum()),
            "quality_fail": int((g["quality_status"] == "FAIL").sum()),
            "clipping_gt_1pct": int((ok["clipping_fraction"] > 0.01).sum()),
            "silence_gt_60pct": int((ok["silence_fraction"] > 0.60).sum()),
            "near_full_scale": int((ok["peak_dbfs"] > -0.05).sum()),
            "unique_fingerprints": int(ok["fingerprint"].dropna().nunique()),
        })
    summ = pd.DataFrame(summaries)
    summ.to_csv(SUMMARY, index=False)

    # Probable duplicate count within each source from fingerprints (hamming <= 6)
    dup_rows = []
    for src, g in inv.groupby("dataset_source"):
        g = g[g["fingerprint_ok"] == True].copy()  # noqa: E712
        fps = g["fingerprint"].astype("int64").tolist()
        ids = g["sample_uid"].tolist()
        durs = g["duration_seconds"].tolist()
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                if abs(durs[i] - durs[j]) > max(0.15, 0.05 * max(durs[i], durs[j])):
                    continue
                if hamming(fps[i], fps[j]) <= 6:
                    dup_rows.append((src, ids[i], ids[j], hamming(fps[i], fps[j])))
    write_json(PROCESSED / "metadata" / "fingerprint_candidates_within_source.json",
               [{"dataset_source": a, "sample_a": b, "sample_b": c, "hamming": d} for a, b, c, d in dup_rows])

    write_json(PROCESSED / "metadata" / "audio_quality_summary.json", {
        "clips_total": int(len(inv)),
        "clips_decoded": int((inv["decode_ok"] == True).sum()),  # noqa: E712
        "hours_decoded": round(float(inv.loc[inv["decode_ok"] == True, "duration_seconds"].sum()) / 3600, 4),  # noqa: E712
        "quality_counts": inv["quality_status"].value_counts().to_dict(),
        "sources": summaries,
        "within_source_fingerprint_candidates": len(dup_rows),
    })
    print(f"[ok] wrote {OUT}")
    print(summ.to_string(index=False))
    print(f"[ok] fingerprint candidate pairs: {len(dup_rows)}")


if __name__ == "__main__":
    main()
