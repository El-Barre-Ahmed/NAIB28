"""Transcript validation and cross-source overlap analysis.

Outputs:
  data/processed/metadata/transcript_validation.csv
  data/processed/metadata/transcript_summary_by_source.csv
  data/processed/metadata/transcript_summary.json
  data/review/transcript_review/flagged.csv
  data/review/transcript_review/cross_source_exact_duplicates.csv
"""
from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from naib.pipeline.common import (
    ROOT,
    PROCESSED,
    REVIEW,
    MANIFESTS,
    normalize_text,
    match_key,
    text_stats,
    text_simhash,
    hamming,
    write_json,
)

SAMPLES = PROCESSED / "metadata" / "samples_raw.csv"
AUDIO = PROCESSED / "metadata" / "audio_inventory.csv"
OUT = PROCESSED / "metadata" / "transcript_validation.csv"
SUMMARY = PROCESSED / "metadata" / "transcript_summary_by_source.csv"

PHONE8 = re.compile(r"(?<!\d)\d{8}(?!\d)")
URL = re.compile(r"https?://|www\.", re.I)


def main() -> None:
    df = pd.read_csv(SAMPLES).fillna({"text_original": "", "text_translation": ""})
    inv = pd.read_csv(AUDIO)[["sample_uid", "duration_seconds", "quality_status", "quality_reason"]]
    inv = inv.rename(columns={"duration_seconds": "audio_duration_seconds"})
    df = df.drop(columns=[c for c in ("duration_seconds",) if c in df.columns])
    df = df.merge(inv, on="sample_uid", how="left")

    df["text_original"] = df["text_original"].astype(str)
    df["normalized_text"] = df["text_original"].map(normalize_text)
    df["text_match_key"] = df["text_original"].map(match_key)
    df["text_simhash"] = df["text_original"].map(lambda t: text_simhash(t) if t.strip() else 0)

    # Recompute text stats on the original text
    stats = df["text_original"].map(text_stats).apply(pd.Series)
    for c in stats.columns:
        df[c] = stats[c]

    dur = pd.to_numeric(df["audio_duration_seconds"], errors="coerce")
    df["words_per_second"] = np.where(dur > 0, df["word_count"] / dur, np.nan)
    df["chars_per_second"] = np.where(dur > 0, df["char_count"] / dur, np.nan)

    df["flag_missing"] = df["text_original"].str.strip() == ""
    df["flag_too_short"] = df["word_count"] < 3
    df["flag_too_long"] = df["word_count"] > 120
    df["flag_no_arabic"] = df["arabic_letter_count"] == 0
    df["flag_low_arabic_ratio"] = (df["arabic_ratio"] < 0.8) & ~df["flag_no_arabic"]
    df["flag_latin"] = df["latin_letter_count"] > 0
    df["flag_digits"] = df["digit_count"] > 0
    df["flag_diacritics"] = df["diacritic_count"] > 0
    df["flag_phone8"] = df["text_original"].map(lambda t: bool(PHONE8.search(t)))
    df["flag_url"] = df["text_original"].map(lambda t: bool(URL.search(t)))
    df["flag_low_wps"] = (df["words_per_second"] < 0.5) & (dur >= 2)
    df["flag_high_wps"] = (df["words_per_second"] > 6.0) & (dur >= 2)

    # Exact duplicate transcripts within each source
    df["exact_dup_within_source"] = False
    df["duplicate_of"] = ""
    for src, g in df.groupby("dataset_source"):
        nonempty = g[g["text_match_key"] != ""]
        for key, gg in nonempty.groupby("text_match_key"):
            if len(gg) > 1:
                first = gg.iloc[0]["sample_uid"]
                for uid in gg["sample_uid"]:
                    df.loc[df["sample_uid"] == uid, "exact_dup_within_source"] = True
                    if uid != first:
                        df.loc[df["sample_uid"] == uid, "duplicate_of"] = first

    # Cross-source exact duplicates
    df["exact_dup_cross_source"] = False
    cross_rows = []
    for key, gg in df[df["text_match_key"] != ""].groupby("text_match_key"):
        srcs = gg["dataset_source"].unique()
        if len(srcs) > 1:
            df.loc[gg.index, "exact_dup_cross_source"] = True
            cross_rows.append({
                "text_match_key": key,
                "sources": ";".join(sorted(srcs)),
                "n_samples": len(gg),
                "sample_uids": ";".join(gg["sample_uid"].tolist()[:20]),
                "text_example": gg.iloc[0]["text_original"][:300],
            })
    pd.DataFrame(cross_rows).to_csv(REVIEW / "transcript_review" / "cross_source_exact_duplicates.csv", index=False)

    # Near duplicates within source (SimHash <= 2, length ratio 0.8-1.25, >= 20 chars)
    df["near_dup_within_source"] = False
    df["near_dup_of"] = ""
    for src, g in df.groupby("dataset_source"):
        g = g[(g["char_count"] >= 20) & (g["text_match_key"] != "")].copy()
        if len(g) < 2:
            continue
        hashes = g["text_simhash"].astype("int64").to_numpy()
        lengths = g["char_count"].to_numpy()
        uids = g["sample_uid"].to_numpy()
        keys = g["text_match_key"].to_numpy()
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if keys[i] == keys[j]:
                    continue
                if max(lengths[i], lengths[j]) / max(1, min(lengths[i], lengths[j])) > 1.25:
                    continue
                if hamming(int(hashes[i]), int(hashes[j])) <= 2:
                    df.loc[df["sample_uid"] == uids[j], "near_dup_within_source"] = True
                    df.loc[df["sample_uid"] == uids[j], "near_dup_of"] = uids[i]

    flag_cols = [c for c in df.columns if c.startswith("flag_")]
    df["n_flags"] = df[flag_cols].sum(axis=1)
    df["transcript_review"] = (
        df["flag_missing"] | df["flag_no_arabic"] | df["flag_low_arabic_ratio"] |
        df["flag_low_wps"] | df["flag_high_wps"] | df["flag_phone8"] | df["flag_url"] |
        df["exact_dup_within_source"] | df["near_dup_within_source"]
    )

    keep = ["sample_uid", "dataset_source", "original_id", "split", "transcript_status",
            "text_original", "normalized_text", "text_match_key", "text_simhash",
            "text_translation", "char_count", "word_count", "arabic_letter_count",
            "latin_letter_count", "digit_count", "diacritic_count", "arabic_ratio",
            "words_per_second", "chars_per_second", "audio_duration_seconds",
            "quality_status", "quality_reason"] + flag_cols + [
            "exact_dup_within_source", "duplicate_of", "exact_dup_cross_source",
            "near_dup_within_source", "near_dup_of", "n_flags", "transcript_review"]
    out = df[keep].copy()
    out.to_csv(OUT, index=False)

    # Summaries
    rows = []
    for src, g in out.groupby("dataset_source"):
        rows.append({
            "dataset_source": src,
            "samples": len(g),
            "missing": int(g["flag_missing"].sum()),
            "empty_or_short_<3w": int(g["flag_too_short"].sum()),
            "no_arabic": int(g["flag_no_arabic"].sum()),
            "low_arabic_ratio": int(g["flag_low_arabic_ratio"].sum()),
            "latin_letters": int(g["flag_latin"].sum()),
            "digits": int(g["flag_digits"].sum()),
            "diacritics": int(g["flag_diacritics"].sum()),
            "exact_dup_within_source": int(g["exact_dup_within_source"].sum()),
            "exact_dup_cross_source": int(g["exact_dup_cross_source"].sum()),
            "near_dup_within_source": int(g["near_dup_within_source"].sum()),
            "low_wps_<0.5": int(g["flag_low_wps"].sum()),
            "high_wps_>6": int(g["flag_high_wps"].sum()),
            "review_required": int(g["transcript_review"].sum()),
            "median_words": float(g["word_count"].median()),
            "median_wps": round(float(g["words_per_second"].median()), 3),
        })
    summ = pd.DataFrame(rows)
    summ.to_csv(SUMMARY, index=False)

    flagged = out[out["transcript_review"]].copy()
    flagged.to_csv(REVIEW / "transcript_review" / "flagged.csv", index=False)

    write_json(PROCESSED / "metadata" / "transcript_summary.json", {
        "samples": int(len(out)),
        "missing": int(out["flag_missing"].sum()),
        "review_required": int(out["transcript_review"].sum()),
        "cross_source_exact_duplicate_groups": len(cross_rows),
        "by_source": rows,
    })
    print(f"[ok] wrote {OUT}")
    print(summ.to_string(index=False))
    print(f"[ok] flagged {len(flagged)} transcripts; cross-source duplicate groups={len(cross_rows)}")


if __name__ == "__main__":
    main()
