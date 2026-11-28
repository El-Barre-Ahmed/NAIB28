"""Duplicate detection across audio and transcripts.

Outputs data/manifests/duplicates.csv with exact and probable duplicates and an
explicit keep/drop decision. Original files are never deleted.
"""
from __future__ import annotations

import pandas as pd

from naib.pipeline.common import PROCESSED, MANIFESTS, hamming, write_json

SAMPLES = PROCESSED / "metadata" / "samples_raw.csv"
AUDIO = PROCESSED / "metadata" / "audio_inventory.csv"
TEXT = PROCESSED / "metadata" / "transcript_validation.csv"
OUT = MANIFESTS / "duplicates.csv"


def main() -> None:
    s = pd.read_csv(SAMPLES).fillna({"text_original": ""})
    a = pd.read_csv(AUDIO).rename(columns={
        "duration_seconds": "audio_duration_seconds",
        "fingerprint": "audio_fingerprint",
        "fingerprint_ok": "audio_fingerprint_ok",
        "quality_status": "audio_quality_status",
    })
    t = pd.read_csv(TEXT).fillna({"text_match_key": ""})
    df = s.merge(a[["sample_uid", "audio_duration_seconds", "audio_fingerprint",
                    "audio_fingerprint_ok", "audio_quality_status"]], on="sample_uid", how="left")
    df = df.merge(t[["sample_uid", "text_match_key", "text_simhash"]], on="sample_uid", how="left")
    # samples_raw carries SHA-256 for extracted Mamadou audio; compute the rest.
    from naib.pipeline.common import ROOT, sha256_file
    df["sha256"] = df["sha256"].fillna("").astype(str) if "sha256" in df.columns else ""
    missing = df["sha256"].str.len() != 64
    for idx in df.index[missing]:
        p = ROOT / str(df.at[idx, "audio_path"])
        df.at[idx, "sha256"] = sha256_file(p) if p.exists() else ""
    df["duration_seconds"] = df["audio_duration_seconds"].fillna(df["duration_metadata"])
    priority = {
        "mauriai_read_speech_v1": 0,
        "mamadou_parler_tts": 1,
        "mamadou_speech_dataset": 2,
        "mamadou_french_translation": 3,
        "mauriai_speech_test_v1": 4,
        "casablanca_mauritania": 5,
    }
    df["source_priority"] = df["dataset_source"].map(priority).fillna(9)

    rows: list[dict] = []

    # 1) exact audio duplicates by SHA-256
    for sha, g in df[df["sha256"].astype(str).str.len() == 64].groupby("sha256"):
        if len(g) < 2:
            continue
        g = g.sort_values(["source_priority", "split", "original_id"])
        keep = g.iloc[0]
        for _, rec in g.iloc[1:].iterrows():
            rows.append({
                "duplicate_type": "exact_audio_sha256",
                "dataset_a": keep["dataset_source"], "sample_a": keep["sample_uid"],
                "dataset_b": rec["dataset_source"], "sample_b": rec["sample_uid"],
                "similarity": 1.0, "duration_a": keep["duration_seconds"],
                "duration_b": rec["duration_seconds"],
                "decision": "KEEP_A_DROP_B",
                "notes": "Byte-identical audio. Retain the canonical copy; do not count twice.",
            })

    # 2) exact transcript duplicates (cross-source and within-source)
    for key, g in df[df["text_match_key"].astype(str).str.len() > 0].groupby("text_match_key"):
        if len(g) < 2:
            continue
        g = g.sort_values(["source_priority", "split", "original_id"])
        keep = g.iloc[0]
        for _, rec in g.iloc[1:].iterrows():
            same_src = rec["dataset_source"] == keep["dataset_source"]
            rows.append({
                "duplicate_type": "exact_transcript",
                "dataset_a": keep["dataset_source"], "sample_a": keep["sample_uid"],
                "dataset_b": rec["dataset_source"], "sample_b": rec["sample_uid"],
                "similarity": 1.0, "duration_a": keep["duration_seconds"],
                "duration_b": rec["duration_seconds"],
                "decision": "KEEP_BOTH_IF_AUDIO_DIFFERS" if not same_src else "REVIEW",
                "notes": ("Identical normalized transcript but different audio; keep both only if the "
                          "audio is genuinely different and the text is a legitimate repeated prompt."
                          if not same_src else
                          "Identical transcript within the same source; may be a repeated prompt."),
            })

    # 3) probable audio duplicates by fingerprint (duration-matched)
    fp = df[df["audio_fingerprint_ok"] == True].copy()  # noqa: E712
    fp = fp.sort_values("duration_seconds").reset_index(drop=True)
    fps = fp["audio_fingerprint"].astype("int64").to_numpy()
    durs = fp["duration_seconds"].astype(float).to_numpy()
    for i in range(len(fp)):
        for j in range(i + 1, len(fp)):
            if durs[j] - durs[i] > max(0.25, 0.06 * max(durs[i], durs[j])):
                break
            if abs(durs[j] - durs[i]) > max(0.25, 0.06 * max(durs[i], durs[j])):
                continue
            h = hamming(int(fps[i]), int(fps[j]))
            if h <= 4:
                a_rec, b_rec = fp.iloc[i], fp.iloc[j]
                if a_rec["sha256"] == b_rec["sha256"]:
                    continue
                rows.append({
                    "duplicate_type": "probable_audio_fingerprint",
                    "dataset_a": a_rec["dataset_source"], "sample_a": a_rec["sample_uid"],
                    "dataset_b": b_rec["dataset_source"], "sample_b": b_rec["sample_uid"],
                    "similarity": round(1 - h / 64, 4),
                    "duration_a": a_rec["duration_seconds"], "duration_b": b_rec["duration_seconds"],
                    "decision": "REVIEW",
                    "notes": f"SimHash Hamming distance {h}/64; not a cryptographic match.",
                })

    # 4) near-duplicate transcripts (SimHash <= 2, length ratio <= 1.25), cross-source
    tx = df[(df["text_match_key"].astype(str).str.len() >= 20)].copy()
    tx["char_count"] = tx["text_match_key"].astype(str).str.len()
    tx = tx.sort_values("char_count").reset_index(drop=True)
    hashes = tx["text_simhash"].fillna(0).astype("int64").to_numpy()
    lens = tx["char_count"].to_numpy()
    srcs = tx["dataset_source"].to_numpy()
    uids = tx["sample_uid"].to_numpy()
    keys = tx["text_match_key"].to_numpy()
    durs_arr = tx["duration_seconds"].to_numpy()
    for i in range(len(tx)):
        for j in range(i + 1, len(tx)):
            if lens[j] > 1.25 * lens[i]:
                break
            if srcs[i] == srcs[j] or keys[i] == keys[j]:
                continue
            h = hamming(int(hashes[i]), int(hashes[j]))
            if h <= 2:
                rows.append({
                    "duplicate_type": "near_transcript",
                    "dataset_a": srcs[i], "sample_a": uids[i],
                    "dataset_b": srcs[j], "sample_b": uids[j],
                    "similarity": round(1 - h / 64, 4),
                    "duration_a": durs_arr[i], "duration_b": durs_arr[j],
                    "decision": "REVIEW",
                    "notes": f"Character 4-gram SimHash Hamming distance {h}/64.",
                })

    out = pd.DataFrame(rows)
    if len(out):
        out = out.drop_duplicates(subset=["duplicate_type", "sample_a", "sample_b"])
    out.to_csv(OUT, index=False)
    write_json(MANIFESTS / "duplicates_summary.json", {
        "rows": int(len(out)),
        "by_type": out["duplicate_type"].value_counts().to_dict() if len(out) else {},
        "by_decision": out["decision"].value_counts().to_dict() if len(out) else {},
        "unique_audio_sha256": int(df["sha256"].nunique()),
        "total_rows": int(len(df)),
        "unique_audio_hours": round(float(
            df.drop_duplicates("sha256")["duration_seconds"].sum()) / 3600, 4),
    })
    print(f"[ok] wrote {OUT} rows={len(out)}")
    if len(out):
        print(out["duplicate_type"].value_counts().to_string())
        print(out["decision"].value_counts().to_string())
    print(f"unique audio hours by SHA-256: {df.drop_duplicates('sha256')['duration_seconds'].sum()/3600:.4f}")


if __name__ == "__main__":
    main()
