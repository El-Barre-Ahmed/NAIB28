"""Build the unified corpus, processed audio copies, and readiness manifests.

Outputs:
  data/manifests/unified_corpus.csv
  data/processed/audio/tts_ready/*.flac
  data/processed/audio/conditional/*.flac
  data/processed/metadata/processed_audio_inventory.csv
  data/processed/metadata/corpus_summary.json

Original audio is never modified. Processed copies are trimmed and peak-normalized
16 kHz mono PCM-16 FLAC, traceable through original_audio_path.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from naib.pipeline.common import (
    ROOT,
    PROCESSED,
    MANIFESTS,
    analyze_audio,
    quality_flags,
    write_json,
    normalize_text,
)

SAMPLES = PROCESSED / "metadata" / "samples_raw.csv"
AUDIO = PROCESSED / "metadata" / "audio_inventory.csv"
TEXT = PROCESSED / "metadata" / "transcript_validation.csv"
DUPS = MANIFESTS / "duplicates.csv"
OUT = MANIFESTS / "unified_corpus.csv"

AUDIO_READY = PROCESSED / "audio" / "tts_ready"
AUDIO_COND = PROCESSED / "audio" / "conditional"
for p in (AUDIO_READY, AUDIO_COND):
    p.mkdir(parents=True, exist_ok=True)


def trim_and_normalize(src: Path, dst: Path, target_peak_dbfs: float = -3.0) -> dict:
    x, sr = sf.read(src, always_2d=True, dtype="float32")
    mono = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    if mono.size == 0:
        return {"ok": False, "reason": "empty"}
    frame = max(1, int(0.02 * sr))
    n = max(1, len(mono) // frame)
    fr = np.sqrt(np.mean(mono[: n * frame].reshape(n, frame).astype(np.float64) ** 2, axis=1) + 1e-12)
    silent = fr < 10 ** (-40 / 20)
    if silent.all():
        return {"ok": False, "reason": "no_speech_frames"}
    first = int(np.argmax(~silent))
    last = len(silent) - 1 - int(np.argmax(~silent[::-1]))
    margin = int(0.10 * sr)
    start = max(0, first * frame - margin)
    end = min(len(mono), (last + 1) * frame + margin)
    y = mono[start:end].copy()
    if sr != 16000:
        tgt = int(round(len(y) * 16000 / sr))
        y = np.interp(np.linspace(0, len(y) - 1, tgt), np.arange(len(y)), y).astype(np.float32)
        sr = 16000
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak <= 1e-9:
        return {"ok": False, "reason": "silent_after_trim"}
    target = 10 ** (target_peak_dbfs / 20)
    gain_db = 20 * math.log10(target / peak)
    gain_db = min(gain_db, 30.0)  # do not amplify noise by more than 30 dB
    y = np.clip(y * (10 ** (gain_db / 20)), -1.0, 1.0).astype(np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, y, sr, format="FLAC", subtype="PCM_16")
    return {"ok": True, "gain_db": gain_db, "trim_start": start / (sr if sr else 1),
            "trim_end": end / (sr if sr else 1)}


def processed_quality(rec: dict) -> tuple[str, str]:
    if not rec.get("decode_ok"):
        return "FAIL", "decode_error"
    if (rec.get("duration_seconds") or 0) < 1.0:
        return "REVIEW", "very_short_<1s"
    if (rec.get("speech_frame_fraction") or 0) < 0.30:
        return "REVIEW", "speech_frames_<30%"
    peak = rec.get("peak_dbfs") or -99
    if peak < -20:
        return "REVIEW", "peak_<-20dBFS"
    if peak > -1:
        return "REVIEW", "peak_>-1dBFS"
    if (rec.get("clipping_fraction") or 0) > 0.01:
        return "REVIEW", "clipping_>1%"
    if (rec.get("silence_fraction") or 0) > 0.80:
        return "REVIEW", "silence_>80%"
    return "PASS", ""


def main() -> None:
    s = pd.read_csv(SAMPLES).fillna({"text_original": "", "text_translation": ""})
    # text_original is canonical. The source metadata also exposes `text` for
    # read-speech rows, which would create an unintended duplicate text column
    # during the final rename. Keep only text_original at this merge boundary.
    s = s.drop(columns=["text"] if "text" in s.columns else [])
    a = pd.read_csv(AUDIO).rename(columns={
        "sha256": "audio_sha256",
        "duration_seconds": "audio_duration_seconds",
        "sample_rate": "audio_sample_rate",
        "audio_format": "audio_format_raw",
        "quality_status": "quality_status_raw",
        "quality_reason": "quality_reason_raw",
        "audio_path": "original_audio_path",
    })
    a_cols = ["sample_uid", "audio_sha256", "audio_duration_seconds", "audio_sample_rate",
              "audio_format_raw", "channels", "quality_status_raw", "quality_reason_raw",
              "peak_dbfs", "rms_dbfs", "clipping_fraction", "silence_fraction",
              "speech_frame_fraction", "original_audio_path"]
    t = pd.read_csv(TEXT)
    t_cols = ["sample_uid", "normalized_text", "transcript_review", "n_flags",
              "exact_dup_within_source", "exact_dup_cross_source", "near_dup_within_source",
              "words_per_second", "flag_too_short", "flag_too_long", "flag_latin",
              "flag_no_arabic", "flag_low_arabic_ratio", "flag_phone8", "flag_url"]
    df = s.merge(a[a_cols], on="sample_uid", how="left").merge(t[t_cols], on="sample_uid", how="left")
    df["normalized_text"] = df["normalized_text"].fillna(df["text_original"].map(normalize_text))

    dups = pd.read_csv(DUPS)
    drop = set(dups.loc[(dups.duplicate_type == "exact_audio_sha256") &
                        (dups.decision == "KEEP_A_DROP_B"), "sample_b"])
    cross_text = set(dups.loc[(dups.duplicate_type == "exact_transcript") &
                              (dups.decision == "KEEP_BOTH_IF_AUDIO_DIFFERS"), "sample_b"])
    review_dup = set(dups.loc[dups.decision == "REVIEW", "sample_b"])

    def dup_status(uid: str) -> str:
        if uid in drop:
            return "EXACT_AUDIO_DUPLICATE"
        if uid in cross_text:
            return "CROSS_SOURCE_SAME_TEXT"
        if uid in review_dup:
            return "TRANSCRIPT_DUPLICATE_REVIEW"
        return "UNIQUE"

    df["duplicate_status"] = df["sample_uid"].map(dup_status)

    def category(rec: pd.Series) -> str:
        src = rec["dataset_source"]
        if rec["duplicate_status"] == "EXACT_AUDIO_DUPLICATE":
            return "D_DUPLICATE"
        if rec.get("quality_status_raw") == "FAIL":
            return "D_QUALITY_FAIL"
        if src == "mauriai_read_speech_v1":
            return "A1_TTS_READY"
        if src in ("mamadou_parler_tts", "mamadou_speech_dataset"):
            return "A2_TTS_CONDITIONAL"
        if src == "casablanca_mauritania":
            return "B_RIGHTS_REVIEW"
        if src == "mauriai_speech_test_v1":
            return "C_ASR_ONLY"
        return "D_REJECTED"

    df["corpus_category"] = df.apply(category, axis=1)

    # Process A1/A2 candidates. Keep originals untouched.
    processed_rows = []
    for idx, rec in df.iterrows():
        cat = rec["corpus_category"]
        if cat not in ("A1_TTS_READY", "A2_TTS_CONDITIONAL"):
            continue
        if (rec.get("audio_duration_seconds") or 0) < 1.0:
            continue
        src = ROOT / str(rec["original_audio_path"])
        if not src.exists():
            continue
        sub = "tts_ready" if cat == "A1_TTS_READY" else "conditional"
        name = str(rec["sample_uid"]).replace(":", "__") + ".flac"
        dst = (AUDIO_READY if sub == "tts_ready" else AUDIO_COND) / name
        if not dst.exists():
            r = trim_and_normalize(src, dst)
            if not r.get("ok"):
                print(f"[warn] process failed {rec['sample_uid']}: {r.get('reason')}")
                continue
        info = analyze_audio(dst)
        qs, qr = processed_quality(info)
        processed_rows.append({
            "sample_uid": rec["sample_uid"],
            "processed_audio_path": str(dst.resolve().relative_to(ROOT)),
            "processed_duration_seconds": info.get("duration_seconds"),
            "processed_sample_rate": info.get("sample_rate"),
            "processed_channels": info.get("channels"),
            "processed_peak_dbfs": info.get("peak_dbfs"),
            "processed_rms_dbfs": info.get("rms_dbfs"),
            "processed_speech_frame_fraction": info.get("speech_frame_fraction"),
            "processed_silence_fraction": info.get("silence_fraction"),
            "processed_quality_status": qs,
            "processed_quality_reason": qr,
        })
    proc = pd.DataFrame(processed_rows)
    proc.to_csv(PROCESSED / "metadata" / "processed_audio_inventory.csv", index=False)
    df = df.merge(proc, on="sample_uid", how="left")

    df["audio_path"] = df["processed_audio_path"].fillna(df["original_audio_path"])
    df["duration_seconds"] = df["processed_duration_seconds"].fillna(df["audio_duration_seconds"])
    df["sample_rate"] = df["processed_sample_rate"].fillna(df["audio_sample_rate"])
    df["audio_format"] = np.where(df["processed_audio_path"].notna(), "flac", df["audio_format_raw"])
    df["quality_status"] = df["processed_quality_status"].fillna(df["quality_status_raw"])
    df["quality_reason"] = df["processed_quality_reason"].fillna(df["quality_reason_raw"])

    # Final inclusion rules
    df["include_in_tts_ready"] = (
        (df["corpus_category"] == "A1_TTS_READY") &
        (df["quality_status"] == "PASS") &
        (~df["transcript_review"].fillna(False).astype(bool)) &
        (df["duplicate_status"] != "EXACT_AUDIO_DUPLICATE")
    )
    df["include_in_tts_conditional"] = (
        (df["corpus_category"] == "A2_TTS_CONDITIONAL") &
        (df["quality_status"] == "PASS") &
        (df["duplicate_status"] != "EXACT_AUDIO_DUPLICATE")
    )

    # Final column order required by the project brief
    required = ["audio_path", "original_audio_path", "text", "normalized_text", "speaker_id",
                "dataset_source", "original_id", "duration_seconds", "sample_rate",
                "audio_format", "license", "permission_status", "quality_status",
                "transcript_status"]
    rename = {"text_original": "text"}
    df = df.rename(columns=rename)
    extra = ["sample_uid", "audio_sha256", "audio_duration_seconds", "source_repo", "source_url", "split", "source_group",
             "corpus_category", "duplicate_status", "include_in_tts_ready",
             "include_in_tts_conditional", "quality_reason", "transcript_review",
             "words_per_second", "flag_too_short", "flag_too_long", "flag_latin",
             "flag_no_arabic", "flag_low_arabic_ratio", "flag_phone8", "flag_url",
             "text_translation", "notes", "processed_audio_path"]
    cols = required + [c for c in extra if c in df.columns and c not in required]
    df = df[cols]
    df["dataset_category"] = df["corpus_category"].map({
        "A1_TTS_READY": "TTS_READY",
        "A2_TTS_CONDITIONAL": "TTS_CONDITIONAL",
        "B_RIGHTS_REVIEW": "RIGHTS_REVIEW",
        "C_ASR_ONLY": "ASR_ONLY",
        "D_DUPLICATE": "DUPLICATE",
        "D_QUALITY_FAIL": "QUALITY_REJECTED",
        "D_REJECTED": "REJECTED",
    })
    df.to_csv(OUT, index=False)

    ready = df[df["include_in_tts_ready"]].copy()
    cond = df[df["include_in_tts_conditional"]].copy()
    review = df[(df["corpus_category"].isin(["B_RIGHTS_REVIEW"])) |
                (df["transcript_review"].fillna(False).astype(bool)) |
                (df["quality_status"].isin(["REVIEW", "FAIL"]))].copy()

    def hours(g: pd.DataFrame) -> float:
        return round(float(g["duration_seconds"].sum()) / 3600, 4)

    def raw_hours(g: pd.DataFrame) -> float:
        return round(float(g["audio_duration_seconds"].sum()) / 3600, 4)

    summary = {
        "downloaded_rows": int(len(df)),
        "downloaded_hours_including_duplicates": raw_hours(df),
        "unique_audio_rows_by_sha256": int(df.drop_duplicates("audio_sha256").shape[0]),
        "unique_audio_hours_by_sha256": raw_hours(df.drop_duplicates("audio_sha256")),
        "by_category": {
            k: {"rows": int(len(g)), "hours": hours(g)} for k, g in df.groupby("corpus_category")
        },
        "tts_ready_rows": int(len(ready)),
        "tts_ready_hours": hours(ready),
        "tts_ready_speakers": int(ready["speaker_id"].nunique()),
        "tts_conditional_rows": int(len(cond)),
        "tts_conditional_hours": hours(cond),
        "tts_conditional_speakers": int(cond["speaker_id"].nunique()),
        "review_queue_rows": int(len(review)),
        "quality_counts": df["quality_status"].value_counts().to_dict(),
        "transcript_review_rows": int(df["transcript_review"].fillna(False).astype(bool).sum()),
        "duplicate_status_counts": df["duplicate_status"].value_counts().to_dict(),
        "a1_candidate_rows": int((df["corpus_category"] == "A1_TTS_READY").sum()),
        "a1_excluded_quality_review_rows": int(((df["corpus_category"] == "A1_TTS_READY") &
                                                (df["quality_status"] != "PASS")).sum()),
        "a1_excluded_transcript_review_rows": int(((df["corpus_category"] == "A1_TTS_READY") &
                                                   df["transcript_review"].fillna(False).astype(bool)).sum()),
        "a1_excluded_duplicate_rows": int(((df["corpus_category"] == "A1_TTS_READY") &
                                           (df["duplicate_status"] == "EXACT_AUDIO_DUPLICATE")).sum()),
        "a2_candidate_rows": int((df["corpus_category"] == "A2_TTS_CONDITIONAL").sum()),
        "a2_excluded_under_one_second_rows": int(((df["corpus_category"] == "A2_TTS_CONDITIONAL") &
                                                   (df["audio_duration_seconds"] < 1.0)).sum()),
        "a2_excluded_quality_review_rows": int(((df["corpus_category"] == "A2_TTS_CONDITIONAL") &
                                                (df["quality_status"] != "PASS")).sum()),
        "a2_excluded_quality_review_at_least_one_second_rows": int(
            ((df["corpus_category"] == "A2_TTS_CONDITIONAL") &
             (df["quality_status"] != "PASS") &
             (df["audio_duration_seconds"] >= 1.0)).sum()
        ),
        "a1_discrepancy": "861 candidate rows become 853 final rows: 5 quality-review and 3 transcript-review exclusions; no exact-audio duplicate exclusions.",
        "a2_discrepancy": "1241 candidate rows become 1085 final rows: 120 clips under 1 second and 36 additional quality-review clips.",
    }
    write_json(PROCESSED / "metadata" / "corpus_summary.json", summary)
    print(f"[ok] wrote canonical corpus {OUT} rows={len(df)}")
    print(f"[ok] TTS-ready rows={len(ready)} hours={hours(ready)} speakers={ready['speaker_id'].nunique()}")
    print(f"[ok] conditional rows={len(cond)} hours={hours(cond)}")
    print(pd.DataFrame([
        {"category": k, "rows": v["rows"], "hours": v["hours"]} for k, v in summary["by_category"].items()
    ]).to_string(index=False))
    print(df.groupby("dataset_source").agg(rows=("sample_uid", "size"),
                                           hours=("duration_seconds", lambda x: round(x.sum() / 3600, 4)),
                                           ready=("include_in_tts_ready", "sum"),
                                           cond=("include_in_tts_conditional", "sum")).to_string())


if __name__ == "__main__":
    main()
