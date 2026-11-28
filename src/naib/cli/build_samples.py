"""Build the raw sample table from downloaded, authorized sources.

Output: data/processed/metadata/samples_raw.csv
One row = one audio file with its source transcript and provenance.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from naib.pipeline.common import (
    ROOT,
    RAW,
    PROCESSED,
    MANIFESTS,
    read_jsonl,
    text_stats,
)

OUT = PROCESSED / "metadata" / "samples_raw.csv"


def rel(p: str | Path) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


def mauriai_read() -> pd.DataFrame:
    base = RAW / "hassaniya-read-speech"
    md = read_jsonl(base / "audio" / "metadata.jsonl")
    md["audio_path"] = md["file_name"].map(lambda f: rel(base / "audio" / f))
    md["dataset_source"] = "mauriai_read_speech_v1"
    md["source_repo"] = "MauriAI-lab/hassaniya-read-speech-v1"
    md["source_url"] = "https://huggingface.co/datasets/MauriAI-lab/hassaniya-read-speech-v1"
    md["license"] = "CC-BY-NC-4.0"
    md["permission_status"] = "AUTHORIZED_WITH_RESTRICTIONS"
    md["transcript_status"] = "platform_accepted_read_prompt"
    md["text_original"] = md["text"]
    md["text_translation"] = ""
    md["speaker_id"] = md["speaker_id"].fillna("unknown")
    md["gender"] = "unknown"
    md["source_group"] = md["speaker_id"]
    md["duration_metadata"] = md["duration_seconds"]
    md["original_id"] = md["id"]
    md["notes"] = "Read speech; platform accepted; not independently word-audited (dataset card)."
    md["sample_uid"] = "mauriai_read:" + md["id"].astype(str)
    return md


def mauriai_test() -> pd.DataFrame:
    base = RAW / "hassaniya-speech-test"
    md = read_jsonl(base / "test.jsonl")
    md["audio_path"] = md["file"].map(lambda f: rel(base / f))
    md["dataset_source"] = "mauriai_speech_test_v1"
    md["source_repo"] = "MauriAI-lab/hassaniya-speech-test-v1"
    md["source_url"] = "https://huggingface.co/datasets/MauriAI-lab/hassaniya-speech-test-v1"
    md["license"] = "CC-BY-NC-4.0"
    md["permission_status"] = "AUTHORIZED_WITH_RESTRICTIONS"
    md["transcript_status"] = "human_reviewed_asr_reference"
    md["text_original"] = md["text"]
    md["text_translation"] = ""
    md["speaker_id"] = "unknown"
    md["gender"] = "unknown"
    md["source_group"] = md["video_id"].astype(str)
    md["duration_metadata"] = md["duration_seconds"]
    md["original_id"] = md["id"]
    md["notes"] = ("ASR evaluation set from third-party media; underlying audio rights not cleared; "
                   "not for TTS training.")
    md["sample_uid"] = "mauriai_test:" + md["id"].astype(str)
    return md


def mamadou_parler(repo_slug: str, dataset_source: str, translation: bool) -> pd.DataFrame:
    base = RAW / "mamadou_aw" / repo_slug
    ext = pd.read_csv(MANIFESTS / "mamadou_audio_extraction.csv")
    ext = ext[ext["source_repo"] == f"Mamadou-Aw/{repo_slug}"].copy()
    frames = []
    for parquet in sorted(base.rglob("*.parquet")):
        df = pd.read_parquet(parquet)
        split = parquet.stem.split("-")[0]
        df["split"] = split
        df["row_index"] = range(len(df))
        frames.append(df)
    md = pd.concat(frames, ignore_index=True)
    md = md.merge(
        ext[["split", "row_index", "audio_path", "original_id", "sha256", "duration_seconds"]],
        on=["split", "row_index"], how="left", validate="one_to_one",
    )
    md["audio_path"] = md["audio_path"].map(rel)
    md["dataset_source"] = dataset_source
    md["source_repo"] = f"Mamadou-Aw/{repo_slug}"
    md["source_url"] = f"https://huggingface.co/datasets/Mamadou-Aw/{repo_slug}"
    md["license"] = "NO_EXPLICIT_LICENSE"
    md["permission_status"] = "AUTHORIZED_BY_SUPERVISOR"
    md["transcript_status"] = "unverified_old_transcription"
    md["text_original"] = md["text"] if "text" in md.columns else md["old_transcription"]
    md["text_translation"] = md["translation"] if "translation" in md.columns else ""
    md["speaker_id"] = "unknown"
    md["gender"] = "unknown"
    md["source_group"] = dataset_source
    md["duration_metadata"] = md["duration_seconds"]
    md["notes"] = ("Supervisor-authorized use; no explicit dataset licence. `old_transcription` is not "
                   "documented as human-verified. Parler `text_description` is one constant boilerplate "
                   "string, not a real speaker description.")
    md["sample_uid"] = dataset_source + ":" + md["split"].astype(str) + ":" + md["row_index"].map(lambda i: f"{i:05d}")
    keep = ["sample_uid", "dataset_source", "source_repo", "source_url", "license", "permission_status",
            "transcript_status", "original_id", "split", "audio_path", "sha256", "duration_metadata",
            "text_original", "text_translation", "speaker_id", "gender", "source_group", "notes"]
    return md[keep]


def mamadou_speech() -> pd.DataFrame:
    repo_slug = "Hassaniya-speech-dataset"
    base = RAW / "mamadou_aw" / repo_slug
    ext = pd.read_csv(MANIFESTS / "mamadou_audio_extraction.csv")
    ext = ext[ext["source_repo"] == f"Mamadou-Aw/{repo_slug}"].copy()
    df = pd.read_parquet(base / "audios_dataset.parquet")
    df["row_index"] = range(len(df))
    df["split"] = "audios_dataset"
    md = df.merge(ext[["split", "row_index", "audio_path", "original_id", "sha256", "duration_seconds"]],
                  on=["split", "row_index"], how="left", validate="one_to_one")
    md["audio_path"] = md["audio_path"].map(rel)
    md["dataset_source"] = "mamadou_speech_dataset"
    md["source_repo"] = f"Mamadou-Aw/{repo_slug}"
    md["source_url"] = f"https://huggingface.co/datasets/Mamadou-Aw/{repo_slug}"
    md["license"] = "NO_EXPLICIT_LICENSE"
    md["permission_status"] = "AUTHORIZED_BY_SUPERVISOR"
    md["transcript_status"] = "unverified_transcription"
    md["text_original"] = md["transcription"]
    md["text_translation"] = ""
    md["speaker_id"] = "unknown"
    md["gender"] = "unknown"
    md["source_group"] = "mamadou_speech_dataset"
    md["duration_metadata"] = md["duration_seconds"]
    md["notes"] = "Supervisor-authorized use; no explicit dataset licence; transcript provenance undocumented."
    md["sample_uid"] = "mamadou_speech:" + md["row_index"].map(lambda i: f"{i:05d}")
    keep = ["sample_uid", "dataset_source", "source_repo", "source_url", "license", "permission_status",
            "transcript_status", "original_id", "split", "audio_path", "sha256", "duration_metadata",
            "text_original", "text_translation", "speaker_id", "gender", "source_group", "notes"]
    return md[keep]


def casablanca() -> pd.DataFrame:
    base = RAW / "other_sources" / "casablanca" / "Mauritania"
    ext = pd.read_csv(MANIFESTS / "casablanca_audio_extraction.csv")
    frames = []
    for parquet in sorted(base.glob("*.parquet")):
        df = pd.read_parquet(parquet)
        df["parquet_file"] = parquet.name
        df["split"] = parquet.stem.split("-")[0]
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    md = pd.concat(frames, ignore_index=True)
    md["original_id"] = md["seg_id"].astype(str)
    md = md.merge(ext[["original_id", "audio_path", "sha256"]], on="original_id", how="left")
    md["audio_path"] = md["audio_path"].map(rel)
    md["dataset_source"] = "casablanca_mauritania"
    md["source_repo"] = "UBC-NLP/Casablanca"
    md["source_url"] = "https://huggingface.co/datasets/UBC-NLP/Casablanca"
    md["license"] = "CC-BY-NC-ND-4.0"
    md["permission_status"] = "PERMISSION_REQUIRED"
    md["transcript_status"] = "human_transcribed_asr"
    md["text_original"] = md["transcription"]
    md["text_translation"] = ""
    md["speaker_id"] = "unknown"
    md["source_group"] = "casablanca_mauritania"
    md["duration_metadata"] = md["duration"]
    md["notes"] = ("Mauritanian (Hassaniya) subset of Casablanca; CC BY-NC-ND 4.0. NoDerivatives "
                   "restriction means TTS training/model publication needs explicit permission.")
    md["sample_uid"] = "casablanca_mr:" + md["seg_id"].astype(str)
    keep = ["sample_uid", "dataset_source", "source_repo", "source_url", "license", "permission_status",
            "transcript_status", "original_id", "split", "audio_path", "sha256", "duration_metadata",
            "text_original", "text_translation", "speaker_id", "gender", "source_group", "notes"]
    return md[keep]


def main() -> None:
    frames = [mauriai_read(), mauriai_test(),
              mamadou_parler("hassaniya-parler-tts", "mamadou_parler_tts", False),
              mamadou_parler("hassaniya-french-speech-translation", "mamadou_french_translation", True),
              mamadou_speech()]
    cas = casablanca()
    if len(cas):
        frames.append(cas)
    df = pd.concat(frames, ignore_index=True)
    # Text statistics (on the original text, no modification)
    stats = df["text_original"].fillna("").map(text_stats).apply(pd.Series)
    df = pd.concat([df, stats], axis=1)
    df["audio_path"] = df["audio_path"].fillna("")
    df.to_csv(OUT, index=False)
    print(f"[ok] wrote {OUT} rows={len(df)}")
    print(df.groupby("dataset_source").size().to_string())
    print(df.groupby("dataset_source")["duration_metadata"].sum().div(3600).round(4).to_string())


if __name__ == "__main__":
    main()
