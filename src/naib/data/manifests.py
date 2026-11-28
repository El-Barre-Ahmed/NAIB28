from __future__ import annotations

from pathlib import Path

import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
MANIFEST_DIR = ROOT / "data" / "manifests"
TRAINING_MANIFEST_PATH = ROOT / "data" / "processed" / "training_manifest.csv"
EXCLUDED_TRAINING_SOURCE = "mamadou_french_translation"
INDEPENDENT_TEST_SOURCE = "mauriai_speech_test_v1"


def resolve_project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_manifest(name: str) -> pd.DataFrame:
    path = MANIFEST_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    return pd.read_csv(path)


def build_training_manifest() -> pd.DataFrame:
    corpus = load_manifest("unified_corpus.csv")
    selected = corpus.loc[
        corpus["dataset_source"].ne(EXCLUDED_TRAINING_SOURCE)
    ].copy()

    selected["source_record_count_for_audio"] = selected.groupby(
        "audio_sha256", dropna=False
    )["sample_uid"].transform("size")
    french_hashes = set(
        corpus.loc[
            corpus["dataset_source"].eq(EXCLUDED_TRAINING_SOURCE), "audio_sha256"
        ].dropna().astype(str)
    )
    selected["excluded_translation_audio_overlap"] = (
        selected["audio_sha256"].fillna("").astype(str).isin(french_hashes)
    )

    source_priority = {
        INDEPENDENT_TEST_SOURCE: 0,
        "mauriai_read_speech_v1": 1,
        "mamadou_parler_tts": 2,
        "mamadou_speech_dataset": 3,
        "casablanca_mauritania": 4,
    }
    quality_priority = {"PASS": 0, "REVIEW": 1, "FAIL": 2}
    split_priority = {"test": 0, "validation": 1, "train": 2, "audios_dataset": 3}
    selected["_source_priority"] = selected["dataset_source"].map(
        source_priority
    ).fillna(len(source_priority))
    selected["_quality_priority"] = selected["quality_status"].map(
        quality_priority
    ).fillna(len(quality_priority))
    selected["_split_priority"] = selected["split"].map(
        split_priority
    ).fillna(len(split_priority))
    selected = selected.sort_values(
        ["_source_priority", "_split_priority", "_quality_priority", "sample_uid"],
        kind="stable",
    )

    known_hash = selected["audio_sha256"].fillna("").astype(str).str.strip().ne("")
    hashed = selected.loc[known_hash].drop_duplicates("audio_sha256", keep="first")
    unhashed = selected.loc[~known_hash]
    training = pd.concat([hashed, unhashed], ignore_index=True)

    training["source_split"] = training["split"].fillna("").astype(str)
    training["split"] = training.apply(_prepared_split, axis=1)
    training["text"] = training["text"].fillna("").astype(str)
    training["speaker_id"] = training["speaker_id"].fillna("unknown").astype(str)
    training["language_validation_status"] = training.apply(
        _language_validation_status, axis=1
    )
    training["transcript_audio_status"] = training["transcript_status"].map(
        _transcript_audio_status
    )
    training["training_candidate_pool"] = training["split"].isin(
        {"train_candidate", "unassigned"}
    )

    training["source_duration_seconds"] = training["audio_duration_seconds"]
    training = training.drop(
        columns=["duration_seconds", "sample_rate", "channels", "audio_format"],
        errors="ignore",
    )
    audio_headers = _read_audio_headers(training["audio_path"])
    header_frame = pd.DataFrame(audio_headers)
    training = training.merge(header_frame, on="audio_path", how="left")
    training["data_readiness_status"] = training.apply(
        _data_readiness_status, axis=1
    )
    training["license_or_permission_status"] = (
        training["permission_status"].fillna("UNKNOWN").astype(str)
        + "; "
        + training["license"].fillna("LICENSE_UNSPECIFIED").astype(str)
    )

    columns = [
        "audio_path",
        "original_audio_path",
        "text",
        "normalized_text",
        "dataset_source",
        "speaker_id",
        "duration_seconds",
        "source_duration_seconds",
        "sample_rate",
        "channels",
        "audio_format",
        "source_split",
        "split",
        "license_or_permission_status",
        "license",
        "permission_status",
        "quality_status",
        "quality_reason",
        "transcript_status",
        "transcript_audio_status",
        "language_validation_status",
        "data_readiness_status",
        "training_candidate_pool",
        "audio_sha256",
        "source_record_count_for_audio",
        "excluded_translation_audio_overlap",
        "duplicate_status",
        "transcript_review",
        "flag_no_arabic",
        "flag_low_arabic_ratio",
        "sample_uid",
        "original_id",
        "source_repo",
        "source_url",
        "audio_validation_error",
    ]
    return training[[column for column in columns if column in training.columns]]


def _truthy(value: object) -> bool:
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


def _prepared_split(row: pd.Series) -> str:
    if row["dataset_source"] == INDEPENDENT_TEST_SOURCE:
        return "independent_test"
    source_split = str(row.get("split", "")).strip().lower()
    if source_split == "test":
        return "source_test"
    if source_split in {"validation", "valid", "dev"}:
        return "source_validation"
    if source_split == "train":
        return "train_candidate"
    return "unassigned"


def _language_validation_status(row: pd.Series) -> str:
    if not str(row.get("text", "")).strip():
        return "MISSING_TRANSCRIPT"
    if _truthy(row.get("flag_no_arabic")):
        return "ARABIC_SCRIPT_NOT_DETECTED_REVIEW"
    if _truthy(row.get("flag_low_arabic_ratio")):
        return "LOW_ARABIC_SCRIPT_RATIO_REVIEW"
    return "ARABIC_SCRIPT_PRESENT_DIALECT_REQUIRES_HUMAN_REVIEW"


def _transcript_audio_status(value: object) -> str:
    status = "" if pd.isna(value) else str(value).strip()
    if status.startswith("unverified"):
        return "SOURCE_PAIRING_UNVERIFIED"
    if status == "platform_accepted_read_prompt":
        return "PLATFORM_ACCEPTED_NOT_INDEPENDENTLY_WORD_AUDITED"
    if status == "human_transcribed_asr":
        return "HUMAN_ASR_TRANSCRIPT"
    if status == "human_reviewed_asr_reference":
        return "HUMAN_REVIEWED_ASR_REFERENCE"
    return status.upper() or "TRANSCRIPT_STATUS_MISSING"


def _data_readiness_status(row: pd.Series) -> str:
    split = row["split"]
    if split == "independent_test":
        return "INDEPENDENT_TEST"
    if split == "source_test":
        return "SOURCE_TEST"
    if split == "source_validation":
        return "SOURCE_VALIDATION"
    if not str(row.get("audio_path", "")).strip():
        return "AUDIO_PATH_MISSING"
    if str(row.get("audio_validation_error", "")).strip():
        return "AUDIO_FILE_INVALID"
    if not str(row.get("text", "")).strip():
        return "TRANSCRIPT_MISSING"
    quality = str(row.get("quality_status", ""))
    if quality == "FAIL":
        return "AUDIO_QUALITY_FAIL"
    if quality == "REVIEW":
        return "AUDIO_QUALITY_REVIEW"
    if row["language_validation_status"] != (
        "ARABIC_SCRIPT_PRESENT_DIALECT_REQUIRES_HUMAN_REVIEW"
    ):
        return "TRANSCRIPT_LANGUAGE_REVIEW"
    if _truthy(row.get("transcript_review")):
        return "TRANSCRIPT_CONTENT_REVIEW"
    if row["transcript_audio_status"] == "SOURCE_PAIRING_UNVERIFIED":
        return "TRANSCRIPT_PAIRING_REVIEW"
    return "READY_CANDIDATE"


def _read_audio_headers(audio_paths: pd.Series) -> list[dict[str, object]]:
    headers: list[dict[str, object]] = []
    for audio_path in audio_paths.fillna("").astype(str).drop_duplicates():
        metadata: dict[str, object] = {
            "audio_path": audio_path,
            "duration_seconds": pd.NA,
            "sample_rate": pd.NA,
            "channels": pd.NA,
            "audio_format": pd.NA,
            "audio_validation_error": "",
        }
        path = resolve_project_path(audio_path) if audio_path else None
        if path is None or not path.is_file():
            metadata["audio_validation_error"] = "audio_file_missing"
        else:
            try:
                info = sf.info(path)
                metadata.update(
                    duration_seconds=float(info.duration),
                    sample_rate=int(info.samplerate),
                    channels=int(info.channels),
                    audio_format=info.format.lower(),
                )
            except (OSError, RuntimeError, ValueError) as exc:
                metadata["audio_validation_error"] = (
                    f"{type(exc).__name__}: {exc}"
                )
        headers.append(metadata)
    return headers
