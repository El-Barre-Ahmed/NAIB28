"""Validate the unified inventory and model-independent dataset manifest."""
from __future__ import annotations

import json

import pandas as pd

from naib.data.manifests import (
    EXCLUDED_TRAINING_SOURCE,
    INDEPENDENT_TEST_SOURCE,
    ROOT,
    TRAINING_MANIFEST_PATH,
)
from naib.data.validation import validate_manifest

MANIFEST_DIR = ROOT / "data" / "manifests"
PROCESSED = ROOT / "data" / "processed"
EXPECTED_TRAINING_SOURCES = {
    "mauriai_read_speech_v1",
    INDEPENDENT_TEST_SOURCE,
    "casablanca_mauritania",
    "mamadou_parler_tts",
    "mamadou_speech_dataset",
}


def main() -> None:
    errors: list[str] = []
    corpus = pd.read_csv(MANIFEST_DIR / "unified_corpus.csv")
    duplicates = pd.read_csv(MANIFEST_DIR / "duplicates.csv")
    sources = pd.read_csv(MANIFEST_DIR / "all_sources.csv")
    training = pd.read_csv(TRAINING_MANIFEST_PATH)

    corpus_sources = set(corpus["dataset_source"].dropna().astype(str))
    training_sources = set(training["dataset_source"].dropna().astype(str))
    if EXCLUDED_TRAINING_SOURCE in training_sources:
        errors.append("French-translation records are present in the training manifest")
    if training_sources != EXPECTED_TRAINING_SOURCES:
        errors.append(
            "Training manifest source set differs from approved downloaded sources: "
            f"{sorted(training_sources)}"
        )
    if len(training) != training["audio_sha256"].nunique(dropna=True):
        errors.append("Training manifest has repeated audio SHA-256 values")
    if training["audio_sha256"].isna().any():
        errors.append("Training manifest contains records without audio SHA-256")
    if training["text"].fillna("").astype(str).str.strip().eq("").any():
        errors.append("Training manifest contains empty transcripts")
    if training["audio_path"].fillna("").astype(str).str.strip().eq("").any():
        errors.append("Training manifest contains empty audio paths")
    if training["source_record_count_for_audio"].isna().any():
        errors.append("Training manifest is missing duplicate-count evidence")
    if training["training_candidate_pool"].isna().any():
        errors.append("Training manifest is missing candidate-pool roles")

    independent_test = training[
        training["dataset_source"].eq(INDEPENDENT_TEST_SOURCE)
    ]
    if len(independent_test) != 408 or not independent_test["split"].eq(
        "independent_test"
    ).all():
        errors.append("MauriAI independent test records are not kept separate")
    if not training["dataset_source"].isin(
        {"mamadou_parler_tts", "mamadou_speech_dataset"}
    ).any():
        errors.append("Approved Mamadou TTS sources are absent")
    if not training["excluded_translation_audio_overlap"].fillna(False).any():
        errors.append("Parler/translation overlap evidence is missing")

    missing_original = [
        path
        for path in corpus["original_audio_path"].dropna().astype(str).unique()
        if path and not (ROOT / path).is_file()
    ]
    if missing_original:
        errors.append(f"{len(missing_original)} original audio paths are missing")

    errors.extend(
        f"training_manifest.csv: {error}"
        for error in validate_manifest(
            training,
            require_transcript=True,
            verify_audio_metadata=True,
        )
    )
    if duplicates.empty:
        errors.append("Duplicate audit evidence is empty")
    if not corpus_sources.issuperset(
        EXPECTED_TRAINING_SOURCES | {EXCLUDED_TRAINING_SOURCE}
    ):
        errors.append("Unified corpus is missing one or more requested source collections")
    if int((sources["download_status"] == "DOWNLOADED").sum()) != 6:
        errors.append("Source registry downloaded-source count is not six")

    french_records = corpus[
        corpus["dataset_source"].eq(EXCLUDED_TRAINING_SOURCE)
    ]
    source_unique = training.groupby("dataset_source", dropna=False).agg(
        unique_audio_records=("audio_sha256", "nunique"),
        original_hours=("source_duration_seconds", lambda values: values.sum() / 3600),
        audio_path_hours=("duration_seconds", lambda values: values.sum() / 3600),
        known_speaker_ids=(
            "speaker_id",
            lambda values: values[
                values.fillna("unknown").astype(str).ne("unknown")
            ].nunique(),
        ),
    )
    candidate_ready = training[
        training["data_readiness_status"].eq("READY_CANDIDATE")
    ]
    pairing_review = training[
        training["data_readiness_status"].eq("TRANSCRIPT_PAIRING_REVIEW")
    ]
    training_pool = training[training["training_candidate_pool"].fillna(False)]
    french_hashes = set(french_records["audio_sha256"].dropna().astype(str))
    approved_raw = corpus[
        corpus["dataset_source"].ne(EXCLUDED_TRAINING_SOURCE)
    ]

    result = {
        "status": "PASS" if not errors else "FAIL",
        "unified_inventory_records": int(len(corpus)),
        "unified_inventory_unique_audio": int(corpus["audio_sha256"].nunique()),
        "training_manifest_unique_audio_records": int(len(training)),
        "training_candidate_pool_records": int(len(training_pool)),
        "source_test_records": int(training["split"].eq("source_test").sum()),
        "source_validation_records": int(
            training["split"].eq("source_validation").sum()
        ),
        "independent_test_records": int(len(independent_test)),
        "ready_candidate_records": int(len(candidate_ready)),
        "ready_candidate_audio_path_hours": round(
            float(candidate_ready["duration_seconds"].sum()) / 3600, 4
        ),
        "transcript_pairing_review_records": int(len(pairing_review)),
        "transcript_pairing_review_source_hours": round(
            float(pairing_review["source_duration_seconds"].sum()) / 3600, 4
        ),
        "unique_approved_source_original_hours": round(
            float(training["source_duration_seconds"].sum()) / 3600, 4
        ),
        "prepared_audio_path_hours": round(
            float(training["duration_seconds"].sum()) / 3600, 4
        ),
        "known_speakers": int(
            training.loc[
                training["speaker_id"].fillna("unknown").astype(str).ne("unknown"),
                "speaker_id",
            ].nunique()
        ),
        "unknown_speaker_records": int(
            training["speaker_id"].fillna("unknown").astype(str).eq("unknown").sum()
        ),
        "missing_audio_paths": len(missing_original),
        "missing_transcripts": int(
            training["text"].fillna("").astype(str).str.strip().eq("").sum()
        ),
        "exact_duplicate_records_removed_from_unique_manifest": int(
            len(approved_raw) - len(training)
        ),
        "excluded_french_translation_records": int(len(french_records)),
        "excluded_french_translation_unique_audio": int(len(french_hashes)),
        "parler_audio_hashes_overlapping_excluded_translation": int(
            training["excluded_translation_audio_overlap"].fillna(False).sum()
        ),
        "language_script_status_counts": {
            str(name): int(count)
            for name, count in training["language_validation_status"]
            .value_counts(dropna=False)
            .items()
        },
        "source_distribution": {
            str(source): {
                "unique_audio_records": int(row["unique_audio_records"]),
                "original_hours": round(float(row["original_hours"]), 4),
                "audio_path_hours": round(float(row["audio_path_hours"]), 4),
                "known_speakers": int(row["known_speaker_ids"]),
            }
            for source, row in source_unique.iterrows()
        },
        "errors": errors,
    }

    output = PROCESSED / "metadata" / "final_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
