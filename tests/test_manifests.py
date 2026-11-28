from pathlib import Path

import pandas as pd

from naib.data.manifests import build_training_manifest
from naib.data.validation import validate_manifest


ROOT = Path(__file__).resolve().parents[1]


def test_training_manifest_has_required_columns():
    frame = pd.read_csv(ROOT / "data/processed/training_manifest.csv")
    required = {
        "audio_path", "text", "speaker_id", "dataset_source", "duration_seconds",
        "sample_rate", "channels", "audio_format", "audio_sha256", "license",
        "permission_status", "quality_status", "transcript_status", "source_split",
        "split", "data_readiness_status", "transcript_audio_status",
    }
    assert required.issubset(frame.columns)


def test_training_manifest_includes_all_approved_sources_but_not_french_translation():
    frame = pd.read_csv(ROOT / "data/processed/training_manifest.csv")
    assert set(frame["dataset_source"]) == {
        "mauriai_read_speech_v1",
        "mauriai_speech_test_v1",
        "casablanca_mauritania",
        "mamadou_parler_tts",
        "mamadou_speech_dataset",
    }
    assert frame["dataset_source"].ne("mamadou_french_translation").all()
    assert frame["dataset_source"].eq("mamadou_parler_tts").any()
    assert frame["dataset_source"].eq("mamadou_speech_dataset").any()


def test_training_manifest_is_exactly_unique():
    frame = pd.read_csv(ROOT / "data/processed/training_manifest.csv")
    assert frame["audio_sha256"].isna().sum() == 0
    assert frame["audio_sha256"].duplicated().sum() == 0


def test_independent_mauriai_test_is_preserved_separately():
    frame = pd.read_csv(ROOT / "data/processed/training_manifest.csv")
    test = frame[frame["dataset_source"].eq("mauriai_speech_test_v1")]
    assert len(test) == 408
    assert test["split"].eq("independent_test").all()


def test_unverified_mamadou_pairs_are_retained_and_marked():
    frame = pd.read_csv(ROOT / "data/processed/training_manifest.csv")
    mamadou = frame[
        frame["dataset_source"].isin(
            {"mamadou_parler_tts", "mamadou_speech_dataset"}
        )
    ]
    assert len(mamadou) == 1242
    assert mamadou["transcript_audio_status"].eq(
        "SOURCE_PAIRING_UNVERIFIED"
    ).all()


def test_manifest_builder_matches_saved_training_manifest():
    built = build_training_manifest()
    saved = pd.read_csv(ROOT / "data/processed/training_manifest.csv")
    assert built["audio_sha256"].tolist() == saved["audio_sha256"].tolist()
    assert built["text"].tolist() == saved["text"].tolist()
