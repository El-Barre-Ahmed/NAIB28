from pathlib import Path

import pandas as pd

from naib.data.validation import validate_manifest


ROOT = Path(__file__).resolve().parents[1]


def test_ready_manifest_paths_exist():
    corpus = pd.read_csv(ROOT / "data/manifests/unified_corpus.csv")
    frame = corpus[corpus["include_in_tts_ready"].fillna(False).astype(bool)]
    errors = validate_manifest(frame, require_16khz_mono=True)
    assert not errors, errors


def test_training_manifest_has_no_empty_text():
    frame = pd.read_csv(ROOT / "data/processed/training_manifest.csv")
    errors = validate_manifest(frame, verify_audio_metadata=True)
    text_errors = [error for error in errors if "transcripts" in error]
    assert not text_errors


def test_audio_metadata_must_match_manifest():
    frame = pd.read_csv(ROOT / "data/processed/training_manifest.csv").head(1).copy()
    frame.loc[:, "sample_rate"] = 8000
    errors = validate_manifest(frame, verify_audio_metadata=True)
    assert any("metadata does not match" in error for error in errors)
