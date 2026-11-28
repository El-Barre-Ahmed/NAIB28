# NAIB Project Log

## 2026-11-28 — Corpus completion audit

- Preserved original datasets and audio files under `data/raw/`.
- Reconciled final manifests against decoded audio durations and SHA-256 values.
- TTS-ready: 853 rows, 3.9586 hours.
- Conditional: 1085 rows, 0.7320 hours.
- Recorded A1 discrepancy: 861 candidates to 853 final due to 5 quality-review and 3 transcript-review exclusions.
- Recorded A2 discrepancy: 1241 candidates to 1085 final due to 120 under-one-second clips and 36 additional quality-review clips at least one second.
- Generated source/license manifests, suspicious-audio review list, reports, notebooks, and final validation.
- No model training, weights, or publication performed.

## Remaining risks

- Mamadou Aw transcript provenance and redistribution/publication rights remain unresolved.
- MauriAI read prompts are platform accepted but not independently word-audited.
- Casablanca and MauriAI test media rights require further permission review.
- Final TTS-ready speaker count is 4; speaker balance remains limited.

## 2026-11-28 — Manifest and repository cleanup

- Kept `data/manifests/unified_corpus.csv` as the single master sample inventory; removed the redundant generated `all_collected.csv` copy.
- Archived four superseded notebooks and the old README/notebook finalizer under `notebooks/archive/` and `scripts/archive/`; retained their contents.
- Verified the training candidate manifest has 1,938 rows and 1,938 unique SHA-256 values. The Mamadou Parler and French-translation releases overlap in audio; duplicate content is not trained twice.
- Reworked deterministic speaker-group allocation to retain speaker isolation while balancing the dominant identified speaker into training.
- Final split: train 1,724 rows / 4.1301 h; validation 127 / 0.3541 h; test 87 / 0.2063 h.
- Validation: 9 tests passed; training data preparation notebook executed; final corpus consistency validation passed.
- No original audio, transcripts, or downloaded datasets were deleted or overwritten.

## 2026-11-28 — Strict training-data cleanup

- Renamed the single canonical sample inventory to `data/manifests/corpus.csv` and generated `data/manifests/train.csv`.
- Replaced the prior 1,938-row candidate with 853 A1 records / 3.9586 hours. All A2 records remain in the corpus but are excluded until transcript/audio correspondence is verified.
- Archived superseded category-view manifests, the old candidate manifest and splits, duplicate split-validation entry point, unused configs, four redundant active notebooks, and earlier reports. Raw audio and source metadata were not moved or modified.
- Consolidated active EDA into corpus/text/readiness and audio-analysis notebooks.
- Recommended XTTS-v2 as a technical candidate based on official Arabic support and GPT-encoder fine-tuning documentation; model selection remains blocked on license review and GPU smoke testing. No checkpoint was downloaded or training run.
- New split: train 747 / 3.4715 h, validation 73 / 0.3150 h, test 33 / 0.1720 h; identified speakers remain isolated.
- Validation: 9 tests passed; both active notebooks executed; manifest consistency and Streamlit smoke checks passed.

## 2026-11-28 — Python package layout

- Moved executable code under the installable `src/naib` package: reusable pipeline helpers under `naib.pipeline`, commands under `naib.cli`, and domain modules under `data`, `evaluation`, and official-text input.
- Registered 12 console commands in `pyproject.toml`; removed loose Python entry points from the `src/` root.
- Kept manifest validation in `naib.data.validation` and made it compare manifest sample rate, channel count, format, and duration with audio headers.
- Added standard exclusions for raw/derived audio, generated outputs, and Python build artifacts.
- Validation: editable installation succeeded, all 12 command targets imported, 10 tests passed, both notebooks executed, and the CLI corpus validator passed.
- Removed unimplemented model-loader, synthesizer, trainer, and evaluation placeholders. Data preparation and audio inspection remain available; synthesis is unavailable until a real model implementation is selected and tested.
