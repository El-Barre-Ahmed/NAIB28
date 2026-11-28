"""Generate review artifacts, professional reports, notebooks, and project documentation.

This script uses only existing manifests and processed metadata. It does not modify
original or processed audio and does not invent results.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from common import ROOT, MANIFESTS, PROCESSED, REVIEW, REPORTS


def md_table(df: pd.DataFrame, float_format: str = "{:.4f}") -> str:
    df = df.copy()
    for c in df.select_dtypes(include="float").columns:
        df[c] = df[c].map(lambda v: float_format.format(v) if pd.notna(v) else "")
    headers = [str(c) for c in df.columns]
    rows = [[str(v) if pd.notna(v) else "" for v in row] for row in df.itertuples(index=False, name=None)]
    widths = [len(h) for h in headers]
    for row in rows:
        widths = [max(w, len(v)) for w, v in zip(widths, row)]
    def fmt_row(row: list[str]) -> str:
        return "| " + " | ".join(v.ljust(width) for v, width in zip(row, widths)) + " |"
    header = fmt_row(headers)
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = "\n".join(fmt_row(row) for row in rows)
    return "\n".join([header, separator, body])


def make_suspicious_review() -> pd.DataFrame:
    unified = pd.read_csv(MANIFESTS / "unified_corpus.csv")
    suspicious = unified[
        unified["quality_status"].isin(["REVIEW", "FAIL"])
    ].copy()
    suspicious["review_type"] = suspicious["quality_status"].map({
        "REVIEW": "audio_quality_review",
        "FAIL": "audio_quality_fail",
    })
    suspicious["review_reason"] = suspicious["quality_reason"].fillna("")
    suspicious["original_audio_exists"] = suspicious["original_audio_path"].map(
        lambda p: (ROOT / str(p)).exists()
    )
    cols = [
        "sample_uid", "dataset_source", "original_id", "audio_path",
        "original_audio_path", "audio_sha256", "audio_duration_seconds",
        "audio_sample_rate", "quality_status", "quality_reason", "review_type",
        "review_reason", "original_audio_exists",
    ]
    suspicious = suspicious[[c for c in cols if c in suspicious.columns]]
    out = REVIEW / "suspicious_audio" / "review_list.csv"
    suspicious.to_csv(out, index=False)
    print(f"[ok] wrote {out} rows={len(suspicious)}")
    return suspicious


def write_reports() -> None:
    unified = pd.read_csv(MANIFESTS / "unified_corpus.csv")
    ready = pd.read_csv(MANIFESTS / "tts_ready.csv")
    cond = pd.read_csv(MANIFESTS / "tts_conditional.csv")
    sources = pd.read_csv(MANIFESTS / "all_sources.csv")
    audio_summary = pd.read_csv(PROCESSED / "metadata" / "audio_summary_by_source.csv")
    transcript_summary = pd.read_csv(PROCESSED / "metadata" / "transcript_summary_by_source.csv")
    corpus = json.loads((PROCESSED / "metadata" / "corpus_summary.json").read_text())
    aud = json.loads((PROCESSED / "metadata" / "audio_quality_summary.json").read_text())
    trx = json.loads((PROCESSED / "metadata" / "transcript_summary.json").read_text())
    review = pd.read_csv(REVIEW / "transcript_review" / "flagged.csv")

    source_counts = sources.groupby("category").size().rename("sources").reset_index()
    downloaded_sources = int((sources["download_status"] == "DOWNLOADED").sum())
    category = unified.groupby("corpus_category").agg(
        rows=("sample_uid", "size"),
        hours=("duration_seconds", lambda s: s.sum() / 3600),
    ).reset_index()
    speaker_ready = ready["speaker_id"].fillna("unknown").value_counts().rename_axis("speaker_id").reset_index(name="rows")
    speaker_cond = cond["speaker_id"].fillna("unknown").value_counts().rename_axis("speaker_id").reset_index(name="rows")

    excluded = unified[
        ~unified["include_in_tts_ready"].fillna(False).astype(bool)
        & ~unified["include_in_tts_conditional"].fillna(False).astype(bool)
    ]

    (REPORTS / "dataset_inventory.md").write_text(
        "# Dataset Inventory\n\n"
        "## Methodology\n\n"
        "Sources were collected in `data/manifests/all_sources.csv` from repository cards, "
        "papers, and direct local inventory. Downloaded data came only from existing files under "
        "`data/raw/`; no sources were re-downloaded for this report. Verified durations are decoded "
        "from local audio files.\n\n"
        "## Discovered sources\n\n"
        f"- Total discovered sources/resources: **{len(sources)}**\n"
        f"- Downloaded sources: **{downloaded_sources}**\n"
        f"- Downloaded audio-text rows: **{len(unified)}**\n"
        f"- Downloaded hours including duplicates: **{corpus['downloaded_hours_including_duplicates']:.4f}**\n"
        f"- Unique SHA-256 audio rows: **{corpus['unique_audio_rows_by_sha256']}**\n"
        f"- Unique SHA-256 audio hours: **{corpus['unique_audio_hours_by_sha256']:.4f}**\n\n"
        "### Sources by category\n\n"
        + md_table(source_counts)
        + "\n\n### Downloaded corpus category counts\n\n"
        + md_table(category)
        + "\n\n## Limitations and risks\n\n"
        "- Source discovery is a point-in-time evidence audit; private or removed repositories remain unresolved.\n"
        "- Claimed hours are not used when they differ from locally decoded audio durations.\n"
        "- Duplicate and source counts do not establish legal permission.\n"
        "- Several Mamadou Aw rows have no speaker identifiers.\n",
        encoding="utf-8",
    )

    license_audit = pd.read_csv(MANIFESTS / "license_audit.csv")
    (REPORTS / "license_audit.md").write_text(
        "# License and Permission Audit\n\n"
        "## Methodology\n\n"
        "The audit is based on repository/card statements and the project evidence recorded in "
        "`data/manifests/license_audit.csv`. It does not assume a license where none is explicit. "
        "Permission decisions distinguish project training authorization, redistribution, and model publication.\n\n"
        "## Permission categories\n\n"
        + md_table(license_audit[[
            "dataset_name", "license", "permission_status", "training_allowed",
            "redistribution_allowed", "model_publication_allowed", "category",
        ]])
        + "\n\n## Actual corpus status\n\n"
        "- A1 MauriAI read speech is **non-commercial TTS-ready candidate** data under CC-BY-NC-4.0.\n"
        "- A2 Mamadou Aw data is **conditional**: supervisor authorization permits project training use, "
        "but redistribution and model-publication rights are not established.\n"
        "- B Casablanca data remains excluded; CC-BY-NC-ND-4.0 and unclear underlying YouTube rights require permission.\n"
        "- C MauriAI test data remains ASR-only because underlying media rights are unclear.\n"
        "- D data is duplicate, rejected, text-only, unavailable, or unrelated.\n\n"
        "## Risks and limitations\n\n"
        "- This report is a technical evidence summary, not legal advice.\n"
        "- Attribution is required for CC-BY-NC sources.\n"
        "- Commercial use is not authorized for the A1 or B/C sources covered here.\n"
        "- No explicit Mamadou Aw redistribution licence was found.\n",
        encoding="utf-8",
    )

    (REPORTS / "audio_quality_report.md").write_text(
        "# Audio Quality Report\n\n"
        "## Methodology\n\n"
        "Local files were decoded with `soundfile`. Measurements include sample rate, channels, duration, "
        "20 ms-frame RMS, peak dBFS, clipping fraction, silence fraction, and speech-frame fraction. "
        "Quality labels come from `src/inspect_audio.py` and processed-copy checks in `src/prepare_corpus.py`; "
        "the corpus pipeline preserves every original file.\n\n"
        "## Measured results\n\n"
        f"- Clips decoded: **{aud['clips_decoded']} / {aud['clips_total']}**\n"
        f"- Decoded hours: **{aud['hours_decoded']:.4f}**\n"
        f"- Quality counts: PASS={aud['quality_counts'].get('PASS', 0)}, "
        f"REVIEW={aud['quality_counts'].get('REVIEW', 0)}, "
        f"FAIL={aud['quality_counts'].get('FAIL', 0)}\n"
        f"- Within-source fingerprint candidates: **{aud['within_source_fingerprint_candidates']}**\n\n"
        "### By source\n\n"
        + md_table(audio_summary)
        + "\n\n## Suspicious clips\n\n"
        f"{len(make_suspicious_review())} clips are listed in "
        "`data/review/suspicious_audio/review_list.csv` for QUALITY REVIEW or FAIL reasons.\n\n"
        "## Limitations and risks\n\n"
        "- RMS/silence thresholds are conservative screening measures, not perceptual MOS scores.\n"
        "- Fingerprints are probabilistic and not used as proof of duplicate identity.\n"
        "- Casablanca is mostly stereo and 48 kHz before processing, while final TTS copies use 16 kHz mono.\n"
        "- Processed copies were not added to the TTS-ready set merely because they normalized successfully.",
        encoding="utf-8",
    )

    (REPORTS / "transcript_quality_report.md").write_text(
        "# Transcript Quality Report\n\n"
        "## Methodology\n\n"
        "Transcript checks preserve original text and use normalization only for separate TTS-facing text. "
        "Rules measure script composition, length, word rate, suspicious duplicates, URLs, phone-like numbers, "
        "and exact/near duplicate overlap. Flags are evidence for human review, not automatic corrections.\n\n"
        "## Measured results\n\n"
        f"- Total rows screened: **{trx['samples']}**\n"
        f"- Transcript-review rows: **{trx['review_required']}**\n"
        f"- Cross-source exact duplicate groups: **{trx['cross_source_exact_duplicate_groups']}**\n"
        f"- Flagged transcript manifest rows: **{len(review)}**\n\n"
        "### By source\n\n"
        + md_table(transcript_summary)
        + "\n\n## Transcript limitations and risks\n\n"
        "- MauriAI read-speech prompts are platform accepted and not independently word-audited.\n"
        "- Mamadou Aw transcript provenance is undocumented; `old_transcription`/`transcription` fields are not established as human-audited text.\n"
        "- The pipeline does not alter transcripts to eliminate suspicious flags.\n"
        "- Script/length/word-rate rules do not prove semantic correctness.\n"
        "- Remaining transcript verification is required before publication or high-stakes use.",
        encoding="utf-8",
    )

    hours_excluded = excluded["audio_duration_seconds"].sum() / 3600
    (REPORTS / "corpus_readiness.md").write_text(
        "# Corpus Readiness\n\n"
        "## Methodology\n\n"
        "Readiness is derived from `data/manifests/unified_corpus.csv`, `tts_ready.csv`, "
        "`tts_conditional.csv`, the processed audio inventory, duplicate records, and source licences. "
        "A1 and A2 inclusion rules require PASS audio quality; A1 additionally excludes transcript-review "
        "flags. TTS-ready excludes conditional and restricted sources.\n\n"
        "## Final composition\n\n"
        f"- Downloaded rows: **{corpus['downloaded_rows']}**\n"
        f"- Downloaded hours including duplicates: **{corpus['downloaded_hours_including_duplicates']:.4f}**\n"
        f"- Unique audio rows by SHA-256: **{corpus['unique_audio_rows_by_sha256']}**\n"
        f"- Final TTS-ready rows/hours: **{len(ready)} / {corpus['tts_ready_hours']:.4f}**\n"
        f"- Final conditional rows/hours: **{len(cond)} / {corpus['tts_conditional_hours']:.4f}**\n"
        f"- Excluded or not training-ready rows: **{len(excluded)}**\n"
        f"- Excluded/non-ready duration: **{hours_excluded:.4f} hours**\n"
        f"- TTS-ready speakers: **{corpus['tts_ready_speakers']}**\n"
        f"- Conditional speakers: **{corpus['tts_conditional_speakers']}**\n"
        f"- Review queue: **{corpus['review_queue_rows']}**\n"
        f"- Transcript-review flags: **{corpus['transcript_review_rows']}**\n\n"
        "### A1 discrepancy explanation\n\n"
        f"- A1 candidates: **861**\n"
        "- Final TTS-ready: **853**\n"
        "- Excluded: 5 quality REVIEW clips and 3 transcript-review clips; no A1 exact-audio duplicate exclusions.\n\n"
        "### A2 discrepancy explanation\n\n"
        f"- A2 candidates: **1241**\n"
        "- Final conditional: **1085**\n"
        "- Excluded: 120 clips shorter than 1 second and 36 additional clips at least 1 second with REVIEW quality.\n\n"
        "### TTS-ready speakers\n\n"
        + md_table(speaker_ready)
        + "\n\n### Conditional speakers\n\n"
        + md_table(speaker_cond)
        + "\n\n### Readiness decision\n\n"
        "- **Technical readiness:** READY FOR MODEL SELECTION, subject to source-specific gates.\n"
        "- **Research readiness:** Conditional A2 may be used for project training under supervisor authorization; "
        "A1 is the stronger non-commercial research candidate.\n"
        "- **Legal/publication readiness:** NOT unrestricted. Redistribution and model publication require resolution "
        "of A2 rights and A1 commercial attribution restrictions.\n"
        "- No model was trained or published.",
        encoding="utf-8",
    )


def notebook(cells: list[tuple[str, str]], title: str) -> dict:
    out = {
        "cells": [],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out["cells"].append({
        "cell_type": "markdown", "metadata": {}, "source": [f"# {title}\n"]
    })
    for kind, source in cells:
        out["cells"].append({
            "cell_type": kind,
            "metadata": {},
            "source": source.splitlines(True),
            **({"execution_count": None, "outputs": []} if kind == "code" else {}),
        })
    return out


def write_notebooks() -> None:
    common = "from pathlib import Path\nimport pandas as pd\nROOT = Path.cwd()\nif ROOT.name == 'notebooks':\n    ROOT = ROOT.parent\n"
    notebooks = {
        "01_dataset_inventory.ipynb": notebook([
            ("code", common),
            ("code", "sources = pd.read_csv(ROOT/'data/manifests/all_sources.csv')\nprint('Sources:', len(sources))\nsources.groupby('category').size()"),
            ("code", "corpus = pd.read_csv(ROOT/'data/manifests/unified_corpus.csv')\nprint(corpus.groupby('corpus_category').agg(rows=('sample_uid','size'), hours=('duration_seconds',lambda s:s.sum()/3600)))"),
            ("code", "ready = pd.read_csv(ROOT/'data/manifests/tts_ready.csv')\ncond = pd.read_csv(ROOT/'data/manifests/tts_conditional.csv')\nprint('Ready speakers:', ready.speaker_id.fillna('unknown').value_counts().to_dict())\nprint('Conditional speakers:', cond.speaker_id.fillna('unknown').value_counts().to_dict())"),
        ], "Dataset Inventory"),
        "02_audio_quality_analysis.ipynb": notebook([
            ("code", common),
            ("code", "inventory = pd.read_csv(ROOT/'data/processed/metadata/audio_inventory.csv')\nprint(inventory[['duration_seconds','sample_rate','channels','peak_dbfs','rms_dbfs','silence_fraction','clipping_fraction']].describe())"),
            ("code", "print(inventory['quality_status'].value_counts())\nprint(inventory.groupby('dataset_source')['quality_status'].value_counts().unstack(fill_value=0))"),
            ("code", "inventory[['duration_seconds','peak_dbfs','rms_dbfs','silence_fraction','speech_frame_fraction','clipping_fraction']].hist(figsize=(12,8))"),
        ], "Audio Quality Analysis"),
        "03_transcript_validation.ipynb": notebook([
            ("code", common),
            ("code", "tx = pd.read_csv(ROOT/'data/processed/metadata/transcript_validation.csv')\nprint(tx[['char_count','word_count','arabic_ratio','words_per_second']].describe())"),
            ("code", "print(tx['transcript_review'].value_counts())\nprint(tx.groupby('dataset_source')['transcript_review'].sum().sort_values(ascending=False))"),
            ("code", "flagged = pd.read_csv(ROOT/'data/review/transcript_review/flagged.csv')\nflagged[['sample_uid','dataset_source','text_original','n_flags']].head(20)"),
        ], "Transcript Validation"),
        "04_corpus_analysis.ipynb": notebook([
            ("code", common),
            ("code", "import json\nready = pd.read_csv(ROOT/'data/manifests/tts_ready.csv')\ncond = pd.read_csv(ROOT/'data/manifests/tts_conditional.csv')\nsummary = json.loads((ROOT/'data/processed/metadata/corpus_summary.json').read_text())\nprint({k:v for k,v in summary.items() if k.startswith('tts_') or k in ('downloaded_rows','downloaded_hours_including_duplicates','review_queue_rows')})"),
            ("code", "duplicates = pd.read_csv(ROOT/'data/manifests/duplicates.csv')\nprint(duplicates['duplicate_type'].value_counts())\nprint('Ready SHA duplicates:', ready['audio_sha256'].duplicated().sum())"),
            ("code", "print('Ready speakers:', ready.speaker_id.fillna('unknown').value_counts().to_dict())\nprint('Conditional speakers:', cond.speaker_id.fillna('unknown').value_counts().to_dict())"),
        ], "Final Corpus Analysis"),
    }
    for name, content in notebooks.items():
        path = ROOT / "notebooks" / name
        path.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[ok] wrote {path}")


def write_project_docs() -> None:
    corpus = json.loads((PROCESSED / "metadata" / "corpus_summary.json").read_text())
    sources = pd.read_csv(MANIFESTS / "all_sources.csv")

    readme = f"""# NAIB — Hassaniya Arabic TTS Corpus

## Objective

NAIB builds a reproducible Hassaniya Arabic speech-corpus pipeline for future TTS research. The project inventories sources, preserves original media, performs conservative audio/transcript quality checks, separates duplicate/restricted data, and creates traceable TTS-ready and conditional manifests.

No model has been trained or published.

## Current corpus statistics

- Discovered sources/resources: **{len(sources)}**
- Downloaded sources: **6**
- Downloaded audio-text rows: **{corpus['downloaded_rows']}**
- Downloaded hours including duplicates: **{corpus['downloaded_hours_including_duplicates']:.4f}**
- Unique audio rows by SHA-256: **{corpus['unique_audio_rows_by_sha256']}**
- Unique audio hours by SHA-256: **{corpus['unique_audio_hours_by_sha256']:.4f}**
- Final TTS-ready: **{corpus['tts_ready_rows']} clips / {corpus['tts_ready_hours']:.4f} hours**
- Conditional: **{corpus['tts_conditional_rows']} clips / {corpus['tts_conditional_hours']:.4f} hours**
- TTS-ready speakers: **{corpus['tts_ready_speakers']}**
- Conditional speaker records: **{corpus['tts_conditional_speakers']}** (all use `unknown`)
- Transcript-review rows: **{corpus['transcript_review_rows']}**

## Source and data categories

- **A1 — TTS-ready candidate:** MauriAI Hassaniya Read Speech v1. CC-BY-NC-4.0. Platform-accepted read prompts; not independently word-audited.
- **A2 — Conditional:** Mamadou Aw Parler and speech datasets. Project training authorization exists, but no explicit redistribution or model-publication licence is established.
- **B — Rights review:** Casablanca Mauritania and other rights-unresolved sources. Excluded from final TTS-ready data.
- **C — ASR-only:** MauriAI Speech Test and auxiliary evaluation material. Kept separate from TTS training.
- **D — Duplicate/rejected:** duplicate uploads, text-only data, unrelated languages, unavailable/private sources, and other exclusions.

The corpus is **not legally unrestricted**, is **not ready for commercial publication**, and is not a claim that every transcript was manually verified.

## Processing pipeline

Run from the project root with the existing virtual environment:

```bash
.venv/bin/python src/build_samples.py
.venv/bin/python src/inspect_audio.py
.venv/bin/python src/validate_transcripts.py
.venv/bin/python src/detect_duplicates.py
.venv/bin/python src/prepare_corpus.py
.venv/bin/python src/discover_datasets.py
.venv/bin/python src/finalize_deliverables.py
.venv/bin/python src/final_validate.py
```

Pipeline stages preserve original files and write processed copies below `data/processed/`. Do not rerun expensive stages unnecessarily.

## Reproducing analysis

Execute the notebooks with Jupyter from the project root:

```bash
.venv/bin/jupyter nbconvert --execute --to notebook --inplace notebooks/01_dataset_inventory.ipynb
.venv/bin/jupyter nbconvert --execute --to notebook --inplace notebooks/02_audio_quality_analysis.ipynb
.venv/bin/jupyter nbconvert --execute --to notebook --inplace notebooks/03_transcript_validation.ipynb
.venv/bin/jupyter nbconvert --execute --to notebook --inplace notebooks/04_corpus_analysis.ipynb
```

## Directory structure

- `src/` — discovery, extraction, validation, duplicate detection, corpus preparation, reporting
- `data/raw/` — original downloaded datasets, never modified
- `data/processed/` — normalized metadata and 16 kHz mono processed copies
- `data/manifests/` — unified corpus, readiness, duplicate, source, and licence manifests
- `data/review/` — suspicious audio and transcript-review artifacts
- `notebooks/` — reproducible inventory and quality analysis notebooks
- `reports/` — professional Markdown reports
- `logs/` — project audit log

## Licensing and attribution

- A1 MauriAI data: CC-BY-NC-4.0; attribution and non-commercial use only.
- B Casablanca: CC-BY-NC-ND-4.0; no TTS derivatives or model publication without permission.
- Mamadou Aw: no explicit dataset licence established; supervisor project-training authorization only.
- MauriAI test: third-party media rights are unresolved; ASR-only.

See `reports/license_audit.md` and `data/manifests/license_audit.csv` for the evidence trail.

## Discrepancy audit

- A1: 861 candidates -> 853 final rows. Three transcript-review clips and five quality-review clips are excluded.
- A2: 1241 candidates -> 1085 final rows. One hundred twenty clips are under 1 second; thirty-six additional clips at least 1 second have REVIEW quality. The 120 short clips are also quality REVIEW rows, not a separate 156-row count.

## Why no model was trained

The project pauses after corpus engineering and documentation. Model selection and training require separate source gates, speaker-balance review, transcript verification, and legal clearance, especially for conditional and rights-restricted material.
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")

    req = """numpy
pandas
pyarrow
soundfile
tqdm
matplotlib
jupyter
nbformat
nbclient
nbconvert
"""
    (ROOT / "requirements.txt").write_text(req, encoding="utf-8")

    log = f"""# NAIB Project Log

## {date.today().isoformat()} — Corpus completion audit

- Preserved original datasets and audio files under `data/raw/`.
- Reconciled final manifests against decoded audio durations and SHA-256 values.
- TTS-ready: {corpus['tts_ready_rows']} rows, {corpus['tts_ready_hours']:.4f} hours.
- Conditional: {corpus['tts_conditional_rows']} rows, {corpus['tts_conditional_hours']:.4f} hours.
- Recorded A1 discrepancy: 861 candidates to 853 final due to 5 quality-review and 3 transcript-review exclusions.
- Recorded A2 discrepancy: 1241 candidates to 1085 final due to 120 under-one-second clips and 36 additional quality-review clips at least one second.
- Generated source/license manifests, suspicious-audio review list, reports, notebooks, and final validation.
- No model training, weights, or publication performed.

## Remaining risks

- Mamadou Aw transcript provenance and redistribution/publication rights remain unresolved.
- MauriAI read prompts are platform accepted but not independently word-audited.
- Casablanca and MauriAI test media rights require further permission review.
- Final TTS-ready speaker count is 4; speaker balance remains limited.
"""
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "project_log.md").write_text(log, encoding="utf-8")


def main() -> None:
    make_suspicious_review()
    write_reports()
    write_notebooks()
    write_project_docs()
    print("[ok] finalized reports, notebooks, README, requirements, and project log")


if __name__ == "__main__":
    main()
