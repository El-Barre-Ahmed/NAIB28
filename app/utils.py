from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]


def load_csv(relative_path: str) -> pd.DataFrame:
    path = ROOT / relative_path
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def corpus_statistics() -> dict:
    corpus = load_csv("data/manifests/unified_corpus.csv")
    training = load_csv("data/processed/training_manifest.csv")
    if corpus.empty:
        return {}
    ready = training[training["data_readiness_status"].eq("READY_CANDIDATE")]
    return {
        "discovered_sources": len(load_csv("data/manifests/all_sources.csv")),
        "downloaded_rows": len(corpus),
        "unique_audio": int(corpus["audio_sha256"].nunique()),
        "ready_rows": len(ready),
        "ready_hours": round(float(ready["duration_seconds"].sum()) / 3600, 4),
        "manifest_rows": len(training),
        "candidate_pool_rows": int(
            training["training_candidate_pool"].fillna(False).sum()
        ),
        "independent_test_rows": int(training["split"].eq("independent_test").sum()),
    }
