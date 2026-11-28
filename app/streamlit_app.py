from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.utils import corpus_statistics, load_csv


st.set_page_config(
    page_title="NAIB — Hassaniya AI Voice",
    page_icon="NAIB",
    layout="wide",
)

st.title("NAIB — Hassaniya AI Voice")
st.caption("Corpus engineering platform for future Hassaniya Arabic text-to-speech")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Text-to-Speech", "Dataset Explorer", "Model Information", "About"],
)

stats = corpus_statistics()

if page == "Home":
    st.subheader("Project status")
    st.warning("No trained TTS model is currently available.")
    st.info(
        "NAIB is ready for model selection and future authorized fine-tuning. "
        "Training, checkpoint creation, and speech generation are not complete."
    )
    if stats:
        cols = st.columns(4)
        cols[0].metric("Collected rows", f"{stats['downloaded_rows']:,}")
        cols[1].metric("Unique audio", f"{stats['unique_audio']:,}")
        cols[2].metric("TTS-ready hours", f"{stats['ready_hours']:.4f}")
        cols[3].metric("Ready candidate hours", f"{stats['ready_hours']:.4f}")
        st.write(
            f"Unified model-independent manifest: **{stats['manifest_rows']:,} unique audio records**; "
            f"**{stats['candidate_pool_rows']:,} candidate-pool records**. "
            f"The independent MauriAI test remains separate ({stats['independent_test_rows']:,} records)."
        )

elif page == "Text-to-Speech":
    st.subheader("Text-to-Speech")
    official_path = ROOT / "data" / "official_independence_speech.txt"
    if official_path.exists():
        official_text = official_path.read_text(encoding="utf-8").strip()
    else:
        official_text = ""
    if not official_text:
        st.warning(
            "The official Independence Day speech text has not been supplied. "
            "It has not been fabricated or replaced."
        )
    text = st.text_area(
        "Hassaniya Arabic text",
        value=official_text,
        height=180,
        help="The official speech must be supplied in data/official_independence_speech.txt.",
    )
    st.selectbox("Model", ["No trained model available"], disabled=True)
    st.button("Generate Speech", disabled=True)
    st.error("No trained TTS model is currently available.")

elif page == "Dataset Explorer":
    st.subheader("Dataset statistics")
    corpus = load_csv("data/manifests/unified_corpus.csv")
    training = load_csv("data/processed/training_manifest.csv")
    if corpus.empty:
        st.warning("Unified corpus manifest is unavailable.")
    else:
        ready = training[training["data_readiness_status"].eq("READY_CANDIDATE")]
        col1, col2 = st.columns(2)
        with col1:
            st.write("### Source distribution")
            st.bar_chart(corpus["dataset_source"].value_counts())
            st.write("### Corpus categories")
            st.bar_chart(training["data_readiness_status"].value_counts())
        with col2:
            st.write("### Duration distribution")
            if "duration_seconds" in corpus:
                st.bar_chart(corpus["duration_seconds"].clip(upper=60))
            st.write("### Speaker distribution")
            st.bar_chart(corpus["speaker_id"].fillna("unknown").value_counts().head(20))
            st.write(f"Ready candidate records: **{len(ready):,}**")
            st.write(f"Independent test records: **{len(training[training['split'].eq('independent_test')]):,}**")
        st.dataframe(
            training[
                [
                    c for c in [
                        "sample_uid", "dataset_source", "split", "data_readiness_status",
                        "duration_seconds", "speaker_id", "quality_status",
                        "license", "permission_status", "transcript_audio_status",
                    ] if c in training.columns
                ]
            ].head(500),
            use_container_width=True,
        )

elif page == "Model Information":
    st.subheader("Model information")
    st.error("No trained TTS model is currently available.")
    st.table(
        pd.DataFrame(
            [
                ("Architecture", "Not selected"),
                ("Checkpoint", "None"),
                ("Training status", "NOT_TRAINED"),
                ("Evaluation status", "NOT_RUN"),
                ("Legal status", "A1 non-commercial candidate; Mamadou Aw project-training authorization only"),
            ],
            columns=["Field", "Value"],
        )
    )

else:
    st.subheader("About NAIB")
    st.write(
        "NAIB is a research corpus-engineering and future TTS project for Hassaniya Arabic. "
        "The repository preserves original data and separates ready, conditional, ASR-only, "
        "rights-review, duplicate, and rejected resources."
    )
    st.markdown(
        "- MauriAI read speech: CC-BY-NC-4.0; non-commercial use and attribution required.\n"
        "- Mamadou Aw: supervisor-authorized project training, but redistribution/publication rights remain unresolved.\n"
        "- Casablanca: CC-BY-NC-ND-4.0 and underlying media rights require permission.\n"
        "- MauriAI test: ASR-only; third-party media rights are not cleared."
    )
