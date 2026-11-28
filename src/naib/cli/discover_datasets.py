"""Discovery registry for every Hassaniya source investigated for NAIB.

This script is deliberately a curated, evidence-based registry rather than a
blind web scraper: each row records what was actually checked, where, and what
the outcome was. It writes:

  data/manifests/all_sources.csv
  data/manifests/license_audit.csv
  data/manifests/discovery_log.json

Re-running it is idempotent. No network access is required; pass --check to
re-query Hugging Face for repository availability and last-modified dates.

Evidence rules used here:
  * "verified_hours" means we downloaded and decoded the audio ourselves.
  * "claimed_hours" is what the dataset card / paper states, and is never
    counted as usable corpus.
  * A dataset with no explicit licence is never treated as freely reusable.
"""
from __future__ import annotations

import argparse
import json
from datetime import date

import pandas as pd

from naib.pipeline.common import MANIFESTS, write_json

TODAY = date.today().isoformat()

# ---------------------------------------------------------------------------
# Registry. One row per investigated resource.
# category:
#   A1 = TTS-ready read speech
#   A2 = supervisor-authorized, transcript provenance unverified
#   B  = potentially useful, rights review required
#   C  = ASR-only / translation-only / auxiliary
#   D  = rejected (text-only, duplicate, unrelated, unavailable)
# ---------------------------------------------------------------------------
SOURCES = [
    # ---------------- Priority 1: Mamadou Aw ----------------
    dict(
        source_id="mamadou_parler",
        dataset_name="Mamadou-Aw/hassaniya-parler-tts",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/Mamadou-Aw/hassaniya-parler-tts",
        language_claimed="Hassaniya Arabic (mey)",
        modality="audio+text",
        has_audio=True, has_text=True, paired_audio_text=True,
        category="A2",
        discovered_via="Supervisor profile + HF search 'hassaniya'",
        license="NO_EXPLICIT_LICENSE",
        permission_status="AUTHORIZED_WITH_RESTRICTIONS",
        downloaded="yes",
        local_path="data/raw/mamadou_aw/hassaniya-parler-tts",
        n_records=1000,
        hours_claimed=0.6557,
        hours_verified=0.6557,
        speakers="unknown (no speaker_id column)",
        transcript_provenance="column `old_transcription`; `text` is identical; not documented as human-verified",
        evidence_notes=(
            "1000 rows (800 train / 200 test); 948 unique SHA-256 audio (52 internal duplicates). "
            "`text_description` is one constant boilerplate string, not a real speaker description. "
            "No LICENSE file. Supervisor Mamadou Aw authorized use for this project, but that is "
            "training authorization, not redistribution or model-publication permission."
        ),
    ),
    dict(
        source_id="mamadou_speech",
        dataset_name="Mamadou-Aw/Hassaniya-speech-dataset",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/Mamadou-Aw/Hassaniya-speech-dataset",
        language_claimed="Hassaniya Arabic (mey)",
        modality="audio+text",
        has_audio=True, has_text=True, paired_audio_text=True,
        category="A2",
        discovered_via="Supervisor profile + HF search 'hassaniya'",
        license="NO_EXPLICIT_LICENSE",
        permission_status="AUTHORIZED_WITH_RESTRICTIONS",
        downloaded="yes",
        local_path="data/raw/mamadou_aw/Hassaniya-speech-dataset",
        n_records=294,
        hours_claimed=0.1730,
        hours_verified=0.1730,
        speakers="unknown (no speaker_id column)",
        transcript_provenance="column `transcription`; provenance undocumented",
        evidence_notes=(
            "294 rows, 16 kHz mono WAV, 0.173 h. Same 294 clips are re-published in the "
            "Muhammed-OTP GitHub TTS project. No LICENSE file. Supervisor-authorized, not "
            "redistribution-authorized."
        ),
    ),
    dict(
        source_id="mamadou_translation",
        dataset_name="Mamadou-Aw/hassaniya-french-speech-translation",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/Mamadou-Aw/hassaniya-french-speech-translation",
        language_claimed="Hassaniya Arabic (mey) + French",
        modality="audio+text",
        has_audio=True, has_text=True, paired_audio_text=True,
        category="D",
        discovered_via="Supervisor profile + HF search 'hassaniya'",
        license="NO_EXPLICIT_LICENSE",
        permission_status="AUTHORIZED_WITH_RESTRICTIONS",
        downloaded="yes",
        local_path="data/raw/mamadou_aw/hassaniya-french-speech-translation",
        n_records=1000,
        hours_claimed=0.6557,
        hours_verified=0.6557,
        speakers="unknown (no speaker_id column)",
        transcript_provenance="column `old_transcription`; same audio as parler-tts",
        evidence_notes=(
            "1000 rows, but byte-identical audio to Mamadou-Aw/hassaniya-parler-tts "
            "(1000/1000 SHA-256 matches). Counted once via parler; retained as a translation "
            "resource, not as additional TTS hours."
        ),
    ),
    dict(
        source_id="mamadou_whisper_model",
        dataset_name="Mamadou-Aw/hassaniya-french-speech-translation (model)",
        source_type="HF model",
        source_url="https://huggingface.co/Mamadou-Aw/hassaniya-french-speech-translation",
        language_claimed="Hassaniya Arabic -> French",
        modality="model",
        has_audio=False, has_text=False, paired_audio_text=False,
        category="D",
        discovered_via="Supervisor profile",
        license="NO_EXPLICIT_LICENSE",
        permission_status="UNCLEAR",
        downloaded="no",
        local_path="",
        n_records=None,
        hours_claimed=None,
        hours_verified=None,
        speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes=(
            "WhisperForConditionalGeneration (ASR/translation), 37.7M parameters. "
            "It is NOT a TTS model and provides no new paired training audio."
        ),
    ),
    # ---------------- Priority 2: MauriAI ----------------
    dict(
        source_id="mauriai_read",
        dataset_name="MauriAI-lab/hassaniya-read-speech-v1",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/MauriAI-lab/hassaniya-read-speech-v1",
        language_claimed="Hassaniya Arabic (mey)",
        modality="audio+text",
        has_audio=True, has_text=True, paired_audio_text=True,
        category="A1",
        discovered_via="HF search 'hassaniya'; known project source",
        license="CC-BY-NC-4.0",
        permission_status="AUTHORIZED_WITH_RESTRICTIONS",
        downloaded="yes",
        local_path="data/raw/hassaniya-read-speech",
        n_records=900,
        hours_claimed=4.355,
        hours_verified=4.3555,
        speakers="5 (speaker_01..speaker_05)",
        transcript_provenance="platform-accepted read prompts; not independently word-audited",
        evidence_notes=(
            "900 FLAC, 16 kHz mono, SHA256SUMS.txt verified (sha256sum -c exit 0). "
            "Card: 900 accepted recordings, ~4.355 h, 5 speakers. Read speech is the strongest "
            "TTS source; CC BY-NC 4.0 allows non-commercial derivatives with attribution. "
            "Underlying recordings were made on MauriAI's own platform."
        ),
    ),
    dict(
        source_id="mauriai_test",
        dataset_name="MauriAI-lab/hassaniya-speech-test-v1",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/MauriAI-lab/hassaniya-speech-test-v1",
        language_claimed="Hassaniya Arabic (mey)",
        modality="audio+text",
        has_audio=True, has_text=True, paired_audio_text=True,
        category="C",
        discovered_via="HF search 'hassaniya'; known project source",
        license="CC-BY-NC-4.0",
        permission_status="PERMISSION_REQUIRED",
        downloaded="yes",
        local_path="data/raw/hassaniya-speech-test",
        n_records=408,
        hours_claimed=1.045,
        hours_verified=1.0446,
        speakers="unknown; 12 source videos, 6 transcribers",
        transcript_provenance="human-reviewed ASR references",
        evidence_notes=(
            "408 FLAC, 16 kHz mono, SHA256SUMS.txt verified. Derived from 11 YouTube videos "
            "and 1 Facebook video. The repository licence does not establish rights in the "
            "underlying third-party media, so this stays ASR-only and is not counted as "
            "TTS-ready."
        ),
    ),
    # ---------------- Other audio+text sources ----------------
    dict(
        source_id="casablanca_mauritania",
        dataset_name="UBC-NLP/Casablanca (Mauritania config)",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/UBC-NLP/Casablanca",
        language_claimed="Mauritanian Arabic / Hassaniya",
        modality="audio+text",
        has_audio=True, has_text=True, paired_audio_text=True,
        category="B",
        discovered_via="Web search; Casablanca paper (arXiv 2410.04527)",
        license="CC-BY-NC-ND-4.0",
        permission_status="PERMISSION_REQUIRED",
        downloaded="yes",
        local_path="data/raw/other_sources/casablanca/Mauritania",
        n_records=1906,
        hours_claimed=5.83,
        hours_verified=1.9494,
        speakers="unknown (segments only; gender field present)",
        transcript_provenance="human-transcribed ASR segments",
        evidence_notes=(
            "Downloaded Mauritania config: 1906 clips (953 validation + 953 test), 48 kHz WAV. "
            "Decoded duration is 1.9494 h, not the 5.83 h stated in the paper/README; the "
            "public HF release appears to omit many source segments. NoDerivatives blocks TTS "
            "training and model publication without explicit permission; underlying YouTube "
            "rights are also unclear."
        ),
    ),
    dict(
        source_id="hadramibegnoug_abc",
        dataset_name="hadramibegnoug/abc.hassaniya_ASR",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/hadramibegnoug/abc.hassaniya_ASR",
        language_claimed="Hassaniya Arabic",
        modality="audio+text",
        has_audio=True, has_text=True, paired_audio_text=True,
        category="D",
        discovered_via="HF search 'hassaniya asr'",
        license="NO_EXPLICIT_LICENSE",
        permission_status="UNCLEAR",
        downloaded="no",
        local_path="",
        n_records=1906,
        hours_claimed=None,
        hours_verified=None,
        speakers="unknown",
        transcript_provenance="same transcriptions as Casablanca Mauritania",
        evidence_notes=(
            "Duplicate re-upload of UBC-NLP/Casablanca Mauritania: identical 953+953 rows and "
            "identical parquet byte sizes. No licence and no added value; excluded."
        ),
    ),
    dict(
        source_id="muhammed_otp_github",
        dataset_name="Muhammed-OTP/Hassaniya-Arabic-TTS (GitHub)",
        source_type="GitHub repository",
        source_url="https://github.com/Muhammed-OTP/Hassaniya-Arabic-Text-To-Speech-System-Using-Transfer-Learning",
        language_claimed="Hassaniya Arabic",
        modality="audio+text+code",
        has_audio=True, has_text=True, paired_audio_text=True,
        category="D",
        discovered_via="Web search 'Hassaniya TTS'",
        license="MIT (code only)",
        permission_status="UNCLEAR",
        downloaded="no",
        local_path="",
        n_records=294,
        hours_claimed=0.173,
        hours_verified=None,
        speakers="unknown",
        transcript_provenance="same 294 clips as Mamadou-Aw/Hassaniya-speech-dataset",
        evidence_notes=(
            "Student TTS proof-of-concept. The audios_dataset.parquet reproduces Mamadou Aw's "
            "294-clip dataset. MIT covers the code, not the audio rights. No new hours."
        ),
    ),
    dict(
        source_id="leghna",
        dataset_name="hassan-IA/leghna-v0",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/hassan-IA/leghna-v0",
        language_claimed="Hassaniya Arabic (mey) poetry",
        modality="audio+text",
        has_audio=True, has_text=True, paired_audio_text=True,
        category="B",
        discovered_via="HF language:mey filter",
        license="other",
        permission_status="PERMISSION_REQUIRED",
        downloaded="no",
        local_path="",
        n_records=63,
        hours_claimed=0.8067,
        hours_verified=None,
        speakers="unknown; whole reels, mostly no speaker IDs",
        transcript_provenance="poetry captions aligned to Facebook reels",
        evidence_notes=(
            "Leghna Hassaniya poetry corpus: 63 reels, ~48.4 min, 16 kHz audio. Licence is "
            "`other` and the source is third-party Facebook reels. Whole reels are not "
            "sentence-segmented. Rights unresolved, so not downloaded and not counted."
        ),
    ),
    dict(
        source_id="cardamom",
        dataset_name="CARDAMOM (UBC-NLP) Mauritania subset",
        source_type="paper / dataset",
        source_url="https://arxiv.org/abs/2609.34481",
        language_claimed="21 Arabic micro-dialects incl. Mauritania",
        modality="audio+text (claimed)",
        has_audio=True, has_text=True, paired_audio_text=True,
        category="B",
        discovered_via="Web search 'CARDAMOM Arabic speech dataset'",
        license="CC-BY-NC-ND-4.0 (paper)",
        permission_status="UNCLEAR",
        downloaded="no",
        local_path="",
        n_records=None,
        hours_claimed=None,
        hours_verified=None,
        speakers="unknown",
        transcript_provenance="human-transcribed YouTube speech (claimed)",
        evidence_notes=(
            "~40 h across 21 micro-dialects, but the Mauritania subset size is not reported and "
            "no public Hugging Face/GitHub release was found (UBC-NLP/CARDAMOM returns 404). "
            "Documented only; not downloadable at audit time."
        ),
    ),
    dict(
        source_id="desertmind_dataset",
        dataset_name="DesertMindAI/ASR-hassaniya-dataset-v1",
        source_type="HF dataset (referenced)",
        source_url="https://huggingface.co/DesertMindAI/ASR-hassaniya-whisper-medium-v1",
        language_claimed="Hassaniya Arabic",
        modality="audio+text (claimed)",
        has_audio=True, has_text=True, paired_audio_text=True,
        category="B",
        discovered_via="HF model card cross-reference",
        license="UNKNOWN",
        permission_status="UNCLEAR",
        downloaded="no",
        local_path="",
        n_records=None,
        hours_claimed=None,
        hours_verified=None,
        speakers="unknown",
        transcript_provenance="unknown",
        evidence_notes=(
            "The model card cites DesertMindAI/ASR-hassaniya-dataset-v1, but the dataset "
            "repository returns 401/404 (private or removed). No data available to audit."
        ),
    ),
    dict(
        source_id="zenodo_hassaniya_asr",
        dataset_name="Speech Recognition for Hassaniya Arabic (Zenodo 23401494)",
        source_type="Zenodo record / paper",
        source_url="https://zenodo.org/records/23401494",
        language_claimed="Hassaniya Arabic",
        modality="paper + possible derived data",
        has_audio=False, has_text=False, paired_audio_text=False,
        category="C",
        discovered_via="Zenodo API search 'hassaniya speech'",
        license="CC-BY-NC-ND-4.0",
        permission_status="PERMISSION_REQUIRED",
        downloaded="no",
        local_path="",
        n_records=13375,
        hours_claimed=37.42,
        hours_verified=None,
        speakers="unknown",
        transcript_provenance="human-transcribed clips (claimed), overlapping views",
        evidence_notes=(
            "Preprint reporting 13,375 human-transcribed clips / 37.42 clip-hours, ~30.3-32.3 h "
            "distinct audio, plus ASR adaptation experiments. The record is a paper, not a "
            "clearly released audio corpus; no downloadable audio package was identified. "
            "Not counted."
        ),
    ),
    dict(
        source_id="zenodo_hakem",
        dataset_name="HAKEM: Multilingual Spoken-Item Selection (Zenodo 23326833)",
        source_type="Zenodo record",
        source_url="https://zenodo.org/records/23326833",
        language_claimed="Multilingual incl. Hassaniya",
        modality="speech items / no transcription",
        has_audio=True, has_text=False, paired_audio_text=False,
        category="C",
        discovered_via="Zenodo API search",
        license="UNKNOWN",
        permission_status="UNCLEAR",
        downloaded="no",
        local_path="",
        n_records=None,
        hours_claimed=None,
        hours_verified=None,
        speakers="unknown",
        transcript_provenance="none (spoken-item selection without transcription)",
        evidence_notes="Explicitly without transcription; cannot support TTS training.",
    ),
    dict(
        source_id="peace_corps",
        dataset_name="Peace Corps Hassaniya Arabic language lessons",
        source_type="Web archive (PDF + audio)",
        source_url="https://files.peacecorps.gov/multimedia/audio/languagelessons/mauritania/MR_Hassaniya_Language_Lessons.pdf",
        language_claimed="Hassaniya Arabic",
        modality="audio+text (lesson-based)",
        has_audio=True, has_text=True, paired_audio_text=False,
        category="D",
        discovered_via="Web search 'Hassaniya audio lessons'",
        license="UNKNOWN / US Government work (unverified)",
        permission_status="UNCLEAR",
        downloaded="no",
        local_path="",
        n_records=None,
        hours_claimed=None,
        hours_verified=None,
        speakers="unknown",
        transcript_provenance="lesson scripts, not sentence-level transcripts",
        evidence_notes=(
            "Audio lessons with accompanying PDF, but not sentence-aligned audio-text pairs. "
            "Would require manual segmentation and transcript alignment; rights unclear."
        ),
    ),
    # ---------------- Text-only / non-speech (rejected) ----------------
    dict(
        source_id="hassaniya_gpt",
        dataset_name="seyid22/Hassaniya-GPT",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/seyid22/Hassaniya-GPT",
        language_claimed="Hassaniya / MSA / English",
        modality="text",
        has_audio=False, has_text=True, paired_audio_text=False,
        category="D",
        discovered_via="HF search 'hassaniya'",
        license="CC-BY-NC-4.0",
        permission_status="AUTHORIZED_WITH_RESTRICTIONS",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes="Parallel text (hassaniya/msa/english). No audio. Rejected for TTS.",
    ),
    dict(
        source_id="dah",
        dataset_name="Hassan-IA/DAH (DAtaset Hassaniya)",
        source_type="GitHub + HF dataset",
        source_url="https://github.com/Hassan-IA/DAH",
        language_claimed="Hassaniya / English",
        modality="text",
        has_audio=False, has_text=True, paired_audio_text=False,
        category="D",
        discovered_via="GitHub search 'hassaniya'",
        license="UNKNOWN",
        permission_status="UNCLEAR",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes="Parallel English-Hassaniya text corpus. No audio.",
    ),
    dict(
        source_id="alexandria",
        dataset_name="UBC-NLP/alexandria",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/UBC-NLP/alexandria",
        language_claimed="Multidialect Arabic incl. mey",
        modality="text",
        has_audio=False, has_text=True, paired_audio_text=False,
        category="D",
        discovered_via="HF language:mey filter",
        license="CC-BY-NC-4.0",
        permission_status="AUTHORIZED_WITH_RESTRICTIONS",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes="Dialectal/English conversation text. No audio.",
    ),
    dict(
        source_id="lahga",
        dataset_name="lahga/arabic-dialects",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/lahga/arabic-dialects",
        language_claimed="Arabic dialects",
        modality="text",
        has_audio=False, has_text=True, paired_audio_text=False,
        category="D",
        discovered_via="HF language:mey filter",
        license="CC-BY-SA-4.0",
        permission_status="AUTHORIZED_WITH_RESTRICTIONS",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes="Text dialect resource; no Hassaniya audio-text pairs identified.",
    ),
    dict(
        source_id="elgassas",
        dataset_name="KhaimaLabs/ElGassas",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/KhaimaLabs/ElGassas",
        language_claimed="Hassaniya / Arabic / English",
        modality="image+text",
        has_audio=False, has_text=True, paired_audio_text=False,
        category="D",
        discovered_via="HF language:mey filter",
        license="CC-BY-4.0",
        permission_status="AUTHORIZED_WITH_RESTRICTIONS",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes="Multiple-choice / QA benchmark with images; no speech audio.",
    ),
    dict(
        source_id="amthal",
        dataset_name="ahmed02mk/amthal-hassaniya",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/ahmed02mk/amthal-hassaniya",
        language_claimed="Hassaniya proverbs",
        modality="text",
        has_audio=False, has_text=True, paired_audio_text=False,
        category="D",
        discovered_via="HF search 'hassaniya'",
        license="CC-BY-4.0",
        permission_status="AUTHORIZED_WITH_RESTRICTIONS",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes="Proverb text collection. No audio.",
    ),
    dict(
        source_id="punctuation",
        dataset_name="Emin009/hassaniya-punctuation-dataset",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/Emin009/hassaniya-punctuation-dataset",
        language_claimed="Hassaniya",
        modality="text",
        has_audio=False, has_text=True, paired_audio_text=False,
        category="D",
        discovered_via="HF search 'hassaniya'",
        license="NO_EXPLICIT_LICENSE",
        permission_status="UNCLEAR",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes="Punctuation restoration text pairs. No audio.",
    ),
    dict(
        source_id="stories_ocr",
        dataset_name="hassan-IA/hassaniya-stories-ocr",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/hassan-IA/hassaniya-stories-ocr",
        language_claimed="Hassaniya",
        modality="image+text",
        has_audio=False, has_text=True, paired_audio_text=False,
        category="D",
        discovered_via="HF search 'hassaniya'",
        license="NO_EXPLICIT_LICENSE",
        permission_status="UNCLEAR",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes="OCR of stories. No audio.",
    ),
    dict(
        source_id="mbark_agent",
        dataset_name="mokhtar-46/mbark-hassaniya-agent-tp3",
        source_type="HF dataset",
        source_url="https://huggingface.co/datasets/mokhtar-46/mbark-hassaniya-agent-tp3",
        language_claimed="Hassaniya",
        modality="text",
        has_audio=False, has_text=True, paired_audio_text=False,
        category="D",
        discovered_via="HF search 'hassaniya'",
        license="NO_EXPLICIT_LICENSE",
        permission_status="UNCLEAR",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes="Instruction/agent text data. No audio.",
    ),
    dict(
        source_id="mendeley_hassaniya",
        dataset_name="Mendeley HASSANIYA (m2swkr2bhx)",
        source_type="Mendeley Data",
        source_url="https://data.mendeley.com/datasets/m2swkr2bhx",
        language_claimed="Hassaniya",
        modality="text",
        has_audio=False, has_text=True, paired_audio_text=False,
        category="D",
        discovered_via="Web search 'HASSANIYA dataset'",
        license="UNKNOWN",
        permission_status="UNCLEAR",
        downloaded="no", local_path="", n_records=2000,
        hours_claimed=None, hours_verified=None, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes="2000 sentiment-classified text records. No audio.",
    ),
    dict(
        source_id="mendeley_dtcd",
        dataset_name="HASSANIYA-DTCD (Mendeley r5k9ktwr4g)",
        source_type="Mendeley Data",
        source_url="https://data.mendeley.com/datasets/r5k9ktwr4g/1",
        language_claimed="Hassaniya",
        modality="text",
        has_audio=False, has_text=True, paired_audio_text=False,
        category="D",
        discovered_via="Web search 'HASSANIYA dataset'",
        license="UNKNOWN",
        permission_status="UNCLEAR",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes="Text classification benchmark. No audio.",
    ),
    dict(
        source_id="saharaponics",
        dataset_name="Saharaponics Project: Manual in Hassaniya Arabic",
        source_type="Zenodo record",
        source_url="https://zenodo.org/records/14128822",
        language_claimed="Hassaniya",
        modality="text (PDF)",
        has_audio=False, has_text=True, paired_audio_text=False,
        category="D",
        discovered_via="Zenodo API search 'hassaniya'",
        license="UNKNOWN",
        permission_status="UNCLEAR",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes="Agricultural manual text. No audio.",
    ),
    dict(
        source_id="common_voice",
        dataset_name="Mozilla Common Voice (Hassaniya locale)",
        source_type="Speech corpus platform",
        source_url="https://commonvoice.mozilla.org/languages",
        language_claimed="Hassaniya (not listed)",
        modality="audio+text (if locale existed)",
        has_audio=False, has_text=False, paired_audio_text=False,
        category="D",
        discovered_via="Web search + platform check",
        license="CC0 (platform)",
        permission_status="UNCLEAR",
        downloaded="no", local_path="", n_records=0,
        hours_claimed=0, hours_verified=0, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes="No Hassaniya (mey) locale on Common Voice at audit time.",
    ),
    dict(
        source_id="zenaga_eldp",
        dataset_name="ELDP/ELAR Zenaga language archive (Mauritania)",
        source_type="Language archive",
        source_url="https://www.eldp.net/en/our+projects/",
        language_claimed="Zenaga (Berber), not Hassaniya",
        modality="audio+text (different language)",
        has_audio=True, has_text=True, paired_audio_text=True,
        category="D",
        discovered_via="Web search 'Mauritania corpus audio'",
        license="UNKNOWN",
        permission_status="UNCLEAR",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="unknown",
        transcript_provenance="linguistic archive",
        evidence_notes="Zenaga is a Berber language, not Hassaniya Arabic. Unrelated dialect; rejected.",
    ),
    dict(
        source_id="arvoice",
        dataset_name="ArVoice multi-speaker Arabic TTS dataset",
        source_type="Paper / dataset",
        source_url="https://arxiv.org/html/2505.20506v1",
        language_claimed="Modern Standard Arabic",
        modality="audio+text",
        has_audio=True, has_text=True, paired_audio_text=True,
        category="D",
        discovered_via="Web search 'Arabic speech synthesis dataset'",
        license="UNKNOWN",
        permission_status="UNCLEAR",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="multi",
        transcript_provenance="MSA read speech",
        evidence_notes="MSA, not Hassaniya. Would only be auxiliary if separately justified; not included.",
    ),
    # ---------------- Models (no data) ----------------
    dict(
        source_id="hassaniya_asr_models",
        dataset_name="Public Hassaniya ASR checkpoints (hadramibegnoug, DesertMindAI, Hassen80, tahermedsk, HamidAmeer)",
        source_type="HF models",
        source_url="https://huggingface.co/models?search=hassaniya",
        language_claimed="Hassaniya Arabic",
        modality="model",
        has_audio=False, has_text=False, paired_audio_text=False,
        category="D",
        discovered_via="HF model search 'hassaniya asr'",
        license="varies (Apache-2.0 / unknown)",
        permission_status="UNCLEAR",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes=(
            "Whisper/MMS Hassaniya ASR checkpoints. Useful later as auxiliary transcript "
            "validators, but they contain no training audio-text pairs and are not TTS models."
        ),
    ),
    dict(
        source_id="shihab_voice",
        dataset_name="Shihab Voice Mauritanian Hassaniya ASR API",
        source_type="Commercial API",
        source_url="https://voice.shihab.co.uk/dialects/mauritanian",
        language_claimed="Hassaniya",
        modality="API",
        has_audio=False, has_text=False, paired_audio_text=False,
        category="D",
        discovered_via="Web search 'Hassaniya speech to text'",
        license="Proprietary",
        permission_status="PROHIBITED",
        downloaded="no", local_path="", n_records=None,
        hours_claimed=None, hours_verified=None, speakers="n/a",
        transcript_provenance="n/a",
        evidence_notes="Commercial transcription service; no dataset release. Not usable as corpus.",
    ),
]

LICENSE_ROWS = {
    # source_id -> (attribution, training, redistribution, model_publication, notes)
    "mamadou_parler": ("YES (courtesy)", "YES (project use only)", "NO", "UNCLEAR",
                       "No LICENSE file. Supervisor authorization covers training use for NAIB, "
                       "not redistribution of recordings or publication of derived weights."),
    "mamadou_speech": ("YES (courtesy)", "YES (project use only)", "NO", "UNCLEAR",
                       "No LICENSE file. Same supervisor-only authorization as above."),
    "mamadou_translation": ("YES (courtesy)", "YES (project use only)", "NO", "UNCLEAR",
                            "Same audio as parler-tts; no separate licence."),
    "mamadou_whisper_model": ("UNKNOWN", "NO", "NO", "NO", "ASR/translation model, not a data source."),
    "mauriai_read": ("YES", "YES (non-commercial)", "YES (non-commercial, with attribution)",
                     "YES (non-commercial, with attribution)",
                     "CC BY-NC 4.0. Non-commercial TTS training and non-commercial model release "
                     "are permitted with attribution. Commercial use requires permission."),
    "mauriai_test": ("YES", "NO (underlying media rights unclear)", "NO", "NO",
                     "Repository licence cannot grant rights in third-party YouTube/Facebook media. "
                     "Evaluation-only; ASR category."),
    "casablanca_mauritania": ("YES", "PERMISSION_REQUIRED", "YES (with attribution, unmodified)",
                              "PERMISSION_REQUIRED",
                              "CC BY-NC-ND 4.0: NoDerivatives. TTS training and publishing a trained "
                              "model require explicit permission; underlying YouTube rights also unclear."),
    "hadramibegnoug_abc": ("NO", "NO", "NO", "NO",
                           "No licence; duplicate re-upload of Casablanca. Excluded."),
    "muhammed_otp_github": ("YES (code)", "NO", "NO", "NO",
                            "MIT applies to code only; audio rights unstated and duplicate of Mamadou data."),
    "leghna": ("UNKNOWN", "PERMISSION_REQUIRED", "NO", "NO",
               "Licence `other`; third-party Facebook reels; no clear reuse grant."),
    "cardamom": ("YES (paper)", "PERMISSION_REQUIRED", "NO", "NO",
                 "Paper CC BY-NC-ND 4.0; dataset not publicly released."),
    "desertmind_dataset": ("UNKNOWN", "NO", "NO", "NO", "Private/removed repository."),
    "zenodo_hassaniya_asr": ("YES", "PERMISSION_REQUIRED", "NO", "NO",
                             "Paper licence; audio package not clearly released."),
    "zenodo_hakem": ("UNKNOWN", "NO", "NO", "NO", "No transcription; cannot train TTS."),
    "peace_corps": ("UNKNOWN", "UNCLEAR", "UNCLEAR", "UNCLEAR",
                    "US Government lesson materials; not sentence-aligned; rights not audited."),
    "hassaniya_gpt": ("YES", "N/A (text)", "YES (non-commercial)", "N/A", "Text only."),
    "dah": ("UNKNOWN", "N/A (text)", "UNKNOWN", "N/A", "Text only."),
    "alexandria": ("YES", "N/A (text)", "YES (non-commercial)", "N/A", "Text only."),
    "lahga": ("YES", "N/A (text)", "YES (CC BY-SA)", "N/A", "Text only."),
    "elgassas": ("YES", "N/A (no speech)", "YES", "N/A", "Image+text benchmark."),
    "amthal": ("YES", "N/A (text)", "YES", "N/A", "Text only."),
    "punctuation": ("UNKNOWN", "N/A (text)", "UNKNOWN", "N/A", "Text only."),
    "stories_ocr": ("UNKNOWN", "N/A (text)", "UNKNOWN", "N/A", "Image+text only."),
    "mbark_agent": ("UNKNOWN", "N/A (text)", "UNKNOWN", "N/A", "Text only."),
    "mendeley_hassaniya": ("UNKNOWN", "N/A (text)", "UNKNOWN", "N/A", "Text only."),
    "mendeley_dtcd": ("UNKNOWN", "N/A (text)", "UNKNOWN", "N/A", "Text only."),
    "saharaponics": ("UNKNOWN", "N/A (text)", "UNKNOWN", "N/A", "Text PDF."),
    "common_voice": ("N/A", "N/A", "N/A", "N/A", "No Hassaniya locale."),
    "zenaga_eldp": ("UNKNOWN", "NO", "NO", "NO", "Different language (Berber)."),
    "arvoice": ("UNKNOWN", "NO", "NO", "NO", "MSA, not Hassaniya."),
    "hassaniya_asr_models": ("VARIES", "N/A (model)", "N/A", "N/A", "No training audio."),
    "shihab_voice": ("NO", "NO", "NO", "NO", "Proprietary API."),
}


def build_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    src = pd.DataFrame(SOURCES)
    src["audit_date"] = TODAY
    suitability = {
        "A1": "TTS-ready candidate (non-commercial)",
        "A2": "Conditional; supervisor training authorization only",
        "B": "Rights review required",
        "C": "ASR-only / auxiliary",
        "D": "Rejected or unavailable",
    }
    src["source_name"] = src["dataset_name"]
    src["url"] = src["source_url"]
    src["dataset_type"] = src["source_type"]
    src["number_of_records"] = src["n_records"]
    src["duration_hours"] = src["hours_verified"].fillna(src["hours_claimed"])
    src["download_status"] = src["downloaded"].map({"yes": "DOWNLOADED", "no": "NOT_DOWNLOADED"})
    src["tts_suitability"] = src["category"].map(suitability)
    src["reason_for_inclusion_exclusion"] = src["evidence_notes"]
    src["evidence_documentation_url"] = src["source_url"]
    src = src[[
        "source_name", "url", "dataset_type", "category", "number_of_records",
        "duration_hours", "license", "permission_status", "download_status",
        "tts_suitability", "reason_for_inclusion_exclusion",
        "evidence_documentation_url", "source_id", "dataset_name", "source_type",
        "source_url", "language_claimed", "modality", "has_audio", "has_text",
        "paired_audio_text", "discovered_via", "downloaded", "local_path",
        "n_records", "hours_claimed", "hours_verified", "speakers",
        "transcript_provenance", "evidence_notes", "audit_date",
    ]]

    lic_rows = []
    for rec in SOURCES:
        att, train, redist, model, note = LICENSE_ROWS[rec["source_id"]]
        lic_rows.append({
            "dataset_name": rec["dataset_name"],
            "source_url": rec["source_url"],
            "license": rec["license"],
            "attribution_required": att,
            "training_allowed": train,
            "redistribution_allowed": redist,
            "model_publication_allowed": model,
            "permission_status": rec["permission_status"],
            "notes": note,
            "category": rec["category"],
            "audit_date": TODAY,
        })
    lic = pd.DataFrame(lic_rows)
    return src, lic


def check_hf(src: pd.DataFrame) -> pd.DataFrame:
    """Optional availability refresh for Hugging Face repositories."""
    from huggingface_hub import HfApi
    api = HfApi()
    rows = []
    for _, r in src.iterrows():
        if "huggingface.co/datasets/" not in r["source_url"]:
            continue
        repo = r["source_url"].split("datasets/")[-1].strip("/")
        try:
            info = api.dataset_info(repo)
            rows.append({"source_id": r["source_id"], "repo": repo, "available": True,
                         "last_modified": str(info.lastModified), "gated": bool(info.gated)})
        except Exception as exc:  # noqa: BLE001
            rows.append({"source_id": r["source_id"], "repo": repo, "available": False,
                         "error": f"{type(exc).__name__}: {exc}"})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="re-query Hugging Face availability")
    args = ap.parse_args()

    src, lic = build_frames()
    src.to_csv(MANIFESTS / "all_sources.csv", index=False)
    lic.to_csv(MANIFESTS / "license_audit.csv", index=False)

    log = {
        "audit_date": TODAY,
        "n_sources": int(len(src)),
        "by_category": src["category"].value_counts().to_dict(),
        "downloaded_sources": src.loc[src["downloaded"] == "yes", "dataset_name"].tolist(),
        "verified_hours_total": round(float(src["hours_verified"].fillna(0).sum()), 4),
        "verified_hours_note": "Sum includes duplicated Mamadou parler/translation audio; see corpus_summary.json for de-duplicated hours.",
        "registry_note": "Curated from direct HF/GitHub/Zenodo/paper inspection during this audit.",
    }
    if args.check:
        hf = check_hf(src)
        hf.to_csv(MANIFESTS / "hf_availability_check.csv", index=False)
        log["hf_check_rows"] = int(len(hf))
    write_json(MANIFESTS / "discovery_log.json", log)

    print(f"[ok] wrote {MANIFESTS / 'all_sources.csv'} rows={len(src)}")
    print(f"[ok] wrote {MANIFESTS / 'license_audit.csv'} rows={len(lic)}")
    print(src["category"].value_counts().to_string())
    print(src.groupby("permission_status").size().to_string())


if __name__ == "__main__":
    main()
