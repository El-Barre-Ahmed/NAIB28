# NAIB28 — Hassaniya Arabic Text-to-Speech

**Giving Hassaniya a Voice.**

NAIB28 is an AI project focused on developing a Text-to-Speech (TTS) system for Hassaniya Arabic.

The goal is to enable users to enter text in Hassaniya and generate corresponding speech. The project relies on Mauritanian speech datasets and the adaptation of a pre-trained TTS model.

## 🎯 Our Solution

NAIB28 aims to develop a system that converts written Hassaniya text into synthesized speech.

The solution is built around three main components:

- **Speech Data:** Collecting and preparing Hassaniya recordings from different Mauritanian sources.
- **TTS Model:** Adapting a pre-trained speech synthesis model to Hassaniya through fine-tuning.
- **Application:** Providing a simple interface where users can enter text and listen to the generated speech.

## 📊 Data Sources

The project uses several Mauritanian speech collections:

| Dataset Source | Records | Unique Audio | Duration |
|---|---:|---:|---:|
| MauriAI Read Speech v1 | 900 | 900 | 4.36 h |
| MauriAI Speech Test v1 | 408 | 408 | 1.04 h |
| Casablanca Mauritania | 1,906 | 1,906 | 1.95 h |
| Mamadou Parler TTS | 1,000 | 948 | 0.62 h |
| Mamadou Speech Dataset | 294 | 294 | 0.17 h |
| **Total** | **4,508** | **4,456** | **8.15 h** |

### Corpus Statistics

- 4,456 unique audio recordings.
- 8.15 hours based on source-reported durations.
- 7.97 hours measured from the selected audio files.
- 853 initial training candidates.
- 3.96 hours corresponding to these candidates.
- 408 recordings reserved for independent testing.

These figures describe the corpus inventory and its different categories. They do not mean that every recording is used for training.

## 🗂️ Data Organization

The `data/manifests/` directory contains the essential files used to organize and track the speech corpus.

```text
data/
├── manifests/
│   ├── unified_corpus.csv
│   └── all_sources.csv
│
└── processed/
    └── training_manifest.csv
```

### Essential Manifest Files

**1. `unified_corpus.csv`**

The central corpus inventory. It brings together recordings from different sources and their associated metadata.

It includes information such as:

- Audio file paths.
- Associated transcripts.
- Dataset sources.
- Speaker information.
- Audio characteristics.
- SHA-256 hashes.
- Dataset splits and quality statuses.

**2. `all_sources.csv`**

The source registry. It provides an organized overview of the datasets used in NAIB28 and helps track their origins.

### Training Manifest

**`data/processed/training_manifest.csv`**

This file contains unique audio records retained in the working corpus, together with their metadata and validation statuses.

It serves as the starting point for building the dataset used by the TTS training pipeline.

It also helps distinguish training candidates, validation records and test records.

## ⚙️ Development Pipeline

NAIB28 follows these main development stages:

1. Collecting and inventorying speech data sources.
2. Extracting and organizing audio recordings.
3. Inspecting audio file properties.
4. Analyzing associated transcripts.
5. Detecting duplicates using SHA-256.
6. Verifying text-to-audio correspondence.
7. Preparing the final training dataset.
8. Selecting a pre-trained TTS model.
9. Fine-tuning the model on Hassaniya data.
10. Evaluating the generated speech.

## 🔬 Exploratory Data Analysis

The project includes dedicated Jupyter notebooks for data exploration:

- `notebooks/01_corpus_eda.ipynb`: Dataset sources, data distribution and transcript analysis.
- `notebooks/02_audio_analysis.ipynb`: Audio duration, sample rates, channels and signal characteristics.

## 🖥️ Application

A Streamlit interface will allow users to interact with the system through:

- Entering text in Hassaniya.
- Generating speech from text.
- Listening to the generated audio.
- Exploring information about the model.

## 🛠️ Technologies

- Python
- PyTorch
- Hugging Face
- Pandas
- NumPy
- Librosa
- Jupyter Notebook
- Streamlit
- Git & GitHub

## 🚧 Project Status

| Component | Status |
|---|---|
| Data collection and inventory | Completed |
| Corpus organization and processing | Completed |
| Exploratory Data Analysis (EDA) | Available |
| Text-to-audio correspondence verification | Completed |
| Final training dataset validation | Completed |
| TTS model selection | Not started |
| Fine-tuning | Not started |
| Speech synthesis evaluation | Not started |
| Streamlit integration | In development |

## 🚀 Next Steps

- Select a suitable pre-trained TTS model.
- Prepare the fine-tuning pipeline.
- Train the model using the validated Hassaniya dataset.
- Compare speech generation before and after fine-tuning.
- Evaluate speech quality and intelligibility.
- Integrate the trained model into the Streamlit application.

---

**NAIB28 — Giving Hassaniya a Voice.**