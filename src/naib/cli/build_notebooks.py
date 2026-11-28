"""Create the two active NAIB EDA notebooks."""
from __future__ import annotations

from pathlib import Path
import uuid

import nbformat

ROOT = Path(__file__).resolve().parents[3]
NOTEBOOKS = ROOT / "notebooks"
NOTEBOOKS.mkdir(parents=True, exist_ok=True)


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "outputs": [],
        "source": source,
    }


def markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": source,
    }


def make_notebook(title: str, intro: str, cells: list[dict]) -> nbformat.NotebookNode:
    notebook = nbformat.v4.new_notebook(
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        }
    )
    notebook.cells = [
        nbformat.from_dict(cell)
        for cell in [
        markdown(f"# {title}\n\n{intro}\n"),
        code(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "ROOT = Path.cwd()\n"
            "if ROOT.name == 'notebooks':\n"
            "    ROOT = ROOT.parent\n"
            "pd.set_option('display.max_colwidth', 120)\n"
        ),
        *cells,
        ]
    ]
    return notebook


def write(name: str, notebook: nbformat.NotebookNode) -> None:
    nbformat.write(notebook, NOTEBOOKS / name)
    print(f"[ok] wrote {NOTEBOOKS / name}")


def main() -> None:
    write("01_corpus_eda.ipynb", make_notebook(
        "Corpus and Text EDA",
        "Summarizes source provenance, corpus readiness, transcript characteristics, and speaker coverage without modifying source text.",
        [
            code("sources = pd.read_csv(ROOT/'data/manifests/all_sources.csv')\ncorpus = pd.read_csv(ROOT/'data/manifests/unified_corpus.csv')\ntrain = pd.read_csv(ROOT/'data/processed/training_manifest.csv')\nprint('Discovered source resources:', len(sources))\nprint('Downloaded sources:', (sources.download_status == 'DOWNLOADED').sum())\nprint('Unified inventory records:', len(corpus), '| unique audio hashes:', corpus.audio_sha256.nunique())\nprint('Unique non-French training-manifest records:', len(train))\nprint('Ready candidates:', int(train.data_readiness_status.eq('READY_CANDIDATE').sum()))\nprint('Independent MauriAI test records:', int(train.split.eq('independent_test').sum()))"),
            code("category = corpus.groupby('corpus_category').agg(rows=('sample_uid','size'), hours=('duration_seconds',lambda s:s.sum()/3600)).sort_index()\nax = category['rows'].plot(kind='bar', figsize=(10,4), title='Inventory by Usage Category')\nax.set_ylabel('Records')\nplt.tight_layout()\nplt.show()\ncategory"),
            code("source = train.groupby('dataset_source').agg(unique_audio=('audio_sha256','nunique'), source_hours=('source_duration_seconds',lambda s:s.sum()/3600), audio_path_hours=('duration_seconds',lambda s:s.sum()/3600)).sort_values('source_hours', ascending=False)\nsource"),
            code("missing = corpus.isna().mean().sort_values(ascending=False)\nmissing[missing > 0].to_frame('missing_fraction').head(20)"),
            code("duplicates = pd.read_csv(ROOT/'data/manifests/duplicates.csv')\nprint('Duplicate audit events:', len(duplicates))\nprint(duplicates['duplicate_type'].value_counts())\nprint('Unique-manifest SHA-256 duplicates:', int(train.audio_sha256.duplicated().sum()))\nprint('Exact duplicates within approved sources:', int(train.source_record_count_for_audio.gt(1).sum()))\nprint('Parler records overlapping excluded French export:', int(train.excluded_translation_audio_overlap.sum()))"),
            code("tx = pd.read_csv(ROOT/'data/processed/metadata/transcript_validation.csv')\ntx = tx[tx.dataset_source.ne('mamadou_french_translation')]\nprint(tx[['char_count','word_count','arabic_ratio','words_per_second']].describe())"),
            code("for column, title, upper in [('char_count','Transcript Characters',500),('word_count','Transcript Words',100)]:\n    ax = tx[column].clip(upper=upper).hist(bins=50, figsize=(9,3))\n    ax.set_title(title)\n    ax.set_xlabel(title)\n    ax.set_ylabel('Records')\n    plt.tight_layout()\n    plt.show()"),
            code("speaker = train.assign(speaker_label=train.speaker_id.fillna('unknown').astype(str))\nprint('Known speaker IDs:', speaker.loc[speaker.speaker_label.ne('unknown'),'speaker_label'].nunique())\nprint('Unknown speaker records:', int(speaker.speaker_label.eq('unknown').sum()))\nspeaker.groupby('speaker_label').agg(rows=('sample_uid','size'),hours=('source_duration_seconds',lambda s:s.sum()/3600)).sort_values('rows',ascending=False).head(20)"),
            code("print('Training-data readiness:')\nprint(train.data_readiness_status.value_counts(dropna=False))\nprint('Split roles:')\nprint(train.split.value_counts(dropna=False))\nprint('Sources retained:')\nprint(train.dataset_source.value_counts().to_dict())\nprint('Non-empty transcripts:',int(train.text.fillna('').astype(str).str.strip().ne('').sum()))\nprint('Mamadou transcript/audio pairings remain explicitly unverified.')"),
        ],
    ))

    write("02_audio_analysis.ipynb", make_notebook(
        "Audio EDA",
        "Characterizes all decoded local audio. Measurements are descriptive screening evidence, not perceptual MOS scores.",
        [
            code("inventory = pd.read_csv(ROOT/'data/processed/metadata/audio_inventory.csv')\ninventory = inventory[inventory.dataset_source.ne('mamadou_french_translation')].drop_duplicates('sha256')\nprint('Unique approved-source audio records:', len(inventory))\nprint(inventory[['duration_seconds','sample_rate','channels','peak_dbfs','rms_dbfs','silence_fraction','clipping_fraction']].describe())"),
            code("ax = inventory['duration_seconds'].clip(upper=60).hist(bins=50, figsize=(10,4))\nax.set_title('Duration Distribution (Clipped at 60 Seconds)')\nax.set_xlabel('Seconds')\nax.set_ylabel('Clips')\nplt.tight_layout()\nplt.show()"),
            code("print(inventory['sample_rate'].value_counts())\nprint(inventory['channels'].value_counts())\nprint(inventory['quality_status'].value_counts())"),
            code("for column, title in [('peak_dbfs','Peak dBFS'),('rms_dbfs','RMS dBFS'),('silence_fraction','Silence Fraction'),('clipping_fraction','Clipping Fraction')]:\n    ax = inventory[column].dropna().hist(bins=50, figsize=(8,3))\n    ax.set_title(title)\n    ax.set_xlabel(title)\n    plt.tight_layout()\n    plt.show()"),
            code("source_quality = inventory.groupby('dataset_source')['quality_status'].value_counts().unstack(fill_value=0)\nsource_quality"),
            code("source_duration = inventory.groupby('dataset_source')['duration_seconds'].sum().div(3600).sort_values(ascending=False)\nax = source_duration.plot(kind='bar', figsize=(10,4), title='Decoded Hours by Source')\nax.set_ylabel('Hours')\nplt.tight_layout()\nplt.show()\nsource_duration"),
        ],
    ))

if __name__ == "__main__":
    main()
