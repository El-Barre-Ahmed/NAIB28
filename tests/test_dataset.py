from pathlib import Path

from naib.data.dataset import TTSManifestDataset


ROOT = Path(__file__).resolve().parents[1]


def test_dataset_loader_reads_only_ready_candidate_records():
    dataset = TTSManifestDataset("data/processed/training_manifest.csv")
    assert len(dataset) == 853
    sample = next(iter(dataset))
    assert sample.audio_path.is_absolute()
    assert sample.text
