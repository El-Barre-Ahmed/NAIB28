from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pandas as pd

from .manifests import ROOT, resolve_project_path


@dataclass(frozen=True)
class TTSSample:
    audio_path: Path
    text: str
    speaker_id: str
    source: str
    duration_seconds: float


class TTSManifestDataset:
    """Lightweight manifest-backed dataset interface for future TTS trainers."""

    def __init__(self, manifest_path: str | Path) -> None:
        path = resolve_project_path(manifest_path)
        if not path.exists():
            raise FileNotFoundError(path)
        self.manifest = pd.read_csv(path)
        required = {"audio_path", "text", "speaker_id", "dataset_source"}
        missing = sorted(required - set(self.manifest.columns))
        if missing:
            raise ValueError(f"Manifest missing columns: {', '.join(missing)}")
        if {"training_candidate_pool", "data_readiness_status"}.issubset(
            self.manifest.columns
        ):
            self.manifest = self.manifest[
                self.manifest["training_candidate_pool"].fillna(False)
                & self.manifest["data_readiness_status"].eq("READY_CANDIDATE")
            ].copy()

    def __len__(self) -> int:
        return len(self.manifest)

    def __iter__(self) -> Iterator[TTSSample]:
        for row in self.manifest.to_dict("records"):
            yield TTSSample(
                audio_path=resolve_project_path(str(row["audio_path"])),
                text=str(row["text"]),
                speaker_id=str(row.get("speaker_id") or "unknown"),
                source=str(row["dataset_source"]),
                duration_seconds=float(row.get("duration_seconds") or 0),
            )
