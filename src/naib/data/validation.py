"""Validation helpers for sample manifests and their referenced audio files."""

from __future__ import annotations

import pandas as pd
import soundfile as sf

from .manifests import resolve_project_path


def validate_manifest(
    manifest: pd.DataFrame,
    *,
    require_transcript: bool = True,
    require_16khz_mono: bool = False,
    verify_audio_metadata: bool = False,
) -> list[str]:
    """Return actionable validation errors without altering the manifest or audio."""
    errors: list[str] = []
    if "audio_path" not in manifest:
        return ["Manifest must contain an audio_path column"]

    missing_paths: list[str] = []
    unreadable: list[str] = []
    metadata_mismatch: list[str] = []

    rows = manifest.drop_duplicates(subset=["audio_path"])
    for _, row in rows.iterrows():
        path_value = str(row["audio_path"]) if pd.notna(row["audio_path"]) else ""
        if not path_value:
            missing_paths.append("<empty>")
            continue
        path = resolve_project_path(path_value)
        if not path.is_file():
            missing_paths.append(path_value)
            continue
        if require_16khz_mono or verify_audio_metadata:
            try:
                info = sf.info(path)
                format_mismatch = (
                    "audio_format" in manifest
                    and pd.notna(row.get("audio_format"))
                    and str(row["audio_format"]).lower() != info.format.lower()
                )
                duration_mismatch = (
                    "duration_seconds" in manifest
                    and pd.notna(row.get("duration_seconds"))
                    and abs(float(row["duration_seconds"]) - info.duration) > 0.02
                )
                sample_rate_mismatch = (
                    "sample_rate" in manifest
                    and pd.notna(row.get("sample_rate"))
                    and int(row["sample_rate"]) != info.samplerate
                )
                channels_mismatch = (
                    "channels" in manifest
                    and pd.notna(row.get("channels"))
                    and int(row["channels"]) != info.channels
                )
                model_format_invalid = (
                    require_16khz_mono
                    and (info.samplerate != 16000 or info.channels != 1)
                )
                if (
                    model_format_invalid
                    or format_mismatch
                    or duration_mismatch
                    or sample_rate_mismatch
                    or channels_mismatch
                ):
                    metadata_mismatch.append(path_value)
            except (OSError, RuntimeError, ValueError):
                unreadable.append(path_value)

    if missing_paths:
        errors.append(f"Missing audio paths: {len(missing_paths)}")
    if unreadable:
        errors.append(f"Unreadable audio paths: {len(unreadable)}")
    if metadata_mismatch:
        errors.append(
            "Audio format or manifest metadata does not match the file: "
            f"{len(metadata_mismatch)}"
        )

    if require_transcript:
        if "text" not in manifest:
            errors.append("Manifest must contain a text column")
        elif manifest["text"].fillna("").astype(str).str.strip().eq("").any():
            errors.append("Manifest contains empty transcripts")
    hash_column = next(
        (column for column in ("audio_sha256", "sha256") if column in manifest),
        None,
    )
    if hash_column and manifest[hash_column].dropna().duplicated().any():
        errors.append("Manifest contains duplicate SHA-256 audio")
    if "audio_validation_error" in manifest:
        invalid_audio = (
            manifest["audio_validation_error"]
            .astype("string")
            .fillna("")
            .str.strip()
        )
        if invalid_audio.ne("").any():
            errors.append(f"Manifest records audio-header errors: {int(invalid_audio.ne('').sum())}")

    return errors
