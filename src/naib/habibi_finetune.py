from __future__ import annotations

import argparse
import csv
import gc
import importlib
import json
import math
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import soundfile as sf


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/processed/training_manifest.csv"
CONFIRMATION = ROOT / "data/processed/habibi/mamadou_team_confirmation.csv"
OUTPUT_DIR = ROOT / "data/processed/habibi"
ALG_VOCAB = OUTPUT_DIR / "tokenizers/alg_vocab.txt"
EXTENDED_VOCAB = OUTPUT_DIR / "tokenizers/alg_vocab_extended.txt"
SUMMARY = OUTPUT_DIR / "preparation_summary.json"
DATASET_NAME = "NAIB_Hassaniya_ALG"
F5_DATASET_DIRNAME = f"{DATASET_NAME}_char"
F5_CHECKPOINT_DIR = f"ckpts/NAIB_Habibi_ALG_vocos_char_{DATASET_NAME}"
F5_CHECKPOINT = "pretrained_habibi_alg_expanded.safetensors"
SOURCES = {
    "mauriai_read_speech_v1",
    "mamadou_parler_tts",
    "mamadou_speech_dataset",
}
MAMADOU_SOURCES = {"mamadou_parler_tts", "mamadou_speech_dataset"}


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def _write_f5_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="|")
        writer.writerow(["audio_file", "text"])
        for row in rows:
            writer.writerow([row["audio_file"], row["text"]])


def remap_audio_path(audio_path: str | Path, audio_root: Path) -> Path:
    """Map a project-relative or local absolute data path under an external data root."""
    path = Path(audio_path).expanduser()
    root = audio_root.expanduser().resolve()

    if path.is_absolute():
        try:
            data_index = path.parts.index("data")
        except ValueError as exc:
            raise ValueError(f"Absolute audio path is not inside a project data directory: {path}") from exc
        relative = Path(*path.parts[data_index + 1 :])
    elif path.parts and path.parts[0] == "data":
        relative = Path(*path.parts[1:])
    else:
        relative = path

    if not relative.parts:
        raise ValueError(f"Audio path does not identify a file under the data root: {path}")

    mapped = (root / relative).resolve()
    if not mapped.is_relative_to(root):
        raise ValueError(f"Audio path escapes the configured audio root: {path}")
    return mapped


def remap_manifests(
    audio_root: Path,
    output_dir: Path,
    source_dir: Path = OUTPUT_DIR,
) -> dict[str, object]:
    """Copy the existing split manifests with paths remapped; never rewrite their sources."""
    audio_root = audio_root.expanduser().resolve()
    source_dir = source_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not audio_root.is_dir():
        raise NotADirectoryError(audio_root)
    if output_dir == source_dir or source_dir in output_dir.parents:
        raise ValueError("The remapped manifests must be written outside the source manifest directory.")

    output_dir.mkdir(parents=True, exist_ok=True)
    split_results: dict[str, dict[str, object]] = {}
    all_paths: set[str] = set()
    for split in ("train", "validation"):
        source_path = source_dir / f"{split}.csv"
        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        with source_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="|")
            if reader.fieldnames != ["audio_file", "text"]:
                raise ValueError(f"Unexpected F5 manifest header in {source_path}: {reader.fieldnames}")
            rows: list[dict[str, object]] = []
            durations: list[float] = []
            sample_rates: Counter[int] = Counter()
            channel_counts: Counter[int] = Counter()
            for row_number, row in enumerate(reader, start=2):
                text = str(row.get("text", "")).strip()
                if not text:
                    raise ValueError(f"Empty transcript in {source_path} row {row_number}.")
                path = remap_audio_path(str(row.get("audio_file", "")), audio_root)
                if not path.is_file():
                    raise FileNotFoundError(f"Missing audio in {source_path} row {row_number}: {path}")
                try:
                    info = sf.info(path)
                except (OSError, RuntimeError, ValueError) as exc:
                    raise ValueError(f"Unreadable audio in {source_path} row {row_number}: {path}") from exc
                if not 0.3 <= float(info.duration) <= 30.0:
                    raise ValueError(
                        f"Audio duration outside F5's 0.3–30 second limit in {source_path} "
                        f"row {row_number}: {info.duration:.3f}s ({path})"
                    )
                resolved = str(path)
                if resolved in all_paths:
                    raise ValueError(f"Audio appears in more than one split: {resolved}")
                all_paths.add(resolved)
                rows.append({"audio_file": resolved, "text": text})
                durations.append(float(info.duration))
                sample_rates[int(info.samplerate)] += 1
                channel_counts[int(info.channels)] += 1

        _write_f5_csv(output_dir / f"{split}.csv", rows)
        split_results[split] = {
            "records": len(rows),
            "measured_hours": round(sum(durations) / 3600, 6),
            "sample_rates": dict(sample_rates),
            "channels": dict(channel_counts),
        }

    return {
        "audio_root": str(audio_root),
        "output_dir": str(output_dir),
        "train": split_results["train"],
        "validation": split_results["validation"],
        "combined_unique_audio_paths": len(all_paths),
    }


def prepare(seed: int = 42) -> dict[str, object]:
    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)
    if not ALG_VOCAB.is_file():
        raise FileNotFoundError(ALG_VOCAB)
    if not CONFIRMATION.is_file():
        raise FileNotFoundError(CONFIRMATION)

    manifest = pd.read_csv(MANIFEST, keep_default_na=False)
    required = {
        "audio_path",
        "text",
        "normalized_text",
        "dataset_source",
        "source_split",
        "training_candidate_pool",
        "permission_status",
        "audio_sha256",
        "quality_status",
    }
    missing_columns = required - set(manifest.columns)
    if missing_columns:
        raise ValueError(f"Training manifest is missing columns: {', '.join(sorted(missing_columns))}")

    confirmation = pd.read_csv(CONFIRMATION, keep_default_na=False)
    confirmed_sources = set(
        confirmation.loc[
            confirmation["team_confirmation_status"].eq("USER_REPORTED_TEAM_CONFIRMATION"),
            "dataset_source",
        ]
    )
    if not MAMADOU_SOURCES.issubset(confirmed_sources):
        raise ValueError("The separate Mamadou team-confirmation record is missing or incomplete.")

    source = manifest["dataset_source"].astype(str)
    source_split = manifest["source_split"].astype(str).str.lower()
    pool = manifest["training_candidate_pool"].map(_truthy)
    french = source.str.contains(r"french|translation", case=False, regex=True)
    permission_blocked = manifest["permission_status"].astype(str).str.contains(
        "PERMISSION_REQUIRED", case=False, regex=False
    )
    held_out = source_split.isin({"test", "validation", "source_test", "independent_test"})
    eligible = pool & source.isin(SOURCES) & ~french & ~permission_blocked & ~held_out

    selected = manifest.loc[eligible].copy()
    if selected.empty:
        raise ValueError("No approved non-French training candidates were found.")
    if selected["dataset_source"].isin(MAMADOU_SOURCES).any():
        unconfirmed = set(selected.loc[selected["dataset_source"].isin(MAMADOU_SOURCES), "dataset_source"]) - confirmed_sources
        if unconfirmed:
            raise ValueError(f"Mamadou sources lack team confirmation: {', '.join(sorted(unconfirmed))}")

    rows: list[dict[str, object]] = []
    out_of_range: list[dict[str, str]] = []
    missing_audio: list[str] = []
    source_pool_duration = 0.0
    for row in selected.to_dict("records"):
        audio_path = Path(str(row["audio_path"])).expanduser()
        if not audio_path.is_absolute():
            audio_path = ROOT / audio_path
        audio_path = audio_path.resolve()
        if not audio_path.is_file():
            missing_audio.append(str(row.get("sample_uid", audio_path)))
            continue

        text = str(row["normalized_text"] or row["text"]).strip()
        if not text:
            raise ValueError(f"Empty transcript for {row.get('sample_uid', audio_path)}")
        duration = float(sf.info(audio_path).duration)
        source_pool_duration += duration
        if not 0.3 <= duration <= 30.0:
            out_of_range.append(
                {
                    "sample_uid": str(row.get("sample_uid", "")),
                    "dataset_source": str(row["dataset_source"]),
                    "duration_seconds": f"{duration:.6f}",
                }
            )
            continue
        rows.append(
            {
                "audio_file": str(audio_path),
                "text": text,
                "sample_uid": str(row.get("sample_uid", "")),
                "dataset_source": str(row["dataset_source"]),
                "duration_seconds": duration,
                "quality_status": str(row["quality_status"]),
                "audio_sha256": str(row["audio_sha256"]),
            }
        )

    if missing_audio:
        raise FileNotFoundError(f"Missing candidate audio files: {', '.join(missing_audio[:10])}")
    if not rows:
        raise ValueError("No records meet the F5-TTS 0.3–30 second duration requirement.")
    if len({row["audio_sha256"] for row in rows}) != len(rows):
        raise ValueError("Duplicate audio hashes remain in the selected training pool.")

    vocab = ALG_VOCAB.read_text(encoding="utf-8").splitlines()
    if not vocab or vocab[0] != " " or len(vocab) != len(set(vocab)):
        raise ValueError("Habibi ALG vocab must be unique and have space at token index 0.")
    missing_chars = sorted(set("".join(str(row["text"]) for row in rows)) - set(vocab))
    extended_vocab = vocab + missing_chars
    EXTENDED_VOCAB.parent.mkdir(parents=True, exist_ok=True)
    EXTENDED_VOCAB.write_text("\n".join(extended_vocab) + "\n", encoding="utf-8")

    by_source: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_source[str(row["dataset_source"])].append(row)
    target_validation = round(len(rows) * 0.1)
    quotas = {name: len(group) * target_validation / len(rows) for name, group in by_source.items()}
    validation_counts = {name: math.floor(value) for name, value in quotas.items()}
    remaining = target_validation - sum(validation_counts.values())
    for name in sorted(quotas, key=lambda key: (-(quotas[key] - validation_counts[key]), key))[:remaining]:
        validation_counts[name] += 1

    rng = random.Random(seed)
    train_rows: list[dict[str, object]] = []
    validation_rows: list[dict[str, object]] = []
    for name in sorted(by_source):
        group = sorted(by_source[name], key=lambda item: str(item["sample_uid"]))
        rng.shuffle(group)
        count = validation_counts[name]
        validation_rows.extend(group[:count])
        train_rows.extend(group[count:])

    train_rows.sort(key=lambda item: str(item["sample_uid"]))
    validation_rows.sort(key=lambda item: str(item["sample_uid"]))
    _write_f5_csv(OUTPUT_DIR / "train.csv", train_rows)
    _write_f5_csv(OUTPUT_DIR / "validation.csv", validation_rows)

    def split_summary(split_rows: list[dict[str, object]]) -> dict[str, object]:
        return {
            "records": len(split_rows),
            "measured_hours": round(sum(float(row["duration_seconds"]) for row in split_rows) / 3600, 6),
            "source_counts": dict(Counter(str(row["dataset_source"]) for row in split_rows)),
        }

    quality_counts = dict(Counter(str(row["quality_status"]) for row in rows))
    output_summary: dict[str, object] = {
        "audit_date": "2026-11-28",
        "model": "Habibi-TTS Specialized ALG",
        "base_architecture": "F5-TTS v1 Base / DiT",
        "tokenizer": "Habibi ALG character vocab, extended only for observed OOV characters",
        "seed": seed,
        "source_pool_records_before_duration_filter": int(len(selected)),
        "source_pool_measured_hours_before_duration_filter": round(source_pool_duration / 3600, 6),
        "duration_excluded_records": len(out_of_range),
        "duration_excluded_hours": round(
            sum(float(row["duration_seconds"]) for row in out_of_range) / 3600, 6
        ),
        "duration_excluded": out_of_range,
        "records_after_duration_filter": len(rows),
        "quality_status_included_as_requested": quality_counts,
        "train": split_summary(train_rows),
        "validation": split_summary(validation_rows),
        "habibi_vocab_entries": len(vocab),
        "extended_vocab_entries": len(extended_vocab),
        "added_characters": missing_chars,
        "source_test_and_independent_test_used_for_training": False,
        "french_source_used_for_training": False,
        "casablanca_used_for_training": False,
        "mamadou_confirmation_record": str(CONFIRMATION.relative_to(ROOT)),
        "checkpoint_downloaded": False,
        "training_started": False,
        "nonfrench_canonical_inventory": {
            "records": int(len(manifest)),
            "measured_hours": round(float(manifest["duration_seconds"].astype(float).sum() / 3600), 6),
        },
        "french_translation_source_excluded": {
            "source_records": 1000,
            "unique_audio_hashes_overlapping_parler": 948,
        },
        "casablanca_permission_blocked": {
            "records": int(permission_blocked.sum()),
            "license": "CC-BY-NC-ND-4.0",
            "permission_status": "PERMISSION_REQUIRED",
            "used_for_training": False,
        },
        "held_out_source_tests": {
            "independent_test_records": int(
                len(pd.read_csv(OUTPUT_DIR / "independent_test.csv", keep_default_na=False))
            ),
            "source_test_records": int(
                len(pd.read_csv(OUTPUT_DIR / "source_holdout.csv", keep_default_na=False))
            ),
        },
        "notes": [
            "The 28 recordings longer than the upstream F5 30-second limit remain in the original manifest and are listed above; no transcript/audio segmentation was invented.",
            "Quality REVIEW/FAIL records inside the explicit training_candidate_pool are included at the user's direction; their original QC statuses remain in the source manifest.",
            "Casablanca remains on disk but is excluded because its permission status is unresolved.",
            "Mamadou pairing statuses were not rewritten; the separate project-team attestation is required.",
            "F5-TTS train.py has no built-in validation loop; validation.csv is reserved for separate evaluation.",
        ],
    }
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(output_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_summary


def _load_expanded_checkpoint_state(
    checkpoint_path: Path, old_vocab_size: int, new_vocab_size: int
) -> dict[str, object]:
    import torch
    from safetensors.torch import load_file

    state = load_file(str(checkpoint_path), device="cpu")
    key = "ema_model.transformer.text_embed.text_embed.weight"
    if key not in state:
        raise ValueError(f"Habibi checkpoint is missing the expected F5 embedding tensor: {key}")
    weights = state[key]
    if weights.shape[0] != old_vocab_size:
        raise ValueError(
            f"Checkpoint vocab size {weights.shape[0]} does not match the ALG vocabulary ({old_vocab_size})."
        )
    if new_vocab_size < old_vocab_size:
        raise ValueError("Extended vocab cannot be smaller than the original vocab.")

    torch.manual_seed(666)
    expanded = torch.randn((new_vocab_size, weights.shape[1]), dtype=weights.dtype)
    expanded[:old_vocab_size] = weights
    state[key] = expanded

    return state


def _expand_checkpoint(checkpoint_path: Path, output_path: Path, old_vocab_size: int, new_vocab_size: int) -> None:
    from safetensors.torch import save_file

    state = _load_expanded_checkpoint_state(checkpoint_path, old_vocab_size, new_vocab_size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(output_path))


def _require_cuda_runtime():
    try:
        import torch
        importlib.import_module("torchaudio")
        importlib.import_module("f5_tts")
    except ImportError as exc:
        raise RuntimeError(
            "Install the F5-TTS dependencies in the active Colab environment before running this command."
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a Colab GPU runtime before continuing.")
    return torch


def run_smoke_test(f5_root: Path, checkpoint: Path, data_dir: Path) -> dict[str, object]:
    f5_root = f5_root.expanduser().resolve()
    checkpoint = checkpoint.expanduser().resolve()
    data_dir = data_dir.expanduser().resolve()
    if not (f5_root / "src/f5_tts/train/train.py").is_file():
        raise FileNotFoundError(f"F5-TTS source checkout is incomplete: {f5_root}")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    train_csv = data_dir / "train.csv"
    validation_csv = data_dir / "validation.csv"
    if not train_csv.is_file() or not validation_csv.is_file():
        raise FileNotFoundError("Both remapped train.csv and validation.csv are required for the smoke test.")
    if not ALG_VOCAB.is_file() or not EXTENDED_VOCAB.is_file():
        raise FileNotFoundError("Copy the existing ALG and extended vocab files into the NAIB project first.")

    torch = _require_cuda_runtime()
    try:
        import torchaudio
        import f5_tts
        import yaml
        from f5_tts.model import CFM
        from f5_tts.model.utils import get_tokenizer
    except ImportError as exc:
        raise RuntimeError("The F5-TTS model, audio, or YAML dependencies are unavailable.") from exc
    if f5_root not in Path(f5_tts.__file__).resolve().parents:
        raise RuntimeError(f"F5-TTS is not installed from the requested checkout: {f5_root}")

    config = yaml.safe_load((ROOT / "configs/training.yaml").read_text(encoding="utf-8"))
    vocab_map, vocab_size = get_tokenizer(str(EXTENDED_VOCAB), "custom")
    original_vocab = ALG_VOCAB.read_text(encoding="utf-8").splitlines()
    if vocab_size != len(EXTENDED_VOCAB.read_text(encoding="utf-8").splitlines()):
        raise ValueError("F5 tokenizer vocabulary size does not match the extended vocabulary file.")
    if vocab_map.get(" ") != 0:
        raise ValueError("Habibi ALG tokenizer must keep space at index 0.")
    if "ڕ" in original_vocab or "ڕ" not in vocab_map:
        raise ValueError("The extended tokenizer must add ڕ without changing the original ALG vocabulary.")

    with train_csv.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="|")
        if reader.fieldnames != ["audio_file", "text"]:
            raise ValueError(f"Unexpected F5 manifest header: {reader.fieldnames}")
        sample = next(reader, None)
    if sample is None:
        raise ValueError("The training manifest is empty.")
    audio_path = Path(sample["audio_file"]).expanduser()
    if not audio_path.is_absolute() or not audio_path.is_file():
        raise FileNotFoundError(f"Smoke-test audio path is missing or not absolute: {audio_path}")
    text = str(sample["text"]).strip()
    if not text:
        raise ValueError("Smoke-test transcript is empty.")
    out_of_vocab = sorted(set(text) - set(vocab_map))
    if out_of_vocab:
        raise ValueError(f"Smoke-test transcript contains characters outside the tokenizer: {out_of_vocab}")

    info = sf.info(audio_path)
    if info.samplerate != 16000 or info.channels != 1:
        raise ValueError(
            f"Expected the prepared pilot audio to be 16 kHz mono; found "
            f"{info.samplerate} Hz / {info.channels} channel(s)."
        )
    waveform, source_rate = torchaudio.load(str(audio_path))
    if source_rate != 16000:
        raise ValueError(f"torchaudio loaded {source_rate} Hz instead of the expected 16 kHz.")
    waveform = waveform[..., : source_rate * 3]
    source_samples = waveform.shape[-1]
    target_rate = int(config["model"]["mel_spec"]["target_sample_rate"])
    if source_rate != target_rate:
        waveform = torchaudio.transforms.Resample(source_rate, target_rate)(waveform)
    expected_samples = round(source_samples * target_rate / source_rate)
    if target_rate != 24000 or abs(waveform.shape[-1] - expected_samples) > 1:
        raise ValueError(f"Expected non-empty 24 kHz smoke audio; got target rate {target_rate}.")

    gpu = torch.cuda.get_device_properties(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    print(
        f"GPU: {gpu.name}; CUDA: {torch.version.cuda}; "
        f"free VRAM: {free_bytes / 2**30:.2f}/{total_bytes / 2**30:.2f} GiB"
    )

    model_module = importlib.import_module("f5_tts.model")
    backbone = getattr(model_module, config["model"]["backbone"])
    model = CFM(
        transformer=backbone(
            **config["model"]["arch"],
            text_num_embeds=vocab_size,
            mel_dim=int(config["model"]["mel_spec"]["n_mel_channels"]),
        ),
        mel_spec_kwargs=config["model"]["mel_spec"],
        vocab_char_map=vocab_map,
    ).to("cuda")

    old_vocab_size = len(original_vocab)
    state = _load_expanded_checkpoint_state(checkpoint, old_vocab_size, vocab_size)
    model_state = {
        key.replace("ema_model.", ""): value
        for key, value in state.items()
        if key not in {"initted", "update", "step"}
    }
    model.load_state_dict(model_state, strict=True)
    del state, model_state
    gc.collect()
    torch.cuda.empty_cache()
    model.eval()

    audio = waveform.to("cuda")
    mel = model.mel_spec(audio).transpose(1, 2)
    if mel.shape[-1] != int(config["model"]["mel_spec"]["n_mel_channels"]):
        raise ValueError(f"Unexpected mel shape from the 24 kHz audio: {tuple(mel.shape)}")
    lengths = torch.tensor([mel.shape[1]], device="cuda", dtype=torch.long)
    first_parameter = next(model.parameters())
    parameter_before = first_parameter.detach().clone()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        loss, _, _ = model(mel, text=[text], lens=lengths)
    if not torch.isfinite(loss) or not torch.equal(parameter_before, first_parameter):
        raise RuntimeError("Smoke forward produced a non-finite loss or changed model weights.")

    result = {
        "status": "PASS",
        "checkpoint_loaded_strictly": True,
        "tokenizer_entries": vocab_size,
        "space_index": vocab_map[" "],
        "hassaniya_rreh_index": vocab_map["ڕ"],
        "source_audio_rate_hz": source_rate,
        "configured_target_rate_hz": target_rate,
        "resampling": f"{source_rate} Hz -> {target_rate} Hz",
        "resampled_audio_samples": int(waveform.shape[-1]),
        "mel_shape": list(mel.shape),
        "forward_loss": float(loss),
        "model_weights_unchanged": True,
        "gpu": gpu.name,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def run_finetuning(
    f5_root: Path,
    checkpoint: Path | None,
    workers: int,
    data_dir: Path = OUTPUT_DIR,
) -> None:
    _require_cuda_runtime()
    f5_root = f5_root.expanduser().resolve()
    data_dir = data_dir.expanduser().resolve()
    prepare_script = f5_root / "src/f5_tts/train/datasets/prepare_csv_wavs.py"
    train_script = f5_root / "src/f5_tts/train/train.py"
    dataset_dir = f5_root / "data" / F5_DATASET_DIRNAME
    checkpoint_dir = f5_root / F5_CHECKPOINT_DIR
    train_csv = data_dir / "train.csv"

    if not prepare_script.is_file() or not train_script.is_file():
        raise FileNotFoundError("F5-TTS source checkout is incomplete; pass its repository root.")
    if not train_csv.is_file() or not (data_dir / "validation.csv").is_file():
        raise FileNotFoundError("Run the prepare command before starting fine-tuning.")

    if not (dataset_dir / "raw.arrow").is_file():
        subprocess.run(
            [sys.executable, str(prepare_script), str(train_csv), str(dataset_dir), "--workers", str(workers)],
            cwd=f5_root,
            check=True,
        )
        shutil.copy2(EXTENDED_VOCAB, dataset_dir / "vocab.txt")
    elif (dataset_dir / "vocab.txt").read_text(encoding="utf-8") != EXTENDED_VOCAB.read_text(encoding="utf-8"):
        raise FileExistsError(f"Existing F5 dataset has a different vocab: {dataset_dir}")

    expanded_checkpoint = checkpoint_dir / F5_CHECKPOINT
    if not expanded_checkpoint.is_file():
        if checkpoint is None or not checkpoint.expanduser().is_file():
            raise FileNotFoundError(
                "Place the Habibi ALG model_100000.safetensors checkpoint locally and pass --checkpoint; "
                "this command never downloads model weights."
            )
        _expand_checkpoint(
            checkpoint.expanduser().resolve(),
            expanded_checkpoint,
            len(ALG_VOCAB.read_text(encoding="utf-8").splitlines()),
            len(EXTENDED_VOCAB.read_text(encoding="utf-8").splitlines()),
        )

    accelerate = shutil.which("accelerate")
    if accelerate is None:
        raise FileNotFoundError("accelerate is not installed in the active training environment.")
    subprocess.run(
        [
            accelerate,
            "launch",
            "--mixed_precision=fp16",
            str(train_script),
            "--config-path",
            str(ROOT / "configs"),
            "--config-name",
            "training.yaml",
        ],
        cwd=f5_root,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and fine-tune the Habibi-TTS ALG checkpoint.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare", help="Create deterministic F5 train/validation CSVs.")
    prepare_parser.add_argument("--seed", type=int, default=42)
    remap_parser = subparsers.add_parser(
        "remap",
        help="Copy the existing train/validation CSVs with paths remapped to an external data root.",
    )
    remap_parser.add_argument("--audio-root", type=Path, required=True, help="Directory corresponding to project data/.")
    remap_parser.add_argument("--output-dir", type=Path, required=True, help="Separate destination for remapped CSV copies.")
    remap_parser.add_argument("--source-dir", type=Path, default=OUTPUT_DIR)
    smoke_parser = subparsers.add_parser(
        "smoke",
        help="Load the checkpoint and run one GPU forward pass without updating weights.",
    )
    smoke_parser.add_argument("--f5-root", type=Path, required=True)
    smoke_parser.add_argument("--checkpoint", type=Path, required=True)
    smoke_parser.add_argument("--data-dir", type=Path, default=OUTPUT_DIR)
    run_parser = subparsers.add_parser("run", help="Prepare F5 data and launch the official F5 trainer.")
    run_parser.add_argument("--f5-root", type=Path, required=True)
    run_parser.add_argument("--checkpoint", type=Path)
    run_parser.add_argument("--workers", type=int, default=4)
    run_parser.add_argument("--data-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    if args.command == "prepare":
        print(json.dumps(prepare(args.seed), ensure_ascii=False, indent=2))
    elif args.command == "remap":
        print(json.dumps(remap_manifests(args.audio_root, args.output_dir, args.source_dir), ensure_ascii=False, indent=2))
    elif args.command == "smoke":
        run_smoke_test(args.f5_root, args.checkpoint, args.data_dir)
    else:
        run_finetuning(args.f5_root, args.checkpoint, args.workers, args.data_dir)


if __name__ == "__main__":
    main()
