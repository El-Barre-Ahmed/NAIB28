#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    args = parser.parse_args()
    path = Path(args.audio)
    if not path.exists():
        raise SystemExit(f"Generated audio does not exist: {path}")

    info = sf.info(path)
    audio, sample_rate = sf.read(path, always_2d=True, dtype="float32")
    mono = audio.mean(axis=1)
    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2) + 1e-12))
    frame_size = max(1, int(0.02 * sample_rate))
    n = len(mono) // frame_size
    frames = mono[:n * frame_size].reshape(n, frame_size)
    frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    silence_fraction = float(np.mean(frame_rms < 10 ** (-40 / 20)))
    clipping_fraction = float(np.mean(np.abs(mono) >= 0.999))

    print(json.dumps({
        "path": str(path),
        "duration_seconds": round(float(info.duration), 4),
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 4),
        "rms_dbfs": round(20 * np.log10(max(rms, 1e-9)), 4),
        "silence_fraction": round(silence_fraction, 4),
        "clipping_fraction": round(clipping_fraction, 4),
    }, indent=2))


if __name__ == "__main__":
    main()
