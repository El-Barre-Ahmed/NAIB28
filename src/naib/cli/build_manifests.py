from __future__ import annotations

from naib.data.manifests import build_training_manifest, TRAINING_MANIFEST_PATH


def main() -> None:
    training = build_training_manifest()
    TRAINING_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    training.to_csv(TRAINING_MANIFEST_PATH, index=False)
    print(f"[ok] {TRAINING_MANIFEST_PATH.relative_to(TRAINING_MANIFEST_PATH.parents[2])}: {len(training)} unique audio rows")


if __name__ == "__main__":
    main()
