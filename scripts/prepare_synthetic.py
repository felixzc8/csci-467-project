"""Expand the published synthetic recordings and labels into analyzer inputs."""
import json
from pathlib import Path

import numpy as np

from harmonic_graffiti.dsp import features

DATA = Path("data/main")


def main():
    metadata = json.loads((DATA / "metadata.json").read_text())
    with np.load(DATA / "recordings_and_targets.npz") as bundle:
        audio, targets = bundle["audio"], bundle["targets"]
    inputs = np.stack([features(y, row["f0"]) for y, row in zip(audio, metadata, strict=True)])
    np.savez_compressed(DATA / "dataset.npz", audio=audio, targets=targets, features=inputs)


if __name__ == "__main__":
    main()
