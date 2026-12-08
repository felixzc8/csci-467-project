"""Flatten an isolated sustain excerpt and add Animate motion."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .animate import FAMILIES, SEED, SR, analyze, render_motion
from .dsp import read_note

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "results/animate_final/donors.npz"


def donor_descriptor(slow, midi):
    flattened = render_motion(slow, 0, midi)
    log_rms = np.log(np.sqrt(np.mean(flattened**2)) + 1e-7)
    return np.r_[midi, log_rms, slow.mean(0)[:9]]


def load_donors(model_path=DEFAULT_MODEL):
    with np.load(model_path) as checkpoint:
        return {name: checkpoint[name] for name in checkpoint.files}


def donor_sample(slow, midi, family, rng, model_path=DEFAULT_MODEL, *, donors=None):
    if donors is None:
        donors = load_donors(model_path)
    descriptor = (donor_descriptor(slow, midi) - donors["mean"]) / donors["std"]
    candidates = np.flatnonzero(donors["families"] == family)
    if candidates.size == 0:
        raise ValueError(f"No donor motion for family {family!r}")
    distance = np.sum((donors["descriptors"][candidates] - descriptor) ** 2, axis=1)
    nearest = candidates[np.argsort(distance, kind="stable")[: int(donors["k"])]]
    index = rng.choice(nearest)
    return donors["amount"] * donors["residuals"][index], str(donors["notes"][index])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument(
        "--midi", type=int, required=True, choices=range(48, 79), metavar="48..78"
    )
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument(
        "--amount", type=float, default=1.0, help="motion strength from 0 to 1"
    )
    parser.add_argument(
        "--seed", type=int, default=SEED, help="nonnegative random seed"
    )
    parser.add_argument(
        "--sequence-index",
        type=int,
        default=0,
        help="dataset index for benchmark replay",
    )
    parser.add_argument(
        "--draw", type=int, default=0, help="draw index for benchmark replay"
    )
    parser.add_argument(
        "--method", choices=("donor", "neural", "spectral"), default="donor"
    )
    parser.add_argument(
        "--model", type=Path, help="override the checkpoint for the selected method"
    )
    args = parser.parse_args()
    if not 0 <= args.amount <= 1:
        parser.error("--amount must lie between 0 and 1")
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be a nonnegative signed 64-bit integer")
    if args.sequence_index < 0 or args.draw < 0:
        parser.error("--sequence-index and --draw must be nonnegative")
    audio, padded = read_note(args.input)
    _, slow = analyze(padded, args.midi)
    rng = np.random.default_rng([args.seed, args.sequence_index, args.draw])
    results = DEFAULT_MODEL.parents[1]
    if args.method == "neural":
        from .animate_neural import load_model, sample

        predictor = load_model(
            args.model or results / "animate_neural/expanded/model.pt"
        )
        motion = sample(predictor, slow, args.midi, args.family, rng)
    elif args.method == "spectral":
        from .animate_upgrade import sample

        with np.load(
            args.model or results / "animate_upgrade/expanded/model.npz"
        ) as archive:
            bank = dict(archive)
        motion = sample(
            bank,
            donor_descriptor(slow, args.midi),
            args.family,
            rng,
            int(bank["k"]),
            float(bank["amount"]),
        )
    else:
        motion, _ = donor_sample(
            slow, args.midi, args.family, rng, args.model or DEFAULT_MODEL
        )
    output = render_motion(slow, motion, args.midi, args.amount)
    wavfile.write(args.output, SR, output[: len(audio)].astype(np.float32))


if __name__ == "__main__":
    main()
