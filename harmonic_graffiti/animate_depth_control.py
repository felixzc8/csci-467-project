"""Replace neural motion with independently modulated channels at exactly the same depth."""

import csv
from pathlib import Path

import numpy as np
import torch

from .animate import SEED, analyze, dataset, fixed_motion, render_motion
from .animate_comparison import BASE, DATA, OUT, read_set, save_metrics
from .animate_final import DRAWS, METRICS, metrics
from .animate_neural import load_model, sample


def main():
    torch.set_num_threads(2)
    model = load_model(Path("results/animate_neural/expanded/model.pt"))
    scale = np.array(torch.load(BASE / "model.pt", weights_only=True)["scale"])
    for split in ("original_test", "fresh"):
        with (OUT / f"{split}.csv").open() as stream:
            rows = [
                dict(
                    note=r["note"],
                    instrument=r["instrument"],
                    draw=int(r["draw"]),
                    method="refined_expanded",
                    **{m: float(r[m]) for m in METRICS},
                )
                for r in csv.DictReader(stream)
                if r["method"] == "refined_expanded"
            ]
        expected = {r["note"] for r in rows}
        notes, recordings = (
            dataset() if split == "original_test" else read_set(DATA / "fresh_test.npz")
        )
        for i, (note, audio) in enumerate(zip(notes, recordings)):
            if note not in expected:
                continue
            inst, pitch, _ = note.rsplit("-", 2)
            midi = int(pitch)
            ref, slow = analyze(audio, midi)
            for draw in range(DRAWS):
                rng = np.random.default_rng([SEED, i, draw])
                neural = sample(model, slow, midi, inst.split("_")[0], rng)
                replacement = fixed_motion(rng, neural.std(0))
                synth = render_motion(slow, replacement, midi)
                scores = metrics(audio, ref, synth, midi, scale)
                scores["composite"] = np.mean([scores[m] for m in METRICS[:3]])
                rows.append(
                    dict(
                        note=note,
                        instrument=inst,
                        draw=draw,
                        method="neural_depth_fixed",
                        **scores,
                    )
                )
        save_metrics(f"{split}_depth_control", rows)


if __name__ == "__main__":
    main()
