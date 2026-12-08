"""Train the unchanged VAE on expanded data or score frozen Animate models."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .animate import (
    FAMILIES,
    SEED,
    MotionVAE,
    analyze,
    dataset,
    fixed_motion,
    render_motion,
)
from .animate_final import DRAWS, METRICS, metrics, train_vae
from .animate_neural import GAINS, STEPS
from .animate_note import donor_descriptor, donor_sample, load_donors

BASE = Path("results/animate_final")
OUT = Path("results/animate_comparison")
DATA = Path("data/animate")


def read_set(path):
    with np.load(path) as archive:
        return archive["notes"].tolist(), archive["segments"]


def original_train():
    notes, wave = dataset()
    groups = json.loads((BASE / "summary.json").read_text())["splits"]["train"][
        "instruments"
    ]
    indices = [i for i, note in enumerate(notes) if note.rsplit("-", 2)[0] in groups]
    return [notes[i] for i in indices], wave[indices]


def fit_control(expanded):
    notes, wave = original_train()
    if expanded:
        extra_notes, extra_wave = read_set(DATA / "extra_train.npz")
        notes += extra_notes
        wave = np.concatenate((wave, extra_wave))
    residual, pitches, levels, families = [], [], [], []
    for note, audio in zip(notes, wave):
        midi = int(note.split("-")[-2])
        motion, slow = analyze(audio, midi)
        residual.append(motion)
        pitches.append(midi)
        levels.append(donor_descriptor(slow, midi)[1])
        families.append(note.split("_")[0])
    levels = np.array(levels)
    targets = np.stack(residual)
    scale = np.maximum(targets.std((0, 1)), 1e-5)
    condition = torch.tensor(
        np.column_stack(
            [
                (np.asarray(pitches) - 60) / 12,
                (levels - levels.mean()) / levels.std(),
                *(np.asarray(families) == family for family in FAMILIES),
            ]
        ),
        dtype=torch.float,
    )
    model = train_vae(targets, condition, np.arange(len(notes)), scale, steps=STEPS)
    path = OUT / ("expanded_vae.pt" if expanded else "original_vae.pt")
    state = {
        "weights": model.state_dict(),
        "scale": scale.tolist(),
        "families": FAMILIES,
        "log_rms_mean": float(levels.mean()),
        "log_rms_std": float(levels.std()),
    }
    predict = vae_sampler(state)
    all_notes, all_wave = dataset()
    dev_inst = json.loads((BASE / "summary.json").read_text())["splits"]["dev"][
        "instruments"
    ]
    metric_scale = np.array(torch.load(BASE / "model.pt", weights_only=True)["scale"])
    by_gain = {g: defaultdict(list) for g in GAINS}
    for i, (note, audio) in enumerate(zip(all_notes, all_wave)):
        inst, midi, _ = note.rsplit("-", 2)
        if inst not in dev_inst:
            continue
        pitch = int(midi)
        ref, slow = analyze(audio, pitch)
        for d in range(2):
            motion = predict(
                slow, pitch, inst.split("_")[0], np.random.default_rng([SEED, i, d])
            )
            for g in GAINS:
                scores = metrics(
                    audio,
                    ref,
                    render_motion(slow, motion, pitch, g),
                    pitch,
                    metric_scale,
                )
                by_gain[g][inst].append(np.mean([scores[k] for k in METRICS[:3]]))
    losses = {
        g: float(np.mean([np.mean(notes) for notes in v.values()]))
        for g, v in by_gain.items()
    }
    state["gain"] = min(losses, key=losses.get)
    torch.save(state, path)
    path.with_suffix(".json").write_text(
        json.dumps({"steps": STEPS, "dev": losses, "gain": state["gain"]}, indent=2)
    )


def vae_sampler(state):
    model = MotionVAE(len(FAMILIES) + 2)
    model.load_state_dict(state["weights"])
    model.eval()
    scale = np.array(state["scale"]) * state.get("gain", 1.0)

    def sample(slow, midi, family, rng):
        loud = donor_descriptor(slow, midi)[1]
        conditioning = torch.tensor(
            [
                [
                    (midi - 60) / 12,
                    (loud - state["log_rms_mean"]) / state["log_rms_std"],
                    *(f == family for f in FAMILIES),
                ]
            ],
            dtype=torch.float,
        )
        generator = torch.Generator().manual_seed(int(rng.integers(2**31)))
        with torch.no_grad():
            return (
                model.decode(torch.randn(1, 8, 16, generator=generator), conditioning)[
                    0
                ].T.numpy()
                * scale
            )

    return sample


def save_metrics(prefix, rows):
    with (OUT / f"{prefix}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["method"]][row["instrument"]].append([row[k] for k in METRICS])
    expected_notes = {r["note"] for r in rows}
    coverage = defaultdict(lambda: defaultdict(list))
    for row in rows:
        coverage[row["method"]][row["note"]].append(row["draw"])
    for method, per_note in coverage.items():
        expected_draws = [0] if method in ("flat", "oracle") else list(range(DRAWS))
        if set(per_note) != expected_notes or any(
            sorted(draws) != expected_draws for draws in per_note.values()
        ):
            raise ValueError(f"Incomplete paired observations for {method}")
    means = {
        m: np.stack([np.mean(groups[i], axis=0) for i in sorted(groups)])
        for m, groups in grouped.items()
    }
    n = len(next(iter(means.values())))
    draws = np.random.default_rng(SEED).integers(n, size=(10000, n))
    output = {}
    for method, values in means.items():
        entry = dict(zip(METRICS, values.mean(0)))
        entry["composite_differences"] = {}
        for baseline, controls in means.items():
            differences = values[:, -1] - controls[:, -1]
            entry["composite_differences"][baseline] = {
                "mean": differences.mean(),
                "paired_ci95": np.quantile(
                    differences[draws].mean(1), [0.025, 0.975]
                ).tolist(),
            }
        output[method] = entry
    (OUT / f"{prefix}.json").write_text(json.dumps(output, indent=2) + "\n")


def add_structured_models(methods):
    from .animate_upgrade import sample

    for fit in ("original", "expanded"):
        with np.load(Path("results/animate_upgrade", fit, "model.npz")) as checkpoint:
            bank = dict(checkpoint)

        def predict(slow, midi, family, rng, bank=bank):
            return sample(
                bank,
                donor_descriptor(slow, midi),
                family,
                rng,
                int(bank["k"]),
                float(bank["amount"]),
            )

        methods[f"structured_{fit}"] = predict


def score(prefix):
    bank = load_donors(BASE / "donors.npz")
    scale = np.array(torch.load(BASE / "model.pt", weights_only=True)["scale"])
    methods = {
        f"control_{fit}": vae_sampler(
            torch.load(OUT / f"{fit}_vae.pt", weights_only=True)
        )
        for fit in ("original", "expanded")
    }
    if prefix == "fresh":
        from .animate_neural import load_model, sample

        notes, wave = read_set(DATA / "fresh_test.npz")
        ids = list(range(len(notes)))
        methods["vae_original"] = vae_sampler(
            torch.load(BASE / "model.pt", weights_only=True)
        )
        for fit in ("original", "expanded"):
            predictor = load_model(Path("results/animate_neural", fit, "model.pt"))
            methods[f"refined_{fit}"] = lambda s, p, f, rng, model=predictor: sample(
                model, s, p, f, rng
            )
        add_structured_models(methods)
    else:
        all_notes, all_wave = dataset()
        groups = json.loads((BASE / "summary.json").read_text())["splits"]["test"][
            "instruments"
        ]
        ids = [i for i, n in enumerate(all_notes) if n.rsplit("-", 2)[0] in groups]
        notes, wave = [all_notes[i] for i in ids], all_wave[ids]
    rows = []
    if prefix == "original_test":
        prior_files = [(BASE / "test.csv", None)]
        for fit in ("original", "expanded"):
            prior_files.extend(
                [
                    (Path("results/animate_neural", fit, "test.csv"), f"refined_{fit}"),
                    (
                        Path("results/animate_upgrade", fit, "test.csv"),
                        f"structured_{fit}",
                    ),
                ]
            )
        for source, label in prior_files:
            with source.open() as stream:
                for saved in csv.DictReader(stream):
                    rows.append(
                        dict(
                            note=saved["note"],
                            instrument=saved["instrument"],
                            draw=int(saved["draw"]),
                            method=label
                            or (
                                "vae_original"
                                if saved["method"] == "vae"
                                else saved["method"]
                            ),
                            **{m: float(saved[m]) for m in METRICS},
                        )
                    )
    family_depths = {
        f: bank["residuals"][bank["families"] == f].std(1).mean(0) for f in FAMILIES
    }
    for idx, note, audio in zip(ids, notes, wave):
        instrument, pitch, _ = note.rsplit("-", 2)
        family = instrument.split("_")[0]
        pitch = int(pitch)
        ref, slow = analyze(audio, pitch)
        for draw in range(DRAWS):
            seed = [SEED, idx, draw]
            motions = {
                method: predict(slow, pitch, family, np.random.default_rng(seed))
                for method, predict in methods.items()
            }
            if prefix == "fresh":
                donor, _ = donor_sample(
                    slow, pitch, family, np.random.default_rng(seed), donors=bank
                )
                baseline_rng = np.random.default_rng(seed)
                baseline_rng.integers(
                    2**31
                )  # Match the original benchmark's draw order.
                motions["fixed"] = fixed_motion(baseline_rng, family_depths[family])
                motions["matched_fixed"] = fixed_motion(baseline_rng, donor.std(0))
                motions["donor"] = donor
                if draw == 0:
                    motions.update(flat=ref * 0, oracle=ref)
            for method, motion in motions.items():
                synth = render_motion(slow, motion, pitch)
                measured = metrics(audio, ref, synth, pitch, scale)
                measured["composite"] = np.mean([measured[k] for k in METRICS[:3]])
                rows.append(
                    dict(
                        note=note,
                        instrument=instrument,
                        draw=draw,
                        method=method,
                        **measured,
                    )
                )
    save_metrics(prefix, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("train_original", "train_expanded", "original_test", "fresh")
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage.startswith("train_"):
        fit_control(args.stage == "train_expanded")
    else:
        score(args.stage)


if __name__ == "__main__":
    main()
