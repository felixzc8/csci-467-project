"""Ablate refined VAE components and double the training budget on final splits."""

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .animate import SEED, MotionVAE, analyze, dataset, render_motion
from .animate_comparison import BASE, DATA, read_set
from .animate_final import DRAWS, METRICS, metrics
from .animate_neural import GAINS, STEPS, DepthVAE, features, save_rows, statistics

OUT = Path("results/animate_ablation")
VARIANTS = ("joint", "refined", "without_levels", "without_depth", "without_note_loss")
BUDGETS = (STEPS, 2 * STEPS)


def prepare(notes, wave, indices):
    ids = [n.rsplit("-", 2)[0] for n in notes]
    midi = np.array([int(n.split("-")[-2]) for n in notes])
    residual, slow = map(np.stack, zip(*(analyze(y, p) for y, p in zip(wave, midi))))
    descriptor = np.stack(
        [features(s, p, inst.split("_")[0]) for s, p, inst in zip(slow, midi, ids)]
    )
    return {
        "notes": notes,
        "ids": ids,
        "midi": midi,
        "residual": residual,
        "slow": slow,
        "features": descriptor,
        "wave": wave,
        "indices": indices,
    }


def conditions(variant, fit, evaluation):
    pitch_loudness_family = np.r_[0:2, 11 : fit.shape[1]]
    if variant == "joint":
        raw = evaluation[:, pitch_loudness_family].copy()
        raw[:, 0] = (raw[:, 0] - 60) / 12
        raw[:, 1] = (raw[:, 1] - fit[:, 1].mean()) / fit[:, 1].std()
    else:
        raw = (evaluation - fit.mean(0)) / fit.std(0).clip(1e-5)
        if variant == "without_levels":
            raw = raw[:, pitch_loudness_family]
    return torch.tensor(raw, dtype=torch.float32)


def architecture(variant):
    return MotionVAE if variant in ("joint", "without_depth") else DepthVAE


def batch_covariance(values):
    return (values @ values.transpose(1, 2)).mean(0) / values.shape[-1]


def train(variant, train_features, residual, scale):
    condition = conditions(variant, train_features, train_features)
    x = torch.tensor((residual / scale).transpose(0, 2, 1), dtype=torch.float)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = architecture(variant)(condition.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    budget = BUDGETS if variant in ("refined", "joint") else BUDGETS[:1]
    for step in range(1, max(budget) + 1):
        indices = rng.choice(len(x), 48)
        target, cond = x[indices], condition[indices]
        pred, kl = model(target, cond)
        prior = model.decode(torch.randn(len(indices), 8, 16), cond)
        if variant in ("joint", "without_note_loss"):
            penalty = (
                0.5 * (batch_covariance(prior) - batch_covariance(target)).abs().mean()
            )
        else:
            paired = zip(statistics(prior), statistics(target))
            penalty = sum((a - b).abs().mean() for a, b in paired)
        loss = (target - pred).square().mean() + 0.15 * kl + penalty
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in budget:
            torch.save(model.state_dict(), OUT / f"{variant}_{step}.pt")
    return budget


@torch.no_grad()
def evaluate(variant, budget, fit_features, scale, metric_scale, data, draws, gains):
    cond = conditions(variant, fit_features, data["features"])
    model = architecture(variant)(cond.shape[1])
    model.load_state_dict(torch.load(OUT / f"{variant}_{budget}.pt", weights_only=True))
    model.eval()
    for i, note in enumerate(data["notes"]):
        pitch = data["midi"][i]
        for draw in range(draws):
            rng = np.random.default_rng([SEED, int(data["indices"][i]), draw])
            gen = torch.Generator().manual_seed(int(rng.integers(2**31)))
            motion = (
                model.decode(torch.randn(1, 8, 16, generator=gen), cond[i : i + 1])[
                    0
                ].T.numpy()
                * scale
            )
            for gain in gains:
                y = render_motion(data["slow"][i], motion, pitch, gain)
                score = metrics(
                    data["wave"][i], data["residual"][i], y, pitch, metric_scale
                )
                score["composite"] = np.mean([score[m] for m in METRICS[:3]])
                yield dict(
                    variant=variant,
                    updates=budget,
                    gain=gain,
                    note=note,
                    instrument=data["ids"][i],
                    draw=draw,
                    **score,
                )


def fit_and_select(job):
    variant, fit_features, residual, scale, metric_scale, dev = job
    torch.set_num_threads(2)
    budgets = train(variant, fit_features, residual, scale)
    candidates = []
    for budget in budgets:
        groups = defaultdict(lambda: defaultdict(list))
        for row in evaluate(
            variant, budget, fit_features, scale, metric_scale, dev, 2, GAINS
        ):
            groups[row["gain"]][row["instrument"]].append(row["composite"])
        for gain, instruments in groups.items():
            score = np.mean([np.mean(v) for v in instruments.values()])
            candidates.append(
                {
                    "variant": variant,
                    "updates": budget,
                    "gain": gain,
                    "composite": score,
                }
            )
    print(f"Development complete for {variant}", flush=True)
    return candidates


def score_test(job):
    variant, budget, gain, fit_features, scale, metric_scale, test = job
    torch.set_num_threads(2)
    rows = list(
        evaluate(
            variant, budget, fit_features, scale, metric_scale, test, DRAWS, [gain]
        )
    )
    print(f"Test complete for {variant} at {budget} updates", flush=True)
    return rows


def summarize(test_rows):
    groups = defaultdict(list)
    for row in test_rows:
        key = row["variant"], row["updates"], row["instrument"]
        groups[key].append([row[m] for m in METRICS])
    estimates = defaultdict(dict)
    instruments = []
    for (variant, budget, inst), rows in sorted(groups.items()):
        values = np.mean(rows, axis=0)
        estimates[f"{variant}_{budget}"][inst] = values
        instruments.append(
            dict(
                variant=variant,
                updates=budget,
                instrument=inst,
                **dict(zip(METRICS, values)),
            )
        )
    save_rows(OUT / "instruments.csv", instruments)
    ids = sorted(next(iter(estimates.values())))
    bootstrap = np.random.default_rng(SEED).integers(len(ids), size=(10000, len(ids)))
    matrices = {k: np.stack([v[i] for i in ids]) for k, v in estimates.items()}
    summary = {}
    for label, values in matrices.items():
        summary[label] = {
            "metrics": dict(zip(METRICS, values.mean(0))),
            "paired_differences": {},
        }
        for other, control in matrices.items():
            dif = values - control
            interval = np.quantile(dif[bootstrap].mean(1), [0.025, 0.975], axis=0).T
            summary[label]["paired_differences"][other] = {
                metric: {"mean": mean, "ci95": ci.tolist()}
                for metric, mean, ci in zip(METRICS, dif.mean(0), interval)
            }
    return summary


def write_protocol(workers):
    interpreter = Path(sys.executable)
    if interpreter.is_relative_to(Path.cwd()):
        interpreter = interpreter.relative_to(Path.cwd())
    protocol = {
        "command": f"{interpreter} -m harmonic_graffiti.animate_ablation --workers {workers}",
        "budgets": list(BUDGETS),
        "variants": {
            "joint": "Original seven conditions, joint decoder, batch covariance loss.",
            "refined": "Sixteen conditions, normalized contour plus predicted depths, per-note depth/correlation/lag loss.",
            "without_levels": "Refined with the eight mean log harmonic levels and one mean log noise level removed from conditioning.",
            "without_depth": "Refined with the joint decoder in place of contour normalization and the explicit depth head.",
            "without_note_loss": "Refined with 0.5 times the original batch covariance loss in place of the per-note statistical loss.",
        },
        "optimizer": "Adam, learning rate 0.002, batch size 48",
        "gains": list(GAINS),
        "seed": SEED,
        "dev_draws": 2,
        "test_draws": DRAWS,
        "bootstrap_draws": 10000,
        "bootstrap_unit": "instrument",
        "selection": "Lowest equal-instrument development composite. Select gain separately for each budget; select budget by the same development criterion for joint and refined.",
        "test": "Final fresh_test.npz. All development-selected gains reported as fixed-budget sensitivity checks.",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


def run(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    notes, wave = dataset()
    splits = json.loads((BASE / "summary.json").read_text())["splits"]
    split_ids = {
        k: np.where(np.isin([n.rsplit("-", 2)[0] for n in notes], v["instruments"]))[0]
        for k, v in splits.items()
    }
    original = split_ids["train"]
    extra_notes, extra_audio = read_set(DATA / "extra_train.npz")
    train_notes = [notes[i] for i in original] + extra_notes
    train_audio = np.concatenate([wave[original], extra_audio])
    fit = prepare(train_notes, train_audio, np.arange(len(train_notes)))
    dev = prepare(
        [notes[i] for i in split_ids["dev"]], wave[split_ids["dev"]], split_ids["dev"]
    )
    scale = fit["residual"].std((0, 1)).clip(1e-5)
    metric_scale = fit["residual"][: len(original)].std((0, 1)).clip(1e-5)
    write_protocol(workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [
            (v, fit["features"], fit["residual"], scale, metric_scale, dev)
            for v in VARIANTS
        ]
        dev_rows = [r for batch in pool.map(fit_and_select, jobs) for r in batch]
        save_rows(OUT / "dev.csv", dev_rows)
        selected = {
            variant: min(
                (r for r in dev_rows if r["variant"] == variant),
                key=lambda r: r["composite"],
            )
            for variant in VARIANTS
        }
        settings = {}
        for r in dev_rows:
            k = r["variant"], r["updates"]
            if k not in settings or settings[k]["composite"] > r["composite"]:
                settings[k] = r
        (OUT / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")
        test_notes, test_audio = read_set(DATA / "fresh_test.npz")
        test = prepare(test_notes, test_audio, np.arange(len(test_notes)))
        for a, b in ((fit, dev), (fit, test), (dev, test)):
            if set(a["ids"]) & set(b["ids"]):
                raise ValueError("Overlapping instruments between evaluation splits")
        jobs = [
            (v, b, r["gain"], fit["features"], scale, metric_scale, test)
            for (v, b), r in settings.items()
        ]
        test_rows = [r for batch in pool.map(score_test, jobs) for r in batch]
    save_rows(OUT / "test.csv", test_rows)
    summary = {
        "splits": {
            k: {"notes": len(d["notes"]), "instruments": len(set(d["ids"]))}
            for k, d in (("train", fit), ("dev", dev), ("test", test))
        },
        "selected": selected,
        "fixed_budget_results": summarize(test_rows),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args().workers)
