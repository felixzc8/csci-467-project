"""Train and evaluate a depth-factorized conditional motion VAE on sustain notes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn

from .animate import FAMILIES, SEED, MotionVAE, analyze, dataset, render_motion
from .animate_final import DRAWS, METRICS, metrics
from .animate_note import donor_descriptor
from .dsp import SR

ROOT = Path("results/animate_neural")
GAINS = (0.35, 0.65, 1.0, 1.4)
STEPS = 800


class DepthVAE(MotionVAE):
    def __init__(self, conditions):
        super().__init__(conditions)
        self.depth = nn.Sequential(
            nn.Linear(conditions, 32), nn.GELU(), nn.Linear(32, 10)
        )

    def decode(self, z, condition):
        signal = super().decode(z, condition)
        contour = signal / signal.square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
        depth = self.depth(condition).clamp(-6, 3).exp()
        return contour * depth.unsqueeze(-1)


def features(slow, midi, family):
    return np.r_[donor_descriptor(slow, midi), [family == f for f in FAMILIES]]


def load_model(path):
    """Restore the convolutional decoder and its training-set normalizers on CPU."""
    params = torch.load(path, weights_only=True, map_location="cpu")
    model = DepthVAE(len(params["mean"]))
    model.load_state_dict(params["weights"])
    return model.eval(), params


@torch.no_grad()
def sample(predictor, slow, midi, family, rng):
    """Draw a calibrated [64 frames, 10 channels] residual in physical control units."""
    model, params = predictor
    cond = (features(slow, midi, family) - params["mean"]) / params["std"]
    generator = torch.Generator().manual_seed(int(rng.integers(2**31)))
    z = torch.randn(1, 8, 16, generator=generator)
    pred = model.decode(z, torch.tensor(cond[None], dtype=torch.float32))
    return pred[0].T.numpy() * params["scale"] * params["gain"]


def statistics(x):
    depth = x.square().mean(-1).clamp_min(1e-8).sqrt()
    normalized = x / depth.unsqueeze(-1)
    corr = normalized @ normalized.transpose(1, 2) / x.shape[-1]
    lag = torch.stack(
        [
            (normalized[:, :, shift:] * normalized[:, :, :-shift]).sum(-1) / x.shape[-1]
            for shift in (1, 2, 4, 8)
        ]
    )
    return depth.log(), corr, lag


def train(x, condition):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = DepthVAE(condition.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    for _ in range(STEPS):
        idx = rng.choice(len(x), 48)
        target, cond = x[idx], condition[idx]
        pred, kl = model(target, cond)
        prior = model.decode(torch.randn(len(idx), 8, 16), cond)
        stats = zip(statistics(prior), statistics(target))
        errors = [(a - b).abs().mean() for a, b in stats]
        loss = (target - pred).square().mean() + 0.15 * kl + sum(errors)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def save_rows(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(expanded):
    torch.set_num_threads(2)
    out = ROOT / ("expanded" if expanded else "original")
    examples = out / "examples"
    examples.mkdir(exist_ok=True, parents=True)
    notes, wave = dataset()
    ids = np.array([s.rsplit("-", 2)[0] for s in notes])
    family = np.array([s.split("_")[0] for s in ids])
    groups = [sorted(set(ids[family == f])) for f in FAMILIES]
    dev = np.flatnonzero(np.isin(ids, [g[-2] for g in groups]))
    test = np.flatnonzero(np.isin(ids, [g[-1] for g in groups]))
    fit = np.flatnonzero(~np.isin(np.arange(len(notes)), np.r_[dev, test]))
    if expanded:
        with np.load("data/animate/extra_train.npz") as extra:
            extra_names = extra["notes"].tolist()
            extra_ids = [s.rsplit("-", 2)[0] for s in extra_names]
            assert set(extra_ids).isdisjoint(ids)
            fit = np.r_[fit, np.arange(len(notes), len(notes) + len(extra_names))]
            wave = np.concatenate([wave, extra["segments"]])
            notes += extra_names
            family = np.r_[family, [s.split("_")[0] for s in extra_names]]
    midi = np.array([int(s.split("-")[-2]) for s in notes])
    residual, slow = map(np.stack, zip(*(analyze(y, p) for y, p in zip(wave, midi))))
    feat = np.stack([features(s, p, f) for s, p, f in zip(slow, midi, family)])
    mean, std = feat[fit].mean(0), feat[fit].std(0).clip(1e-5)
    scale = residual[fit].std((0, 1)).clip(1e-5)
    # Use the original training scale for every model's benchmark depth error.
    orig_fit = fit[fit < len(ids)]
    metric_scale = residual[orig_fit].std((0, 1)).clip(1e-5)
    x = torch.tensor((residual[fit] / scale).transpose(0, 2, 1), dtype=torch.float32)
    condition = torch.tensor((feat[fit] - mean) / std, dtype=torch.float32)
    model = train(x, condition)
    params = {
        "weights": model.state_dict(),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "scale": scale.tolist(),
        "gain": 1.0,
        "families": FAMILIES,
    }
    predictor = model, params

    def evaluate(i, d, gains):
        motion = sample(
            predictor,
            slow[i],
            midi[i],
            family[i],
            np.random.default_rng([SEED, int(i), d]),
        )
        for gain in gains:
            y = render_motion(slow[i], motion, midi[i], gain)
            m = metrics(wave[i], residual[i], y, midi[i], metric_scale)
            m["composite"] = float(np.mean([m[n] for n in METRICS[:3]]))
            yield gain, m, y

    scores = {g: {} for g in GAINS}
    for i in dev:
        for d in range(2):
            for g, m, _ in evaluate(i, d, GAINS):
                scores[g].setdefault(ids[i], []).append(m["composite"])
    dev_rows = [
        {"gain": g, "composite": float(np.mean([np.mean(v) for v in inst.values()]))}
        for g, inst in scores.items()
    ]
    save_rows(out / "dev.csv", dev_rows)
    params["gain"] = min(dev_rows, key=lambda r: r["composite"])["gain"]
    torch.save(params, out / "model.pt")
    predictor = load_model(out / "model.pt")
    sample_ids = {
        min(
            test[family[test] == f],
            key=lambda i: (
                abs(midi[i] - 60),
                abs(int(notes[i].split("-")[-1]) - 80),
                notes[i],
            ),
        )
        for f in FAMILIES
    }
    rows = []
    for i in test:
        for d in range(DRAWS):
            _, m, y = next(evaluate(i, d, [1.0]))
            rows.append(
                dict(
                    note=notes[i],
                    instrument=ids[i],
                    family=family[i],
                    draw=d,
                    method="refined",
                    **m,
                )
            )
            if i in sample_ids and d == 0:
                gain = 0.9 / max(np.abs(wave[i]).max(), np.abs(y).max())
                for label, signal in [("reference", wave[i]), ("refined", y)]:
                    sf.write(examples / f"{notes[i]}_{label}.wav", gain * signal, SR)
    save_rows(out / "test.csv", rows)
    with Path("results/animate_final/test.csv").open() as file:
        rows.extend(csv.DictReader(file))
    instruments = sorted(set(ids[test]))
    estimates, groups = {}, []
    indices = np.random.default_rng(SEED).integers(
        len(instruments), size=(10000, len(instruments))
    )
    for method in (
        "refined",
        "vae",
        "fixed",
        "flat",
        "donor",
        "matched_fixed",
        "oracle",
    ):
        vals = []
        for inst in instruments:
            group = [
                r for r in rows if r["method"] == method and r["instrument"] == inst
            ]
            vals.append([np.mean([float(r[n]) for r in group]) for n in METRICS])
            groups.append(
                dict(instrument=inst, method=method, **dict(zip(METRICS, vals[-1])))
            )
        estimates[method] = np.array(vals)
    save_rows(out / "instruments.csv", groups)
    summary = {
        "train_notes": len(fit),
        "train_instruments": len({notes[i].rsplit("-", 2)[0] for i in fit}),
        "dev_notes": len(dev),
        "test_notes": len(test),
        "updates": STEPS,
        "gain": params["gain"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "dev": dev_rows,
        "metrics": {m: dict(zip(METRICS, v.mean(0))) for m, v in estimates.items()},
        "ci_refined_minus": {
            m: dict(
                zip(
                    METRICS,
                    np.quantile(
                        (estimates["refined"] - v)[indices].mean(1),
                        [0.025, 0.975],
                        axis=0,
                    ).T.tolist(),
                )
            )
            for m, v in estimates.items()
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true")
    run(parser.parse_args().expanded)
