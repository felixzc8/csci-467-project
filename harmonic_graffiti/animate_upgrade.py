"""Fit and evaluate a conditional cross-spectral prior on extracted sustain motion."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.fft import dct, idct

from .animate import SEED, analyze, dataset, render_motion
from .animate_final import DRAWS, METRICS, metrics
from .animate_note import donor_descriptor

OUT = Path("results/animate_upgrade")
BASE = Path("results/animate_final")


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def fit_bank(slow, residuals, midi, families):
    desc = np.stack([donor_descriptor(s, p) for s, p in zip(slow, midi)])
    depth = np.maximum(residuals.std(axis=1), 1e-6)
    return {
        "descriptors": desc,
        "scale": np.maximum(desc.std(0), 1e-5),
        "families": families,
        "log_depth": np.log(depth),
        "spectrum": dct(residuals / depth[:, None, :], axis=1, norm="ortho").astype(
            np.float32
        ),
    }


def sample(bank, descriptor, family, rng, k, amount):
    pool = np.flatnonzero(bank["families"] == family)
    dist = np.mean(
        ((bank["descriptors"][pool] - descriptor) / bank["scale"]) ** 2, axis=1
    )
    idx = pool[np.argsort(dist, kind="stable")[:k]]
    spectral = bank["spectrum"][idx]
    mean = spectral.mean(axis=0)
    # One shared Gaussian weight per neighbor and frequency preserves cross-channel covariance.
    weights = rng.standard_normal((*spectral.shape[:2], 1))
    coeff = mean + ((spectral - mean) * weights).sum(0) / np.sqrt(len(idx))
    motion = idct(coeff, axis=0, norm="ortho")
    motion -= motion.mean(0)
    depth = np.exp(np.median(bank["log_depth"][idx], axis=0))
    return amount * depth * motion / np.maximum(motion.std(0), 1e-6)


def sample_motion(slow, midi, family, seed, model_path):
    """Generate motion for a flattened sustain using a saved spectral prior."""
    with np.load(model_path) as bank:
        return sample(
            bank,
            donor_descriptor(slow, midi),
            family,
            np.random.default_rng(seed),
            int(bank["k"]),
            float(bank["amount"]),
        )


def evaluate(
    indices,
    draws,
    notes,
    wave,
    slow,
    residual,
    midi,
    families,
    desc,
    bank,
    scale,
    k,
    amount,
):
    rows = []
    for i in indices:
        for d in range(draws):
            motion = sample(
                bank,
                desc[i],
                families[i],
                np.random.default_rng([SEED, int(i), d]),
                k,
                amount,
            )
            y = render_motion(slow[i], motion, midi[i])
            scores = metrics(wave[i], residual[i], y, midi[i], scale)
            scores["composite"] = float(np.mean([scores[m] for m in METRICS[:3]]))
            rows.append(
                dict(
                    note=notes[i],
                    instrument=notes[i].rsplit("-", 2)[0],
                    draw=d,
                    **scores,
                )
            )
    return rows


def means(rows, instruments):
    return np.array(
        [
            [
                np.mean([float(r[m]) for r in rows if r["instrument"] == inst])
                for m in METRICS
            ]
            for inst in instruments
        ]
    )


def run(expanded):
    root = OUT / ("expanded" if expanded else "original")
    root.mkdir(parents=True, exist_ok=True)
    notes, wave = dataset()
    splits = json.loads((BASE / "summary.json").read_text())["splits"]
    inst = np.array([n.rsplit("-", 2)[0] for n in notes])
    train, dev, test = [
        np.flatnonzero(np.isin(inst, splits[s]["instruments"]))
        for s in ("train", "dev", "test")
    ]
    midi = np.array([int(n.split("-")[-2]) for n in notes])
    families = np.array([n.split("_")[0] for n in notes])
    residual, slow = map(np.stack, zip(*(analyze(y, p) for y, p in zip(wave, midi))))
    scale = np.maximum(residual[train].std((0, 1)), 1e-5)
    tr, ts, tp, tf = residual[train], slow[train], midi[train], families[train]
    train_notes = np.array(notes)[train]
    if expanded:
        with np.load("data/animate/extra_train.npz") as extra:
            names = extra["notes"]
            if {n.rsplit("-", 2)[0] for n in names} & set(inst):
                raise ValueError("Expanded instruments overlap original benchmark")
            pitches = np.array([int(n.split("-")[-2]) for n in names])
            er, es = map(
                np.stack,
                zip(*(analyze(y, p) for y, p in zip(extra["segments"], pitches))),
            )
        tr, ts = np.concatenate([tr, er]), np.concatenate([ts, es])
        tp, tf = np.r_[tp, pitches], np.r_[tf, [n.split("_")[0] for n in names]]
        train_notes = np.r_[train_notes, names]
    bank = fit_bank(ts, tr, tp, tf)
    desc = np.stack([donor_descriptor(s, p) for s, p in zip(slow, midi)])
    args = notes, wave, slow, residual, midi, families, desc, bank, scale
    if expanded:
        selection = json.loads((OUT / "original/summary.json").read_text())["selected"]
    else:
        candidates = []
        for k in (4, 12, 32):
            for amount in (0.45, 0.7, 1.0):
                rows = evaluate(dev, 2, *args, k, amount)
                score = means(rows, splits["dev"]["instruments"])[:, -1].mean()
                candidates.append({"k": k, "amount": amount, "composite": score})
        write_rows(root / "dev.csv", candidates)
        selection = min(candidates, key=lambda c: c["composite"])
    np.savez_compressed(
        root / "model.npz",
        **bank,
        notes=train_notes,
        k=selection["k"],
        amount=selection["amount"],
    )
    rows = evaluate(test, DRAWS, *args, selection["k"], selection["amount"])
    write_rows(root / "test.csv", rows)
    instruments = splits["test"]["instruments"]
    current = means(rows, instruments)
    with (BASE / "test.csv").open() as f:
        baseline = list(csv.DictReader(f))
    comps = {
        m: means([r for r in baseline if r["method"] == m], instruments)
        for m in sorted({r["method"] for r in baseline})
    }
    if expanded:
        with (OUT / "original/test.csv").open() as f:
            comps["original_spectral"] = means(list(csv.DictReader(f)), instruments)
    samples = np.random.default_rng(SEED).integers(
        len(instruments), size=(10000, len(instruments))
    )
    contrasts = {}
    for name, ref in comps.items():
        diff = current - ref
        low, high = np.quantile(diff[samples].mean(axis=1), [0.025, 0.975], axis=0)
        contrasts[name] = {
            m: {"delta": d, "low": l, "high": h}
            for m, d, l, h in zip(METRICS, diff.mean(0), low, high)
        }
    summary = {
        "selected": selection,
        "train_notes": len(tr),
        "train_instruments": len({n.rsplit("-", 2)[0] for n in train_notes}),
        "test_notes": len(test),
        "draws": DRAWS,
        "estimates": dict(zip(METRICS, current.mean(0))),
        "contrasts": contrasts,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_rows(
        root / "instruments.csv",
        [
            dict(instrument=i, **dict(zip(METRICS, s)))
            for i, s in zip(instruments, current)
        ],
    )
    print(root, summary["estimates"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true")
    run(parser.parse_args().expanded)
