"""Evaluate stochastic motion from reanalyzed waveform renders."""

import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.io import wavfile

from .animate import (
    FAMILIES,
    SEED,
    MotionVAE,
    analyze,
    dataset,
    fixed_motion,
    motion_stats,
    render_motion,
)
from .animate_note import donor_descriptor, donor_sample, load_donors
from .dsp import SR

OUT = Path("results/animate_final")
METRICS = (
    "corr",
    "lag",
    "depth",
    "pitch_depth",
    "envelope_db",
    "interior_corr",
    "interior_lag",
    "composite",
)
DRAWS = 4


def train_vae(residual, condition, train, scale, *, steps=550):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    x = torch.tensor((residual / scale).transpose(0, 2, 1), dtype=torch.float)
    model = MotionVAE(condition.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    for _ in range(steps):
        idx = rng.choice(train, 48)
        target, cond = x[idx], condition[idx]
        pred, kl = model(target, cond)
        prior = model.decode(torch.randn(len(idx), 8, 16), cond)

        def cov(a):
            return (a @ a.transpose(1, 2)).mean(0) / a.shape[-1]

        moment = (cov(prior) - cov(target)).abs().mean()
        loss = (target - pred).square().mean() + 0.15 * kl + 0.5 * moment
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def envelope(y):
    from scipy.ndimage import gaussian_filter1d

    return 10 * np.log10(gaussian_filter1d((y.reshape(64, -1) ** 2).mean(1), 6) + 1e-10)


def metrics(reference, residual, y, pitch, scale):
    r, _ = analyze(y, pitch)
    c, l = motion_stats(r)
    cref, lref = motion_stats(residual)
    interior_c, interior_l = motion_stats(r[4:-4])
    reference_c, reference_l = motion_stats(residual[4:-4])
    return dict(
        zip(
            METRICS[:-1],
            map(
                float,
                [
                    abs(c - cref).mean(),
                    abs(l - lref).mean(),
                    (abs(r.std(0) - residual.std(0)) / scale).mean(),
                    abs(r[:, -1].std() - residual[:, -1].std()),
                    abs(envelope(y) - envelope(reference)).mean(),
                    abs(interior_c - reference_c).mean(),
                    abs(interior_l - reference_l).mean(),
                ],
            ),
        )
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    notes, wave = dataset()
    ids = np.array([s.rsplit("-", 2)[0] for s in notes])
    fam = np.array([s.split("_")[0] for s in ids])
    groups = [sorted(set(ids[fam == f])) for f in FAMILIES]
    dev = np.flatnonzero(np.isin(ids, [g[-2] for g in groups]))
    test = np.flatnonzero(np.isin(ids, [g[-1] for g in groups]))
    train = np.flatnonzero(~np.isin(np.arange(len(notes)), np.r_[dev, test]))
    midi = np.array([int(s.split("-")[-2]) for s in notes])
    residual, slow = map(np.stack, zip(*(analyze(y, p) for y, p in zip(wave, midi))))
    desc = np.stack([donor_descriptor(s, p) for s, p in zip(slow, midi)])
    loud = desc[:, 1]
    mean = desc[train].mean(0)
    std = np.maximum(desc[train].std(0), 1e-5)
    desc = (desc - mean) / std
    scale = np.maximum(residual[train].std((0, 1)), 1e-5)
    condition = torch.tensor(
        np.column_stack(
            [
                (midi - 60) / 12,
                (loud - loud[train].mean()) / loud[train].std(),
                *(fam == f for f in FAMILIES),
            ]
        ),
        dtype=torch.float,
    )
    model = train_vae(residual, condition, train, scale)
    torch.save(
        {
            "weights": model.state_dict(),
            "scale": scale.tolist(),
            "families": FAMILIES,
            "log_rms_mean": float(loud[train].mean()),
            "log_rms_std": float(loud[train].std()),
        },
        OUT / "model.pt",
    )

    def neighbors(i):
        pool = train[fam[train] == fam[i]]
        return pool[np.argsort(((desc[pool] - desc[i]) ** 2).mean(1), kind="stable")]

    def donor(i, draw, k):
        rng = np.random.default_rng([SEED, int(i), draw])
        return rng.choice(neighbors(i)[:k])

    candidates = []
    for k in (1, 4, 12):
        for amount in (0.65, 1.0, 1.4):
            by_inst = {}
            for i in dev:
                for d in range(2):
                    y = render_motion(
                        slow[i], residual[donor(i, d, k)], midi[i], amount
                    )
                    m = metrics(wave[i], residual[i], y, midi[i], scale)
                    by_inst.setdefault(ids[i], []).append(
                        np.mean([m[n] for n in METRICS[:3]])
                    )
            candidates.append(
                {
                    "k": k,
                    "amount": amount,
                    "score": float(np.mean([np.mean(v) for v in by_inst.values()])),
                }
            )
    write_csv("dev.csv", candidates)
    best = min(candidates, key=lambda c: c["score"])
    np.savez_compressed(
        OUT / "donors.npz",
        descriptors=desc[train],
        mean=mean,
        std=std,
        families=fam[train],
        residuals=residual[train],
        notes=np.asarray(notes)[train],
        k=best["k"],
        amount=best["amount"],
    )
    donor_bank = load_donors(OUT / "donors.npz")
    rows = []
    examples = OUT / "examples"
    examples.mkdir(exist_ok=True)
    example_ids = {
        min(
            test[fam[test] == f],
            key=lambda i: (
                abs(midi[i] - 60),
                abs(int(notes[i].split("-")[-1]) - 80),
                notes[i],
            ),
        )
        for f in FAMILIES
    }
    traces = {}
    for i in test:
        family_train = train[fam[train] == fam[i]]
        fixed_depth = residual[family_train].std(1).mean(0)
        signals = {"reference": wave[i]}
        for draw in range(DRAWS):
            rng = np.random.default_rng([SEED, int(i), draw])
            gen = torch.Generator().manual_seed(int(rng.integers(2**31)))
            with torch.no_grad():
                vae = (
                    model.decode(
                        torch.randn(1, 8, 16, generator=gen), condition[i : i + 1]
                    )[0].T.numpy()
                    * scale
                )
            motion, source = donor_sample(
                slow[i],
                midi[i],
                fam[i],
                np.random.default_rng([SEED, int(i), draw]),
                donors=donor_bank,
            )
            motions = {
                "fixed": fixed_motion(rng, fixed_depth),
                "vae": vae,
                "donor": motion,
                "matched_fixed": fixed_motion(rng, motion.std(0)),
            }
            if draw == 0:
                motions.update(flat=residual[i] * 0, oracle=residual[i])
            for label, motion in motions.items():
                y = render_motion(slow[i], motion, midi[i])
                rows.append(
                    dict(
                        note=notes[i],
                        dataset_index=int(i),
                        instrument=ids[i],
                        family=fam[i],
                        draw=draw,
                        method=label,
                        donor=source if label in ("donor", "matched_fixed") else "",
                        **metrics(wave[i], residual[i], y, midi[i], scale),
                    )
                )
                if i in example_ids and draw == 0:
                    signals[label] = y
        if i in example_ids:
            gain = 0.9 / max(abs(y).max() for y in signals.values())
            wavfile.write(examples / f"{notes[i]}_input.wav", SR, wave[i])
            for label, y in signals.items():
                sf.write(
                    examples / f"{notes[i]}_{label}.wav", y * gain, SR, subtype="FLOAT"
                )
                traces[f"{notes[i]}_{label}"] = analyze(y, midi[i])[0]
    np.savez_compressed(OUT / "traces.npz", **traces)
    splits = {
        s: {"notes": len(idx), "instruments": sorted(set(ids[idx]))}
        for s, idx in [("train", train), ("dev", dev), ("test", test)]
    }
    summarize(rows, splits, best)


def summarize(rows, splits, best):
    for row in rows:
        row["composite"] = np.mean([row[n] for n in METRICS[:3]])
    write_csv("test.csv", rows)
    grouped = []
    for inst in splits["test"]["instruments"]:
        for method in ("flat", "fixed", "matched_fixed", "vae", "donor", "oracle"):
            sample = [
                r for r in rows if r["instrument"] == inst and r["method"] == method
            ]
            grouped.append(
                dict(
                    instrument=inst,
                    method=method,
                    **{n: np.mean([r[n] for r in sample]) for n in METRICS},
                )
            )
    write_csv("instruments.csv", grouped)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(5, size=(10000, 5))
    estimates = {}
    for method in ("flat", "fixed", "matched_fixed", "vae", "donor", "oracle"):
        v = np.array(
            [[r[n] for n in METRICS] for r in grouped if r["method"] == method]
        )
        estimates[method] = dict(zip(METRICS, v.mean(0)))
        for baseline in ("flat", "fixed", "matched_fixed", "vae"):
            b = np.array(
                [[r[n] for n in METRICS] for r in grouped if r["method"] == baseline]
            )
            intervals = np.quantile((v - b)[indices].mean(1), [0.025, 0.975], axis=0).T
            estimates[method][f"ci_vs_{baseline}"] = dict(
                zip(METRICS, intervals.tolist())
            )
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "splits": splits,
                "selected": best,
                "draws": DRAWS,
                "estimates": estimates,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
