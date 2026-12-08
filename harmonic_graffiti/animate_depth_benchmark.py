"""Compare depth predictors and example transfers on the instrument-disjoint final test."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .animate import FAMILIES, SEED, analyze, dataset, fixed_motion, render_motion
from .animate_comparison import BASE, DATA, read_set
from .animate_final import DRAWS, METRICS, metrics
from .animate_neural import features, load_model, sample, save_rows

OUT = Path("results/animate_depth_benchmark")
SCORES = ("direct_depth", *METRICS)


@dataclass
class Note:
    name: str
    index: int
    instrument: str
    family: str
    midi: int
    audio: np.ndarray
    residual: np.ndarray
    slow: np.ndarray
    features: np.ndarray

    @property
    def depth(self):
        return self.residual.std(0)


def prepare(names, wave, indices):
    output = []
    for i in indices:
        name, audio = names[i], wave[i]
        instrument, pitch, _ = name.rsplit("-", 2)
        family, midi = instrument.split("_")[0], int(pitch)
        residual, slow = analyze(audio, midi)
        output.append(
            Note(
                name,
                i,
                instrument,
                family,
                midi,
                audio,
                residual,
                slow,
                features(slow, midi, family),
            )
        )
    return output


def split_notes():
    splits = json.loads((BASE / "summary.json").read_text())["splits"]
    names, wave = dataset()
    instruments = [n.rsplit("-", 2)[0] for n in names]
    original = {
        split: prepare(
            names,
            wave,
            [
                i
                for i, inst in enumerate(instruments)
                if inst in splits[split]["instruments"]
            ],
        )
        for split in ("train", "dev")
    }
    extra_names, extra = read_set(DATA / "extra_train.npz")
    fresh_names, fresh = read_set(DATA / "fresh_test.npz")
    full = original["train"] + prepare(extra_names, extra, range(len(extra_names)))
    test = prepare(fresh_names, fresh, range(len(fresh_names)))
    groups = [{n.instrument for n in split} for split in (full, original["dev"], test)]
    if any(groups[i] & groups[j] for i, j in ((0, 1), (1, 2), (0, 2))):
        raise ValueError("An instrument occurs in two benchmark splits")
    return original["train"], full, original["dev"], test


class DepthPredictors:
    def __init__(self, training):
        self.notes = training
        descriptors = np.stack([note.features for note in training])
        self.mean = descriptors.mean(0)
        self.std = descriptors.std(0).clip(1e-5)
        self.x = (descriptors - self.mean) / self.std
        self.y = np.stack([note.depth for note in training])
        families = np.array([note.family for note in training])
        self.members = {f: np.flatnonzero(families == f) for f in FAMILIES}
        self.family = {f: self.y[idx].mean(0) for f, idx in self.members.items()}

    def describe(self, notes):
        return (np.stack([note.features for note in notes]) - self.mean) / self.std

    def ridge(self, x, alpha, target):
        # Fit an unpenalized intercept and penalize slopes on standardized features.
        y = np.log(self.y.clip(1e-8)) if target == "log" else self.y
        center = y.mean(0)
        normal = self.x.T @ self.x + alpha * np.eye(self.x.shape[1])
        weights = np.linalg.solve(normal, self.x.T @ (y - center))
        pred = x @ weights + center
        return np.exp(pred) if target == "log" else pred.clip(0)

    def neighbors(self, x, notes, *, same_family):
        neighbors = []
        for row, note in zip(x, notes):
            members = (
                self.members[note.family] if same_family else np.arange(len(self.notes))
            )
            distance = ((self.x[members] - row) ** 2).sum(1)
            neighbors.append(members[np.argsort(distance, kind="stable")])
        return neighbors


def render_scores(note, motion, scale):
    audio = render_motion(note.slow, motion, note.midi)
    scores = metrics(note.audio, note.residual, audio, note.midi, scale)
    scores["composite"] = np.mean([scores[m] for m in METRICS[:3]])
    return scores


def macro_average(notes, values):
    instruments = np.array([n.instrument for n in notes])
    values = np.asarray(values)
    return float(
        np.mean([values[instruments == inst].mean() for inst in np.unique(instruments)])
    )


def tune_depth(bank, dev, scale):
    x = bank.describe(dev)
    ref = np.stack([note.depth for note in dev])
    rows = []

    def add(method, param, target, prediction):
        errors = (abs(ref - prediction) / scale).mean(1)
        rows.append(
            {
                "method": method,
                "parameter": param,
                "target": target,
                "gain": 1.0,
                "criterion": "direct_depth",
                "score": macro_average(dev, errors),
            }
        )

    for target in ("linear", "log"):
        for alpha in (0.1, 1, 10, 100, 1000):
            add("ridge_fixed", alpha, target, bank.ridge(x, alpha, target))
    nearest = bank.neighbors(x, dev, same_family=False)
    for k in (1, 4, 8, 16, 32, 64):
        pred = np.stack([bank.y[order[:k]].mean(0) for order in nearest])
        add("knn_fixed", k, "linear", pred)
    return rows


def tune_example(bank, dev, scale):
    nearest = bank.neighbors(bank.describe(dev), dev, same_family=True)
    rows = []
    for k in (1, 4, 12):
        donors = [
            [
                bank.notes[
                    np.random.default_rng([SEED, note.index, d]).choice(order[:k])
                ]
                for d in range(2)
            ]
            for note, order in zip(dev, nearest)
        ]
        for gain in (0.65, 1.0, 1.4):
            losses = [
                np.mean(
                    [
                        render_scores(note, gain * src.residual, scale)["composite"]
                        for src in draws
                    ]
                )
                for note, draws in zip(dev, donors)
            ]
            rows.append(
                {
                    "method": "example",
                    "parameter": k,
                    "target": "residual",
                    "gain": gain,
                    "criterion": "composite",
                    "score": macro_average(dev, losses),
                }
            )
    return rows


def evaluate(fit, bank, test, scale, selected):
    checkpoint = "expanded" if fit == "full" else "original"
    predictor = load_model(Path("results/animate_neural", checkpoint, "model.pt"))
    x = bank.describe(test)
    ridge = selected["ridge_fixed"]
    ridge_depths = bank.ridge(x, ridge["parameter"], ridge["target"])
    nearest = bank.neighbors(x, test, same_family=False)
    donors = bank.neighbors(x, test, same_family=True)
    k = selected["knn_fixed"]["parameter"]
    example = selected["example"]
    rows = []
    for i, note in enumerate(test):
        ref_depth = note.depth
        knn_depth = bank.y[nearest[i][:k]].mean(0)
        for draw in range(DRAWS):
            seed = [SEED, note.index, draw]
            rng = np.random.default_rng(seed)
            neural = sample(predictor, note.slow, note.midi, note.family, rng)
            # The neural draw consumed one seed. This reproduces the frozen depth control.
            pattern = fixed_motion(rng, np.ones_like(ref_depth))
            src = bank.notes[
                np.random.default_rng(seed).choice(donors[i][: example["parameter"]])
            ]
            transfer = src.residual * example["gain"]
            depths = {
                "family_fixed": bank.family[note.family],
                "ridge_fixed": ridge_depths[i],
                "knn_fixed": knn_depth,
                "neural_fixed": neural.std(0),
                "example_fixed": transfer.std(0),
            }
            motions = {method: pattern * depth for method, depth in depths.items()}
            motions.update(neural=neural, example=transfer)
            depths.update(
                neural=depths["neural_fixed"], example=depths["example_fixed"]
            )
            for method, motion in motions.items():
                rows.append(
                    dict(
                        fit=fit,
                        method=method,
                        instrument=note.instrument,
                        family=note.family,
                        note=note.name,
                        draw=draw,
                        donor=src.name if method.startswith("example") else "",
                        direct_depth=float(
                            (abs(depths[method] - ref_depth) / scale).mean()
                        ),
                        **render_scores(note, motion, scale),
                    )
                )
    return rows


def summarize(test_rows):
    grouped = {}
    for row in test_rows:
        key = row["fit"], row["method"], row["family"], row["instrument"]
        grouped.setdefault(key, []).append(row)
    instruments, by_method = [], {}
    for (fit, method, family, inst), rows in sorted(grouped.items()):
        avg = [np.mean([r[m] for r in rows]) for m in SCORES]
        instruments.append(
            dict(
                fit=fit,
                method=method,
                family=family,
                instrument=inst,
                notes=len({r["note"] for r in rows}),
                **dict(zip(SCORES, avg)),
            )
        )
        by_method.setdefault((fit, method), {})[inst] = avg
    save_rows(OUT / "instruments.csv", instruments)
    order = sorted({r["instrument"] for r in instruments})
    arrays = {
        key: np.array([groups[i] for i in order]) for key, groups in by_method.items()
    }
    estimates = [
        dict(fit=fit, method=method, **dict(zip(SCORES, arr.mean(0))))
        for (fit, method), arr in arrays.items()
    ]
    save_rows(OUT / "estimates.csv", estimates)
    bootstrap = np.random.default_rng(SEED).integers(
        len(order), size=(10000, len(order))
    )
    differences = []
    for (fit, method), scores in arrays.items():
        for (other_fit, other), controls in arrays.items():
            if (fit != other_fit and method != other) or (fit, method) == (
                other_fit,
                other,
            ):
                continue
            for metric in ("direct_depth", "composite"):
                j = SCORES.index(metric)
                diff = scores[:, j] - controls[:, j]
                low, high = np.quantile(diff[bootstrap].mean(1), [0.025, 0.975])
                differences.append(
                    {
                        "fit": fit,
                        "method": method,
                        "other_fit": other_fit,
                        "other": other,
                        "metric": metric,
                        "mean": diff.mean(),
                        "low": low,
                        "high": high,
                        "instruments_lower": int((diff < 0).sum()),
                    }
                )
    save_rows(OUT / "differences.csv", differences)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    small, full, dev, test = split_notes()
    scale = np.asarray(torch.load(BASE / "model.pt", weights_only=True)["scale"])
    dev_rows, test_rows = [], []
    for fit, notes in (("small", small), ("full", full)):
        bank = DepthPredictors(notes)
        candidates = tune_depth(bank, dev, scale) + tune_example(bank, dev, scale)
        selected = {
            m: min(
                (r for r in candidates if r["method"] == m), key=lambda r: r["score"]
            )
            for m in ("ridge_fixed", "knn_fixed", "example")
        }
        dev_rows.extend(
            dict(fit=fit, **row, selected=row == selected[row["method"]])
            for row in candidates
        )
        test_rows += evaluate(fit, bank, test, scale, selected)
    save_rows(OUT / "dev.csv", dev_rows)
    save_rows(OUT / "test.csv", test_rows)
    summarize(test_rows)


if __name__ == "__main__":
    main()
