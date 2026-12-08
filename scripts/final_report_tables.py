"""Build the final report's test tables from the saved per-instrument scores."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from harmonic_graffiti.animate import SEED

COMPARISON = Path("results/animate_comparison")
DEPTH = Path("results/animate_depth_benchmark")
REPORT = Path("report/final")
SCORES = ("depth", "lag", "corr", "composite")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def instruments(rows, keys, metrics):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[tuple(row[k] for k in keys)][row["instrument"]].append(
            [float(row[m]) for m in metrics]
        )
    return {
        key: {inst: np.mean(values, axis=0) for inst, values in sorted(by_inst.items())}
        for key, by_inst in groups.items()
    }


def tex_rows(path, rows):
    with path.open("w") as out:
        for row in rows:
            out.write(" & ".join(row) + r" \\" + "\n")
        out.write(r"\bottomrule" + "\n")


def fmt(value):
    return f"{value:.3f}"


def interval(values):
    indices = np.random.default_rng(SEED).integers(len(values), size=(10000, len(values)))
    lo, hi = np.quantile(values[indices].mean(1), (0.025, 0.975))
    return f"[{fmt(lo)}, {fmt(hi)}]"


def main():
    old = instruments(read_csv(COMPARISON / "fresh.csv"), ["method"], SCORES)
    new = instruments(read_csv(DEPTH / "instruments.csv"), ["fit", "method"], SCORES)
    depth = instruments(
        read_csv(DEPTH / "instruments.csv"), ["fit", "method"], ["direct_depth", *SCORES]
    )
    report_rows = [
        ("Flat reference", "Both", old["flat",]),
        ("Recording controls", "Both", old["oracle",]),
    ]
    for fit, label, suffix in (("small", "423", "original"), ("full", "1,448", "expanded")):
        report_rows += [
            ("Family-average oscillators", label, new[fit, "family_fixed"]),
            ("Example-depth oscillators", label, new[fit, "example_fixed"]),
            ("Example transfer", label, new[fit, "example"]),
            ("Cosine model", label, old["structured_" + suffix,]),
            ("Joint VAE", label, old["control_" + suffix,]),
            ("VAE with depth prediction", label, old["refined_" + suffix,]),
        ]
    tex_rows(
        REPORT / "test_rows.tex",
        (
            [name, fit, *map(fmt, values.mean(0)), interval(values[:, -1])]
            for name, fit, groups in report_rows
            for values in [np.stack(list(groups.values()))]
        ),
    )

    labels = (
        ("Family average", "family_fixed"),
        ("Ridge", "ridge_fixed"),
        ("Nearest neighbors", "knn_fixed"),
        ("VAE depth prediction", "neural_fixed"),
    )
    tex_rows(
        REPORT / "depth_rows.tex",
        (
            [name, fmt(values[:, 0].mean()), fmt(values[:, 1].mean()), fmt(values[:, -1].mean())]
            for name, key in labels
            for values in [np.stack(list(depth["full", key].values()))]
        ),
    )

    methods = [(name, groups) for name, fit, groups in report_rows if fit == "1,448"]
    path = DEPTH / "family_render_scores.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["family", "method", *SCORES])
        for name, groups in methods:
            families = sorted({i.split("_")[0] for i in groups})
            for family in families:
                values = [v for i, v in groups.items() if i.startswith(family + "_")]
                writer.writerow([family, name, *np.mean(values, axis=0)])


if __name__ == "__main__":
    main()
