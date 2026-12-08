import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .dsp import HOP, baseline, render, spectral_error
from .train import load_data, predict


def score(reference, truth, predicted, f0, seed):
    synthesized = render(predicted, f0, seed)
    metrics = {"spectral": spectral_error(reference, synthesized)}
    for name, sl in (("harmonic_nrmse", slice(0, 64)), ("noise_nrmse", slice(64, 96))):
        metrics[name] = float(np.sqrt(np.sum((predicted[:, sl] - truth[:, sl]) ** 2) /
                                     max(np.sum(truth[:, sl] ** 2), 1e-12)))
    a = np.sqrt(np.mean(reference.reshape(-1, HOP) ** 2, axis=1))
    b = np.sqrt(np.mean(synthesized.reshape(-1, HOP) ** 2, axis=1))
    metrics["loudness_db"] = float(np.mean(abs(20 * np.log10((b + 1e-5) / (a + 1e-5)))))
    return metrics


def evaluate(data_path, split, out, checkpoint=None, smoothing=1, oracle=False):
    torch.set_num_threads(4)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if split == "test" and not Path("results/selection.json").exists():
        raise RuntimeError("Freeze development selections in results/selection.json before testing.")
    data, metadata = load_data(data_path)
    ids = [i for i, r in enumerate(metadata) if r["split"] == split]
    rows = [metadata[i] for i in ids]
    start = time.perf_counter()
    if checkpoint:
        params = predict(checkpoint, data["features"][ids], rows)
    elif oracle:
        params = data["targets"][ids]
    else:
        params = np.stack([baseline(data["audio"][i], metadata[i]["f0"], smoothing) for i in ids])
    analysis_seconds = time.perf_counter() - start
    metrics = []
    for j, i in enumerate(ids):
        row = metadata[i]
        # All analyzers and the oracle use the same fresh noise realization.
        measured = score(data["audio"][i], data["targets"][i], params[j], row["f0"], row["seed"] + 10000000)
        metrics.append({**row, **measured})
    keys = ("spectral", "harmonic_nrmse", "noise_nrmse", "loudness_db")
    summary = {key: float(np.mean([r[key] for r in metrics])) for key in keys}
    summary.update(clips=len(ids), split=split, smoothing=smoothing if not checkpoint else None,
                   checkpoint=str(checkpoint) if checkpoint else None, oracle=oracle,
                   analysis_seconds=analysis_seconds, total_seconds=time.perf_counter() - start)
    (out / f"{split}_summary.json").write_text(json.dumps(summary, indent=2))
    with (out / f"{split}_metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    np.savez_compressed(out / f"{split}_predictions.npz", ids=ids, params=params)
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/main")
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--smoothing", type=int, default=1)
    p.add_argument("--oracle", action="store_true")
    a = p.parse_args()
    evaluate(a.data, a.split, a.out, a.checkpoint, a.smoothing, a.oracle)
