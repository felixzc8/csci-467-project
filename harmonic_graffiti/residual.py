"""Fit and evaluate pitch-centered contextual analyzers on the grouped benchmark."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .dsp import HARMONICS, SR, baseline
from .evaluate import score
from .train import Analyzer, load_data


CONFIGS = {"frame": (0, True), "context3": (1, True),
           "context5": (2, True), "direct3": (1, False)}


def context_features(controls, features, radius):
    frame = np.concatenate((controls, features[..., -2:]), axis=-1)
    padded = np.pad(frame, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    return np.concatenate([padded[:, j:j + frame.shape[1]]
                           for j in range(2 * radius + 1)], axis=-1)


@torch.no_grad()
def predict_controls(params, features, f0, checkpoint):
    """Correct one note's DSP controls using its observed audio features."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    anchor = np.log1p(np.asarray(params, dtype=np.float32) / .01)
    x = context_features(anchor[None], np.asarray(features)[None], saved["radius"])[0]
    model = Analyzer(x.shape[-1], saved["hidden"])
    model.load_state_dict(saved["state"])
    model.eval()
    inputs = torch.from_numpy(((x - saved["mean"]) / saved["std"]).astype(np.float32))
    output = model(inputs).numpy()
    if saved["residual"]:
        output += anchor
    controls = .01 * np.expm1(np.clip(output, 0, 6))
    controls[:, :HARMONICS] *= np.arange(1, HARMONICS + 1) * f0 < SR / 2
    return controls


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def run(data_path, out, epochs):
    torch.manual_seed(467)
    torch.set_num_threads(4)
    data, rows = load_data(data_path)
    splits = {split: np.array([i for i, row in enumerate(rows) if row["split"] == split])
              for split in ("train", "dev", "test")}
    dsp = np.stack([baseline(y, row["f0"]) for y, row in zip(data["audio"], rows)])
    anchor = np.log1p(dsp / .01)
    target = torch.from_numpy(np.log1p(data["targets"] / .01))
    valid = torch.tensor(np.stack([np.arange(1, HARMONICS + 1) * row["f0"] < SR / 2
                                   for row in rows]))[:, None, :]
    split_rows = {}

    def evaluate(name, split, prediction):
        ids = splits[split]
        records = []
        for i, params in zip(ids, prediction):
            row = rows[i]
            metrics = score(data["audio"][i], data["targets"][i], params,
                            row["f0"], row["seed"] + 10000000)
            records.append({**row, **metrics})
        folder = out / name
        with (folder / f"{split}_metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
        summary = {key: float(np.mean([row[key] for row in records])) for key in metrics}
        summary.update(split=split, clips=len(ids))
        save_json(folder / f"{split}_summary.json", summary)
        np.savez_compressed(folder / f"{split}_predictions.npz", ids=ids, params=prediction)
        return summary

    def tensors(ids, x, mean, std, residual):
        inputs = torch.from_numpy((x[ids] - mean) / std).flatten(0, 1)
        base = torch.from_numpy(anchor[ids]).flatten(0, 1)
        truth = target[ids].flatten(0, 1)
        mask = valid[ids].expand(-1, target.shape[1], -1).flatten(0, 1)
        return inputs, base if residual else torch.zeros_like(base), truth, mask

    def loss(output, truth, mask):
        sq = (output - truth).square()
        return .5 * ((sq[:, :64] * mask).sum() / mask.sum() + sq[:, 64:].mean())

    def predict(model, arrays):
        x, base, _, mask = arrays
        with torch.no_grad():
            values = torch.cat([model(chunk) for chunk in x.split(2048)]) + base
            values = .01 * torch.expm1(values.clamp(0, 6))
            values[:, :64] *= mask
        return values.reshape(-1, target.shape[1], 96).numpy()

    for name, (radius, residual) in CONFIGS.items():
        torch.manual_seed(467)
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        x = context_features(anchor, data["features"], radius)
        train = x[splits["train"]].reshape(-1, x.shape[-1])
        mean, std = train.mean(0), np.maximum(train.std(0), .05)
        del train
        tx, base, truth, mask = tensors(splits["train"], x, mean, std, residual)
        dev = tensors(splits["dev"], x, mean, std, residual)
        model = Analyzer(x.shape[-1], 128)
        if residual:
            nn.init.zeros_(model.net[-1].weight)
            nn.init.zeros_(model.net[-1].bias)
        opt = torch.optim.Adam(model.parameters(), lr=.001)
        history = []
        best = float("inf")
        for epoch in range(1, epochs + 1):
            for idx in torch.randperm(len(tx)).split(1024):
                value = loss(model(tx[idx]) + base[idx], truth[idx], mask[idx])
                opt.zero_grad(set_to_none=True)
                value.backward()
                opt.step()
            with torch.no_grad():
                value = loss(model(dev[0]) + dev[1], dev[2], dev[3]).item()
            history.append(value)
            if value < best:
                best, best_epoch = value, epoch
                torch.save(dict(state=model.state_dict(), mean=mean, std=std, radius=radius,
                                residual=residual, hidden=128), folder / "model.pt")
            if epoch - best_epoch >= 12:
                break
        save_json(folder / "training.json", dict(seed=467, learning_rate=.001, hidden=128,
                  radius=radius, residual=residual, best_epoch=best_epoch, dev_losses=history,
                  parameters=sum(p.numel() for p in model.parameters())))
        model.load_state_dict(torch.load(folder / "model.pt", weights_only=False)["state"])
        split_rows[name] = evaluate(name, "dev", predict(model, dev))
        print(name, split_rows[name], flush=True)

    winner = min((k for k, (_, residual) in CONFIGS.items() if residual),
                 key=lambda k: split_rows[k]["spectral"])
    save_json(out / "selection.json", dict(selected=winner, metric="dev spectral",
              candidates=[k for k, (_, residual) in CONFIGS.items() if residual],
              dev_spectral={k: row["spectral"] for k, row in split_rows.items()}))
    for name, (radius, residual) in CONFIGS.items():
        saved = torch.load(out / name / "model.pt", weights_only=False)
        ids = splits["test"]
        x = context_features(anchor, data["features"], radius)
        test = tensors(ids, x, saved["mean"], saved["std"], residual)
        model = Analyzer(x.shape[-1], saved["hidden"])
        model.load_state_dict(saved["state"])
        print(name, evaluate(name, "test", predict(model, test)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/main")
    parser.add_argument("--out", type=Path, default=Path("results/residual"))
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    run(args.data, args.out, args.epochs)
