import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .dsp import HARMONICS, SR


class Analyzer(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 96))

    def forward(self, x):
        return self.net(x)


def load_data(path):
    with np.load(Path(path) / "dataset.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    metadata = json.loads((Path(path) / "metadata.json").read_text())
    return data, metadata


def fit(data_path, out, hidden=128, lr=0.001, epochs=80, seed=0, device="cpu", overfit=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    data, metadata = load_data(data_path)
    train_ids = [i for i, r in enumerate(metadata) if r["split"] == "train"]
    dev_ids = [i for i, r in enumerate(metadata) if r["split"] == "dev"]
    if overfit:
        train_ids = train_ids[:2]
        dev_ids = train_ids
    x = data["features"]
    mean = x[train_ids].reshape(-1, x.shape[-1]).mean(0)
    std = np.maximum(x[train_ids].reshape(-1, x.shape[-1]).std(0), 0.05)
    # A fixed invertible compression preserves zeros without per-output scaling.
    y = np.log1p(data["targets"] / 0.01)
    tensors = []
    for ids in (train_ids, dev_ids):
        tx = torch.tensor(((x[ids] - mean) / std).reshape(-1, x.shape[-1]), device=device)
        ty = torch.tensor(y[ids].reshape(-1, 96), device=device)
        mask = np.ones_like(y[ids])
        for row, i in enumerate(ids):
            mask[row, :, :HARMONICS] = np.arange(1, HARMONICS + 1) * metadata[i]["f0"] < SR / 2
        tm = torch.tensor(mask.reshape(-1, 96), device=device)
        tensors.append((tx, ty, tm))
    tx, ty, tm = tensors[0]
    dx, dy, dm = tensors[1]
    model = Analyzer(tx.shape[-1], hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    batch_size = 1024

    def loss(pred, target, mask):
        sq = (pred - target) ** 2 * mask
        return (sq[:, :64].sum() / mask[:, :64].sum() + sq[:, 64:].mean()) / 2

    started = time.perf_counter()
    best, best_epoch, history = float("inf"), 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(tx), device=device)
        total = 0.0
        for index in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            value = loss(model(tx[index]), ty[index], tm[index])
            value.backward()
            optimizer.step()
            total += value.item() * len(index)
        model.eval()
        with torch.no_grad():
            dev_loss = loss(model(dx), dy, dm).item()
        history.append(dict(epoch=epoch, train_loss=total / len(tx), dev_loss=dev_loss))
        if dev_loss < best:
            best, best_epoch = dev_loss, epoch
            torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()},
                            mean=mean, std=std, hidden=hidden, input_size=tx.shape[-1],
                            seed=seed, lr=lr, epoch=epoch), out / "model.pt")
        if epoch == 1 or epoch % 10 == 0:
            print(f"{out.name} epoch={epoch} train={total / len(tx):.5f} dev={dev_loss:.5f}", flush=True)
        if not overfit and epoch - best_epoch >= 15:
            break
    result = dict(hidden=hidden, lr=lr, seed=seed, device=device, best_epoch=best_epoch,
                  best_dev_loss=best, epochs_run=epoch, seconds=time.perf_counter() - started,
                  parameters=sum(p.numel() for p in model.parameters()),
                  overfit=overfit, initial_train_loss=history[0]["train_loss"],
                  final_train_loss=history[-1]["train_loss"], history=history)
    (out / "training.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "history"}), flush=True)
    return result


@torch.no_grad()
def predict(checkpoint, features, metadata):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = Analyzer(saved["input_size"], saved["hidden"])
    model.load_state_dict(saved["state"])
    model.eval()
    x = ((features - saved["mean"]) / saved["std"]).reshape(-1, saved["input_size"])
    output = torch.cat([model(t) for t in torch.tensor(x).split(4096)]).numpy()
    output = 0.01 * np.expm1(np.clip(output, 0, 6))
    output = output.reshape(*features.shape[:2], 96)
    for i, row in enumerate(metadata):
        output[i, :, :64] *= np.arange(1, 65) * row["f0"] < SR / 2
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/main")
    p.add_argument("--out", required=True)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--overfit", action="store_true")
    a = p.parse_args()
    fit(a.data, a.out, a.hidden, a.lr, a.epochs, a.seed, a.device, a.overfit)
