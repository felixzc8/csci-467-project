import argparse
import json
from pathlib import Path

from .evaluate import evaluate
from .train import fit

CONFIGS = ((128, 0.001, "mlp_h128_lr001"), (128, 0.0003, "mlp_h128_lr0003"),
           (256, 0.001, "mlp_h256_lr001"), (256, 0.0003, "mlp_h256_lr0003"))


def development():
    for smoothing in (1, 3, 5):
        evaluate("data/main", "dev", f"results/dsp_s{smoothing}", smoothing=smoothing)
    evaluate("data/main", "dev", "results/oracle", oracle=True)
    for hidden, lr, name in CONFIGS:
        path = Path("results") / name
        if not all((path / name).is_file() for name in ("training.json", "model.pt")):
            fit("data/main", path, hidden, lr, epochs=100)
        evaluate("data/main", "dev", path, checkpoint=path / "model.pt")


def freeze_and_test():
    candidates = []
    for hidden, lr, name in CONFIGS:
        result = json.loads((Path("results") / name / "dev_summary.json").read_text())
        candidates.append((result["spectral"], hidden, lr, name))
    _, hidden, lr, name = min(candidates)
    smoothing = min((json.loads(Path(f"results/dsp_s{s}/dev_summary.json").read_text())["spectral"], s)
                    for s in (1, 3, 5))[1]
    selection = dict(criterion="Mean development multi-resolution log-spectral error",
                     mlp=name, hidden=hidden, lr=lr, smoothing=smoothing,
                     seed=0, additional_seeds=[1, 2], max_epochs=100,
                     early_stopping_patience=15, test_used_for_selection=False)
    path = Path("results/selection.json")
    if path.exists() and json.loads(path.read_text()) != selection:
        raise RuntimeError("Refusing to overwrite a frozen selection.")
    path.write_text(json.dumps(selection, indent=2))
    for seed in (1, 2):
        folder = Path(f"results/mlp_seed{seed}")
        fit("data/main", folder, hidden, lr, epochs=100, seed=seed)
        evaluate("data/main", "dev", folder, checkpoint=folder / "model.pt")
    evaluate("data/main", "test", f"results/dsp_s{smoothing}", smoothing=smoothing)
    evaluate("data/main", "test", "results/oracle", oracle=True)
    for folder in (Path("results") / name, Path("results/mlp_seed1"), Path("results/mlp_seed2")):
        evaluate("data/main", "test", folder, checkpoint=folder / "model.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dev", "test"))
    args = parser.parse_args()
    development() if args.stage == "dev" else freeze_and_test()
