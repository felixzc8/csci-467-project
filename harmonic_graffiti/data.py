import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .dsp import BANDS, CENTERS, FRAMES, HARMONICS, N, SR, features, render

FAMILIES = ("rolloff", "odd", "resonant")


def generate(out, groups_per_family=100, variants=4, seed=467):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows, sounds, targets, inputs = [], [], [], []
    started = time.perf_counter()
    k = np.arange(1, HARMONICS + 1)
    t = CENTERS / SR
    duration = N / SR
    for family_id, family in enumerate(FAMILIES):
        group_order = rng.permutation(groups_per_family)
        for local_group, split_index in enumerate(group_order):
            group = family_id * groups_per_family + local_group
            split = "train" if split_index < int(0.7 * groups_per_family) else (
                "dev" if split_index < int(0.85 * groups_per_family) else "test")
            slope = rng.uniform(0.65, 1.8)
            profile = k.astype(float) ** -slope
            if family == "odd":
                profile[1::2] *= rng.uniform(0.03, 0.25)
            elif family == "resonant":
                center, width = rng.uniform(3, 18), rng.uniform(1.5, 5)
                profile *= 1 + rng.uniform(3, 10) * np.exp(-0.5 * ((k - center) / width) ** 2)
            attack = float(rng.uniform(0.015, 0.18))
            release = float(rng.uniform(0.12, 0.35))
            decay = float(rng.uniform(0.0, 1.2))
            envelope = np.minimum(t / attack, 1) * np.minimum((duration - t) / release, 1)
            envelope *= np.exp(-decay * np.maximum(t - attack, 0))
            band_grid = np.linspace(0, 1, BANDS)
            noise_profile = np.exp(rng.uniform(-2, 2) * band_grid)
            noise_profile /= np.sqrt(np.mean(noise_profile ** 2))
            for variant in range(variants):
                f0 = float(np.exp(rng.uniform(np.log(65), np.log(1000))))
                ratio = float(np.exp(rng.uniform(np.log(0.03), np.log(0.6))))
                gain = float(rng.uniform(0.04, 0.14))
                harmonic = profile * (k * f0 < SR / 2)
                harmonic /= np.sqrt(0.5 * np.sum(harmonic ** 2))
                a = gain * envelope[:, None] * harmonic[None]
                noise = gain * ratio * np.sqrt(3) * envelope[:, None] * noise_profile[None]
                params = np.concatenate([a, noise], axis=1).astype(np.float32)
                noise_seed = seed * 100000 + group * variants + variant
                audio = render(params, f0, noise_seed)
                rows.append(dict(id=len(rows), group=group, variant=variant, family=family,
                                 split=split, f0=f0, noise_ratio=ratio, attack=attack,
                                 release=release, gain=gain, seed=noise_seed))
                sounds.append(audio)
                targets.append(params)
                inputs.append(features(audio, f0))
    np.savez_compressed(out / "dataset.npz", audio=np.stack(sounds),
                        targets=np.stack(targets), features=np.stack(inputs))
    (out / "metadata.json").write_text(json.dumps(rows, indent=2))
    summary = dict(seed=seed, groups_per_family=groups_per_family, variants=variants,
                   clips=len(rows), duration_seconds=N / SR, frames_per_clip=FRAMES,
                   seconds=time.perf_counter() - started,
                   splits={s: sum(r["split"] == s for r in rows) for s in ("train", "dev", "test")},
                   max_abs_audio=float(np.max(np.abs(sounds))))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/main")
    parser.add_argument("--groups-per-family", type=int, default=100)
    parser.add_argument("--variants", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(4)
    generate(args.out, args.groups_per_family, args.variants)
