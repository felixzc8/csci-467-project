"""Fit a conditional motion prior to acoustic NSynth sustain segments."""
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.ndimage import gaussian_filter1d
from torch import nn

from .dsp import HOP, SR, CENTERS, N, stft

DATA = Path("data/animate")
OUT = Path("results/animate")
URL = "https://huggingface.co/datasets/jg583/NSynth/resolve/5ba57c8114d9d4d7cf076c4cb3c8f508f105fca8/data/test/test.parquet"
FAMILIES = ["brass", "guitar", "mallet", "reed", "string"]
SEED = 467


def analyze(y, midi):
    f0 = 440 * 2 ** ((midi - 69) / 12)
    mag = abs(stft(y, 2048))
    bins = np.arange(mag.shape[1])
    harmonics = np.arange(1, 9)
    centers = f0 * harmonics * 2048 / SR
    amp = []
    cents = []
    for center in centers:
        region = bins[abs(bins - center) <= max(1.5, center * 0.035)]
        k = region[np.argmax(mag[:, region], axis=1)]
        a, b, c = np.log(np.maximum(mag[np.arange(64)[:, None], k[:, None] + [-1, 0, 1]], 1e-9)).T
        offset = np.clip(0.5 * (a - c) / np.minimum(a + c - 2*b, -1e-6), -0.5, 0.5)
        amp.append(np.exp(b - 0.25 * (a-c)*offset) / 512)
        cents.append(1200 * np.log2((k + offset) / center))
    amp = np.stack(amp, axis=1)
    weights = amp**2
    pitch = (np.stack(cents, axis=1) * weights).sum(1) / np.maximum(weights.sum(1), 1e-12)
    harmonic_distance = abs(bins - np.round(bins / centers[0]) * centers[0])
    noise = np.median(mag[:, (bins > 2) & (harmonic_distance > 2.5)], axis=1) / 22
    controls = np.column_stack([np.log(np.maximum(amp, 1e-5)), np.log(np.maximum(noise, 1e-6)), pitch])
    slow = gaussian_filter1d(controls, 6, axis=0)
    return controls - slow, slow


def dataset():
    DATA.mkdir(parents=True, exist_ok=True)
    cache = DATA / "segments.npz"
    if not cache.exists():
        source = DATA / "test.parquet"
        if not source.exists():
            urllib.request.urlretrieve(URL, source)
        with source.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == "68ad599a7f64541843e55d6f304ab03c0ac1cfa70107718e28d44eda4b0650e5"
        notes, segments = [], []
        columns = ["note_str", "instrument_source_str", "pitch", "instrument_family_str", "audio"]
        for batch in pq.ParquetFile(source).iter_batches(batch_size=16, columns=columns):
            for i in range(len(batch)):
                name, source_type, midi, family = [batch.column(k)[i].as_py() for k in range(4)]
                if source_type != "acoustic" or family not in FAMILIES or not 48 <= midi <= 78:
                    continue
                samples = batch.column(4)[i]["array"].values.to_numpy()[4096:4096+N]
                segments.append(samples.astype(np.float32))
                notes.append(name)
        np.savez_compressed(cache, notes=notes, segments=segments)
    with np.load(cache) as records:
        return records["notes"].tolist(), records["segments"]


class MotionVAE(nn.Module):
    def __init__(self, conditions):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(10, 32, 5, 2, 2), nn.GELU(), nn.Conv1d(32, 32, 5, 2, 2), nn.GELU())
        self.posterior = nn.Conv1d(32 + conditions, 16, 3, padding=1)
        self.dec = nn.Sequential(nn.Conv1d(8 + conditions, 48, 5, padding=2), nn.GELU(),
                                 nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
                                 nn.Conv1d(48, 48, 5, padding=2), nn.GELU(),
                                 nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
                                 nn.Conv1d(48, 10, 5, padding=2))

    def decode(self, z, condition):
        pred = self.dec(torch.cat([z, condition[:, :, None].expand(-1, -1, 16)], 1))
        return pred - pred.mean(-1, keepdim=True)

    def forward(self, x, condition):
        enc = self.enc(x)
        mu, logvar = self.posterior(torch.cat([enc, condition[:, :, None].expand(-1, -1, 16)], 1)).chunk(2, 1)
        logvar = logvar.clamp(-8, 4)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, condition), (mu.square() + logvar.exp() - logvar - 1).mean() / 2


def sample_motion(audio, midi, family, seed=SEED, model_path=OUT/"model.pt"):
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = MotionVAE(2 + len(FAMILIES))
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    log_rms = np.log(np.sqrt(np.mean(np.asarray(audio)**2)) + 1e-7)
    loudness = (log_rms-checkpoint["log_rms_mean"])/checkpoint["log_rms_std"]
    condition = torch.tensor([[(midi-60)/12, loudness, *(family==f for f in FAMILIES)]], dtype=torch.float)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        motion = model.decode(torch.randn((1,8,16), generator=generator), condition)[0].T.numpy()
    return motion * np.array(checkpoint["scale"])


def fixed_motion(rng, depth):
    t = np.arange(64)[:, None] * HOP / SR
    lfo = np.sin(2*np.pi*t*rng.uniform(2, 9, 10) + rng.uniform(0, 2*np.pi, 10))
    random = gaussian_filter1d(rng.normal(size=(64, 10)), 1.3, axis=0)
    raw = lfo + random / random.std(0)
    return (raw - raw.mean(0)) * depth / raw.std(0)


def render_motion(slow, motion, midi, amount=1.0):
    ctrl = slow + amount * motion
    t = np.arange(N)
    ctrl = np.stack([np.interp(t, CENTERS, col) for col in ctrl.T], axis=1)
    pitch = 440 * 2 ** ((midi - 69 + ctrl[:, -1]/100) / 12)
    phase = np.cumsum(2*np.pi*pitch/SR)
    wave = (np.sin(phase[:, None] * np.arange(1, 9)) * np.exp(ctrl[:, :8])).sum(1)
    wave += np.random.default_rng(SEED).normal(size=N) * np.exp(ctrl[:, 8])
    return wave


def motion_stats(x):
    rows = x.T
    centered = rows - rows.mean(1, keepdims=True)
    norm = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-9)
    corr = (norm @ norm.T)[np.triu_indices(10, 1)]
    lags = np.array([(norm[:, lag:] * norm[:, :-lag]).sum(1) for lag in (1, 2, 4, 8)])
    return corr, lags


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng = np.random.default_rng(SEED)
    notes, wave = dataset()
    ids = np.array([s.rsplit("-", 2)[0] for s in notes])
    families = np.array([s.split("_")[0] for s in ids])
    held = [sorted(set(ids[families == family]))[-1] for family in FAMILIES]
    test = np.isin(ids, held)
    midi = np.array([int(s.split("-")[-2]) for s in notes])
    loud = np.log(np.sqrt((wave**2).mean(1)) + 1e-7)
    analyzed = [analyze(y, p) for y,p in zip(wave, midi)]
    residual = np.stack([r for r,_ in analyzed])
    scale = np.maximum(residual[~test].std((0,1)), 1e-5)
    x = torch.tensor((residual / scale).transpose(0,2,1), dtype=torch.float)
    condition = torch.tensor(np.column_stack([(midi-60)/12, (loud-loud[~test].mean())/loud[~test].std(),
                                              *(families==f for f in FAMILIES)]), dtype=torch.float)
    model = MotionVAE(condition.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    train = np.flatnonzero(~test)
    for step in range(550):
        indices = rng.choice(train, 48)
        target, cond = x[indices], condition[indices]
        pred, kl = model(target, cond)
        prior = model.decode(torch.randn(len(indices), 8, 16), cond)
        cov = lambda a: a @ a.transpose(1,2) / a.shape[-1]
        moment = (cov(prior).mean(0) - cov(target).mean(0)).abs().mean()
        loss = (target-pred).square().mean() + 0.15*kl + 0.5*moment
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(dict(weights=model.state_dict(), scale=scale.tolist(), families=FAMILIES,
                    log_rms_mean=float(loud[train].mean()), log_rms_std=float(loud[train].std())), OUT/"model.pt")
    rows = []
    examples = OUT/"examples"
    examples.mkdir(exist_ok=True)
    rendered = set()
    for i in np.flatnonzero(test):
        with torch.no_grad():
            sample = model.decode(torch.randn(1,8,16), condition[i:i+1])[0].T.numpy() * scale
        fixed = fixed_motion(rng, sample.std(0))
        real_stats = motion_stats(residual[i])
        row = {"note":notes[i], "instrument":ids[i]}
        slow = analyzed[i][1]
        base = render_motion(slow, sample, midi[i], 0)
        for label, mod in [("vae",sample),("fixed",fixed)]:
            stats = motion_stats(mod)
            row[label+"_corr"] = float(np.abs(stats[0]-real_stats[0]).mean())
            row[label+"_lag"] = float(np.abs(stats[1]-real_stats[1]).mean())
            row[label+"_pitch_cents"] = float(np.mean(abs(mod[:, -1])))
            edited = render_motion(slow, mod, midi[i])
            rms = lambda y: np.sqrt(gaussian_filter1d((y.reshape(64,HOP)**2).mean(1), 6))
            row[label+"_drift_db"] = float(np.mean(abs(20*np.log10((rms(edited)+1e-9)/(rms(base)+1e-9)))))
        rows.append(row)
        if families[i] not in rendered:
            rendered.add(families[i])
            signals = [wave[i], base, render_motion(slow,sample,midi[i]), render_motion(slow,fixed,midi[i])]
            gain = 0.9/max(np.max(abs(y)) for y in signals)
            for label, y in zip(["reference","base","vae","fixed"],signals):
                sf.write(examples/f"{notes[i]}_{label}.wav", gain*y, SR)
    (OUT/"notes.json").write_text(json.dumps(rows, indent=2)+"\n")
    summary = {"train_notes":len(train), "test_notes":len(rows), "train_instruments":len(set(ids[train])),
               "held_out_instruments":held, "seed":SEED, "updates":550}
    for metric in ["corr","lag","pitch_cents","drift_db"]:
        means = np.array([[np.mean([r[k+"_"+metric] for r in rows if r["instrument"]==inst])
                           for k in ["vae","fixed"]] for inst in held])
        diff = means[:,0]-means[:,1]
        boots = rng.choice(diff, (10000,len(diff))).mean(1)
        summary[metric] = dict(vae=means.mean(0)[0], fixed=means.mean(0)[1],
                               difference_ci95=np.quantile(boots,[.025,.975]).tolist(), by_instrument=diff.tolist())
    (OUT/"metrics.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
