"""Plot one final-test note per family and check its first draw against the benchmark."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .animate import FAMILIES, SEED, analyze, fixed_motion, motion_stats, render_motion
from .animate_comparison import BASE, DATA, OUT, read_set
from .animate_final import METRICS, metrics
from .animate_neural import load_model, sample
from .animate_note import donor_sample, load_donors
from .dsp import CENTERS, SR

DB_PER_NEPER = 20 / np.log(10)
PLOT_STYLES = {
    "neural_depth_fixed": ("Matched-depth oscillators", "#087e8b", "--"),
    "refined_expanded": ("VAE with depth prediction", "#bf5b17", "-."),
    "reference": ("Recording", "#202124", "-"),
}


def select_examples(notes):
    def distance(index):
        note = notes[index]
        _, pitch, velocity = note.rsplit("-", 2)
        return abs(int(pitch) - 60), abs(int(velocity) - 80), note

    return [
        min((i for i, note in enumerate(notes) if note.split("_")[0] == family), key=distance)
        for family in FAMILIES
    ]


def diagnostics(motion):
    corr, lag = motion_stats(motion)
    # The 2048-sample analysis window extends past the excerpt at four frames on each end.
    interior = motion[4:-4]
    return dict(
        pitch_sd_cents=motion[:, -1].std(),
        interior_pitch_sd_cents=interior[:, -1].std(),
        interior_h1_sd_db=DB_PER_NEPER * interior[:, 0].std(),
        h1_h2_correlation=corr[0],
        pitch_lag4=lag[2, -1],
    )


def plot_examples(examples):
    fig, axes = plt.subplots(len(examples), 2, figsize=(7.1, 4.3), sharex=True,
                             layout="constrained")
    time = CENTERS / SR
    for (note, traces), (pitch, amplitude) in zip(examples, axes):
        for method, (label, color, linestyle) in PLOT_STYLES.items():
            motion = traces[method]
            for ax, values in ((pitch, motion[:, -1]), (amplitude, DB_PER_NEPER * motion[:, 0])):
                ax.plot(time, values, color=color, lw=1, ls=linestyle, label=label)
        pitch.set_ylabel(note.split("_")[0].title(), fontsize=9)
        for ax in (pitch, amplitude):
            ax.axhline(0, color="#999999", linewidth=.4, zorder=-2)
            ax.tick_params(labelsize=8, length=2)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_title("Pitch fluctuation (cents)", fontsize=10)
    axes[0, 1].set_title("Change in fundamental amplitude (dB)", fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("Time in excerpt (s)", fontsize=9)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center",
               ncols=3, frameon=False, fontsize=9)
    fig.savefig("report/final/motion_examples.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    notes, recordings = read_set(DATA / "fresh_test.npz")
    donors = load_donors(BASE / "donors.npz")
    predictor = load_model(Path("results/animate_neural/expanded/model.pt"))
    scale = np.array(torch.load(BASE / "model.pt", weights_only=True)["scale"])
    first_draw = {}
    for scores in ("fresh.csv", "fresh_depth_control.csv"):
        with (OUT / scores).open() as stream:
            first_draw.update({
                (r["note"], r["method"]): r for r in csv.DictReader(stream) if r["draw"] == "0"
            })
    rows, examples = [], []
    for idx in select_examples(notes):
        note, audio = notes[idx], recordings[idx]
        instrument, pitch, _ = note.rsplit("-", 2)
        family, pitch = instrument.split("_")[0], int(pitch)
        reference, slow = analyze(audio, pitch)
        seed = [SEED, idx, 0]
        donor, from_note = donor_sample(slow, pitch, family, np.random.default_rng(seed), donors=donors)
        rng = np.random.default_rng(seed)
        revised = sample(predictor, slow, pitch, family, rng)
        oscillator = fixed_motion(rng, revised.std(0))
        np.testing.assert_allclose(oscillator.std(0), revised.std(0), rtol=1e-6)
        motions = {
            "flat": 0 * reference, "oracle": reference, "donor": donor,
            "refined_expanded": revised, "neural_depth_fixed": oscillator,
        }
        traces = {"reference": reference}
        for method, motion in motions.items():
            rendered = render_motion(slow, motion, pitch)
            measured = metrics(audio, reference, rendered, pitch, scale)
            measured["composite"] = np.mean([measured[m] for m in METRICS[:3]])
            saved = first_draw[note, method]
            np.testing.assert_allclose(
                [measured[m] for m in METRICS], [float(saved[m]) for m in METRICS],
                rtol=1e-6, atol=1e-8, err_msg=f"{note}, {method}, draw 0",
            )
            traces[method] = analyze(rendered, pitch)[0]
        examples.append((note, traces))
        for method, trace in traces.items():
            rows.append(dict(note=note, test_index=idx, method=method,
                             draw="" if method == "reference" else 0,
                             donor_note=from_note if method == "donor" else "",
                             **diagnostics(trace)))
    with (OUT / "fresh_review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    plot_examples(examples)


if __name__ == "__main__":
    main()
