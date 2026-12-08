# Harmonic Graffiti

CSCI 467 project on predicting modulation depth for recorded instrument notes.

The real recordings come from [NSynth](https://magenta.tensorflow.org/datasets/nsynth). The benchmark downloads a [pinned copy](https://huggingface.co/datasets/jg583/NSynth/tree/5ba57c8114d9d4d7cf076c4cb3c8f508f105fca8) and recreates the instrument splits. The [synthetic dataset](data/main/) includes the recordings, target controls, and split metadata used for the midterm comparison.

## Reproduce the results

Run from the repository root with Python 3.12.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

# Synthetic control estimation
python -m scripts.prepare_synthetic
python -m harmonic_graffiti.experiment dev
python -m harmonic_graffiti.experiment test
python -m harmonic_graffiti.residual

# NSynth modulation experiments
python -m harmonic_graffiti.expand_animate
python -m harmonic_graffiti.animate_final
python -m harmonic_graffiti.animate_neural
python -m harmonic_graffiti.animate_neural --expanded
python -m harmonic_graffiti.animate_upgrade
python -m harmonic_graffiti.animate_upgrade --expanded
for stage in train_original train_expanded original_test fresh; do
  python -m harmonic_graffiti.animate_comparison "$stage"
done
python -m harmonic_graffiti.animate_depth_control
python -m harmonic_graffiti.animate_depth_benchmark
python -m harmonic_graffiti.animate_ablation --workers 3

# Paper tables and error analysis
mkdir -p report/final
python -m scripts.final_report_tables
python -m harmonic_graffiti.motion_review
```

Scores are written to `results/`. The report table rows and motion figure are written to `report/final/`. [Data and software credits](THIRD_PARTY.md)
