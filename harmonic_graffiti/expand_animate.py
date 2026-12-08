"""Build deterministic training and blind evaluation excerpts from the pinned NSynth mirror’s train-labeled shard 0."""
import argparse
import csv
import hashlib
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .animate import DATA, FAMILIES, URL, dataset
from .dsp import N, SR

TRAIN_URL = URL.replace("/test/test.parquet", "/train/batch_0.parquet")
TRAIN_SHA = "62b3dba596f8920469cbdd0c80be1472e81fb4804ad8ca1c7ce73199a50ac64b"
TEST_SHA = "68ad599a7f64541843e55d6f304ab03c0ac1cfa70107718e28d44eda4b0650e5"
OUT = Path("results/animate_expansion")
FIELDS = ["note_str", "instrument_str", "instrument", "pitch", "velocity",
          "instrument_source_str", "instrument_family_str", "sample_rate"]


def verify(path, url, digest):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".partial")
        urllib.request.urlretrieve(url, partial)
        with partial.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Download checksum mismatch for {url}")
        partial.replace(path)
        return
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Source checksum mismatch for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("tmp/nsynth-train-0.parquet"))
    args = parser.parse_args()
    verify(args.source, TRAIN_URL, TRAIN_SHA)
    test_path = DATA / "test.parquet"
    verify(test_path, URL, TEST_SHA)
    original_notes, original_wave = dataset()
    original_notes = set(original_notes)
    names = {n.rsplit("-", 2)[0] for n in original_notes}
    original_ids = {r["instrument"] for r in pq.read_table(
        test_path, columns=["instrument", "instrument_str"]).to_pylist() if r["instrument_str"] in names}

    source = pq.ParquetFile(args.source)
    metadata = source.read(columns=FIELDS).to_pylist()
    groups = defaultdict(lambda: defaultdict(list))
    for row in metadata:
        family, name = row["instrument_family_str"], row["instrument_str"]
        if (family in FAMILIES and row["instrument_source_str"] == "acoustic" and
                48 <= row["pitch"] <= 78 and row["sample_rate"] == SR and
                name not in names and row["instrument"] not in original_ids):
            assert name == row["note_str"].rsplit("-", 2)[0]
            groups[family][name].append(row)

    selected = {}
    for family in FAMILIES:
        instruments = groups[family]
        reserved = sorted(instruments, key=lambda name: (len(instruments[name]), name))[-2:]
        for rows in instruments.values():
            rows.sort(key=lambda r: hashlib.sha256(r["note_str"].encode()).digest())
        training = [rows for name, rows in sorted(instruments.items()) if name not in reserved]
        interleaved = [rows[i] for i in range(max(map(len, training))) for rows in training if i < len(rows)]
        for partition, rows in [("extra_train", interleaved[:240]), ("fresh_test", [r for name in reserved for r in instruments[name]])]:
            for row in rows:
                assert row["note_str"] not in selected
                selected[row["note_str"]] = (partition, row)
    samples = {}
    for batch in source.iter_batches(batch_size=12, columns=["note_str", "audio"]):
        for i, name in enumerate(batch.column(0).to_pylist()):
            if name in selected:
                audio = batch.column(1)[i]
                assert audio["sampling_rate"].as_py() == SR
                samples[name] = audio["array"].values.to_numpy()[4096:4096+N].astype(np.float32)
    assert selected.keys() == samples.keys()
    OUT.mkdir(parents=True, exist_ok=True)
    audit = {"source": TRAIN_URL, "sha256": TRAIN_SHA, "mirror_split": "train",
             "validation_check": {
                 "source": URL.replace("/test/test.parquet", "/validation/validation.parquet"),
                 "sha256": "a8f5b5b6db152c25c7f5bb6a72737470d1ae7744cd4d8e933bd5637decf3ac44",
                 "eligible_instruments": 23, "novel_instruments": 0,
                 "decision": "All 23 eligible instrument names also occur in the original cohort. Excluded the entire validation shard."},
             "identity_checks": ["instrument_str", "instrument", "exact float32 waveform SHA256"],
             "original_test_source": URL, "original_test_sha256": TEST_SHA,
             "original_instruments_excluded": sorted(names),
             "reproduce": "python -m harmonic_graffiti.expand_animate",
             "selection": "Reserve the two best-covered eligible instruments per family (ties favor lexicographically later identifiers). Use all reserved notes for blind evaluation. Rank notes within each remaining instrument by SHA256(note_str), then select up to 240 training notes per family by round-robin.",
             "sample_start": 4096, "sample_count": N, "sample_rate": SR, "partitions": {}}
    audit["duplicate_excerpts_excluded"] = []
    used_ids = set(original_ids)
    seen = {hashlib.sha256(w.tobytes()).hexdigest() for w in original_wave}
    with (OUT / "notes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["partition", *FIELDS, "wave_sha256"])
        writer.writeheader()
        for split in ["extra_train", "fresh_test"]:
            keys = sorted(n for n, (s, _) in selected.items() if s == split)
            rows = [selected[n][1] for n in keys]
            ids = {row["instrument"] for row in rows}
            assert not ids & used_ids
            used_ids.update(ids)
            retained = []
            for row in rows:
                wave = samples[row["note_str"]]
                assert wave.shape == (N,) and np.isfinite(wave).all()
                digest = hashlib.sha256(wave.tobytes()).hexdigest()
                if digest in seen:
                    audit["duplicate_excerpts_excluded"].append(row["note_str"])
                    continue
                retained.append(row)
                seen.add(digest)
                writer.writerow(dict(row, partition=split, wave_sha256=digest))
            rows = retained
            keys = [row["note_str"] for row in rows]
            ids = {row["instrument"] for row in rows}
            np.savez_compressed(DATA / f"{split}.npz", notes=keys, segments=[samples[n] for n in keys])
            audit["partitions"][split] = {"notes": len(keys), "instrument_count": len(ids),
                "instruments": sorted({r["instrument_str"] for r in rows}),
                "family_counts": {f: sum(r["instrument_family_str"] == f for r in rows) for f in FAMILIES}}
    (OUT / "split_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit["partitions"], indent=2))


if __name__ == "__main__":
    main()
