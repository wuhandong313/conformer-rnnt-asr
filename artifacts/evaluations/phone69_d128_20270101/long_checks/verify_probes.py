"""Recompute the matched frozen-model checks from the two small CSV files.

Uses only NumPy. Eight layer measurements from one speaker are averaged
before any bootstrap draw. The five contrasts form one joint family.
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ATTENTION = ["extrema", "no_log", "uniform"]
FUSION = ["trained", "mean", "center", "spaced"]


def read(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def audit(write=False):
    rows = read("attention_local.csv")
    likelihood = read("fusion_local.csv")
    assert len(rows) == 320 and len(likelihood) == 40
    assert sum(int(r["phones"]) for r in likelihood) == 3494
    assert sum(int(r["changed"]) for r in likelihood) == 2169
    attention, fusion = [], []
    for j, r in enumerate(likelihood, 1):
        uid = f"Q{j:02}"
        assert r["sample"] == uid
        a = [z for z in rows if z["sample"] == uid]
        assert [int(z["layer"]) for z in a] == list(range(1, 9))
        frames, kept, n, protected, changed = map(
            int, (r[k] for k in ("frames", "kept", "candidates", "anchors", "changed"))
        )
        assert [int(z["queries"]) for z in a] == [frames] + [kept] * 7
        assert all(0 < int(z["segments"]) <= int(z["queries"]) for z in a)
        assert kept == max(protected, int(.75 * n + .5))
        assert 0 <= changed <= min(kept - protected, n - kept)
        assert max(float(z["reconstruction_rel"]) for z in a) < 1.31e-6
        matrix = []
        for z in a:
            values = [float(z[k + "_diff_norm"]) / float(z["dense_norm"]) for k in ATTENTION]
            assert all(abs(float(z[k + "_rel"]) - v) < 1e-12 for k, v in zip(ATTENTION, values))
            matrix.append(values)
        attention.append(matrix)
        assert max(abs(float(r[k + "_nll"]) - float(r[k + "_fp64"])) for k in FUSION) < .0001
        fusion.append([float(r[k + "_nll"]) / int(r["phones"]) for k in FUSION])
    by_layer = np.asarray(attention)
    x, y = by_layer.mean(axis=1), np.asarray(fusion)
    print("Per-layer mean errors (extrema, no log, uniform)\n", by_layer.mean(0).round(6))
    print("Mean reference NLL per phone (trained, mean, center, spaced)", y.mean(0).round(6))
    differences = np.column_stack((x[:, 1:] - x[:, :1], y[:, 1:] - y[:, :1]))
    means = differences.mean(axis=0)
    draws = np.random.default_rng(42).integers(0, 40, (20000, 40))
    boot = differences[draws].mean(axis=1)
    sd = boot.std(axis=0, ddof=1)
    q = np.percentile(np.max(np.abs(boot - means) / sd, axis=1), 95)
    out = []
    for i, name in enumerate(ATTENTION[1:] + FUSION[1:]):
        a, b = (x, i + 1) if i < 2 else (y, i - 1)
        out.append(dict(
            measure="relative_norm" if i < 2 else "NLL_per_phone", control=name,
            original=round(a[:, 0].mean(), 8), alternative=round(a[:, b].mean(), 8),
            delta=round(means[i], 8), low=round(means[i] - q * sd[i], 8),
            high=round(means[i] + q * sd[i], 8), higher=(differences[:, i] > 0).sum(),
            lower=(differences[:, i] < 0).sum(), tied=(differences[:, i] == 0).sum()
        ))
    if write:
        with (ROOT / "diagnostic_contrasts.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=out[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(out)
    for got, expected in zip(out, read("diagnostic_contrasts.csv"), strict=True):
        for key, value in got.items():
            if isinstance(value, (float, np.floating)):
                assert abs(value - float(expected[key])) < 2e-8
            else:
                assert str(value) == expected[key]
    print(f"Verified 40 speakers, 320 layer cases, 160 target scores. Critical value {q:.8f}.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable all checks.")
    audit()
