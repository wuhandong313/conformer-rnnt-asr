"""Reference phone composition, deletion, and reference-position checks for WWZip.

Requires NumPy only. The preferred path is the one used for primary PER.
No insertions are assigned to reference phones. D and S+D ranges for each
class are marginal over optimal edit paths, not joint or confidence intervals.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CLASSES = {
    "affricate": "CH JH",
    "approximant": "L R W Y",
    "fricative": "DH F HH S SH TH V Z ZH",
    "nasal": "M N NG",
    "stop": "B D G K P T",
    "vowel": "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW",
}
BASE = sorted(t for group in CLASSES.values() for t in group.split())
CATEGORY = {t: c for c, group in CLASSES.items() for t in group.split()}
SCOPES = ["slow", "mid", "fast"]
MODELS = ["G06", "S10", "G08", "S12"]
PAIRS = [("G06", "S10"), ("G08", "S12")]


def read(filename):
    with (ROOT / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_or_write(name, rows, write):
    if write:
        with (ROOT / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    expected = read(name)
    assert len(rows) == len(expected)
    for actual, given in zip(rows, expected):
        assert set(actual) == set(given)
        for k, x in actual.items():
            if isinstance(x, (float, np.floating)):
                assert abs(float(given[k]) - x) < 2e-8, (given, actual)
            else:
                assert str(x) == given[k], (given, actual)


def counts():
    # Speaker, rate band, reference base phone. Sum over stress only AFTER alignment.
    n = np.zeros((40, 3, len(BASE)), np.int64)
    y = {m: np.zeros((40, 3, len(BASE), 2), np.int64) for m in MODELS}
    seen = set()
    for r in read("by_phone.csv"):
        s, g = int(r["speaker"][1:]) - 1, SCOPES.index(r["scope"])
        b = r["phone"].rstrip("012")
        assert b == r["base"] and CATEGORY[b] == r["category"]
        assert (s, g, r["phone"]) not in seen
        seen.add((s, g, r["phone"]))
        j = BASE.index(b)
        size = int(r["phones"])
        n[s, g, j] += size
        for m in MODELS:
            sub, delete = (int(r[m + "_" + k]) for k in ("S", "D"))
            assert 0 <= delete <= sub + delete <= size
            y[m][s, g, j] += [delete, sub + delete]
    assert (n.sum(axis=0) > 0).all() and len(BASE) == 39
    assert np.array_equal(n.sum(axis=(0, 2)), [36624, 83207, 69192])
    for r in read("stress_by_speaker.csv"):
        if r["model"] not in MODELS or r["scope"] == "all":
            continue
        s, g = int(r["speaker"][1:]) - 1, SCOPES.index(r["scope"])
        assert n[s, g].sum() == int(r["phones"])
        d, sd = y[r["model"]][s, g].sum(axis=0)
        assert d == int(r["deletions69"]) and sd - d == int(r["substitutions69"])
    return n, y


def standardize(n, y, write):
    weights = n.sum(axis=(0, 1)) / n.sum()
    totals = n.sum(axis=0)
    values = []
    for left, right in PAIRS:
        # Positive = larger reduction on the faster side. Linear reweighting by
        # pooled reference inventory, with all 39 phones in both rate groups.
        edits = (y[right] - y[left]).sum(axis=0)
        raw = 100 * edits.sum(axis=1) / totals.sum(axis=1)[:, None]
        adjusted = 100 * (edits / totals[:, :, None] * weights[None, :, None]).sum(axis=1)
        for k, name in enumerate(["D", "SD"]):
            for group, item in [("raw", raw), ("pooled39", adjusted)]:
                values.append(dict(left=left, right=right, measure=name, weights=group,
                                   slow_pp=round(item[0, k], 8), fast_pp=round(item[2, k], 8),
                                   extra_reduction_pp=round(item[2, k] - item[0, k], 8)))
    check_or_write("phone_standardization.csv", values, write)


def class_intervals(n, y, write):
    ranges = {}
    for r in read("phone_ranges.csv"):
        key = r["model"], r["scope"], r["speaker"], r["category"]
        assert key not in ranges
        ranges[key] = np.array(
            [int(r[k]) for k in ("min_D", "max_D", "min_SD", "max_SD")]
        ).reshape((2, 2))
    assert len(ranges) == 4 * 3 * 40 * 6
    rng = np.random.default_rng(42)
    draws = rng.integers(0, 40, size=(20000, 40))
    hist = np.stack([np.bincount(row, minlength=40) for row in draws]).astype(float)
    results, samples, estimates = [], [], []
    for c in CLASSES:
        ids = [i for i, b in enumerate(BASE) if CATEGORY[b] == c]
        ref = n[:, :, ids].sum(axis=2)
        totals, bounds = {}, {}
        for m in MODELS:
            totals[m] = y[m][:, :, ids, :].sum(axis=2)
            bounds[m] = np.stack(
                [np.stack([ranges[m, g, f"P{s+1:02}", c] for g in SCOPES]) for s in range(40)]
            )
            assert (bounds[m][..., 0] <= totals[m]).all()
            assert (totals[m] <= bounds[m][..., 1]).all()
            assert (bounds[m][..., 1] <= ref[:, :, None]).all()
        for left, right in PAIRS:
            # WWZip minus Stride 4. Less than zero favors WWZip.
            diff = totals[left] - totals[right]
            lo = bounds[left][..., 0] - bounds[right][..., 1]
            hi = bounds[left][..., 1] - bounds[right][..., 0]
            den = hist @ ref[:, 2]
            assert den.min() > 0
            for k, measure in enumerate(["D", "SD"]):
                h = diff[:, 2, k]
                samples.append((hist @ h) * 100 / den)
                estimates.append(100 * h.sum() / ref[:, 2].sum())
                a, b = totals[left][:, 2, k].sum(), totals[right][:, 2, k].sum()
                results.append(dict(left=left, right=right, category=c, metric=measure,
                                    fast_phones=ref[:, 2].sum(), left_edits=a, right_edits=b,
                                    delta_count=h.sum(), min_delta=lo[:, 2, k].sum(),
                                    max_delta=hi[:, 2, k].sum()))
    std = np.std(samples, axis=1, ddof=1)
    assert std.min() > 0
    pivot = (np.stack(samples) - np.array(estimates)[:, None]) / std[:, None]
    crit = np.quantile(np.abs(pivot).max(axis=0), .95)
    for row, point, se in zip(results, estimates, std):
        row.update(delta_pp=round(point, 8), low_pp=round(point - crit * se, 8),
                   high_pp=round(point + crit * se, 8))
    check_or_write("phone_classes_fast.csv", results, write)
    print(f"Verified 39 phone types, 6 classes and 24 intervals. Critical value {crit:.8f}.")


def main(write=False):
    n, y = counts()
    standardize(n, y, write)
    class_intervals(n, y, write)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable all checks.")
    main()
