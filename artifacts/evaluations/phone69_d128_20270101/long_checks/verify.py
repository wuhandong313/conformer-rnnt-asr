"""Recompute all WWZip long-paper intervals using speaker-level edit counts.

Run with Python 3.10+ and NumPy 1.22+. No audio, checkpoint or accelerator needed.
"""

from __future__ import annotations

import csv
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SIZES = {"all": 189023, "slow": 36624, "mid": 83207, "fast": 69192}
DEPTHS = (6, 8, 10, 12)
KEYS = [(f"G{x:02d}", f"{name}{y:02d}") for x, name, y in product(DEPTHS, "ST", DEPTHS)]
LABELS = {"Phone69": "69", "Base39": "39"}


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def validate_counts() -> dict[tuple[str, str], np.ndarray]:
    raw = rows(ROOT / "stress_by_speaker.csv")
    scores = rows(ROOT / "stress_scores.csv")
    columns = list(raw[0])[3:]
    assert len(raw) == 17 * 4 * 40 and len(scores) == 17 * 4
    groups = {}
    for score in scores:
        model, scope = score["model"], score["scope"]
        rr = sorted(
            (r for r in raw if (r["model"], r["scope"]) == (model, scope)),
            key=lambda r: r["speaker"],
        )
        assert [r["speaker"] for r in rr] == [f"P{i:02}" for i in range(1, 41)]
        vals = np.array([[int(r[k]) for k in columns] for r in rr], dtype=np.int64)
        n = vals[:, 0]
        assert n.sum() == SIZES[scope] and np.all(vals >= 0)
        np.testing.assert_array_equal(vals.sum(axis=0), [int(score[k]) for k in columns])
        for j, suffix in [(1, "69"), (5, "39")]:
            np.testing.assert_array_equal(vals[:, j], vals[:, j + 1 : j + 4].sum(axis=1))
            np.testing.assert_allclose(
                100 * vals[:, j].sum() / n.sum(),
                float(score[f"PER{suffix}_pct"]),
                atol=5.1e-9,
                rtol=0,
            )
        assert np.all(vals[:, 5] <= vals[:, 1])
        assert np.all(vals[:, 9] <= vals[:, 7]) and np.all(vals[:, 7] <= vals[:, 10])
        assert (model, scope) not in groups
        groups[model, scope] = vals
    for model in {k for k, _ in groups}:
        np.testing.assert_array_equal(
            groups[model, "all"], sum(groups[model, c] for c in ("slow", "mid", "fast"))
        )
        for c in SIZES:
            np.testing.assert_array_equal(groups[model, c][:, 0], groups["G06", c][:, 0])
    if (ROOT.parent / "main.csv").is_file() and (
        ROOT.parent / "speaker_errors.csv"
    ).is_file():
        old = rows(ROOT.parent / "speaker_errors.csv")
        for item in rows(ROOT.parent / "main.csv"):
            model = item["method"][0] + item["layers"].zfill(2)
            np.testing.assert_array_equal(
                groups[model, "all"][:, 1], [int(r[item["ID"]]) for r in old]
            )
            assert groups[model, "all"][:, 1].sum() == int(item["phone_errors"])
    print("Verified 17 models, 4 scopes and 40 speakers for both alphabets.")
    return groups


def intervals(groups: dict[tuple[str, str], np.ndarray]) -> None:
    raw = rows(ROOT / "depth_intervals.csv")
    saved = {(r["left"], r["right"], r["score"], r["scope"]): r for r in raw}
    assert len(saved) == len(raw) == 256
    rng = np.random.default_rng(42)
    # Resample speaker indices directly. Compute ratios after pooling the counts.
    draws = rng.integers(0, 40, size=(20000, 40))
    for scope, score in product(SIZES, LABELS):
        n = groups["G06", scope][:, 0]
        den = n[draws].sum(axis=1)
        assert den.min() > 0
        start = 1 if score == "Phone69" else 5
        cells = [saved[left, right, score, scope] for left, right in KEYS]
        contrasts = []
        for (left, right), cell in zip(KEYS, cells, strict=True):
            delta = (groups[left, scope] - groups[right, scope])[:, start : start + 4]
            assert int(cell["phones"]) == n.sum()
            np.testing.assert_array_equal(
                delta.sum(axis=0), [int(cell[k]) for k in ["errors", "S", "D", "I"]]
            )
            contrasts.append(delta)
        for col, measure in [(0, "PER"), (2, "Del")]:
            # Different computation from the count-matrix product used to generate the tables.
            estimates = np.array([100 * a[:, col].sum() / n.sum() for a in contrasts])
            boot = np.array([100 * a[:, col][draws].sum(axis=1) / den for a in contrasts])
            std = boot.std(axis=1, ddof=1)
            assert std.min() > 0
            pivots = np.abs(boot - estimates[:, None]) / std[:, None]
            q = np.percentile(pivots.max(axis=0), 95)
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=1)
            wanted = np.column_stack(
                [
                    estimates,
                    estimates - q * std,
                    estimates + q * std,
                    lo,
                    hi,
                    np.repeat(q, len(KEYS)),
                ]
            )
            saved_fields = [
                "pp",
                "max32_low",
                "max32_high",
                "paired_low",
                "paired_high",
                "max32_critical",
            ]
            check = [[float(cell[f"{measure}_{c}"]) for c in saved_fields] for cell in cells]
            np.testing.assert_allclose(wanted, check, rtol=0, atol=5.1e-9)
            if (measure, score, scope) == ("PER", "Phone69", "all"):
                print(f"Primary 32-comparison critical value: {q:.8f}")
                for pair in [("G06", "S10"), ("G08", "S12")]:
                    value, a, b = wanted[KEYS.index(pair), :3]
                    print(f"{pair[0]} minus {pair[1]}: {value:+.3f} pp [{a:+.3f}, {b:+.3f}]")
    print("Verified 256 contrasts with paired and simultaneous PER and deletion intervals.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable consistency checks.")
    intervals(validate_counts())
