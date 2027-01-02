"""Check the final 12+4 study inventory, counts, deciles and length contrasts.

Run locally with Python 3.10+ and NumPy. A private utterance-count archive can
be checked via --counts. Results never depend on audio or inference hardware.
"""
import argparse
import csv
import gzip
from hashlib import sha256
import math
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parent
FULL = {"S": "stride4", "T": "tadastride", "G": "gate7"}
ORDER = {f"{key}{depth:02}": f"{method}_d128_l{depth:02}" + (
    "_ddp" if key == "G" and depth == 12 else "")
    for depth in (6, 8, 10, 12) for key, method in FULL.items()}
ORDER.update(A="a_kv_hard", B="b_kv_weight7", C="c_kv_only", D="d_gate7_only")
MAIN = (("G06", "S10"), ("G08", "S12"))
SAME_DEPTH = tuple((f"G{d:02}", f"S{d:02}") for d in (6, 8, 10, 12))
PAIRS = MAIN + SAME_DEPTH + (("B", "A"),)
COUNTS = ("errors", "substitutions", "deletions", "insertions", "min_optimal_del",
          "max_optimal_del", "raw_frames", "steps")
KEYS = ("phone_errors", "sub", "del", "ins", "del_min", "del_max", "raw_frames", "output_steps")
DIGEST = "6588673a9710a7d1f44b5b9b9cd93ef3fe288d0e1aa992519cdec4c28f834143"
GROUPS = {"slow": (1, 2, 3), "mid": (4, 5, 6, 7), "fast": (8, 9, 10), "all": tuple(range(1, 11))}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def near(a, b, epsilon=5.1e-7):
    assert math.isclose(float(a), float(b), rel_tol=0, abs_tol=epsilon), (a, b)


def verify_inventory():
    models = read(ROOT / "models.csv")
    table = read(ROOT / "macs_30s.csv")
    assert [t["code"] for t in models] == list(ORDER)
    assert [t["ID"] for t in table] == list(ORDER.values())
    assert len({m["checkpoint_sha256"] for m in models}) == 16
    assert sum(int(m["updates"]) for m in models[:12]) == 1346950
    assert sum(int(m["updates"]) for m in models) == 1496238
    for m, t in zip(models, table, strict=True):
        code = m["code"]
        assert m["model_id"] == ORDER[code]
        assert m["role"] == ("main" if len(code) == 3 else "ablation")
        assert int(m["depth"]) == (int(code[1:]) if len(code) == 3 else 12)
        assert m["width"] == "128" and m["beam"] == "20" and m["precision"] == "FP32"
        assert m["subset"] == "test-clean" and (m["phones"], m["utterances"]) == ("189023", "2620")
        assert all(re.fullmatch(r"[0-9a-f]{64}", m[k]) for k in ("checkpoint_sha256", "predictions_sha256"))
        assert int(m["errors"]) == sum(int(m[k]) for k in COUNTS[1:4])
        near(m["PER_percent"], 100 * int(m["errors"]) / 189023, 1e-10)
        assert t["mel_frames"] == "3001" and t["output_frames"] == m["output_steps_30s"]
        count = sum(int(t[k]) for k in ("encoder_weights", "attention_products", "projections",
                                         "fusion_mlp", "detector_dots", "fusion_weighted_sum",
                                         "stride_scores", "dense_alignment"))
        assert count == int(t["encoder_compression_MAC_30s"])
        near(count / 1e9, m["encoder_compression_GMAC_30s"], 1e-11)
        near(count / 1e9, t["GMAC_30s"], 1e-11)
    if (ROOT.parent / "main.csv").is_file():
        original = read(ROOT.parent / "main.csv")
        variants = read(ROOT.parent / "ablation.csv")
        full = next(v for v in variants if v["code"] == "Full")
        assert full["checkpoint_sha256_prefix"] == original[-1]["checkpoint_sha256_prefix"]
        original.extend(v for v in variants if v["code"] in ("A", "B", "C", "D"))
        for m, row in zip(models, original, strict=True):
            assert m["model_id"] == row["ID"] and m["errors"] == row["phone_errors"]
            assert m["checkpoint_sha256"].startswith(row["checkpoint_sha256_prefix"])
            assert m["predictions_sha256"].startswith(row["csv_sha256_prefix"])
            assert m["epoch"] == row["epoch_best"] and m["updates"] == row["global_step_best"]
    return models


def verify_rates(models, path):
    data = read(ROOT / "rates.csv")
    grouped = {(r["id"], r["bin"]): r for r in data}
    assert len(data) == len(grouped) == 224
    raw = None
    if path:
        assert sha256(path.read_bytes()).hexdigest() == DIGEST
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
            raw = list(csv.DictReader(f))
        assert len(raw) == 2620
        assert raw == sorted(raw, key=lambda r: (int(r["phones"]) / (int(r["samples"]) / 16000), r["uid"]))
    for model in models:
        tag = model["code"]
        for i in range(1, 11):
            row = grouped[tag, f"D{i:02}"]
            assert int(row["utterances"]) == 262
            if raw is None:
                continue
            part = raw[262 * (i - 1):262 * i]
            assert all(int(r["decile"]) == i for r in part)
            assert len({r["speaker"] for r in part}) == int(row["speakers"])
            assert sum(int(r["phones"]) for r in part) == int(row["ref_phones"])
            for k, field in zip(KEYS, COUNTS, strict=True):
                assert int(row[field]) == sum(int(r[f"{tag}_{k}"]) for r in part)
        for scope, bins in GROUPS.items():
            summary = grouped[tag, scope]
            for col in ("ref_phones", "utterances", *COUNTS):
                assert int(summary[col]) == sum(int(grouped[tag, f"D{i:02}"][col]) for i in bins)
        for col in COUNTS[:4]:
            assert model[col] == grouped[tag, "all"][col]
    for row in data:
        n = int(row["ref_phones"])
        assert int(row["errors"]) == sum(int(row[k]) for k in COUNTS[1:4])
        assert int(row["min_optimal_del"]) <= int(row["deletions"]) <= int(row["max_optimal_del"])
        near(row["PER_percent"], 100 * int(row["errors"]) / n)
        near(row["del_percent"], 100 * int(row["deletions"]) / n)
    for (a, b), change in zip(MAIN, (-734, -572), strict=True):
        assert int(grouped[a, "fast"]["deletions"]) - int(grouped[b, "fast"]["deletions"]) == change


def verify_family():
    parent = ROOT.parent / "long_checks"
    folder = ROOT if (ROOT / "length_by_speaker.csv").exists() else parent
    totals = {k: np.zeros((40, 3), dtype=np.int64) for k in ORDER}
    seen = set()
    for row in read(folder / "length_by_speaker.csv"):
        tag, speaker, scope = row["model"], row["speaker"], row["scope"]
        if tag not in ORDER:
            continue
        assert (tag, speaker, scope) not in seen
        seen.add((tag, speaker, scope))
        values = [int(row[k]) for k in ("phones", "absolute_gap", "remaining_edits")]
        assert sum(values[1:]) == int(row["errors"])
        totals[tag][int(speaker[1:]) - 1] += values
    assert len(seen) == 16 * 40 * 3
    n = totals["G06"][:, 0]
    assert n.sum() == 189023 and all(np.array_equal(v[:, 0], n) for v in totals.values())
    draws = np.random.default_rng(42).integers(0, 40, (20000, 40))
    weights = np.stack([(draws == i).sum(axis=1) for i in range(40)], axis=1)
    diff = np.column_stack([(totals[a] - totals[b])[:, 1:] for a, b in PAIRS])
    point = 100 * diff.sum(axis=0) / n.sum()
    boot = 100 * (weights @ diff) / (weights @ n)[:, None]
    sd = boot.std(axis=0, ddof=1)
    q = np.quantile(np.max(np.abs((boot - point) / sd), axis=1), 0.95)
    near(q, 2.86091574, 1e-8)
    rows = read(ROOT / "length_contrasts.csv")
    assert len(rows) == 28
    rows = [r for r in rows if r["scope"] == "all"]
    assert [(r["left"], r["right"]) for r in rows] == list(PAIRS)
    for j, mean in enumerate(point):
        row = rows[j // 2]
        key = ("absolute_gap", "remaining_edits")[j % 2]
        assert int(row["delta_" + key]) == diff[:, j].sum()
        near(row[key + "_pp"], mean, 1e-8)
        near(row[key + "_low"], mean - q * sd[j], 1e-8)
        near(row[key + "_high"], mean + q * sd[j], 1e-8)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path)
    args = parser.parse_args()
    verify_rates(verify_inventory(), args.counts)
    verify_family()
    print("Verified 16 checkpoints, 16 fixed 30 s totals, 160 deciles, 64 aggregates and 14 length intervals.")
