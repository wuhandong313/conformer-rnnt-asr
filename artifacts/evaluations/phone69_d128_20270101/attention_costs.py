"""Recompute the cost of attention at fixed query lengths, without inference.

Run with Python 3.10+, NumPy and PyYAML. A row uses the same query and output
lengths in all three calculations. The full-attention column only changes the
operation count. It does not predict the error rate of another model.
"""
import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "scripts/evaluation/theoretical_phone69_macs.py").is_file())
sys.path.insert(0, str(ROOT))

from scripts.evaluation.theoretical_phone69_macs import encoder_macs  # noqa: E402

D = 128
SECONDS = 19452.480625
LEGACY = ROOT / "artifacts/evaluations/phone69_460h_stride_sweep_local_cpu_20261111/stride1_proj128"
OUTPUT = HERE / "attention_costs.csv"


def read(filename):
    with (HERE / filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def capacities(q):
    """Batched extrema keys include a leading segment and slots for interior extrema."""
    assert np.all(q >= 2)
    return 1 + (q - 2) - (q - 2) // 3


def alternate_costs(encoder, queries, keys, products, pooled, static):
    """The two K/V projections cost 2D² per slot. QK and AV use 2QD per slot."""
    q = np.asarray(queries, dtype=np.int64)
    n_queries = int(q.sum())
    dense_products = int((q * q).sum())
    assert 0 < keys <= n_queries and 0 < products <= dense_products
    if not pooled:
        assert keys == n_queries and products == dense_products
        return encoder, encoder
    allocated = encoder
    if static:
        cap = capacities(q)
        assert keys <= cap.sum() and products <= (q * cap).sum()
        allocated += 2 * D**2 * (int(cap.sum()) - keys)
        allocated += 2 * D * (int((q * cap).sum()) - products)
    dense = encoder + 2 * D**2 * (n_queries - keys) + 2 * D * (dense_products - products)
    # With full-length K/V, omit segment boundary dot products and segment sums.
    # Keep the detector, both heads and mixing for any separate frame selector.
    dense -= D * (2 * n_queries - q.size)
    return allocated, dense


def recompute():
    traces = json.loads((HERE / "traces_30s.json").read_text())
    calibration = json.loads((HERE / "calibration.json").read_text())
    corpus = {r["ID"]: r for r in read("component_counts.csv")}
    lengths = read("attention_lengths.csv")
    inventory = json.loads((LEGACY / "manifest.json").read_text())["audio"]
    assert len(lengths) == len(inventory) == 2620
    raw = np.array([int(r["mel_frames"]) for r in lengths])
    np.testing.assert_array_equal(raw, [a["samples"] // 160 + 1 for a in inventory])
    systems = [r for r in read("main.csv") if r["method"] == "Gate7"]
    systems += [r for r in read("ablation.csv") if r["code"] in {"A", "B", "C", "D"} and r["status"] == "verified"]
    assert set(lengths[0]) == {"mel_frames"} | {r["ID"] for r in systems}
    records = []
    for record in systems:
        name = record["ID"]
        model = yaml.safe_load((ROOT / record["config_source"]).read_text())["model"]
        pooled = "segment_attention" in model
        static = pooled and model["compression"].get("execution_backend") == "batched"
        trace = traces[name]
        q = np.array(trace["layer_frames"])
        m = np.array(trace.get("attention_segments", q))
        depth = int(record["layers"])
        assert len(q) == len(m) == depth and q[0] == 3001
        nominal = sum(encoder_macs(model, trace).values())
        assert nominal == round(float(record["GMAC_30s"]) * 1e9)
        slots, dense = alternate_costs(nominal, q, int(m.sum()), int(q @ m), pooled, static)
        padded_trace = deepcopy(trace)
        if static:
            padded_trace["attention_segments"] = capacities(q).tolist()
        assert slots == sum(encoder_macs(model, padded_trace).values())
        ordinary = deepcopy(model)
        ordinary.pop("segment_attention", None)
        ordinary_trace = deepcopy(trace)
        ordinary_trace.pop("attention_segments", None)
        assert dense == sum(encoder_macs(ordinary, ordinary_trace).values())

        summary = calibration[name]
        out = np.array([int(r[name]) for r in lengths])
        assert np.all((0 < out) & (out <= raw))
        if not model["compression"]["stages"]:
            np.testing.assert_array_equal(out, raw)
        observed = np.column_stack([raw] + [out] * (depth - 1))
        np.testing.assert_array_equal(observed.sum(axis=0), summary["layer_frame_totals"])
        keys = sum(summary["layer_segment_totals"]) if pooled else int(observed.sum())
        costs = corpus[name]
        enc, total = int(costs["encoder_and_compression"]), int(costs["total"])
        search = int(costs["predictor"]) + int(costs["joiner"])
        assert total == enc + search
        all_slots, all_dense = alternate_costs(
            enc, observed, keys, summary["sum_query_times_memory"], pooled, static
        )
        records.append({
            "ID": name,
            "attention": "batched segments" if static else ("compact segments" if pooled else "full"),
            "encoder_nonempty_GMAC_30s": nominal / 1e9,
            "encoder_allocated_GMAC_30s": slots / 1e9,
            "encoder_dense_same_queries_GMAC_30s": dense / 1e9,
            "encoder_nonempty_GMAC_per_audio_s": enc / SECONDS / 1e9,
            "encoder_allocated_GMAC_per_audio_s": all_slots / SECONDS / 1e9,
            "encoder_dense_same_queries_GMAC_per_audio_s": all_dense / SECONDS / 1e9,
            "beam20_nonempty_GMAC_per_audio_s": total / SECONDS / 1e9,
            "beam20_allocated_GMAC_per_audio_s": (all_slots + search) / SECONDS / 1e9,
        })
    return records


def main():
    if not __debug__:
        raise RuntimeError("Use an interpreter with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the derived table before checking it.")
    args = parser.parse_args()
    records = recompute()
    if args.write:
        with OUTPUT.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    assert read(OUTPUT.name) == [{k: str(v) for k, v in row.items()} for row in records]
    print(f"Verified {len(records)} attention-cost comparisons at fixed and observed query lengths.")


if __name__ == "__main__":
    main()
