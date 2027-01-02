"""Recalculate independent TadaStride follow-up statistics from speaker counts.

Run python verify.py in this directory with Python 3.10+ and NumPy installed.
No audio, models, training, decoding, or server access is required.
"""
from pathlib import Path
import csv
import math
import re

import numpy as np


ROOT = Path(__file__).resolve().parent
FIELDS = ("errors", "substitutions", "deletions", "insertions",
          "min_optimal_del", "max_optimal_del", "raw_frames", "steps")


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def unique(rows, *keys):
    result = {tuple(row[key] for key in keys): row for row in rows}
    assert len(rows) == len(result)
    return result


def near(x, y, digits=6):
    assert math.isclose(float(x), float(y), abs_tol=0.51 * 10**(-digits), rel_tol=0), (x, y)


def structural_macs(depth):
    """D128, stride four, 80 input features, dense aligner and Conformer."""
    raw, frames, width = 3001, 751, 128
    projections = frames * width * (80 + 256)
    layers = frames * (4 * width * 512 + 7 * width**2 + 31 * width)
    aligner = raw * 80 * (1 + frames)
    return projections + depth * (layers + 2 * frames**2 * width) + aligner


def group_sums(data, systems):
    unique(data, "speaker", "decile")
    bins = np.array([int(row["decile"]) for row in data])
    speakers = np.array([int(row["speaker"][1:]) - 1 for row in data])
    assert set(speakers) == set(range(40)) and set(bins) == set(range(1, 11))
    shared = np.array([[int(row[k]) for k in ("utterances", "phones", "samples")] for row in data])
    assert np.all(shared > 0) and shared.sum(axis=0).tolist() == [2620, 189023, 311239690]
    by_model = {
        model: np.array([[int(row[f"{model}_{k}"]) for k in FIELDS] for row in data], dtype=np.int64)
        for model in systems
    }
    for model, values in by_model.items():
        assert np.all(values >= 0) and np.all(values[:, 0] == values[:, 1:4].sum(axis=1))
        assert np.all(values[:, 4] <= values[:, 2]) and np.all(values[:, 2] <= values[:, 5])
        assert np.all(values[:, 6] >= values[:, 7]) and values[:, 6].sum() == 1947238
        if model.startswith("T"):
            assert values[:, 7].sum() == 487781
            np.testing.assert_array_equal(values[:, 6:8], by_model[model[:3]][:, 6:8])
    groups = {f"D{i:02d}": bins == i for i in range(1, 11)}
    groups.update(all=bins > 0, slow=bins <= 3, mid=(4 <= bins) & (bins <= 7), fast=bins >= 8)
    result = {}
    for key, mask in groups.items():
        u, phones, samples = shared[mask].sum(axis=0)
        if key.startswith("D"):
            assert u == 262
        totals = {}
        for model, values in by_model.items():
            a = np.zeros((40, len(FIELDS)), dtype=np.int64)
            np.add.at(a, speakers[mask], values[mask])
            totals[model] = a
        speaker_phones = np.bincount(speakers[mask], weights=shared[mask, 1], minlength=40)
        result[key] = (u, samples / 16000, speaker_phones, totals)
    return result


def verify_metrics(key, system, row, grouped):
    u, seconds, speaker_phones, tables = grouped[key]
    den = speaker_phones.sum()
    counts = tables[system].sum(axis=0)
    assert u == int(row["utterances"]) and den == int(row["ref_phones"])
    assert int(row["speakers"]) == np.count_nonzero(speaker_phones)
    near(seconds, row["duration_s"])
    near(den / seconds, row["phones_s"])
    for i, column in enumerate(FIELDS[:8]):
        assert counts[i] == int(row[column])
    for i, field in [(0, "PER_percent"), (2, "del_percent")]:
        near(100 * counts[i] / den, row[field])
    near(counts[7] / seconds, row["steps_s"])
    near(counts[7] / den, row["steps_phone"])
    near(structural_macs(int(system[1:3])) / 1e9, row["gmac_30s"], 9)


def verify_contrast(key, repeat, other, line, grouped):
    _, _, speaker_phones, tables = grouped[key]
    a, b = tables[repeat].sum(axis=0), tables[other].sum(axis=0)
    diff = a - b
    phones = speaker_phones.sum()
    assert int(line["reference_phones"]) == phones
    assert int(line["speakers"]) == np.count_nonzero(speaker_phones)
    change = tables[repeat][:, 0] - tables[other][:, 0]
    assert np.count_nonzero(change < 0) == int(line["speakers_improved"])
    assert np.count_nonzero(change > 0) == int(line["speakers_worse"])
    for i, field in enumerate(("delta_errors", "delta_S", "delta_D", "delta_I")):
        assert diff[i] == int(line[field])
    assert a[4] - b[5] == int(line["delta_D_min"])
    assert a[5] - b[4] == int(line["delta_D_max"])
    near(100 * diff[0] / phones, line["delta_PER_pp"])
    near(100 * diff[2] / phones, line["delta_del_pp"])
    near(diff[7] / phones, line["delta_steps_phone"])



def interval_draws():
    trials = np.random.default_rng(42).integers(40, size=(20_000, 40))
    weights = np.zeros_like(trials, dtype=float)
    for column in trials.T:
        weights[np.arange(len(trials)), column] += 1
    assert np.all(weights.sum(axis=1) == 40)
    return weights


def main():
    provenance = unique(read("provenance"), "tag")
    rates = unique(read("rates"), "id", "bin")
    pairs = unique(read("contrasts"), "left", "right", "bin")
    bands = unique(read("speaker_intervals"), "repeat", "other")
    people = unique(read("speaker_errors"), "repeat", "speaker_id")
    assert len(rates) == 28 and len(bands) == 6 and len(pairs) == 84 and len(people) == 80
    assert set(provenance) == {("T10R",), ("T12R",)}
    codes = {s for a, b in bands for s in (a, b)}
    grouped = group_sums(read("speaker_bins"), codes)
    _, _, speaker_phones, counts = grouped["all"]
    weights = interval_draws()
    recordings = unique(read("reference"), "id")
    assert set(recordings) == {(code,) for code in codes if not code.endswith("R")}
    for (key,), ref in recordings.items():
        metrics = counts[key].sum(axis=0)
        assert int(ref["errors"]) == metrics[0]
        assert int(ref["deletions"]) == metrics[2] and int(ref["insertions"]) == metrics[3]
        if key.startswith("T"):
            near(structural_macs(int(key[1:])) / 1e9, ref["fixed_30s"], 9)
    for depth in (10, 12):
        tag = f"T{depth}R"
        origin = provenance[tag,]
        assert origin["protocol"] == "FP32 CPU batch 1 beam 20"
        assert origin["seed"] == "42" and origin["max_phones"] == "6500"
        for field in ["checkpoint_sha256", "evaluator_sha256", "source_sha256",
                      "effective_config_sha256", "recipe_sha256"]:
            assert re.fullmatch("[0-9a-f]{64}", origin[field])
        assert origin["checkpoint_sha256"] != recordings[tag[:3],]["checkpoint_sha256"]
        assert re.fullmatch("[0-9a-f]{40}", origin["commit"])
        assert re.fullmatch("[0-9a-f]{40}", origin["evaluation_commit"])
        epoch, step = map(int, (origin["epoch_selected"], origin["step_selected"]))
        assert 1 <= epoch <= int(origin["epoch_last"]) <= 80 and 1 <= step <= int(origin["step_last"])
        assert int(origin["epoch_last"]) >= 40
        assert re.fullmatch(fr"val-none-epoch=0*{epoch - 1}-step={step}(?:-v\d+)?\.ckpt", origin["checkpoint"])
        near(structural_macs(depth) / 1e9, origin["fixed_30s"], 9)
        for group in grouped:
            verify_metrics(group, tag, rates[tag, group], grouped)
        for i in range(40):
            one = people[tag, f"P{i+1:02}"]
            assert int(one["phones"]) == speaker_phones[i]
            for col, field in ((0, "errors"), (2, "deletions"), (3, "insertions")):
                assert counts[tag][i, col] == int(one[field])
        for prefix in ("T", "G", "S"):
            other = prefix + str(depth)
            for group in grouped:
                line = pairs[tag, other, group]
                verify_contrast(group, tag, other, line, grouped)
                near(float(origin["fixed_30s"]) - float(recordings[other,]["fixed_30s"]),
                     line["delta_gmac_30s"], 9)
            delta = counts[tag][:, 0] - counts[other][:, 0]
            band = bands[tag, other]
            assert int(delta.sum()) == int(band["delta_errors"])
            near(100 * delta.sum() / speaker_phones.sum(), band["delta_PER_pp"], 11)
            for field, comparison in (("fewer", delta < 0), ("tied", delta == 0), ("more", delta > 0)):
                assert np.count_nonzero(comparison) == int(band[field])
            interval = np.quantile(100 * (weights @ delta) / (weights @ speaker_phones), (0.025, 0.975))
            for value, field in zip(interval, ("ci_low_pp", "ci_high_pp")):
                near(value, band[field], 11)
    print("Verified 2 full runs, 28 rate groups, 84 contrasts, 6 speaker intervals and 2 fixed MAC counts.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable all checks.")
    main()
