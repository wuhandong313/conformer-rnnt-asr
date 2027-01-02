"""Decompose saved Phone69 edit counts before pooling, with no new decoding.

With no arguments, verify the compact speaker tables and recompute all contrasts.
Pass --counts path/to/逐句计数.csv.gz to check the utterance aggregation as well.
Use --write only to regenerate the compact files from the frozen evaluation.
"""
from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DIGEST = "6588673a9710a7d1f44b5b9b9cd93ef3fe288d0e1aa992519cdec4c28f834143"
SYSTEMS = [f"{c}{d:02}" for d in (6, 8, 10, 12) for c in "STG"] + list("ABCDE")
PAIRS = [
    ("G06", "S10"), ("G08", "S12"), ("G06", "S12"),
    ("G06", "S06"), ("G08", "S08"), ("G10", "S10"), ("G12", "S12"),
    ("B", "A"),
]
GROUPS = ["slow", "mid", "fast"]
SIZES = dict(zip(GROUPS + ["all"], (36624, 83207, 69192, 189023)))
KEYS = (
    "utterances", "samples", "phones", "errors", "substitutions", "deletions",
    "insertions", "hyp_phones", "shortfall", "excess", "absolute_gap",
    "remaining_edits", "short_utts", "equal_utts", "long_utts",
)


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_or_check(name, rows, write):
    if write:
        with (ROOT / name).open("w", encoding="utf-8", newline="") as f:
            output = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            output.writeheader()
            output.writerows(rows)
    old = read(name)
    assert len(rows) == len(old) and list(rows[0]) == list(old[0])
    for got, want in zip(rows, old):
        for key, value in got.items():
            if isinstance(value, float):
                assert abs(value - float(want[key])) < 2e-8, (got, want)
            else:
                assert str(value) == want[key], (got, want)


def aggregate(path, write):
    assert sha256(path.read_bytes()).hexdigest() == DIGEST
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["uid"] for r in rows}) == 2620

    def col(name):
        return np.array([int(r[name]) for r in rows], dtype=np.int64)

    decile, phones, samples = map(col, ["decile", "phones", "samples"])
    assert np.array_equal(np.bincount(decile), [0] + [262] * 10)
    speakers = np.array([int(r["speaker"][1:]) - 1 for r in rows])
    assert set(speakers) == set(range(40))
    bins = np.select([decile <= 3, decile >= 8], [0, 2], default=1)
    stats, models = [], {}
    for model in SYSTEMS:
        err, sub, delete, ins = (
            col(model + "_" + suffix)
            for suffix in ("phone_errors", "sub", "del", "ins")
        )
        hyp = phones + ins - delete
        gap = abs(hyp - phones)
        rest = sub + 2 * np.minimum(delete, ins)
        assert (hyp >= 0).all() and np.array_equal(err, sub + delete + ins)
        assert np.array_equal(err, gap + rest)
        models[model] = dict(zip(KEYS, (
            np.ones_like(phones), samples, phones, err, sub, delete, ins, hyp,
            np.maximum(phones - hyp, 0), np.maximum(hyp - phones, 0),
            gap, rest, hyp < phones, hyp == phones, hyp > phones
        ), strict=True))
        x = np.column_stack(list(models[model].values()))
        stats_by_group = np.zeros((3, 40, len(KEYS)), dtype=np.int64)
        np.add.at(stats_by_group, (bins, speakers), x)
        for i, scope in enumerate(GROUPS):
            for speaker, vals in enumerate(stats_by_group[i]):
                stats.append(dict(model=model, scope=scope, speaker=f"P{speaker+1:02}",
                                  **dict(zip(KEYS, vals))))
    save_or_check("length_by_speaker.csv", stats, write)


def load_counts():
    cols = {k: i for i, k in enumerate(KEYS)}
    raw = read("length_by_speaker.csv")
    data = np.zeros((len(SYSTEMS), 3, 40, len(KEYS)), dtype=np.int64)
    original = {(r["model"], r["scope"], r["speaker"]): r for r in read("stress_by_speaker.csv")}
    seen = set()
    for r in raw:
        m, scope, spk = r["model"], r["scope"], r["speaker"]
        assert (m, scope, spk) not in seen
        seen.add((m, scope, spk))
        o = original[m, scope, spk]
        for k in ("errors", "substitutions", "deletions", "insertions"):
            assert r[k] == o[k + "69"]
        assert r["phones"] == o["phones"]
        data[SYSTEMS.index(m), GROUPS.index(scope), int(spk[1:]) - 1] = [int(r[k]) for k in KEYS]
    assert len(seen) == len(SYSTEMS) * 3 * 40 and np.all(data >= 0)
    blocks = {g: data[:, j] for j, g in enumerate(GROUPS)}
    blocks["all"] = data.sum(axis=1)
    for scope, a in blocks.items():
        v = {k: a[:, :, v] for k, v in cols.items()}
        for k in ["phones", "samples", "utterances"]:
            assert (v[k] == v[k][0]).all()
        assert v["phones"][0].sum() == SIZES[scope]
        assert (v["errors"] == v["absolute_gap"] + v["remaining_edits"]).all()
        assert (v["absolute_gap"] == v["shortfall"] + v["excess"]).all()
        assert (v["hyp_phones"] == v["phones"] - v["shortfall"] + v["excess"]).all()
        assert (v["hyp_phones"] == v["phones"] - v["deletions"] + v["insertions"]).all()
        assert (v["short_utts"] + v["equal_utts"] + v["long_utts"] == v["utterances"]).all()
        if scope == "all":
            assert v["samples"][0].sum() == 311239690
            assert v["utterances"][0].sum() == 2620
    return {g: {m: dict(zip(KEYS, a[i].T)) for i, m in enumerate(SYSTEMS)}
            for g, a in blocks.items()}


def contrasts(data, write):
    # One simultaneous family: 8 descriptive contrasts by 2 edit components, full split only.
    draws = np.random.default_rng(42).integers(0, 40, size=(20000, 40))
    hist = np.stack([np.bincount(d, minlength=40) for d in draws]).astype(float)
    parts = ["absolute_gap", "remaining_edits"]
    n = data["all"]["G06"]["phones"]
    changes = np.vstack([data["all"][l][k] - data["all"][r][k] for l, r in PAIRS for k in parts])
    estimate = changes.sum(axis=1) * 100 / n.sum()
    draws_pp = (changes @ hist.T) * 100 / (hist @ n)
    sd = draws_pp.std(axis=1, ddof=1)
    q = np.quantile(np.abs((draws_pp - estimate[:, None]) / sd[:, None]).max(axis=0), .95)
    output = []
    for j, (left, right) in enumerate(PAIRS):
        for scope in ["all"] + GROUPS:
            a, b = data[scope][left], data[scope][right]
            row = dict(left=left, right=right, scope=scope, phones=a["phones"].sum())
            for key in KEYS[3:]:
                row["delta_" + key] = (a[key] - b[key]).sum()
            for i, part in enumerate(parts):
                pp = row["delta_" + part] * 100 / row["phones"]
                row[part + "_pp"] = round(float(pp), 8)
                row[part + "_low"] = row[part + "_high"] = ""
                if scope == "all":
                    assert abs(pp - estimate[2 * j + i]) < 1e-10
                    margin = q * sd[2 * j + i]
                    row[part + "_low"] = round(float(pp - margin), 8)
                    row[part + "_high"] = round(float(pp + margin), 8)
            output.append(row)
    save_or_check("length_contrasts.csv", output, write)
    print(f"Checked 17 systems, 8 comparisons and 16 simultaneous intervals. Critical value {q:.8f}.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable all checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write and not args.counts:
        parser.error("--write requires --counts")
    if args.counts:
        aggregate(args.counts, args.write)
    contrasts(load_counts(), args.write)
