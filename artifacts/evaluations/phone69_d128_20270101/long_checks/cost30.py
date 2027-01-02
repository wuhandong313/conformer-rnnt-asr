"""Recompute the two 30 s budgets by rate, with paired speaker draws.

No decoding. Input rows contain sufficient counts, disjoint by speaker and rate.
GMAC is the estimated algorithmic count at 3001 input frames, excluding empty
attention slots. It is not a timing measurement or a mean across utterance costs.
"""
from pathlib import Path
import csv
import argparse
import numpy as np


BASE = Path(__file__).resolve().parent
D, T, F, KERNEL = 128, 3001, 512, 31
MODEL = {6: (10, 4_335_941_888, 4_231_862_144, 4.34),
         8: (12, 5_196_672_000, 5_076_263_568, 5.20)}


def read(name):
    with (BASE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_or_compare(name, records, write):
    path = BASE / name
    if write:
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
    other = read(name)
    assert len(records) == len(other)
    for a, b in zip(records, other):
        assert set(a) == set(b)
        for key, value in a.items():
            if isinstance(value, float):
                assert abs(value - float(b[key])) < 1e-8, (key, value, b[key])
            else:
                assert str(value) == b[key], (key, value, b[key])


def layers(q, m):
    return (q * (4*D*F + 5*D*D + D*KERNEL) + 2*m*D*D + 2*q*m*D).sum(axis=-1)


def fixed(depth):
    u = (T + 3)//4
    q = np.full(depth, u, dtype=np.int64)
    return int(layers(q, q) + 80*32*T + u*D*256)


def round_count(num, den):
    return (2*num + den)//(2*den)


def projected(counts, depth):
    # Totals: utterances, phones, errors WWZip, errors stride, input, candidates,
    # outputs and one separate nonempty segment count per layer.
    x = np.atleast_2d(counts).astype(np.int64)
    t, c, out = x[:, 4:7].T
    assert (t > 0).all() and (out > 0).all() and (out <= c).all()
    u = round_count(out*T, t)
    n = np.maximum(u, round_count(c*T, t))
    q = np.repeat(u[:, None], depth, axis=1)
    q[:, 0] = T
    raw = np.repeat(out[:, None], depth, axis=1)
    raw[:, 0] = t
    memory = x[:, 7:7+depth]
    assert np.all((memory > 0) & (memory <= raw))
    m = np.maximum(1, round_count(memory*q, raw))
    projection = T*80*D + u*D*256
    fusion = (T-1)*D + n*((7*D+6)*64 + 64*(32+16) + 32*7 + 16) + 7*D*u
    pool = ((2*q-1)*D).sum(axis=1)
    enc = layers(q, m) + projection + fusion + pool
    dense = layers(q, q) + projection + fusion
    return enc, u, n, m, dense


def main(write=False):
    records = read("calibration_speakers.csv")
    summary, variation = [], []
    assert len(records) == 800
    rng = np.random.default_rng(42)
    draws = rng.integers(0, 40, size=(20000, 40))
    weights = np.stack([(draws == i).sum(axis=1) for i in range(40)], axis=1)
    assert np.all(weights.sum(axis=1) == 40)
    for depth, (control, baseline, original, cap) in MODEL.items():
        assert fixed(control) == baseline
        key = f"G{depth:02}"
        part = [r for r in records if r["model"] == key]
        fields = ["utts", "phones", "ww_errors", "s_errors", "input", "candidates", "outputs"]
        fields.extend("M"+str(i+1) for i in range(depth))
        assert [(r["speaker"], int(r["bin"])) for r in part] == [
            (f"P{i:02}", b) for i in range(1, 41) for b in range(1, 11)]
        x = np.array([[int(r[k]) for k in fields] for r in part], dtype=np.int64).reshape(40, 10, -1)
        a = x.sum(axis=1)
        totals = a.sum(axis=0)
        assert tuple(totals[[0, 1, 4]]) == (2620, 189023, 1947238)
        assert np.all(x[:, :, 0].sum(axis=0) == 262)
        assert tuple(totals[[2, 3]]) == {6: (10984, 11738), 8: (10441, 11058)}[depth]
        assert projected(totals, depth)[0][0] == original
        groups = [("all", slice(0, 10)), ("slow", slice(0, 3)), ("middle", slice(3, 7)), ("fast", slice(7, 10))]
        groups.extend((f"D{d+1:02}", slice(d,d+1)) for d in range(10))
        for name, sel in groups:
            row = x[:, sel, :].sum(axis=(0, 1))
            mac, length, candidates, mem, dense = projected(row, depth)
            summary.append(dict(left=key, right=f"S{control}", scope=name,
                                utterances=int(row[0]), phones=int(row[1]), enc_left=int(mac[0]), enc_right=baseline,
                                gmac_left=float(mac[0]/1e9), gmac_right=baseline/1e9,
                                delta_mac_pct=round(float(100*(mac[0]/baseline - 1)), 8),
                                steps=int(length[0]), candidates=int(candidates[0]),
                                memory=" ".join(map(str, mem[0])), dense_if_same_queries=int(dense[0]),
                                errors_left=int(row[2]), errors_right=int(row[3]),
                                delta_PER_pp=round(float((row[2]-row[3])*100/row[1]), 8)))
        sample = weights @ a
        boot = projected(sample, depth)[0]
        loo = projected(totals - a, depth)[0]
        lo, hi = np.quantile(boot, [.025, .975])
        variation.append(dict(left=key, right=f"S{control}", cap_gmac=cap,
                              gmac=original/1e9, baseline=baseline/1e9,
                              gmac_low=round(float(lo/1e9), 9), gmac_high=round(float(hi/1e9), 9),
                              loo_low=float(loo.min()/1e9), loo_high=float(loo.max()/1e9),
                              samples=len(boot), below_stride=int(np.sum(boot < baseline)),
                              within_limit=int(np.sum(boot <= cap*1e9))))
    save_or_compare("rate_budget_30s.csv", summary, write)
    save_or_compare("budget_stability.csv", variation, write)
    print("Verified two full-corpus estimates, 20 separate decile estimates, 80 omissions and 40,000 speaker resamples.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable all checks.")
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    main(p.parse_args().write)
