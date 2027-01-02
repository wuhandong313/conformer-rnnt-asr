"""Independent reference scorer for phone-specific edit counts and path ranges.

Example: python score_reference.py utterances.csv > reference_counts.csv
CSV input has uid, ref, hyp. Use whitespace-delimited Phone69 sequences.
No model, audio, timing, third-party aligner, or test-set IDs required.
"""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import sys

from phone_contrasts import CATEGORY, CLASSES


def score(ref: list[str], hyp: list[str]):
    """Return canonical counts by reference label and exact class-specific ranges."""
    n, m = len(ref), len(hyp)
    dist = [list(range(m + 1))]
    for i, source in enumerate(ref, start=1):
        row = [i]
        for j, target in enumerate(hyp, start=1):
            row.append(min(dist[-1][j - 1] + int(source != target),
                           dist[-1][j] + 1, row[-1] + 1))
        dist.append(row)
    category = [list(CLASSES).index(CATEGORY[t.rstrip("012")]) for t in ref]

    def predecessors(i, j):
        # Return all optimal incoming arcs in the order used for the original PER.
        if i and j and dist[i][j] == dist[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            yield (i - 1, j - 1, "S" if ref[i - 1] != hyp[j - 1] else "C")
        if i and dist[i][j] == dist[i - 1][j] + 1:
            yield (i - 1, j, "D")
        if j and dist[i][j] == dist[i][j - 1] + 1:
            yield (i, j - 1, "I")

    counts = {p: [0, 0, 0] for p in sorted(set(ref))}
    i, j, inserted = n, m, 0
    while i or j:
        i, j, op = next(predecessors(i, j))
        if op == "I":
            inserted += 1
        else:
            counts[ref[i]][0] += 1
            if op != "C":
                counts[ref[i]][1 if op == "S" else 2] += 1
    assert sum(s + d for _, s, d in counts.values()) + inserted == dist[n][m]

    # For each class compute minimum D, maximum D, minimum S+D, maximum S+D.
    # The path need not be the same for the minimum and the maximum.
    @lru_cache(maxsize=None)
    def ranges(i, j):
        if not i or not j:
            base = [0] * (4 * len(CLASSES))
            for group in category[:i]:
                for k in range(4):
                    base[4 * group + k] += 1
            return tuple(base)
        candidates = []
        for a, b, op in predecessors(i, j):
            v = list(ranges(a, b))
            if op in ("S", "D"):
                start = 4 * category[a]
                for k in range(0 if op == "D" else 2, 4):
                    v[start + k] += 1
            candidates.append(v)
        if len(candidates) == 1:
            return tuple(candidates[0])
        return tuple((min(col) if k % 2 == 0 else max(col))
                     for k, col in enumerate(zip(*candidates)))

    result = ranges(n, m)
    ranges.cache_clear()
    return counts, inserted, dist[n][m], {
        c: result[4 * k : 4 * k + 4] for k, c in enumerate(CLASSES)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["uid", "category", "N", "S", "D", "min_D", "max_D", "min_SD", "max_SD"])
    with open(args.file, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            counts, _, _, bounds = score(row["ref"].split(), row["hyp"].split())
            for c, values in bounds.items():
                group = [v for p, v in counts.items() if CATEGORY[p.rstrip("012")] == c]
                totals = [sum(v) for v in zip(*group)] if group else [0, 0, 0]
                writer.writerow([row["uid"], c, *totals, *values])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable all checks.")
    main()
