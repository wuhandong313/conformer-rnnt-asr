"""Re-score a CSV of space-separated Phone69 references and hypotheses, keeping edit ties.

Usage: python score_phones.py utterances.csv > scores.csv
This optional reference implementation does not require the training repository.
"""

from __future__ import annotations
import argparse
import csv
import re
import sys
from pathlib import Path


def align(x: list[str], y: list[str]) -> tuple[int, ...]:
    # A cell stores the minimum cost, S/D/I on the preferred optimal path,
    # and the minimum and maximum D over *all* optimal paths.
    prev = [(j, 0, 0, j, 0, 0) for j in range(len(y) + 1)]
    for i, source in enumerate(x, 1):
        row = [(i, 0, i, 0, i, i)]
        for j, target in enumerate(y, 1):
            diagonal, up, left = prev[j - 1], prev[j], row[j - 1]
            sub = int(source != target)
            scores = (diagonal[0] + sub, up[0] + 1, left[0] + 1)
            best = min(scores)
            op = scores.index(best)  # Prefer diagonal, deletion, insertion on ties.
            parents = (diagonal, up, left)
            parent = parents[op]
            lo = min(p[4] + (k == 1) for k, p in enumerate(parents) if scores[k] == best)
            hi = max(p[5] + (k == 1) for k, p in enumerate(parents) if scores[k] == best)
            row.append(
                (
                    best,
                    parent[1] + (sub if op == 0 else 0),
                    parent[2] + (op == 1),
                    parent[3] + (op == 2),
                    lo,
                    hi,
                )
            )
        prev = row
    return prev[-1]


def score(ref: str, hyp: str) -> tuple[int, ...]:
    x, y = ref.split(), hyp.split()

    def strip_stress(z: list[str]) -> list[str]:
        return [re.sub(r"[012]$", "", tok) for tok in z]

    a, b = align(x, y), align(strip_stress(x), strip_stress(y))
    assert a[0] >= b[0]
    return (len(x), *a, *b)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    fields = (
        "errors",
        "substitutions",
        "deletions",
        "insertions",
        "min_deletions",
        "max_deletions",
    )
    out.writerow(["uid", "phones"] + [f + suffix for suffix in ("69", "39") for f in fields])
    with args.file.open(encoding="utf-8-sig", newline="") as infile:
        for row in csv.DictReader(infile):
            out.writerow([row["uid"], *score(row["ref"], row["hyp"])])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable all checks.")
    main()
