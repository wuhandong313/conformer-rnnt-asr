"""Corpus error counts for whitespace-delimited phones or words."""

from __future__ import annotations


def token_error_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    """Count edits and reference units without modifying case or stress."""
    ref = reference.split()
    hyp = hypothesis.split()
    previous = list(range(len(hyp) + 1))
    for i, token in enumerate(ref, 1):
        row = [i]
        for j, predicted in enumerate(hyp, 1):
            row.append(min(row[-1] + 1, previous[j] + 1,
                           previous[j - 1] + (token != predicted)))
        previous = row
    return previous[-1], len(ref)


# Keep the original phone-specific API used by evaluation scripts.
phone_error_counts = token_error_counts
