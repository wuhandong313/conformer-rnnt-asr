"""Measure the acoustic support of Mel selections against existing MFA alignments."""

from collections import Counter
import csv
import hashlib
import json
import re

import numpy as np
import torch


EPS_MS = 1e-6
HOP_MS = 10
HALF_WINDOW_MS = 12.5  # 400 samples at 16 kHz.
SILENCE = {'', 'spn', 'sp', 'sil', '<unk>'}


def read_intervals(path):
    tiers = re.split(r'(?m)^\s*item \[\d+\]:\s*$', path.read_text(encoding='utf-8-sig'))[1:]
    phones = [t for t in tiers if re.search(r'(?m)^\s*name = "(?:[^"]+ - )?phones"\s*$', t)]
    if len(phones) != 1:
        raise ValueError(f'Expected one MFA phones tier in {path}')
    intervals = []
    for block in re.split(r'(?m)^\s*intervals \[\d+\]:\s*$', phones[0])[1:]:
        start = 1000 * float(re.search(r'xmin = (\S+)', block)[1])
        end = 1000 * float(re.search(r'xmax = (\S+)', block)[1])
        label = re.search(r'(?m)^\s*text = "(.*)"\s*$', block)[1]
        if end <= start or (intervals and start < intervals[-1][1] - EPS_MS):
            raise ValueError(f'Invalid phone interval in {path}')
        intervals.append((start, end, label))
    return intervals


def one_to_one(events, targets, tolerance=20):
    """Maximum number of distinct event/target pairs within the tolerance, in ms."""
    i = j = hits = 0
    while i < len(events) and j < len(targets):
        delta = events[i] - targets[j]
        if delta < -tolerance - EPS_MS:
            i += 1
        elif delta > tolerance + EPS_MS:
            j += 1
        else:
            hits += 1
            i += 1
            j += 1
    return hits


def acoustic_hits(points, starts, ends, boundaries, centers, duration_ms):
    # Strict positive overlap with a phone, inclusive containment for a timestamp.
    def present(lower, upper, lower_side, upper_side):
        return points.searchsorted(upper, side=upper_side) > points.searchsorted(lower, side=lower_side)

    touched = present(starts - HALF_WINDOW_MS + EPS_MS, ends + HALF_WINDOW_MS - EPS_MS, 'right', 'left')

    def covered(targets):
        return int(
            present(
                targets - HALF_WINDOW_MS - EPS_MS, targets + HALF_WINDOW_MS + EPS_MS, 'left', 'right'
            ).sum()
        )

    left = np.maximum(0, points - HALF_WINDOW_MS)
    right = np.minimum(duration_ms, points + HALF_WINDOW_MS)
    union_ms = np.maximum(right - np.maximum(left, np.r_[0.0, right[:-1]]), 0).sum()
    return dict(
        phones=int(touched.sum()),
        short_phones=int(touched[ends - starts < 50 - EPS_MS].sum()),
        boundary=covered(boundaries),
        center=covered(centers),
        audio_ms=float(union_ms),
    )


def score_alignments(directory, dataset, vocab_path, records, detector):
    manifest = directory / 'sample.csv'
    with manifest.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    files = list((directory / 'textgrids').rglob('*.TextGrid'))
    grids = {f.stem: f for f in files}
    by_uid = {row['uid']: row for row in rows}
    if (
        set(grids) != {r.uid for r in records}
        or set(by_uid) != set(grids)
        or len(files) != len(grids)
        or len(rows) != len(by_uid)
        or any(row['split'] != 'test-clean' for row in rows)
    ):
        raise ValueError('MFA manifest and test-clean inventory differ')
    known = set(json.loads(vocab_path.read_bytes())['tokens'])
    totals = Counter()
    methods = {
        name: {mode: Counter() for mode in ('selected_frames', 'fusion_frames')}
        for name in ('threshold', 'extrema')
    }
    routes = {name: Counter() for name in ('low', 'high', 'threshold', 'extrema')}
    for r in records:
        row = by_uid[r.uid]
        flac = dataset / 'LibriSpeech/test-clean' / row['speaker'] / row['chapter'] / (r.uid + '.flac')
        if hashlib.sha256(flac.read_bytes()).hexdigest() != row['audio_sha256']:
            raise ValueError(f'MFA audio checksum mismatch: {r.uid}')
        intervals = read_intervals(grids[r.uid])
        duration = 1000 * r.samples / 16000
        if (
            not intervals
            or abs(intervals[-1][1] - duration) > HOP_MS + EPS_MS
            or {p[2] for p in intervals} - known - SILENCE
        ):
            raise ValueError(f'MFA audio span or phone inventory mismatch: {r.uid}')
        starts, ends = np.array([(s, e) for s, e, p in intervals if p in known]).T
        centers = (starts + ends) / 2
        boundaries = np.array(
            [
                s
                for (_, e, prev), (s, _, cur) in zip(intervals, intervals[1:])
                if prev in known and cur in known and abs(e - s) < EPS_MS
            ]
        )
        totals.update(
            dict(
                phones=len(centers),
                short_phones=int((ends - starts < 50 - EPS_MS).sum()),
                center=len(centers),
                boundary=len(boundaries),
                audio_ms=duration,
            )
        )
        n = len(r.scores) + 1
        selected = torch.where(detector.mask_from_scores(r.scores[None, :], torch.tensor([n]))[0])[
            0
        ].numpy()
        low = torch.where(r.scores < detector.low_z)[0].numpy() + 1
        high = torch.where(r.scores > detector.high_z)[0].numpy() + 1
        for name, indices in (
            ('low', low),
            ('high', high),
            ('threshold', selected),
            ('extrema', r.extrema),
        ):
            points = indices * HOP_MS
            routes[name].update(
                dict(
                    points=len(points),
                    boundary=one_to_one(points, boundaries),
                    center=one_to_one(points, centers),
                )
            )
            if name in methods:
                context = np.unique(np.clip(indices[:, None] + np.arange(-2, 3), 0, n - 1)) * HOP_MS
                for key, support in (('selected_frames', points), ('fusion_frames', context)):
                    methods[name][key].update(
                        acoustic_hits(support, starts, ends, boundaries, centers, duration)
                    )
    matches = {}
    for name, counts in routes.items():
        matches[name] = {}
        for target in ('boundary', 'center'):
            hits, k, reference = counts[target], counts['points'], totals[target]
            matches[name][target] = dict(
                hits=hits,
                points=k,
                targets=reference,
                precision=hits / k if k else 0.0,
                recall=hits / reference,
                f1=2 * hits / (k + reference),
            )
    return dict(
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        utterances=len(records),
        speakers=len({r['speaker'] for r in rows}),
        reference=dict(totals),
        acoustic_support_hits=methods,
        one_to_one_20ms=matches,
        acoustic_window_ms=2 * HALF_WINDOW_MS,
        fusion_window_ms=2 * HALF_WINDOW_MS + 4 * HOP_MS,
    )
