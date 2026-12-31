"""Seven-frame fusion with protected coverage and a learned center budget."""

from bisect import bisect_right
from typing import List, Optional

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from conformer_rnnt.compression.batched_cosine import extrema_capacity, frame_mask_from_cosine_distances
from conformer_rnnt.compression.detectors import adjacent_cosine_distances


def coverage_anchors(centers: List[int], length: int) -> List[int]:
    """Return candidate offsets covering the entire original +/-2 union with +/-3.

    Each first uncovered position is covered by the rightmost eligible window.
    That window reaches at least as far as the current candidate's right edge.
    """
    anchors = []
    right = -1
    i = 0
    while i < len(centers) and right < length - 1:
        left = max(right + 1, centers[i] - 2)
        index = bisect_right(centers, left + 3, i) - 1
        anchors.append(index)
        right = centers[index] + 3
        # Skip the entire covered run. The next uncovered window must
        # have center + 2 > right, and lie after the chosen anchor.
        i = bisect_right(centers, right - 2, index + 1)
    return anchors


@torch.no_grad()
def device_anchors(mask: Tensor, lengths: Tensor) -> Tensor:
    """Exactly follow the greedy radius-3 cover of the radius-2 union on device.

    After choosing frame p, the first outstanding target belongs to the
    first candidate c >= p+2. Its left edge is max(p+4, c-2). Precompute the
    next anchor for every p in parallel, then traverse from the virtual
    anchor -4 by doubling the reachable prefix on each iteration.
    """
    batch, time = mask.shape
    if not time:
        return mask
    pos = torch.arange(time, device=mask.device).expand(batch, time)
    following = torch.where(mask, pos, time).flip(1).cummin(1).values.flip(1)
    preceding = torch.where(mask, pos, -1).cummax(1).values
    # Entries are indexed by the previous center. The last entry is an
    # absorbing sentinel. Add the virtual start at the front temporarily.
    previous = F.pad(pos, (1, 0), value=-4)
    next_center = F.pad(following, (0, 1), value=time).gather(1, (previous + 2).clamp(0, time))
    limit = torch.maximum(previous + 7, next_center + 1).clamp_max(time - 1)
    done = (previous + 4 >= lengths[:, None]) | (next_center == time)
    successor = preceding.gather(1, limit).masked_fill(done, time)
    path = successor[:, :1]
    jump = F.pad(successor[:, 1:], (0, 1), value=time)
    # Two consecutive selected anchors differ by at least two frames.
    while path.size(1) < (time + 1) // 2:
        path = torch.cat((path, jump.gather(1, path)), dim=1)
        jump = jump.gather(1, jump)
    fixed = mask.new_zeros((batch, time + 1))
    return fixed.scatter_(1, path, True)[:, :time]


def uniform_candidate_mask(lengths: Tensor, time: int, rate: float) -> Tensor:
    """Sample the midpoint of each equal-width bin over valid frames only."""
    n = lengths.long().clamp(0, time)[:, None]
    count = (n.double() * rate + 0.5).long().clamp_min(1)
    # For bin i, floor((i + 1/2) * n / count) avoids cumulative rounding drift.
    i = torch.arange(time, device=n.device)[None, :]
    centers = ((2 * i + 1) * n) // (2 * count)
    centers = centers.masked_fill((i >= count) | (n == 0), time)
    mask = torch.zeros((n.size(0), time + 1), device=n.device, dtype=torch.bool)
    return mask.scatter_(1, centers, True)[:, :time]


@torch.no_grad()
def device_plan(distances: Tensor, lengths: Tensor, fraction: float, *, peaks_only: bool = False,
                uniform_rate: Optional[float] = None):
    """Pack candidates and protect their exact greedy anchors on device."""
    if uniform_rate is not None:
        mask = uniform_candidate_mask(lengths, distances.size(1) + 1, uniform_rate)
    else:
        mask = frame_mask_from_cosine_distances(distances, lengths, peaks_only=peaks_only)
    fixed = device_anchors(mask, lengths)
    time = mask.size(1)
    positions = torch.arange(time, device=mask.device).expand_as(mask)
    # Local maxima of the T-1 distances exclude endpoints and cannot be adjacent.
    # One slot is still needed for a nonempty signal without peaks.
    if uniform_rate is not None:
        capacity = max(1, int(time * uniform_rate + 0.5))
    else:
        capacity = max(1, (time - 2) // 2) if peaks_only else extrema_capacity(time)
    packed = positions.masked_fill(~mask, time).sort(dim=1).values[:, :capacity]
    existing = packed < time
    centers = packed.masked_fill(~existing, 0)
    required = existing & fixed.gather(1, centers)
    counts = mask.sum(1)
    # Match Python's nonnegative int(count * fraction + 0.5), even at ties.
    budget = (counts.double() * fraction + 0.5).long()
    kept = torch.maximum(required.sum(1), budget)
    return centers, existing, required, kept


@torch.no_grad()
def coverage_plan(distances: Tensor, lengths: Tensor, sizes: List[int], fraction: float, *,
                  uniform_rate: Optional[float] = None):
    """Budget candidate centers, always retaining the coverage anchors."""
    if max(sizes, default=0):
        if uniform_rate is not None:
            mask = uniform_candidate_mask(lengths, distances.size(1) + 1, uniform_rate)
        else:
            mask = frame_mask_from_cosine_distances(distances, lengths)
        candidates = [np.flatnonzero(row).tolist() for row in mask.cpu().numpy()]
    else:
        candidates = [[] for _ in sizes]
    anchors = [coverage_anchors(c, n) for c, n in zip(candidates, sizes)]
    outputs = [max(len(a), int(len(c) * fraction + 0.5)) for c, a in zip(candidates, anchors)]
    return candidates, anchors, outputs


def pack_candidates(candidates, anchors, device):
    """Pack frame indices with masks for actual candidates and mandatory centers."""
    counts = [len(c) for c in candidates]
    width = max(counts, default=0)
    idx = np.zeros((len(candidates), width), dtype=np.int64)
    fixed = np.zeros_like(idx, dtype=bool)
    for row, (c, a) in enumerate(zip(candidates, anchors)):
        idx[row, :len(c)] = c
        fixed[row, a] = True
    rank = torch.arange(width, device=device)[None, :]
    existing = rank < torch.tensor(counts, device=device)[:, None]
    return torch.as_tensor(idx, device=device), existing, torch.as_tensor(fixed, device=device)


def choose_centers(scores: Tensor, optional: Tensor, draws: Tensor, training: bool):
    """Sample an ordered Plackett-Luce prefix or take stable top-k at inference."""
    logits = F.logsigmoid(scores.float())
    ranking = logits.detach()
    if training:
        # Gumbel top-k samples without replacement. Never perturb protected centers.
        ranking = ranking - torch.empty_like(ranking).exponential_().log()
    order = ranking.masked_fill(~optional, -torch.inf).argsort(dim=1, descending=True, stable=True)
    prefix = torch.arange(order.size(1), device=order.device)[None, :] < draws[:, None]
    chosen = torch.zeros_like(optional).scatter(1, order, prefix)
    if not training:
        return chosen, None
    # The denominator includes every as-yet unchosen optional center, including
    # the suffix beyond k. Finite padding keeps all-protected rows well-defined.
    ranked = logits.masked_fill(~optional, -1e9).gather(1, order)
    normalizer = ranked.flip(1).logcumsumexp(1).flip(1)
    log_prob = (ranked - normalizer).masked_fill(~prefix, 0.0).sum(1)
    return chosen, log_prob


def gate_objective(nll: Tensor, phones: Tensor, log_prob: Tensor, *, distributed: bool = False) -> Tensor:
    """Add a score-function gradient while reporting the original summed NLL.

    Length normalization and a leave-one-out baseline reduce variance. The
    baseline excludes the current sample. A singleton uses a zero baseline.
    """
    cost = nll.detach().reshape(-1) / phones.reshape(-1).clamp_min(1)
    if distributed:
        # The leave-one-out baseline includes utterances on all ranks,
        # including when the last batch splits into unequal local counts.
        stats = torch.stack((cost.sum(), cost.new_tensor(cost.numel())))
        torch.distributed.all_reduce(stats)
        other = (stats[0] - cost) / (stats[1] - 1).clamp_min(1)
    else:
        other = (cost.sum() - cost) / max(1, cost.numel() - 1)
    policy = ((cost - other) * log_prob).sum()
    return nll.sum() + (policy - policy.detach())


class WindowWeightMixer(nn.Module):
    """Gate7 window trunk and weight branch, without a retention score."""

    def __init__(self, input_dim: int, hidden_dim: int, weight_head_dim: int) -> None:
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU())
        self.weight_head = nn.Sequential(
            nn.Linear(hidden_dim, weight_head_dim), nn.SiLU(), nn.Linear(weight_head_dim, 7),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.weight_head(self.shared(features))


class DualHeadCoverageMixer(WindowWeightMixer):
    """Share window features, then predict seven fusion logits and one retention score."""

    def __init__(self, input_dim: int, hidden_dim: int, weight_head_dim: int, score_head_dim: int) -> None:
        super().__init__(input_dim, hidden_dim, weight_head_dim)
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, score_head_dim), nn.SiLU(), nn.Linear(score_head_dim, 1),
        )

    def forward(self, features: Tensor) -> Tensor:
        hidden = self.shared(features)
        # CoverageGate applies the validity mask and softmax only to the first seven logits.
        return torch.cat((self.weight_head(hidden), self.score_head(hidden)), dim=-1)


def window_features(frames, distances, centers, existing, lengths):
    """Seven original frames and six adjacent distances for each packed center."""
    with torch.no_grad():
        pos = centers[:, :, None] + torch.arange(-3, 4, device=frames.device)
        valid = existing[:, :, None] & (pos >= 0) & (pos < lengths[:, None, None])
        clipped = pos.clamp_min(0).minimum((lengths - 1).clamp_min(0)[:, None, None])
        rows = torch.arange(frames.size(0), device=frames.device)[:, None, None]
    windows = frames[rows, clipped]
    edge = F.pad(distances, (0, 1))[rows, clipped[:, :, :-1]]
    edge = edge.masked_fill(~(valid[:, :, :-1] & valid[:, :, 1:]), 0)
    features = torch.cat((windows.flatten(2), edge.to(frames.dtype)), dim=-1)
    return windows, valid, features


class ExtremaFrames(nn.Module):
    """Retain all cosine extrema. Return their center values or seven-frame mixtures."""

    def __init__(self, feature_dim: int, *, weights: Optional[dict] = None):
        super().__init__()
        self.mixer = WindowWeightMixer(7 * feature_dim + 6, **weights) if weights else None
        self.record_indices = False
        self.last_indices = None

    def forward(self, frames: Tensor, lengths: Tensor):
        n = lengths.to(device=frames.device, dtype=torch.long)
        time = frames.size(1)
        distances = adjacent_cosine_distances(frames)
        with torch.no_grad():
            mask = frame_mask_from_cosine_distances(distances, n)[:, :time]
            kept = mask.sum(1)
            sizes, counts = torch.stack((n, kept)).tolist()
            if any(size < 0 or size > time for size in sizes):
                raise ValueError("Invalid sequence lengths")
            self.last_lengths = dict(input=sizes, output=counts)
            self.last_candidate_lengths = counts
            self.last_indices = None
            positions = torch.arange(time, device=frames.device).expand_as(mask)
            packed = positions.masked_fill(~mask, time).sort(1).values[:, :max(counts, default=0)]
            active = packed < time
            centers = packed.masked_fill(~active, 0)
            if self.record_indices:
                trace = [row[:k] for row, k in zip(centers.tolist(), counts)]
                self.last_indices = dict(centres=trace, retained=trace)
        if self.mixer is None or max(sizes, default=0) <= 1:
            output = frames.gather(1, centers.unsqueeze(-1).expand(-1, -1, frames.size(2)))
        else:
            windows, valid, features = window_features(frames, distances, centers, active, n)
            logits = self.mixer(features).masked_fill(~valid, -torch.inf)
            weights = logits.masked_fill(~active[:, :, None], 0).softmax(-1)
            output = (windows * weights.unsqueeze(-1)).sum(2)
        return output.masked_fill(~active[:, :, None], 0), kept.to(lengths)


class CoverageGate(nn.Module):
    """The detector sets the candidates, the gate selects outputs, and all
    original frames remain available to neighboring seven-frame windows.
    """

    def __init__(
        self, feature_dim: int, candidate_fraction: float, *, dual_head: Optional[dict] = None,
        batched_plan: bool = False, uniform_rate: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.candidate_fraction = candidate_fraction
        self.batched_plan = batched_plan
        self.uniform_rate = uniform_rate
        input_dim = 7 * feature_dim + 6
        if dual_head is None:
            # Retain the original state-dict keys for single-head checkpoints.
            self.mixer = nn.Sequential(nn.Linear(input_dim, 32), nn.ReLU(), nn.Linear(32, 8))
        else:
            self.mixer = DualHeadCoverageMixer(input_dim, **dual_head)
        self.record_indices = False
        self.last_indices = None
        self.policy_log_prob: Optional[Tensor] = None

    def forward(self, frames: Tensor, lengths: Tensor):
        batch, time, _ = frames.shape
        if lengths.shape != (batch,):
            raise ValueError("Invalid sequence lengths")
        self.policy_log_prob = None
        self.last_indices = None
        device = frames.device
        distances = adjacent_cosine_distances(frames)
        n = lengths.to(device=device, dtype=torch.long)
        use_device = self.batched_plan and device.type != "mps" and time > 0
        if use_device:
            centers, existing, required, kept = device_plan(
                distances, n, self.candidate_fraction, uniform_rate=self.uniform_rate,
            )
            # Transfer counts once, never the full mask or ragged index lists.
            # Keep the exact batch maxima for Gumbel sampling, BatchNorm and RNN-T.
            sizes, counts, protected, outputs = torch.stack(
                (n, existing.sum(1), required.sum(1), kept)
            ).tolist()
            max_candidates = max(counts, default=0)
            centers = centers[:, :max_candidates]
            existing = existing[:, :max_candidates]
            required = required[:, :max_candidates]
            if self.record_indices:
                candidates = [row[:count] for row, count in zip(centers.tolist(), counts)]
        else:
            sizes = lengths.tolist()
            candidates, anchors, outputs = coverage_plan(
                distances, lengths, sizes, self.candidate_fraction, uniform_rate=self.uniform_rate,
            )
            counts = [len(c) for c in candidates]
            protected = [len(a) for a in anchors]
        if any(size < 0 or size > time for size in sizes):
            raise ValueError("Invalid sequence lengths")
        self.last_candidate_lengths = counts
        self.last_anchor_lengths = protected
        self.last_lengths = dict(input=sizes, output=outputs)
        if max(sizes, default=0) <= 1:
            if self.record_indices:
                self.last_indices = dict(centres=candidates, retained=candidates)
            valid = lengths.to(device).view(-1, 1, 1) > 0
            return frames[:, :max(sizes, default=0)].masked_fill(~valid, 0), lengths

        with torch.no_grad():
            if not use_device:
                centers, existing, required = pack_candidates(candidates, anchors, device)
                kept = torch.tensor(outputs, device=device)
            m = centers.size(1)
            rank = torch.arange(m, device=device)[None, :]
            extra = kept - required.sum(1)
        windows, valid, features = window_features(frames, distances, centers, existing, n)
        prediction = self.mixer(features)
        optional = existing & ~required
        sampled, self.policy_log_prob = choose_centers(prediction[..., 7], optional, extra, self.training)
        selected = required | sampled
        # Restore chronological order, then compute weighted sums only for outputs.
        pick = torch.where(selected, rank, m).sort(dim=1).values[:, :max(outputs)]
        active = pick < m
        pick = pick.clamp_max(m - 1)
        row = torch.arange(batch, device=device)[:, None]
        if self.record_indices:
            chosen = centers[row, pick].masked_fill(~active, -1).tolist()
            self.last_indices = dict(centres=candidates, retained=[c[:k] for c, k in zip(chosen, outputs)])
        logits = prediction[row, pick, :7].masked_fill(~valid[row, pick], -torch.inf)
        weights = logits.masked_fill(~active[:, :, None], 0).softmax(-1)
        y = (windows[row, pick] * weights.unsqueeze(-1)).sum(2)
        return y.masked_fill(~active[:, :, None], 0), kept.to(lengths)
