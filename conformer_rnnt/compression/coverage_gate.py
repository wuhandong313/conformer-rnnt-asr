"""Seven-frame fusion with protected coverage and a learned center budget."""

from bisect import bisect_right
from typing import List, Optional

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from conformer_rnnt.compression.batched_cosine import frame_mask_from_cosine_distances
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
def coverage_plan(distances: Tensor, lengths: Tensor, sizes: List[int], fraction: float):
    """Find extrema and budget their centers, always retaining the coverage anchors."""
    if max(sizes, default=0):
        mask = frame_mask_from_cosine_distances(distances, lengths).cpu().numpy()
        candidates = [np.flatnonzero(row).tolist() for row in mask]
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


def gate_objective(nll: Tensor, phones: Tensor, log_prob: Tensor) -> Tensor:
    """Add a score-function gradient while reporting the original summed NLL.

    Length normalization and a leave-one-out baseline reduce variance. The
    baseline excludes the current sample. A singleton uses a zero baseline.
    """
    cost = nll.detach().reshape(-1) / phones.reshape(-1).clamp_min(1)
    other = (cost.sum() - cost) / max(1, cost.numel() - 1)
    policy = ((cost - other) * log_prob).sum()
    return nll.sum() + (policy - policy.detach())


class CoverageGate(nn.Module):
    """The detector sets the candidates, the gate selects outputs, and all
    original frames remain available to neighboring seven-frame windows.
    """

    def __init__(self, feature_dim: int, candidate_fraction: float) -> None:
        super().__init__()
        self.candidate_fraction = candidate_fraction
        self.mixer = nn.Sequential(
            nn.Linear(7 * feature_dim + 6, 32),
            nn.ReLU(),
            nn.Linear(32, 8),
        )
        self.record_indices = False
        self.last_indices = None
        self.policy_log_prob: Optional[Tensor] = None

    def forward(self, frames: Tensor, lengths: Tensor):
        batch, time, width = frames.shape
        sizes = lengths.tolist()
        if len(sizes) != batch or any(n < 0 or n > time for n in sizes):
            raise ValueError("Invalid sequence lengths")
        self.policy_log_prob = None
        self.last_indices = None
        device = frames.device
        distances = adjacent_cosine_distances(frames)
        candidates, anchors, outputs = coverage_plan(distances, lengths, sizes, self.candidate_fraction)
        self.last_candidate_lengths = [len(c) for c in candidates]
        self.last_anchor_lengths = [len(a) for a in anchors]
        self.last_lengths = dict(input=sizes, output=outputs)
        if max(sizes, default=0) <= 1:
            if self.record_indices:
                self.last_indices = dict(centres=candidates, retained=candidates)
            valid = lengths.to(device).view(-1, 1, 1) > 0
            return frames[:, :max(sizes, default=0)].masked_fill(~valid, 0), lengths

        with torch.no_grad():
            # One host pass over ragged center lists. All neural operations
            # below are batched, including the six original distance features.
            centers, existing, required = pack_candidates(candidates, anchors, device)
            m = centers.size(1)
            rank = torch.arange(m, device=device)[None, :]
            kept = torch.tensor(outputs, device=device)
            extra = kept - required.sum(1)
            n = lengths.to(device=device, dtype=torch.long)
            pos = centers[:, :, None] + torch.arange(-3, 4, device=device)
            valid = existing[:, :, None] & (pos >= 0) & (pos < n[:, None, None])
            clipped = pos.clamp_min(0).minimum((n - 1).clamp_min(0)[:, None, None])
            rows = torch.arange(batch, device=device)[:, None, None]

        windows = frames[rows, clipped]
        # Replicated endpoint pairs contribute a zero distance.
        edge = F.pad(distances, (0, 1))[rows, clipped[:, :, :-1]]
        edge = edge.masked_fill(~(valid[:, :, :-1] & valid[:, :, 1:]), 0)
        features = torch.cat((windows.reshape(batch, m, 7 * width), edge.to(frames.dtype)), dim=-1)
        prediction = self.mixer(features)
        optional = existing & ~required
        sampled, self.policy_log_prob = choose_centers(prediction[..., 7], optional, extra, self.training)
        selected = required | sampled
        # Restore chronological order, then compute weighted sums only for outputs.
        pick = torch.where(selected, rank, m).sort(dim=1).values[:, :max(outputs)]
        active = pick < m
        pick = pick.clamp_max(m - 1)
        row = rows[:, :, 0]
        if self.record_indices:
            chosen = centers[row, pick].masked_fill(~active, -1).tolist()
            self.last_indices = dict(centres=candidates, retained=[c[:k] for c, k in zip(chosen, outputs)])
        logits = prediction[row, pick, :7].masked_fill(~valid[row, pick], -torch.inf)
        weights = logits.masked_fill(~active[:, :, None], 0).softmax(-1)
        y = (windows[row, pick] * weights.unsqueeze(-1)).sum(2)
        return y.masked_fill(~active[:, :, None], 0), lengths.new_tensor(outputs)
