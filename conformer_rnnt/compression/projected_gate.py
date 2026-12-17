"""Seven-frame center scoring and optional learned pooling of projected Mel frames."""

from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from conformer_rnnt.compression.coverage_gate import choose_centers, coverage_plan, device_plan, pack_candidates
from conformer_rnnt.compression.detectors import adjacent_cosine_distances


def pool_by_center(frames: Tensor, logits: Tensor, valid: Tensor, selected: Tensor,
                   max_count: int) -> Tensor:
    """Pool features without exposing the original Mel coordinates."""
    return _pool_with_centers(frames, logits, valid, selected, max_count)[0]


def _pool_with_centers(frames: Tensor, logits: Tensor, valid: Tensor, selected: Tensor,
                       max_count: int) -> Tuple[Tensor, Tensor]:
    """Assign each frame to its closest center, breaking midpoint ties to the left.

    Each group has its own softmax. Padding contributes neither mass nor signal.
    No tensor of shape [batch, time, centers] is materialized.
    """
    batch, time, width = frames.shape
    positions = torch.arange(time, device=frames.device).expand(batch, time)
    centers = positions.masked_fill(~selected, time).sort(dim=1).values[:, :max_count]
    # A boundary is the last frame of the group to its left.
    cuts = (centers[:, :-1] + centers[:, 1:]) // 2
    cuts = cuts.masked_fill(centers[:, 1:] == time, time)
    groups = torch.searchsorted(cuts.contiguous(), positions.contiguous())

    scores = logits.float().masked_fill(~valid, -torch.inf)
    peak = scores.new_full((batch, max_count), -torch.inf)
    peak.scatter_reduce_(1, groups, scores.detach(), reduce="amax")
    # An empty row has no finite maximum. Mask before exponentiation.
    shifted = (scores - peak.gather(1, groups)).masked_fill(~valid, -torch.inf)
    mass = shifted.exp()
    denom = torch.zeros_like(peak).scatter_add_(1, groups, mass)
    weights = mass / denom.gather(1, groups).clamp_min(1.0)
    values = frames * weights.to(frames.dtype).unsqueeze(-1)
    bank = frames.new_zeros((batch, max_count, width))
    return bank.scatter_add_(1, groups.unsqueeze(-1).expand_as(values), values), centers


def project_windows(frames: Tensor, linear: nn.Linear) -> Tensor:
    """Apply the same seven-frame linear map without materializing [B,T,7*D].

    The singleton spatial dimension keeps both the input and the kernel in
    channels-last layout. The checkpoint still stores the original linear map.
    """
    weight = linear.weight.view(linear.out_features, 7, frames.size(2))
    x = frames.transpose(1, 2).unsqueeze(2)
    kernel = weight.transpose(1, 2).unsqueeze(2)
    projected = F.conv2d(x, kernel, linear.bias, padding=(0, 3))
    return projected.squeeze(2).transpose(1, 2)


def _gate_head(hidden_dim: int, head_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(hidden_dim, head_dim), nn.SiLU(), nn.Linear(head_dim, 1))


class Gate7Selector(nn.Module):
    """Choose among extrema with a learned local score, preserving coverage anchors."""

    def __init__(self, feature_dim: int, hidden_dim: int, head_dim: int, candidate_fraction: float):
        super().__init__()
        if not 0 < candidate_fraction <= 1:
            raise ValueError("Gate7 candidate retention must be in (0, 1]")
        self.candidate_fraction = candidate_fraction
        self.shared = nn.Sequential(nn.Linear(7 * feature_dim, hidden_dim), nn.SiLU())

        self.score_head = _gate_head(hidden_dim, head_dim)
        self.policy_log_prob: Optional[Tensor] = None

    def _select(self, frames, centers, existing, required, result):
        batch, time, width = frames.shape
        if frames.dtype == torch.bfloat16:
            hidden = self.shared[1](project_windows(frames, self.shared[0]))
        else:
            padded = F.pad(frames, (0, 0, 3, 3))
            windows = padded.unfold(1, 7, 1).transpose(2, 3).reshape(batch, time, 7 * width)
            # Metal linear kernels require a real buffer for overlapping windows.
            hidden = self.shared(windows.contiguous() if frames.device.type == "mps" else windows)
        rows = torch.arange(batch, device=frames.device)[:, None]
        scores = self.score_head(hidden[rows, centers]).squeeze(-1)
        draws = result.to(frames.device) - required.sum(1)
        sampled, self.policy_log_prob = choose_centers(scores, existing & ~required, draws, self.training)
        # Padded entries also index frame zero. They must not overwrite a real fallback center.
        selected = centers.new_zeros((batch, time))
        selected.scatter_add_(1, centers, (required | sampled).long())
        return selected.bool(), hidden

    def forward(self, frames: Tensor, lengths: Tensor, distances: Tensor) -> Tensor:
        """Select peaks as segment centers on the zero-padded attention input."""
        plan = device_plan(distances, lengths, self.candidate_fraction, peaks_only=True)
        selected, _ = self._select(frames, *plan)
        return selected


class ProjectedGate7(Gate7Selector):
    """Score eligible centers and learn a separate pooling logit for every frame."""

    def __init__(self, feature_dim: int, hidden_dim: int, head_dim: int, candidate_fraction: float):
        super().__init__(feature_dim, hidden_dim, head_dim, candidate_fraction)
        self.weight_head = _gate_head(hidden_dim, head_dim)
        self.record_indices = False
        self.last_indices = None

    def forward(self, frames: Tensor, lengths: Tensor, *, device_padded: bool = False,
                return_positions: bool = False):
        """Optionally return the sorted retained frame IDs used for this exact draw."""
        batch, time, _ = frames.shape
        self.last_indices = None
        self.policy_log_prob = None
        distances = adjacent_cosine_distances(frames.detach())
        if device_padded and time:
            centers, existing, required, counts = device_plan(
                distances, lengths, self.candidate_fraction,
            )
            self.last_candidate_lengths = existing.sum(1)
            self.last_anchor_lengths = required.sum(1)
            self.last_lengths = dict(input=lengths, output=counts)
            result = counts.to(lengths.dtype)
            max_count = centers.size(1)
        else:
            sizes = lengths.tolist()
            if len(sizes) != batch or any(n < 0 or n > time for n in sizes):
                raise ValueError("Invalid projected frame lengths")
            candidates, anchors, counts = coverage_plan(distances, lengths, sizes, self.candidate_fraction)
            self.last_candidate_lengths = [len(c) for c in candidates]
            self.last_anchor_lengths = [len(a) for a in anchors]
            self.last_lengths = dict(input=sizes, output=counts)
            result = lengths.new_tensor(counts)
            max_count = max(counts, default=0)
            if not max_count:
                if self.record_indices:
                    self.last_indices = dict(centres=[[] for _ in sizes], retained=[[] for _ in sizes])
                if return_positions:
                    return frames[:, :0], result, frames.new_empty((batch, 0), dtype=torch.long)
                return frames[:, :0], result
            centers, existing, required = pack_candidates(candidates, anchors, frames.device)

        valid = torch.arange(time, device=frames.device)[None, :] < lengths.to(frames.device)[:, None]
        frames = frames.masked_fill(~valid.unsqueeze(-1), 0)
        selected, hidden = self._select(frames, centers, existing, required, result)
        logits = self.weight_head(hidden).squeeze(-1)
        if self.record_indices:
            if device_padded:
                candidates = [row[keep].tolist() for row, keep in zip(centers, existing)]
            self.last_indices = dict(
                centres=candidates,
                retained=[row.nonzero().flatten().tolist() for row in selected],
            )
        pooled, retained = _pool_with_centers(frames, logits, valid, selected, max_count)
        if return_positions:
            return pooled, result, retained.masked_fill(retained == time, 0)
        return pooled, result
