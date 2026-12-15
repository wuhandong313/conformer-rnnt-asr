"""Frame-selection detectors for inter-block dynamic compression.

Contract
--------
Every detector implements::

    detect(frames: Tensor, diff: Tensor, diff_np: np.ndarray, main_len: int)
        -> (indices: LongTensor, scores: Tensor)

where ``frames`` is ``(main_len, F)`` (main part only, right context excluded),
``diff`` is the inter-frame L1 difference signal ``(main_len - 1,)`` with
``diff[i] = |frames[i+1] - frames[i]|`` summed over channels, and ``main_len``
is the number of compressible frames.

Returns:
    indices — sorted 1-D LongTensor of selected frame positions in
        ``[0, main_len)``. Must be non-empty.
    scores  — 1-D Tensor aligned with ``indices``, used by the universal
        equal-rate top-k mechanism in ``DynamicCompression``.

Rate model
----------
Detectors declare ``fixed_rate``:
    - ``fixed_rate=True``  — the returned index count already realises the
      configured keep rate (uniform, random, energy, topk-diff, max/avg-pool,
      MMDP). The universal top-k must NOT be applied again.
    - ``fixed_rate=False`` — dynamic peak-style detectors (find-peaks family,
      PLE, cosine-diff). When ``DynamicCompression.keep_rate`` is set, the
      top-k equal-rate mechanism picks the highest-scoring indices.

New baselines for the A4 equal-rate study (research-plan §5 I4):
PLE (DTM-Codec cumulative cosine distance) and CosineDiffPeaks (Audio Token
Compression style), plus fixed-rate selectors uniform / random / energy /
topk-diff / maxpool / avgpool / MMDP.
"""

import math
from typing import Optional, Tuple

import numpy as np
import torch
from scipy.signal import find_peaks, savgol_filter, firwin, filtfilt
from torch import Tensor

from conformer_rnnt.compression.feature_smoothing import (
    smooth_feature_frames,
    validate_smoothing_alpha,
)


CENTER_FALLBACK = 0
CENTER_PEAK = 1
CENTER_VALLEY = 2


def adjacent_cosine_distances(frames: Tensor) -> Tensor:
    """Compute distances along time while keeping the normalization epsilon representable."""
    if frames.dtype in (torch.float16, torch.bfloat16):
        frames = frames.float()
    unit = torch.nn.functional.normalize(frames, dim=-1)
    return 1.0 - (unit[..., 1:, :] * unit[..., :-1, :]).sum(dim=-1)


def context3_cosine_distances(frames: Tensor, lengths: Optional[Tensor] = None) -> Tensor:
    """Compare the means of three frames on each side of every frame edge."""
    if frames.dtype in (torch.float16, torch.bfloat16):
        frames = frames.float()
    time = frames.shape[-2]
    if time < 2:
        return frames.new_empty((*frames.shape[:-2], 0))
    positions = torch.arange(-2, time + 2, device=frames.device).clamp_min(0)
    if lengths is None:
        padded = frames.index_select(-2, positions.clamp_max(time - 1))
    else:
        # Replicate each utterance's last valid frame across its padding boundary.
        last = lengths.to(device=frames.device, dtype=torch.long).sub(1).clamp_min(0)
        indices = positions[None, :].minimum(last[:, None])
        padded = frames.gather(1, indices[..., None].expand(-1, -1, frames.shape[-1]))
    means = (padded[..., :-2, :] + padded[..., 1:-1, :] + padded[..., 2:, :]) / 3
    unit = torch.nn.functional.normalize(means, dim=-1)
    return 1.0 - (unit[..., :-3, :] * unit[..., 3:, :]).sum(dim=-1)


class Detector:
    """Base class. Subclasses set ``fixed_rate`` and implement ``detect``."""

    fixed_rate: bool = False

    def detect(
        self,
        frames: Tensor,
        diff: Tensor,
        diff_np: np.ndarray,
        main_len: int,
    ) -> Tuple[Tensor, Tensor]:
        raise NotImplementedError


def _diff_at(diff: Tensor, indices: Tensor, main_len: int) -> Tensor:
    """Score for frame t = |frames[t] - frames[t-1]|; frame 0 scores 0."""
    return torch.cat([diff.new_zeros(1), diff])[indices.clamp(0, main_len - 1)]


# ═══════════════════════════════════════════════════════════════════════════
# Dynamic peak-style detectors (fixed_rate=False)
# ═══════════════════════════════════════════════════════════════════════════


class FindPeaksDetector(Detector):
    """Legacy peak/valley detection family.

    preprocess:
        "raw"    — raw diff → find_peaks  (legacy ``naive`` / ``hanning``)
        "savgol" — Savitzky-Golay smooth → find_peaks (legacy ``savgol``)
        "fir"    — FIR lowpass → coarse peaks → refine ±2 on raw (legacy ``fir``)
    """

    fixed_rate = False

    _FIR_CACHE = {}

    def __init__(self, preprocess: str = "raw") -> None:
        if preprocess not in ("raw", "savgol", "fir"):
            raise ValueError(f"Unknown preprocess '{preprocess}'")
        self.preprocess = preprocess

    def detect(self, frames, diff, diff_np, main_len):
        if self.preprocess == "savgol":
            smoothed = diff_np.copy()
            if len(smoothed) > 1:
                wlen = min(9, len(smoothed))
                if wlen % 2 == 0:
                    wlen -= 1
                if wlen > 3:
                    smoothed = savgol_filter(smoothed, window_length=wlen, polyorder=4)
            peaks, _ = find_peaks(smoothed)
            valleys, _ = find_peaks(-smoothed)
            merged = np.unique(np.concatenate([peaks + 1, valleys]))
        elif self.preprocess == "fir":
            smoothed = diff_np.copy()
            if len(smoothed) > 1:
                num_taps = min(21, len(smoothed) // 8)
                if num_taps >= 5:
                    if num_taps % 2 == 0:
                        num_taps -= 1
                    if num_taps not in self._FIR_CACHE:
                        nyquist = 0.5 * 200  # frame_rate = 200
                        self._FIR_CACHE[num_taps] = firwin(
                            num_taps, 50 / nyquist, pass_zero="lowpass"
                        )
                    smoothed = filtfilt(self._FIR_CACHE[num_taps], 1.0, smoothed)
            peaks_approx, _ = find_peaks(smoothed)
            valleys_approx, _ = find_peaks(-smoothed)
            radius, raw_len = 2, len(diff_np)
            peaks_refined = [
                max(0, p - radius) + np.argmax(diff_np[max(0, p - radius):min(raw_len, p + radius + 1)])
                for p in peaks_approx
            ]
            valleys_refined = [
                max(0, v - radius) + np.argmin(diff_np[max(0, v - radius):min(raw_len, v + radius + 1)])
                for v in valleys_approx
            ]
            merged = np.unique(
                np.concatenate([np.array(peaks_refined) + 1, np.array(valleys_refined)])
            )
        else:  # raw
            peaks, _ = find_peaks(diff_np)
            valleys, _ = find_peaks(-diff_np)
            merged = np.unique(np.concatenate([peaks + 1, valleys]))

        device = diff.device
        indices = torch.as_tensor(merged, device=device).long()
        indices = indices[indices < main_len]
        if len(indices) == 0:
            indices = torch.zeros(1, dtype=torch.long, device=device)
        return indices, _diff_at(diff, indices, main_len)


class PLEDetector(Detector):
    """Prediction-Length Encoder style boundary detection (DTM-Codec).

    Walks the cumulative cosine distance between adjacent frames; every time
    the accumulator exceeds ``threshold``, the frame that caused the jump is
    marked as a segment boundary and the accumulator resets.
    """

    fixed_rate = False

    def __init__(self, threshold: float = 6.0) -> None:
        self.threshold = threshold

    def detect(self, frames, diff, diff_np, main_len):
        f = torch.nn.functional.normalize(frames, dim=-1)
        cos_dist = 1.0 - (f[1:] * f[:-1]).sum(dim=-1)  # (main_len - 1,)

        indices = [0]
        scores = [0.0]
        cum = 0.0
        for i, c in enumerate(cos_dist.tolist()):
            cum += c
            if cum >= self.threshold:
                indices.append(i + 1)
                scores.append(c)
                cum = 0.0
        return (
            torch.tensor(indices, dtype=torch.long, device=frames.device),
            torch.tensor(scores, device=frames.device),
        )


class CosineDiffPeaksDetector(Detector):
    """Audio Token Compression style: peak of per-frame cosine distance.

    ``c_t = 1 - cos(frames[t], frames[t+1])``; a boundary is kept at ``t+1``
    when ``c_t`` is a local maximum (find_peaks), valley positions at ``t``
    when ``c_t`` is a local minimum.

    preprocess:
        "none"   — raw cosine distance → find_peaks (default)
        "savgol" — Savitzky-Golay smooth of ``c`` → find_peaks
                   (signal × smoothing grid completion: cos + savgol)

    feature_smoothing_alpha optionally smooths encoder vectors *before*
    normalization and cosine computation. It is independent of the mixer,
    which still receives original features, and cannot be combined with
    distance-curve smoothing in the same detector.
    """

    fixed_rate = False
    peaks_only = False

    def __init__(
        self, preprocess: str = "none", feature_smoothing_alpha: float = 0.0,
    ) -> None:
        if preprocess not in ("none", "savgol"):
            raise ValueError(f"Unknown preprocess '{preprocess}'")
        self.preprocess = preprocess
        self.feature_smoothing_alpha = validate_smoothing_alpha(feature_smoothing_alpha)
        if self.feature_smoothing_alpha > 0 and preprocess != "none":
            raise ValueError("Feature smoothing cannot be combined with distance-curve smoothing")

    def detect(self, frames, diff, diff_np, main_len):
        return self._detect(frames, main_len, return_center_types=False)

    def detect_typed(self, frames, diff, diff_np, main_len) -> Tuple[Tensor, Tensor, Tensor]:
        """Return the usual indices and scores, with peak and valley bits per index."""
        return self._detect(frames, main_len, return_center_types=True)

    def distance_curve(self, frames, lengths=None):
        return adjacent_cosine_distances(frames)

    def _detect(self, frames, main_len, *, return_center_types):
        if self.feature_smoothing_alpha > 0:
            frames = smooth_feature_frames(frames[:main_len], self.feature_smoothing_alpha)
        c = self.distance_curve(frames).cpu().numpy()
        if len(c) < 3:
            indices = torch.zeros(1, dtype=torch.long, device=frames.device)
            scores = torch.zeros(1, device=frames.device)
            if return_center_types:
                return indices, scores, torch.full_like(indices, CENTER_FALLBACK)
            return indices, scores
        if self.preprocess == "savgol" and len(c) > 3:
            wlen = min(9, len(c))
            if wlen % 2 == 0:
                wlen -= 1
            if wlen > 3:
                c = savgol_filter(c, window_length=wlen, polyorder=4)
        peaks, _ = find_peaks(c)
        peak_centres = peaks + 1
        merged = peak_centres
        if not self.peaks_only:
            valleys, _ = find_peaks(-c)
            merged = np.union1d(merged, valleys)
        merged = merged[merged < main_len]
        if len(merged) == 0:
            merged = np.array([0])
        device = frames.device
        indices = torch.as_tensor(merged, device=device).long()
        scores = torch.as_tensor(c, device=device, dtype=torch.float32)[
            indices.clamp(0, len(c) - 1)
        ]
        if return_center_types:
            types = np.isin(merged, peak_centres) * CENTER_PEAK
            if not self.peaks_only:
                types |= np.isin(merged, valleys) * CENTER_VALLEY
            return indices, scores, torch.as_tensor(types, device=device, dtype=torch.long)
        return indices, scores


class CosineDiffPeaksOnlyDetector(CosineDiffPeaksDetector):
    """Keep the frame immediately after each local maximum of cosine distance."""

    peaks_only = True


class CosineContext3ExtremaDetector(CosineDiffPeaksDetector):
    """Use all extrema of the three-left/three-right change curve."""

    def distance_curve(self, frames, lengths=None):
        return context3_cosine_distances(frames, lengths)


class CosineContext3PeaksDetector(CosineDiffPeaksOnlyDetector):
    """Keep the right frame at every peak of the three-left/three-right change curve."""

    def __init__(self, preprocess: str = "none", feature_smoothing_alpha: float = 0.0):
        super().__init__(preprocess, feature_smoothing_alpha)
        self.adjacent_detector = CosineDiffPeaksDetector(preprocess, feature_smoothing_alpha)

    def distance_curve(self, frames, lengths=None):
        return context3_cosine_distances(frames, lengths)

    def detect_typed(self, frames, diff, diff_np, main_len):
        indices, scores = self.detect(frames, diff, diff_np, main_len)
        original_indices, _, original_types = self.adjacent_detector.detect_typed(
            frames, diff, diff_np, main_len,
        )
        types_by_frame = original_types.new_full((main_len,), CENTER_FALLBACK)
        types_by_frame[original_indices] = original_types
        return indices, scores, types_by_frame[indices]


def standardized_cosine_diff(distances: Tensor, lengths: Tensor) -> Tensor:
    """Population z-score of the valid adjacent distances of each utterance.

    lengths counts frames, not edges. Padding and nearly constant curves score zero.
    """
    if distances.dtype in (torch.float16, torch.bfloat16):
        distances = distances.float()
    n = (lengths.to(device=distances.device, dtype=torch.long) - 1).clamp_min(0)[:, None]
    valid = torch.arange(distances.size(1), device=distances.device) < n
    distances = distances.masked_fill(~valid, 0)
    denom = n.clamp_min(1)
    mean = distances.sum(dim=1, keepdim=True) / denom
    centered = (distances - mean).masked_fill(~valid, 0)
    std = (centered.square().sum(dim=1, keepdim=True) / denom).sqrt()
    return torch.where(std > 1e-6, centered / std.clamp_min(1e-6), 0.0)


class CosineDiffThresholdDetector(Detector):
    """Select the right frame of every edge outside two fixed z thresholds."""

    def __init__(self, low_z: float, high_z: float):
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in (low_z, high_z)):
            raise ValueError("Diff thresholds must be finite numbers")
        if not low_z < 0 < high_z:
            raise ValueError("Diff thresholds must satisfy low_z < 0 < high_z")
        self.low_z = float(low_z)
        self.high_z = float(high_z)

    def mask_from_scores(self, scores: Tensor, lengths: Tensor) -> Tensor:
        lengths = lengths.to(scores.device)
        valid = torch.arange(scores.size(1), device=scores.device) < (lengths[:, None] - 1)
        edges = valid & ((scores < self.low_z) | (scores > self.high_z))
        # Only an empty selection in a nonempty utterance uses the first frame.
        first = (lengths > 0) & ~edges.any(dim=1)
        return torch.cat((first[:, None], edges), dim=1)

    def frame_mask(self, distances: Tensor, lengths: Tensor) -> Tensor:
        return self.mask_from_scores(standardized_cosine_diff(distances, lengths), lengths)

    def detect(self, frames, diff, diff_np, main_len):
        lengths = torch.tensor([main_len], device=frames.device)
        distances = adjacent_cosine_distances(frames[:main_len]).unsqueeze(0)
        scores = standardized_cosine_diff(distances, lengths)
        indices = torch.where(self.mask_from_scores(scores, lengths)[0])[0]
        return indices, torch.nn.functional.pad(scores[0].abs(), (1, 0))[indices]


# ═══════════════════════════════════════════════════════════════════════════
# Fixed-rate detectors (fixed_rate=True)
# ═══════════════════════════════════════════════════════════════════════════


def _num_keep(main_len: int, rate: float) -> int:
    return max(1, round(main_len * rate))


class UniformDetector(Detector):
    """Evenly spaced frames at ``rate``. Fixed rate."""

    fixed_rate = True

    def __init__(self, rate: float) -> None:
        if not 0 < rate <= 1:
            raise ValueError(f"rate must be in (0, 1], got {rate}")
        self.rate = rate

    def detect(self, frames, diff, diff_np, main_len):
        k = _num_keep(main_len, self.rate)
        indices = torch.linspace(0, main_len - 1, k, device=frames.device).round().long()
        indices = torch.unique(indices)
        return indices, _diff_at(diff, indices, main_len)


class RandomDetector(Detector):
    """Random frames at ``rate``. Deterministic per utterance length
    (same-length utterances share the draw — documented baseline weakness)."""

    fixed_rate = True

    def __init__(self, rate: float, seed: int = 0) -> None:
        self.rate = rate
        self.seed = seed

    def detect(self, frames, diff, diff_np, main_len):
        k = _num_keep(main_len, self.rate)
        rng = np.random.default_rng(self.seed + main_len)
        idx = np.sort(rng.choice(main_len, size=min(k, main_len), replace=False))
        indices = torch.as_tensor(idx, device=frames.device).long()
        return indices, _diff_at(diff, indices, main_len)


class EnergyTopKDetector(Detector):
    """Top-``rate`` frames by L2 energy."""

    fixed_rate = True

    def __init__(self, rate: float) -> None:
        self.rate = rate

    def detect(self, frames, diff, diff_np, main_len):
        k = _num_keep(main_len, self.rate)
        scores = frames[:main_len].norm(dim=-1)
        _, indices = torch.topk(scores, k=min(k, main_len))
        indices, _ = torch.sort(indices)
        return indices, scores[indices]


class TopKDiffDetector(Detector):
    """Top-``rate`` frames by inter-frame difference magnitude."""

    fixed_rate = True

    def __init__(self, rate: float) -> None:
        self.rate = rate

    def detect(self, frames, diff, diff_np, main_len):
        k = _num_keep(main_len, self.rate)
        padded = torch.cat([diff.new_zeros(1), diff])  # (main_len,)
        _, indices = torch.topk(padded, k=min(k, main_len))
        indices, _ = torch.sort(indices)
        return indices, padded[indices]


class _SegmentedDetector(Detector):
    """Shared segmentation helper: fixed-rate segments of size
    ``round(1/rate)``; each detector picks one representative per segment."""

    fixed_rate = True

    def __init__(self, rate: float) -> None:
        self.rate = rate
        self.seg_size = max(1, round(1.0 / rate))

    def _segments(self, main_len: int):
        bounds = list(range(0, main_len, self.seg_size))
        if bounds[0] != 0:
            bounds.insert(0, 0)
        return [(s, min(s + self.seg_size, main_len)) for s in bounds]


class MaxPoolDetector(_SegmentedDetector):
    """Per-segment argmax of inter-frame difference."""

    def detect(self, frames, diff, diff_np, main_len):
        padded = torch.cat([diff.new_zeros(1), diff])
        indices, scores = [], []
        for s, e in self._segments(main_len):
            local = padded[s:e]
            i = s + int(torch.argmax(local).item())
            indices.append(i)
            scores.append(padded[i].item())
        return (
            torch.tensor(indices, dtype=torch.long, device=frames.device),
            torch.tensor(scores, device=frames.device),
        )


class AvgPoolDetector(_SegmentedDetector):
    """Per-segment first frame as representative; scores = segment mean diff.

    Intended to pair with :class:`~conformer_rnnt.compression.mixers.SegmentAvgMixer`
    (true avg-pool = uniform segments + segment-average mixing); with the hard
    mixer it degrades to uniform-on-segment-boundaries.
    """

    def detect(self, frames, diff, diff_np, main_len):
        padded = torch.cat([diff.new_zeros(1), diff])
        indices, scores = [], []
        for s, e in self._segments(main_len):
            indices.append(s)
            scores.append(padded[s:e].mean().item())
        return (
            torch.tensor(indices, dtype=torch.long, device=frames.device),
            torch.tensor(scores, device=frames.device),
        )


class MMDPDetector(_SegmentedDetector):
    """Per-segment medoid-style diversity pick: the frame with maximum cosine
    distance to its segment mean (multi-modal diversity pruning heuristic)."""

    def detect(self, frames, diff, diff_np, main_len):
        indices, scores = [], []
        for s, e in self._segments(main_len):
            seg = torch.nn.functional.normalize(frames[s:e], dim=-1)
            mean = seg.mean(dim=0, keepdim=True)
            dist = 1.0 - (seg * mean).sum(dim=-1)
            i = s + int(torch.argmax(dist).item())
            indices.append(i)
            scores.append(float(dist.max().item()))
        return (
            torch.tensor(indices, dtype=torch.long, device=frames.device),
            torch.tensor(scores, device=frames.device),
        )


class DPOracleDetector(Detector):
    """P12 oracle: globally optimal k-segmentation (piecewise-constant L2).

    Dynamic programming over ALL segmentations of the main sequence into
    ``k = round(main_len*rate)`` contiguous segments, minimising total
    within-segment squared error:

        cost(i, t) = ||x[i:t]||² - (Σx[i:t])²/(t-i)   (via prefix sums)
        D[j][t]    = min_i D[j-1][i] + cost(i, t)

    Returns segment-start indices; paired with the ``seg_avg`` mixer, whose
    per-segment means are exactly the DP optimum. Global / non-causal — a
    ceiling reference, not a deployable detector. O(T²·k) per utterance.

    ``dtype`` param: "float32" (default) or "float64" for the DP accumulators.
    """

    fixed_rate = True

    def __init__(self, rate: float, dtype: str = "float32") -> None:
        if not 0 < rate <= 1:
            raise ValueError(f"rate must be in (0, 1], got {rate}")
        self.rate = rate
        self.acc_dtype = {"float32": np.float32, "float64": np.float64}[dtype]

    def detect(self, frames, diff, diff_np, main_len):
        k = _num_keep(main_len, self.rate)
        x = frames.detach().to("cpu").numpy().astype(self.acc_dtype)  # (T, D)
        T = main_len
        D_dim = x.shape[1]
        c1 = np.vstack([np.zeros((1, D_dim), self.acc_dtype),
                        np.cumsum(x, axis=0)])
        c2 = np.vstack([np.zeros((1, D_dim), self.acc_dtype),
                        np.cumsum(x * x, axis=0)])

        INF = np.inf
        best = np.full((k + 1, T + 1), INF, self.acc_dtype)
        best[0, 0] = 0.0
        parent = np.zeros((k + 1, T + 1), dtype=np.int32)

        for j in range(1, k + 1):
            for t in range(j, T + 1):
                i = np.arange(j - 1, t)
                seglen = (t - i).astype(self.acc_dtype)          # (n,)
                sum_ = c1[t] - c1[i]                             # (n, D)
                sq = (c2[t] - c2[i]).sum(axis=1)                 # (n,)
                cost = sq - (sum_ * sum_).sum(axis=1) / seglen   # (n,)
                cost += best[j - 1, i]
                b = int(np.argmin(cost))
                if np.isfinite(cost[b]):
                    best[j, t] = cost[b]
                    parent[j, t] = i[b]

        # Backtrack boundaries (right → left), then take segment starts.
        starts = [0] * k
        t = T
        for j in range(k, 0, -1):
            t = int(parent[j, t])
            if j > 1:
                starts[j - 1] = t
        idx = torch.tensor(starts, dtype=torch.long, device=frames.device)
        if diff is None:  # direct/test calls without a precomputed signal
            diff = torch.abs(frames[1:] - frames[:-1]).sum(dim=-1)
        return idx, _diff_at(diff, idx, main_len)


# ═══════════════════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════════════════

# type -> (class, param key mapping from detector.params)
DETECTOR_REGISTRY = {
    "raw": FindPeaksDetector,
    "fir": FindPeaksDetector,
    "savgol": FindPeaksDetector,
    "ple": PLEDetector,
    "cosine_diff": CosineDiffPeaksDetector,
    "cosine_diff_peaks_only": CosineDiffPeaksOnlyDetector,
    "cosine_context3_extrema": CosineContext3ExtremaDetector,
    "cosine_context3_peaks": CosineContext3PeaksDetector,
    "cosine_diff_threshold": CosineDiffThresholdDetector,
    "cosine_diff_savgol": CosineDiffPeaksDetector,
    "uniform": UniformDetector,
    "random": RandomDetector,
    "energy": EnergyTopKDetector,
    "topk_diff": TopKDiffDetector,
    "max_pool": MaxPoolDetector,
    "avg_pool": AvgPoolDetector,
    "mmdp": MMDPDetector,
    "dp_seg": DPOracleDetector,
}


def build_detector(cfg: dict, keep_rate: Optional[float] = None) -> Detector:
    """Build a detector from ``{type, params}`` config dict.

    Fixed-rate detectors take their ``rate`` from ``params.rate`` or fall back
    to the module-level ``keep_rate``; error if neither is set.
    """
    cfg = dict(cfg or {})
    dtype = cfg.get("type", "raw")
    params = dict(cfg.get("params", {}))
    if dtype not in DETECTOR_REGISTRY:
        raise ValueError(f"Unknown detector type '{dtype}'; known: {sorted(DETECTOR_REGISTRY)}")
    if dtype == "cosine_diff_threshold":
        if (set(cfg) - {"type", "params", "preprocess"} or cfg.get("preprocess", "none") != "none"
                or keep_rate is not None or set(params) != {"low_z", "high_z"}):
            raise ValueError("Diff threshold selection accepts only fixed low_z and high_z")
        return CosineDiffThresholdDetector(**params)
    if dtype in ("raw", "fir", "savgol"):
        return FindPeaksDetector(dtype)
    if dtype == "cosine_diff_savgol":
        return CosineDiffPeaksDetector(preprocess="savgol")

    cls = DETECTOR_REGISTRY[dtype]
    if cls in (UniformDetector, RandomDetector, EnergyTopKDetector, TopKDiffDetector,
               MaxPoolDetector, AvgPoolDetector, MMDPDetector, DPOracleDetector):
        params.setdefault("rate", keep_rate)
        if params.get("rate") is None:
            raise ValueError(
                f"Fixed-rate detector '{dtype}' requires keep_rate (module level) "
                f"or params.rate"
            )
    if cls is RandomDetector:
        params.setdefault("seed", 0)
    return cls(**params)
