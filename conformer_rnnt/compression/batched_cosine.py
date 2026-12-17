"""Batched offline cosine extrema and frame-weighted fusion.

The detector preserves the reference SciPy peak and valley semantics, including
plateau midpoints, peak+1 mapping, natural cardinality and fallback frame 0.
No target retention rate, threshold, or context partition is introduced.
"""

from typing import Callable, Optional, Tuple, Union

import torch
from torch import Tensor
from torch.nn import functional as F

from conformer_rnnt.compression.detectors import (
    CENTER_FALLBACK,
    CENTER_PEAK,
    CENTER_VALLEY,
    adjacent_cosine_distances,
)
from conformer_rnnt.compression.feature_smoothing import (
    smooth_feature_frames,
    validate_smoothing_alpha,
)


def extrema_capacity(time: int) -> int:
    """Upper bound on the number of distinct mapped extrema in T frames.

    A valley at i rules out a center at i+1 (neither a valley there nor a
    peak at i is possible). A peak at i-1 maps to i and cannot be followed
    by a peak at i. Thus no three adjacent frames can all be selected.
    The single fallback at frame zero also fits.
    """
    return time - time // 3


def frame_mask_from_cosine_distances(
    distances: Tensor, lengths: Tensor, *, peaks_only: bool = False,
    return_center_types: bool = False,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    """Return selected [B,T] frame mask for raw distances [B,T-1].

    ``lengths`` are feature-frame lengths, so a length n has n-1 distances.
    This helper deliberately retains NaN comparison semantics of find_peaks.
    Optionally also return the peak and valley bits at each frame.
    """
    batch, width = distances.shape
    device = distances.device
    frame_width = width + 1
    scores_length = (lengths.to(device=device, dtype=torch.long) - 1).clamp(min=0, max=width)
    if width == 0:
        frame_mask = (lengths.to(device=device) > 0).unsqueeze(1)
        if return_center_types:
            return frame_mask, torch.full_like(frame_mask, CENTER_FALLBACK, dtype=torch.long)
        return frame_mask

    position = torch.arange(width, device=device).expand(batch, -1)
    # Every maximal equal-value plateau has its first and last index.  cummax
    # and reverse cummin propagate those bounds independently for each row.
    changed = torch.ones((batch, width), dtype=torch.bool, device=device)
    changed[:, 1:] = distances[:, 1:] != distances[:, :-1]
    starts = torch.where(changed, position, torch.zeros_like(position)).cummax(dim=1).values
    last = torch.ones((batch, width), dtype=torch.bool, device=device)
    last[:, :-1] = distances[:, :-1] != distances[:, 1:]
    ends = torch.where(last, position, torch.full_like(position, width - 1)).flip(1).cummin(dim=1).values.flip(1)
    left = distances.gather(1, (starts - 1).clamp(min=0))
    right = distances.gather(1, (ends + 1).clamp(max=width - 1))
    midpoint = position == ((starts + ends) // 2)
    # SciPy's find_peaks ignores sequence endpoints and cannot use padded
    # scores as neighbours. Rows with <3 distances have no extrema.
    interior = midpoint & (starts > 0) & (ends + 1 < scores_length[:, None]) & (position < scores_length[:, None])
    peak = interior & (distances > left) & (distances > right)
    peak_frames = F.pad(peak, (1, 0))
    frame_mask = peak_frames
    if not peaks_only:
        valley = interior & (distances < left) & (distances < right)
        valley_frames = F.pad(valley, (0, 1))
        frame_mask = frame_mask | valley_frames
    fallback = (lengths.to(device=device) > 0) & ~frame_mask.any(dim=1)
    # Non-in-place expression also avoids surprising aliases for autograd.
    frame_mask = frame_mask | (fallback[:, None] & (torch.arange(frame_width, device=device)[None, :] == 0))
    if return_center_types:
        center_types = peak_frames.to(torch.long) * CENTER_PEAK
        if not peaks_only:
            center_types = center_types | (valley_frames.to(torch.long) * CENTER_VALLEY)
        return frame_mask, center_types
    return frame_mask


def batched_natural_cosine_fusion(
    input: Tensor, lengths: Tensor, mixer, feature_smoothing_alpha: float = 0.0,
    *, peaks_only: bool = False, distance_curve: Optional[Callable] = None,
    threshold_mask: Optional[Callable] = None,
    route_from_adjacent: bool = False,
):
    """Return compressed features, lengths, and selected mask.

    A single batch-level scalar synchronization is used to allocate only the
    observed maximum retained length. It is not a retention budget or quota.
    Optional temporal feature smoothing precedes cosine computation only;
    predictor inputs and fusion windows always use original features.
    """
    feature_smoothing_alpha = validate_smoothing_alpha(feature_smoothing_alpha)
    if input.ndim != 3 or lengths.ndim != 1 or input.shape[0] != lengths.shape[0]:
        raise ValueError('Expected (B,T,F) features and (B,) lengths')
    batch, time, feature = input.shape
    if batch == 0:
        raise ValueError('Expected nonempty batch')
    if time == 0:
        if torch.any(lengths != 0):
            raise ValueError('Sequence length exceeds available frames')
        return input, lengths.new_zeros((batch,)), torch.zeros((batch,0),device=input.device,dtype=torch.bool)
    if mixer.weight_predictor_mode != 'five_frames':
        raise ValueError('Batched cosine fusion requires five_frames')
    window = 5
    if mixer.window_size != window:
        raise ValueError('Batched cosine fusion requires matching predictor and fusion windows')
    # Length checks run on CPU once for consistent error behavior and are
    # included in performance measurements; no per-utterance transfer.
    length_cpu = lengths.detach().cpu()
    if torch.any(length_cpu < 0) or torch.any(length_cpu > time):
        raise ValueError('Sequence length exceeds available frames')
    if torch.all(length_cpu <= 1):
        # The reference bypasses its mixer for every empty/singleton sequence.
        # Do not evaluate the MLP here: zero parameter gradients would still
        # advance optimizer moments, whereas the reference leaves grads None.
        width = int(length_cpu.max().item())
        frame_mask = torch.arange(time, device=input.device)[None, :] < lengths.to(input.device)[:, None]
        output = input[:, :width].masked_fill(~frame_mask[:, :width, None], 0.0)
        return output, lengths.clone(), frame_mask
    with torch.no_grad():
        detection_input = input
        if feature_smoothing_alpha > 0:
            detection_input = smooth_feature_frames(input, feature_smoothing_alpha, lengths)
        distances = (adjacent_cosine_distances(detection_input) if distance_curve is None
                     else distance_curve(detection_input, lengths))
        frame_types = None
        if threshold_mask is not None:
            frame_mask = threshold_mask(distances, lengths)
        elif route_from_adjacent:
            frame_mask = frame_mask_from_cosine_distances(distances, lengths, peaks_only=peaks_only)
            _, frame_types = frame_mask_from_cosine_distances(
                adjacent_cosine_distances(detection_input), lengths, return_center_types=True,
            )
        elif getattr(mixer, 'routing', 'shared') == 'extrema_type':
            frame_mask, frame_types = frame_mask_from_cosine_distances(
                distances, lengths, peaks_only=peaks_only, return_center_types=True,
            )
        else:
            frame_mask = frame_mask_from_cosine_distances(distances, lengths, peaks_only=peaks_only)
        counts = frame_mask.sum(dim=1)
        max_count = int(counts.max().item())
        if max_count == 0:
            return input[:, :0], lengths.new_zeros((batch,)), frame_mask
        positions = torch.arange(time, device=input.device).expand(batch, -1)
        # Unique, ordered frame positions, with sentinel-valued batch padding.
        centres = torch.where(frame_mask, positions, time).sort(dim=1).values[:, :max_count]
        selected = centres < time
        centres = centres.clamp(max=time - 1)
        offsets = torch.arange(-(window // 2), window // 2 + 1, device=input.device)
        pos = centres[:, :, None] + offsets
        n = lengths.to(device=input.device, dtype=torch.long)
        valid_window = selected[:, :, None] & (pos >= 0) & (pos < n[:, None, None])
        mixer_options = {}
        if frame_types is not None:
            mixer_options['center_types'] = frame_types.gather(1, centres).masked_fill(~selected, CENTER_FALLBACK)
            # Singletons bypass fusion, so exclude them from the routed windows.
            valid_window = valid_window & (n != 1)[:, None, None]
        # Predictor boundary rule: replicate closest valid frame, exactly as
        # the reference predictor does. Zero-length rows are masked later.
        clipped = torch.minimum(pos.clamp(min=0), (n - 1).clamp(min=0)[:, None, None])
    rows = torch.arange(batch, device=input.device)[:, None, None]
    windows = input[rows, clipped]
    windows = torch.where(selected[:, :, None, None], windows, torch.zeros_like(windows))
    weights = mixer.predict_weights(
        windows.reshape(batch, max_count, window * feature), valid_window, **mixer_options,
    )
    output = (windows * weights.unsqueeze(-1)).sum(dim=2)
    # The reference returns the single original frame without calling its mixer.
    bypass = (n == 1)[:, None, None] & selected[:, :, None]
    centre_frame = input[torch.arange(batch, device=input.device)[:, None], centres]
    output = torch.where(bypass, centre_frame, output)
    return output, counts.to(dtype=lengths.dtype, device=lengths.device), frame_mask
