"""Pure CTC model and best-path decoding for offline Conformer encoders."""

from typing import List, Tuple

import torch
from torch import Tensor, nn


class ConformerCTC(nn.Module):
    """Map each valid encoder step to one distribution including blank."""

    def __init__(self, transcriber: nn.Module, encoding_dim: int, num_symbols: int):
        super().__init__()
        self.transcriber = transcriber
        self.decoder = nn.Linear(encoding_dim, num_symbols)
        self.blank_idx = num_symbols - 1

    def forward(self, features: Tensor, lengths: Tensor) -> Tuple[Tensor, Tensor]:
        encoded, lengths = self.transcriber(features, lengths)
        return self.decoder(encoded), lengths

    @torch.no_grad()
    def decode(self, features: Tensor, lengths: Tensor) -> List[List[int]]:
        logits, output_lengths = self(features, lengths)
        return greedy_ctc_decode(logits, output_lengths, self.blank_idx)


def greedy_ctc_decode(logits: Tensor, lengths: Tensor, blank: int) -> List[List[int]]:
    """Collapse adjacent repeats before removing blanks, ignoring padded frames."""
    if logits.ndim != 3 or lengths.shape != (logits.size(0),) or not 0 <= blank < logits.size(-1):
        raise ValueError("Expected B x T x V logits, B output lengths and an in-vocabulary blank")
    paths = logits.argmax(dim=-1).cpu()
    results = []
    for path, length in zip(paths, lengths.tolist()):
        if not 0 <= length <= path.size(0):
            raise ValueError("Invalid CTC output length")
        tokens = torch.unique_consecutive(path[:length])
        results.append(tokens[tokens != blank].tolist())
    return results


def ctc_loss_per_utterance(
    criterion: nn.CTCLoss,
    logits: Tensor,
    lengths: Tensor,
    targets: Tensor,
    target_lengths: Tensor,
) -> Tensor:
    """Compute FP32 CTC NLLs and fail explicitly on impossible alignments."""
    positions = torch.arange(targets.size(1), device=targets.device)
    valid = positions[None, :] < target_lengths[:, None]
    repeats = (targets[:, 1:] == targets[:, :-1]) & valid[:, 1:]
    minimum = target_lengths + repeats.sum(dim=1)
    invalid_targets = ((targets < 0) | (targets >= criterion.blank)) & valid
    invalid = (
        (target_lengths < 0) | (target_lengths > targets.size(1)) | invalid_targets.any(dim=1)
        | (lengths < minimum) | (lengths > logits.size(1)) | (lengths <= 0)
    )
    if invalid.any():
        i = int(invalid.nonzero()[0, 0])
        raise ValueError(
            f"Invalid CTC alignment at batch index {i}: {int(lengths[i])} encoder frames, "
            f"{int(target_lengths[i])} targets, minimum {int(minimum[i])} frames. "
            "Check compression and label IDs (blank is padding only)."
        )
    log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1)
    return criterion(log_probs, targets, lengths, target_lengths)
