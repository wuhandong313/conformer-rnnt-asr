"""Conformer encoder for RNN-T ASR.

Architecture:
    input → input_linear → time_reduction
    → ConformerBlock1 (N₁ layers)
    → [DynamicCompression]   ← optional, configurable
    → ConformerBlock2 (N₂ layers)
    → output_linear → layer_norm

The two-stage design lets us insert dynamic compression between blocks:
Block 1 captures local patterns; compression selects key frames at change
points; Block 2 models longer-range dependencies on the reduced sequence.
"""

from typing import List, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F
from torchaudio.models import Conformer
from torchaudio.models.conformer import ConformerLayer

from conformer_rnnt.compression import DynamicCompression, NaturalPeakCompression
from conformer_rnnt.position_encoding import MelRotaryPositions, make_position_encoding


# ═══════════════════════════════════════════════════════════════════════════
# Time reduction
# ═══════════════════════════════════════════════════════════════════════════


class TimeReduction(torch.nn.Module):
    """Coalesce consecutive frames: ``(B, T, D) → (B, T//S, D*S)``.

    Args:
        stride: Number of frames to merge into one output frame.
    """

    def __init__(self, stride: int, pad_to_stride: bool = False) -> None:
        super().__init__()
        if stride < 1:
            raise ValueError("Time reduction stride must be positive")
        self.stride = stride
        self.pad_to_stride = pad_to_stride

    def forward(self, input: Tensor, lengths: Tensor) -> Tuple[Tensor, Tensor]:
        B, T, D = input.shape
        if self.pad_to_stride:
            pad = (-T) % self.stride
            input = torch.nn.functional.pad(input, (0, 0, 0, pad))
            lengths = (lengths + self.stride - 1).div(self.stride, rounding_mode="trunc")
            return input.reshape(B, (T + pad) // self.stride, D * self.stride).contiguous(), lengths
        num_frames = T - (T % self.stride)
        input = input[:, :num_frames, :]
        lengths = lengths.div(self.stride, rounding_mode="trunc")
        T_out = num_frames // self.stride
        output = input.reshape(B, T_out, D * self.stride).contiguous()
        return output, lengths


# ═══════════════════════════════════════════════════════════════════════════
# Conformer encoder
# ═══════════════════════════════════════════════════════════════════════════


class ConformerEncoder(torch.nn.Module):
    """Two-stage Conformer encoder with optional inter-layer compression.

    All constructor arguments are keyword-only for clarity.

    Args:
        input_dim: Mel filterbank dimension (e.g. 80).
        output_dim: Output encoding dimension passed to the joint network.
        right_context_length: Right-context frames appended to each utterance.
        time_reduction_input_dim: Dimension after input projection.
        time_reduction_stride: Frame merging factor (4 → 200→50 fps).
        num_heads: Attention heads per Conformer layer.
        ffn_dim: Feed-forward hidden dimension.
        num_layers_block1: Layers before compression. Default: 2.
        num_layers_block2: Layers after compression. Default: 8.
        dropout: Dropout probability. Default: 0.1.
        position_encoding: Optional sinusoidal input positions or per-layer Mel-time RoPE.
        depthwise_conv_kernel_size: Depthwise conv kernel. Default: 31.
        compression_filter: ``"none"`` | ``"fir"`` | ``"savgol"`` |
            ``"savgol_hanning"`` | ``"hanning"`` | ``"naive"``.
        hanning_window_size: Window size for Hanning smoothing. Default: 5.
        weight_predictor_mode: ``"single_frame"`` | ``"diff5"`` |
            ``"five_frames"``. Default: ``"diff5"``.
    """

    def __init__(
        self,
        *,
        input_dim: int,
        output_dim: int,
        right_context_length: int,
        time_reduction_input_dim: int,
        time_reduction_stride: int,
        compression_right_context_length: Optional[int] = None,
        num_heads: int,
        ffn_dim: int,
        num_layers_block1: int = 2,
        num_layers_block2: int = 8,
        dropout: float = 0.1,
        depthwise_conv_kernel_size: int = 31,
        compression_filter: str = "hanning",
        hanning_window_size: int = 5,
        weight_predictor_mode: str = "diff5",
        compression_detector: Optional[dict] = None,
        compression_mixer: Optional[dict] = None,
        compression_keep_rate: Optional[float] = None,
        sequence_mode: str = "legacy",
        compression_execution_backend: str = "reference",
        position_encoding: str = "none",
    ) -> None:
        super().__init__()
        if compression_execution_backend != "reference" and sequence_mode != "offline":
            raise ValueError("Batched compression backend requires offline mode")
        if sequence_mode not in {"legacy", "offline"}:
            raise ValueError(f"Unknown sequence_mode: {sequence_mode}")
        if sequence_mode != "offline" and position_encoding != "none":
            raise ValueError("position_encoding requires an offline encoder")
        self.rotary_mel = position_encoding == "rope_mel"
        self.position_encoding = None if self.rotary_mel else make_position_encoding(position_encoding, dropout)
        self.sequence_mode = sequence_mode
        if sequence_mode == "offline" and (
            right_context_length != 0 or compression_right_context_length is not None
            or compression_keep_rate is not None
        ):
            raise ValueError("Offline mode has no context partition or compression rate")
        self.right_context_length = right_context_length
        self.time_reduction_stride = time_reduction_stride

        dim = time_reduction_input_dim * time_reduction_stride  # encoder dim
        if self.rotary_mel:
            if compression_filter != "none" or compression_detector is not None or compression_mixer is not None:
                raise ValueError("This rope_mel encoder requires fixed stride with no inter-layer compression")
            if num_heads <= 0 or dim % (2 * num_heads):
                raise ValueError("rope_mel requires an even attention head dimension")
            self.rotary_head_dim = dim // num_heads
        rc_frames = right_context_length // time_reduction_stride    # reduced right-ctx
        compression_rc_frames = (
            right_context_length
            if compression_right_context_length is None
            else compression_right_context_length
        )

        # Frontend
        self.input_linear = torch.nn.Linear(input_dim, time_reduction_input_dim, bias=False)
        self.time_reduction = TimeReduction(time_reduction_stride, pad_to_stride=sequence_mode == "offline")

        # Stage 1 — local patterns
        self.conformer1 = _make_conformer(
            dim, num_heads, ffn_dim, num_layers_block1,
            depthwise_conv_kernel_size, dropout,
        )

        # Inter-stage compression (new detector/mixer axes take precedence
        # over the legacy filter enum)
        if sequence_mode == "offline":
            self.compression = NaturalPeakCompression(
                detector=compression_detector, mixer=compression_mixer, feature_dim=dim,
                window_size=hanning_window_size, weight_predictor_mode=weight_predictor_mode,
                passthrough=compression_filter == "none" and compression_detector is None,
                execution_backend=compression_execution_backend,
            )
        elif compression_detector is not None or compression_mixer is not None:
            det_cfg = compression_detector or {"type": "raw"}
            mix_cfg = compression_mixer or {"type": "hard"}
            self.compression = DynamicCompression(
                right_context_length=compression_rc_frames,
                detector=det_cfg,
                mixer=mix_cfg,
                feature_dim=dim,
                keep_rate=compression_keep_rate,
                hanning_window_size=hanning_window_size,
                weight_predictor_mode=weight_predictor_mode,
            )
        else:
            self.compression = DynamicCompression.from_legacy(
                right_context_length=compression_rc_frames,
                compression_filter=compression_filter,
                hanning_window_size=hanning_window_size,
                feature_dim=dim,
                weight_predictor_mode=weight_predictor_mode,
            )

        # Stage 2 — long-range dependencies
        self.conformer2 = _make_conformer(
            dim, num_heads, ffn_dim, num_layers_block2,
            depthwise_conv_kernel_size, dropout,
        )

        # Output
        self.output_linear = torch.nn.Linear(dim, output_dim)
        self.output_norm = torch.nn.LayerNorm(output_dim)

    # ------------------------------------------------------------------
    def forward(self, input: Tensor, lengths: Tensor) -> Tuple[Tensor, Tensor]:
        """Training / non-streaming forward pass.

        Args:
            input: ``(B, T + right_context_length, D)``.
            lengths: Valid frame counts (without right context), ``(B,)``.

        Returns:
            (encoded, out_lengths): ``(B, T//stride, output_dim)``, ``(B,)``.
        """
        if self.sequence_mode == "offline":
            return self._forward_offline(input, lengths)
        rc_frames = self.right_context_length // self.time_reduction_stride

        # Frontend
        x, x_len = self.time_reduction(self.input_linear(input), lengths)
        x, x_len = self.conformer1(x, x_len + rc_frames)

        # Compression
        if self.compression.passthrough:
            x, x_len = x, x_len
        else:
            x, x_len = self.compression(x, x_len)

        # Stage 2 + output
        x, x_len = self.conformer2(x, x_len)
        return self.output_norm(self.output_linear(x)), x_len

    def _forward_offline(self, input: Tensor, lengths: Tensor) -> Tuple[Tensor, Tensor]:
        """Encode only valid utterance frames; all of them are eligible for selection."""
        valid = torch.arange(input.size(1), device=input.device)[None, :] < lengths[:, None]
        input = input.masked_fill(~valid[:, :, None], 0.0)
        mel_lengths = lengths
        x, lengths = self.time_reduction(self.input_linear(input), lengths)
        if self.rotary_mel:
            # Last stack may contain fewer real frames. Exclude its zero padding
            # from the time coordinate, just as CTC excludes padded output steps.
            indices = torch.arange(x.size(1), device=x.device)[None, :]
            padding = indices >= lengths[:, None]
            starts = indices * self.time_reduction_stride
            ends = (starts + self.time_reduction_stride).minimum(mel_lengths[:, None])
            centers = ((starts + ends - 1) * 0.5).masked_fill(padding, 0)
            rotary = MelRotaryPositions(centers, self.rotary_head_dim)
            x = x.transpose(0, 1)
            for block in (self.conformer1, self.conformer2):
                for layer in block.conformer_layers:
                    x = _rotary_layer(layer, x, padding, rotary)
            return self.output_norm(self.output_linear(x.transpose(0, 1))), lengths
        if self.position_encoding is not None:
            x = self.position_encoding(x, lengths)
        if self.compression.passthrough and (
            x.dtype == torch.bfloat16 or (self.time_reduction_stride == 4 and self.position_encoding is None)
        ):
            # Without compression the second block uses the exact same mask.
            # Avoid two max(lengths).item() calls and a no-op compressor's
            # lengths.tolist() for the FP32 depth sweep as well as BF16.
            padding = torch.arange(x.size(1), device=x.device)[None, :] >= lengths[:, None]
            x = _masked_conformer(self.conformer1, x, padding)
            x = _masked_conformer(self.conformer2, x, padding)
            return self.output_norm(self.output_linear(x)), lengths
        x, lengths = self.conformer1(x, lengths)
        x, lengths = self.compression(x, lengths)
        x, lengths = self.conformer2(x, lengths)
        return self.output_norm(self.output_linear(x)), lengths

    # ------------------------------------------------------------------
    @torch.jit.export
    def infer(
        self,
        input: Tensor,
        lengths: Tensor,
        states: Optional[List[List[Tensor]]] = None,
    ) -> Tuple[Tensor, Tensor, List[List[Tensor]]]:
        """Streaming-compatible forward (delegates to forward, returns empty state)."""
        output, out_len = self.forward(input, lengths)
        return output, out_len, []


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════


def _masked_conformer(block: Conformer, x: Tensor, padding: Tensor) -> Tensor:
    """Use the existing padded tensor width instead of reading a CUDA scalar."""
    x = x.transpose(0, 1)
    for layer in block.conformer_layers:
        x = layer(x, padding)
    return x.transpose(0, 1)


def _dense_rotary_attention(attn: torch.nn.MultiheadAttention, x: Tensor,
                            padding: Tensor, rotary: MelRotaryPositions) -> Tensor:
    """Project every reduced step into Q, K and V. Only padding is masked."""
    time, batch, dim = x.shape
    packed = F.linear(x, attn.in_proj_weight, attn.in_proj_bias)
    q, k, v = packed.view(time, batch, 3, attn.num_heads, attn.head_dim).permute(2, 1, 3, 0, 4).unbind(0)
    q, k = rotary.rotate_dense(q, k)
    attended = F.scaled_dot_product_attention(
        q, k, v, attn_mask=~padding[:, None, None, :],
        dropout_p=attn.dropout if attn.training else 0.0,
    )
    output = attn.out_proj(attended.permute(2, 0, 1, 3).reshape(time, batch, dim))
    return output.masked_fill(padding.T.unsqueeze(-1), 0)


def _rotary_layer(layer: ConformerLayer, x: Tensor, padding: Tensor, rotary: MelRotaryPositions) -> Tensor:
    """Follow ConformerLayer.forward with explicit batch coordinates for attention."""
    x = x + 0.5 * layer.ffn1(x)
    if layer.convolution_first:
        x = layer._apply_convolution(x)
    q = layer.self_attn_layer_norm(x)
    if isinstance(layer.self_attn, torch.nn.MultiheadAttention):
        attended = _dense_rotary_attention(layer.self_attn, q, padding, rotary)
    else:
        attended, _ = layer.self_attn(q, q, q, key_padding_mask=padding, rotary=rotary)
    x = x + layer.self_attn_dropout(attended)
    if not layer.convolution_first:
        x = layer._apply_convolution(x)
    return layer.final_layer_norm(x + 0.5 * layer.ffn2(x))


def _make_conformer(
    dim: int, heads: int, ffn_dim: int, num_layers: int,
    kernel_size: int, dropout: float,
) -> Conformer:
    """Create a Conformer block with consistent arguments."""
    return Conformer(
        dim, heads, ffn_dim,
        num_layers=num_layers,
        depthwise_conv_kernel_size=kernel_size,
        dropout=dropout,
    )
