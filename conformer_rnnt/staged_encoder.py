"""Whole-utterance Conformer with explicitly positioned compression modules."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from functools import partial
from typing import List, Optional, Tuple

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from conformer_rnnt.compression.stages import CompressionSchedule
from conformer_rnnt.compression.segment_attention import install_segment_attention
from conformer_rnnt.encoder import TimeReduction, _make_conformer, _masked_conformer, _rotary_layer
from conformer_rnnt.position_encoding import MelRotaryPositions, make_position_encoding


@contextmanager
def _recompute_batchnorm(layer):
    """Recompute in training mode with disposable running statistics, including SyncBN."""
    buffers = []
    try:
        for norm in layer.modules():
            if isinstance(norm, torch.nn.modules.batchnorm._BatchNorm) and norm.track_running_stats:
                for name in ("running_mean", "running_var", "num_batches_tracked"):
                    original = getattr(norm, name)
                    buffers.append((norm, name, original))
                    setattr(norm, name, original.clone())
        yield
    finally:
        for norm, name, original in buffers:
            setattr(norm, name, original)


def _layer_contexts(layer):
    return nullcontext(), _recompute_batchnorm(layer)


class StagedConformerEncoder(torch.nn.Module):
    """Layer 0 compresses raw or projected Mel. Other stages follow global layers.

    This is opt-in. Existing two-block encoders keep their construction, state
    keys, random initialization order and forward path.
    """

    def __init__(
        self, *, input_dim: int, output_dim: int, time_reduction_input_dim: int,
        time_reduction_stride: int, num_heads: int, ffn_dim: int, num_layers: int,
        compression_stages: List[dict], dropout: float = 0.1,
        depthwise_conv_kernel_size: int = 31,
        compression_execution_backend: str = "reference",
        segment_attention: Optional[dict] = None,
        position_encoding: str = "none",
    ) -> None:
        super().__init__()
        self.sequence_mode = "offline"
        self.frozen_frontend_fp32 = False
        self.checkpoint_layers = False
        self.time_reduction_stride = time_reduction_stride
        dim = time_reduction_input_dim * time_reduction_stride
        self.input_linear = torch.nn.Linear(input_dim, time_reduction_input_dim, bias=False)
        self.time_reduction = TimeReduction(time_reduction_stride, pad_to_stride=True)
        self.rotary_mel = position_encoding == "rope_mel"
        self.position_encoding = None if self.rotary_mel else make_position_encoding(position_encoding, dropout)
        self.compression = CompressionSchedule(
            compression_stages, num_layers, input_dim, dim,
            execution_backend=compression_execution_backend,
            allow_empty=segment_attention == {"method": "extrema"} and time_reduction_stride == 1,
        )
        if self.compression.after_projection and time_reduction_stride != 1:
            raise ValueError("Projected Gate7 requires time_reduction_stride=1")
        if self.rotary_mel:
            if not self.compression.after_projection or len(self.compression.stages) != 1:
                raise ValueError("rope_mel requires one projected Gate7 stage")
            if num_heads <= 0 or dim % (2 * num_heads):
                raise ValueError("rope_mel requires an even attention head dimension")
            self.rotary_head_dim = dim // num_heads
        self.block_ends = [
            stage["after_layer"] for stage in self.compression.definitions if stage["after_layer"] > 0
        ] + [num_layers]
        starts = [0] + self.block_ends[:-1]
        self.block_sizes = [end - start for start, end in zip(starts, self.block_ends)]
        self.conformer_blocks = torch.nn.ModuleList([
            _make_conformer(dim, num_heads, ffn_dim, count, depthwise_conv_kernel_size, dropout)
            for count in self.block_sizes
        ])
        self.output_linear = torch.nn.Linear(dim, output_dim)
        self.output_norm = torch.nn.LayerNorm(output_dim)
        self.placement_definition = {
            "num_layers": num_layers, "layers": list(self.block_sizes),
            "compression_stages": deepcopy(self.compression.definitions),
            "mel_input": "after_existing_data_pipeline_before_projection_and_stacking",
        }

        if self.compression.after_projection:
            self.placement_definition["mel_input"] = "after_input_linear_before_first_conformer"

        if segment_attention is not None:
            self.placement_definition["segment_attention"] = install_segment_attention(
                self.conformer_blocks, segment_attention, static_capacity=compression_execution_backend == "batched",
            )

    def forward(self, input: Tensor, lengths: Tensor) -> Tuple[Tensor, Tensor]:
        device_padded = (
            self.compression.after_projection and self.compression.execution_backend == "batched"
            and len(self.compression.stages) == 1 and input.device.type != "mps" and input.size(1) > 0
            and not self.compression.record_indices
        )
        # L1 Gate7 and packed extrema already transfer the original Mel lengths
        # together with the output lengths. Do not synchronize again before L1.
        reuse_gate_input = (
            self.time_reduction_stride == 1 and self.compression.execution_backend == "batched"
            and (self.compression.has_gate or self.compression.has_packed_extrema)
            and len(self.compression.stages) == 1
            and self.compression.definitions[0]["after_layer"] == 1
        )
        self.compression.start_batch(lengths, device_padded=device_padded, defer_input_lengths=reuse_gate_input)
        input_padding = torch.arange(input.size(1), device=input.device)[None, :] >= lengths[:, None]
        x = input.masked_fill(input_padding[:, :, None], 0.0)
        centers = None
        if self.compression.after_projection:
            if self.rotary_mel:
                x, lengths, centers = self.compression.at_layer(
                    0, self.input_linear(x), lengths, return_positions=True,
                )
            else:
                x, lengths = self.compression.at_layer(0, self.input_linear(x), lengths)
            # Stride is one, so use the output lengths already recorded by Gate7.
            encoder_lengths = self.compression.last_lengths["stages"][0]["output"]
        else:
            x, lengths = self.compression.at_layer(0, x, lengths)
            if self.frozen_frontend_fp32:
                with torch.autocast(device_type=x.device.type, enabled=False):
                    x, lengths = self.time_reduction(self.input_linear(x.float()), lengths)
            else:
                x, lengths = self.time_reduction(self.input_linear(x), lengths)
            if self.time_reduction_stride == 1 and not self.compression.last_lengths["stages"]:
                encoder_lengths = self.compression.last_lengths["input"]
            else:
                encoder_lengths = lengths.tolist()
        self.compression.last_lengths["encoder_input"] = encoder_lengths
        self.compression.last_lengths["stride"] = self.time_reduction_stride
        if device_padded:
            # One scalar read for the whole encoder, at the same point as
            # torchaudio's padding mask. Trim before convolution/BatchNorm so
            # unused capacity cannot alter batch statistics or CTC lengths.
            width = int(lengths.max())
            x = x[:, :width].contiguous()
        if self.position_encoding is not None:
            x = self.position_encoding(x, lengths)
        if device_padded or centers is not None:
            rotary = None
            if centers is not None:
                rotary = MelRotaryPositions(centers[:, :x.size(1)], self.rotary_head_dim)
            padding = torch.arange(x.size(1), device=x.device)[None, :] >= lengths[:, None]
            x = x.transpose(0, 1)
            for layer in self.conformer_blocks[0].conformer_layers:
                x = layer(x, padding) if rotary is None else _rotary_layer(layer, x, padding, rotary)
            x = x.transpose(0, 1)
        else:
            for end, block in zip(self.block_ends, self.conformer_blocks):
                frozen = self.frozen_frontend_fp32 and end == 1
                with torch.autocast(device_type=x.device.type, enabled=False) if frozen else nullcontext():
                    if self.checkpoint_layers and self.training and torch.is_grad_enabled():
                        # Full-rate KV-only encoder. Every rank recomputes the same layers,
                        # including the SyncBN collectives and the original dropout masks.
                        x = x.transpose(0, 1)
                        for layer in block.conformer_layers:
                            x = checkpoint(layer, x, input_padding, use_reentrant=False,
                                           context_fn=partial(_layer_contexts, layer))
                        x = x.transpose(0, 1)
                    elif (not self.compression.stages or (self.compression.execution_backend == "batched"
                          and (self.compression.has_gate or self.compression.has_packed_extrema))):
                        # The first block sees padded Mel. A later block sees the
                        # exact maximum output width already computed by Gate7.
                        if reuse_gate_input and end == 1:
                            padding = input_padding
                        else:
                            padding = torch.arange(x.size(1), device=x.device)[None, :] >= lengths[:, None]
                        x = _masked_conformer(block, x, padding)
                    else:
                        x, lengths = block(x, lengths)
                if frozen:
                    self.last_frozen_dtype = x.dtype
                x, lengths = self.compression.at_layer(end, x, lengths)
        stages = self.compression.last_lengths["stages"]
        if reuse_gate_input:
            self.compression.last_lengths["input"] = stages[0]["input"]
            self.compression.last_lengths["encoder_input"] = stages[0]["input"]
        self.compression.last_lengths["output"] = (
            stages[-1]["output"] if stages and stages[-1]["after_layer"] > 0 else encoder_lengths
        )
        return self.output_norm(self.output_linear(x)), lengths

    @torch.jit.export
    def infer(
        self, input: Tensor, lengths: Tensor,
        states: Optional[List[List[Tensor]]] = None,
    ) -> Tuple[Tensor, Tensor, List[List[Tensor]]]:
        """Decoding adapter; computation remains whole-utterance and non-streaming."""
        output, out_lengths = self.forward(input, lengths)
        return output, out_lengths, []
