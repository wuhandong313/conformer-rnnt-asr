"""Full-rate Conformer queries with keys and values averaged inside temporal spans."""

import torch
from torch import nn
from torch.nn import functional as F

from conformer_rnnt.compression.batched_cosine import extrema_capacity, frame_mask_from_cosine_distances
from conformer_rnnt.compression.detectors import adjacent_cosine_distances
from conformer_rnnt.compression.projected_gate import Gate7Selector


def segment_options(options, depth):
    if not isinstance(options, dict):
        raise ValueError("segment_attention must be a mapping")
    if options == {"method": "extrema"}:
        return dict(method="extrema")
    if set(options) == {"method", "center_gate"} and options["method"] == "peak_centers":
        gate = options["center_gate"]
        if (not isinstance(gate, dict) or set(gate) != {"type", "hidden_dim", "head_dim", "candidate_fraction"}
                or gate["type"] != "gate7"
                or any(type(gate[k]) is not int or gate[k] < 1 for k in ("hidden_dim", "head_dim"))
                or type(gate["candidate_fraction"]) not in (int, float)
                or not 0 < gate["candidate_fraction"] <= 1):
            raise ValueError("Invalid peak_centers center_gate settings")
        return dict(method="peak_centers", center_gate=dict(gate))
    if set(options) != {"method", "reference_counts"} or options["method"] != "fixed":
        raise ValueError("Use extrema, peak_centers with center_gate, or fixed intervals with reference_counts")
    pairs = options["reference_counts"]
    if not isinstance(pairs, list) or len(pairs) != depth:
        raise ValueError("Fixed segmentation needs [queries, segments] for every encoder layer")
    for pair in pairs:
        if (
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or any(type(n) is not int for n in pair)
            or not 0 < pair[1] <= pair[0]
        ):
            raise ValueError("Invalid fixed segment calibration")
    return dict(method="fixed", reference_counts=[list(pair) for pair in pairs])


def install_segment_attention(blocks, options: dict, *, static_capacity: bool) -> dict:
    """Reuse each layer's QKV and output projections for within-layer segment pooling."""
    layers = [layer for block in blocks for layer in block.conformer_layers]
    options = segment_options(options, len(layers))
    pairs = options.get("reference_counts", [None] * len(layers))
    for layer, reference in zip(layers, pairs):
        layer.self_attn = SegmentAttention(
            layer.self_attn, reference, static_capacity=static_capacity, center_gate=options.get("center_gate"),
        )
    return options


def segment_boundaries(x, lengths, reference=None, *, static_capacity=False, center_gate=None):
    """Half-open spans. Gated peaks are centers, legacy extrema are boundaries.

    Each frame belongs to its closest retained peak, with ties going left.
    Nonempty flat or monotone signals have one span. Padded spans have zero length.
    """
    batch, time, _ = x.shape
    if reference is None:
        distances = adjacent_cosine_distances(x.detach())
        if center_gate is not None:
            selected = center_gate(x, lengths, distances)
            counts = selected.sum(1)
            # No adjacent peaks. Allow the single fallback for a short/flat row.
            groups = max(1, (time - 2) // 2) if static_capacity else max(1, int(counts.max()))
            positions = torch.arange(time, device=x.device)
            centers = torch.where(selected, positions, lengths[:, None]).sort(dim=1).values[:, :groups]
            mid = (centers[:, :-1] + centers[:, 1:]) // 2 + 1
            end = lengths[:, None]
            mid = torch.where(centers[:, 1:] < end, mid, end)
            return torch.cat((torch.zeros_like(end), mid, end), dim=1), counts
        starts = frame_mask_from_cosine_distances(distances, lengths)
        starts[:, 0] = lengths > 0
        counts = starts.sum(1)
        # Sort start indices ahead of the utterance-end sentinel. Unlike
        # nonzero(), this has a static shape and needs no extra CUDA sync.
        positions = torch.arange(time, device=x.device)
        ordered = torch.where(starts, positions, lengths[:, None]).sort(dim=1).values
        # Frame zero starts a segment. Real extrema can only land in [1, T-2].
        # A shape-derived capacity avoids reading back the maximum at each layer.
        groups = (1 + extrema_capacity(max(time - 2, 0)) if static_capacity
                  else max(1, int(counts.max())))
        cuts = torch.cat((ordered[:, :groups], lengths[:, None]), dim=1)
    else:
        queries, segments = reference
        counts = (2 * lengths * segments + queries) // (2 * queries)
        counts = counts.clamp_min(1).minimum(lengths)
        groups = (max(1, (2 * time * segments + queries) // (2 * queries)) if static_capacity
                  else max(1, int(counts.max())))
        offsets = torch.arange(groups + 1, device=x.device)
        cuts = (offsets * lengths[:, None] // counts[:, None].clamp_min(1)).minimum(lengths[:, None])
    return cuts, counts


class SegmentAttention(nn.Module):
    """Pool keys and values inside spans and keep the full sequence of queries."""

    def __init__(self, original, reference=None, *, static_capacity=False, center_gate=None):
        super().__init__()
        self.reference = reference
        self.static_capacity = static_capacity
        self.embed_dim = original.embed_dim
        self.num_heads = original.num_heads
        self.dropout = original.dropout
        self.in_proj_weight = original.in_proj_weight
        self.in_proj_bias = original.in_proj_bias
        self.out_proj = original.out_proj
        self.last_segment_counts = None
        self.center_gate = None
        if center_gate is not None:
            self.center_gate = Gate7Selector(
                self.embed_dim, center_gate["hidden_dim"], center_gate["head_dim"],
                center_gate["candidate_fraction"],
            )

    def heads(self, x):
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.num_heads, -1).transpose(1, 2)

    def forward(self, query, key, value, key_padding_mask=None, need_weights=False, *, rotary=None):
        if key is not query or value is not query or need_weights:
            raise ValueError("SegmentAttention expects self-attention without returned weights")
        x = query.transpose(0, 1)
        if x.size(1) == 0:
            if self.center_gate is not None:
                self.center_gate.policy_log_prob = None
            self.last_segment_counts = x.new_zeros(x.size(0), dtype=torch.long)
            return query, None
        padding = key_padding_mask
        if padding is None:
            padding = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        if padding.dtype != torch.bool or padding.shape != x.shape[:2]:
            raise ValueError("Expected a boolean [batch,time] right-padding mask")
        lengths = (~padding).sum(1)
        x = x.masked_fill(padding.unsqueeze(-1), 0)
        cuts, self.last_segment_counts = segment_boundaries(
            x, lengths, self.reference, static_capacity=self.static_capacity, center_gate=self.center_gate,
        )
        counts = cuts.diff(dim=1)

        # A prefix sum makes every valid input contribute to exactly one differentiable mean.
        accum_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        prefix = F.pad(x.cumsum(1, dtype=accum_dtype), (0, 0, 1, 0))
        limits = prefix.gather(1, cuts.unsqueeze(-1).expand(-1, -1, x.size(2)))
        bank = (limits.diff(dim=1) / counts.clamp_min(1).unsqueeze(-1)).to(x.dtype)

        d = self.embed_dim
        q = self.heads(F.linear(x, self.in_proj_weight[:d], self.in_proj_bias[:d]))
        k, v = F.linear(bank, self.in_proj_weight[d:], self.in_proj_bias[d:]).chunk(2, -1)
        k = self.heads(k)
        if rotary is not None:
            q, k = rotary.rotate(q, k, cuts, counts)
        # Zero-size slots contribute zero probability. A fully padded row uses a
        # single inert key to keep its softmax finite before masking its outputs.
        mass = counts.clone()
        mass[:, 0] += (lengths == 0).to(mass.dtype)
        bias = mass.to(q.dtype).log()
        # Align leading strides for CUDA's memory-efficient attention bias.
        bias = F.pad(bias, (0, (-bias.size(1)) % 8))[:, : counts.size(1)]
        context = F.scaled_dot_product_attention(
            q,
            k,
            self.heads(v),
            attn_mask=bias[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = self.out_proj(context.transpose(1, 2).reshape_as(x))
        return out.masked_fill(padding.unsqueeze(-1), 0).transpose(0, 1), None
