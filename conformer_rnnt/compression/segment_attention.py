"""Full-rate Conformer queries with keys and values averaged inside temporal spans."""

import torch
from torch import nn
from torch.nn import functional as F

from conformer_rnnt.compression.batched_cosine import extrema_capacity, frame_mask_from_cosine_distances
from conformer_rnnt.compression.detectors import adjacent_cosine_distances


def segment_options(options, depth):
    if not isinstance(options, dict):
        raise ValueError("segment_attention must be a mapping")
    if options == {"method": "extrema"}:
        return dict(method="extrema")
    if set(options) != {"method", "reference_counts"} or options["method"] != "fixed":
        raise ValueError("Use natural extrema, or fixed time intervals with reference_counts")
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


def segment_boundaries(x, lengths, reference=None, *, static_capacity=False):
    """Half-open spans, following the native peak+1 and valley frame convention.

    Real extrema at the same frame form one boundary. A nonempty flat or
    monotone sequence forms one span. Padded spans have length zero.
    """
    batch, time, _ = x.shape
    if reference is None:
        distances = adjacent_cosine_distances(x.detach())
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
    """Self-attention on [time,batch,dim], with unmodified dense-checkpoint parameters."""

    def __init__(self, original, reference=None, *, static_capacity=False):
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

    def heads(self, x):
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.num_heads, -1).transpose(1, 2)

    def forward(self, query, key, value, key_padding_mask=None, need_weights=False, *, rotary=None):
        if key is not query or value is not query or need_weights:
            raise ValueError("SegmentAttention expects self-attention without returned weights")
        x = query.transpose(0, 1)
        if x.size(1) == 0:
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
            x, lengths, self.reference, static_capacity=self.static_capacity,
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
