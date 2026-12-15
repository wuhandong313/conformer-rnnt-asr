"""Utterance-based Adjacent Token Merging (Li et al., Interspeech 2023)."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def padding(lengths, steps):
    return torch.arange(steps, device=lengths.device)[None, :] >= lengths[:, None]


class AdjacentTokenMerge(nn.Module):
    """Select disjoint adjacent edges from the keys used by the current MHSA."""

    def __init__(self, *, threshold=None, ratio=None, candidates="all_neighbors"):
        super().__init__()
        if (threshold is None) == (ratio is None):
            raise ValueError("Select exactly one of threshold and ratio")
        if threshold is not None and not -1 <= threshold <= 1:
            raise ValueError("Cosine threshold must lie in [-1, 1]")
        if ratio is not None and not 0 <= ratio <= 0.5:
            raise ValueError("Merge ratio must lie in [0, 0.5]")
        if candidates not in ("all_neighbors", "fixed_pairs"):
            raise ValueError("Unknown A-ToMe candidate convention")
        self.threshold, self.ratio, self.candidates = threshold, ratio, candidates

    def select(self, scores, lengths):
        edges = torch.arange(scores.shape[1], device=scores.device)
        eligible = (edges[None, :] + 1 < lengths[:, None]) & torch.isfinite(scores)
        if self.threshold is not None:
            eligible = eligible & (scores > self.threshold)
        if self.candidates == "fixed_pairs":
            accepted = eligible & (edges % 2 == 0)
        else:
            # Resolve overlapping edges by descending similarity, ties to the
            # left. Independent local maxima can be accepted simultaneously.
            accepted = torch.zeros_like(eligible)
            while eligible.any():
                active = scores.masked_fill(~eligible, -torch.inf)
                left = F.pad(active[:, :-1], (1, 0), value=-torch.inf)
                right = F.pad(active[:, 1:], (0, 1), value=-torch.inf)
                winners = eligible & (active > left) & (active >= right)
                accepted |= winners
                eligible = eligible & ~(winners | F.pad(winners[:, :-1], (1, 0))
                                        | F.pad(winners[:, 1:], (0, 1)))
        if self.ratio is None:
            return accepted
        quota = (lengths.double() * self.ratio).floor().long()
        # Above the published 10–20% settings, a greedy matching can be too
        # small. Even-indexed starts are always feasible up to floor(n/2).
        short = accepted.sum(dim=1) < quota
        even_pairs = (edges % 2 == 0) & (edges[None, :] + 1 < lengths[:, None])
        accepted = torch.where(short[:, None], even_pairs, accepted)
        order = scores.masked_fill(~accepted, -torch.inf).argsort(descending=True, stable=True)
        selected = torch.zeros_like(accepted)
        selected.scatter_(1, order, edges[None, :] < quota[:, None])
        return selected & accepted

    def forward(self, states: Tensor, keys: Tensor, lengths: Tensor, *, preserve_padding: bool = False):
        if states.size(1) == 1:
            return states, lengths
        with torch.no_grad():
            scores = F.cosine_similarity(keys[:, :-1].float(), keys[:, 1:].float(), dim=-1)
            merge = self.select(scores, lengths)
        # A selected left endpoint emits the arithmetic mean; its right
        # endpoint disappears. Compact the remaining rows in acoustic order.
        out_lengths = lengths - merge.sum(1).to(lengths.dtype)
        steps = int(out_lengths.max())
        keep = ~F.pad(merge, (1, 0))
        destination = keep.cumsum(1) - 1
        if preserve_padding:
            # The native Conformer convolves over its padded residuals. Carry that
            # tail along when the valid prefix shrinks, including for empty matches.
            keep = keep & (destination < steps)
        else:
            keep = keep & ~padding(lengths, states.size(1))
        batch, time = keep.nonzero(as_tuple=True)
        packed = states.new_zeros(states.size(0), steps, states.size(2))
        packed[batch, destination[batch, time]] = states[batch, time]
        batch, left = merge.nonzero(as_tuple=True)
        packed[batch, destination[batch, left]] = (states[batch, left] + states[batch, left + 1]) * 0.5
        return packed, out_lengths


class VGGSubsampling(nn.Module):
    """Four 3x3 convolutions and two 2x2 pools, with valid utterance tails."""

    def __init__(self, features, dim):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(a, b, 3, padding=1)
                                    for a, b in ((1, 64), (64, 64), (64, 128), (128, 128))])
        self.project = nn.Linear(128 * ((features + 3) // 4), dim)

    def forward(self, frames, lengths):
        if (frames.size(1) < 1 or lengths.shape != (frames.size(0),)
                or torch.any((lengths < 1) | (lengths > frames.size(1)))):
            raise ValueError("Expected one positive valid frame count per utterance")
        x = frames.unsqueeze(1)
        for i, conv in enumerate(self.convs):
            x = conv(x.masked_fill(padding(lengths, x.size(2))[:, None, :, None], 0.0)).relu()
            if i in (1, 3):
                x = x.masked_fill(padding(lengths, x.size(2))[:, None, :, None], 0.0)
                x = F.max_pool2d(x, 2, ceil_mode=True)
                lengths = (lengths + 1) // 2
        x = self.project(x.transpose(1, 2).flatten(2))
        return x.masked_fill(padding(lengths, x.size(1))[:, :, None], 0.0), lengths


def add_positions(states):
    dim = states.size(-1)
    pos = torch.arange(states.size(1), device=states.device, dtype=torch.float32)[:, None]
    channels = torch.arange(0, dim, 2, device=states.device, dtype=torch.float32)
    angles = pos * (-math.log(10000.0) * channels / dim).exp()
    embedding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :dim]
    return states + embedding.to(states.dtype)


class AttentionMergeLayer(nn.Module):
    def __init__(self, dim, heads, ffn, dropout, merge):
        super().__init__()
        if dim % heads:
            raise ValueError("Attention width must divide evenly into heads")
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.attn_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ffn, dim))
        self.dropout = nn.Dropout(dropout)
        self.merge = merge

    def forward(self, states, lengths):
        batch, time, dim = states.shape
        query, key, value = self.qkv(self.attn_norm(states)).chunk(3, dim=-1)
        def heads(t):
            return t.reshape(batch, time, self.heads, dim // self.heads).transpose(1, 2)
        valid = ~padding(lengths, time)
        attended = F.scaled_dot_product_attention(
            heads(query), heads(key), heads(value), attn_mask=valid[:, None, None, :],
            dropout_p=self.dropout.p if self.training else 0.0)
        states = states + self.dropout(self.out(attended.transpose(1, 2).reshape(batch, time, dim)))
        if self.merge is not None:
            states, lengths = self.merge(states, key, lengths)
        states = states + self.dropout(self.ffn(self.ffn_norm(states)))
        return states.masked_fill(padding(lengths, states.size(1))[:, :, None], 0.0), lengths


class AToMeEncoder(nn.Module):
    def __init__(self, *, input_dim, output_dim, width, num_layers, merge_layers,
                 num_heads, ffn_dim, dropout, selection):
        super().__init__()
        sites = set(merge_layers)
        if list(merge_layers) != sorted(sites) or any(type(i) is not int or not 1 <= i <= num_layers for i in sites):
            raise ValueError("A-ToMe merge_layers must be unique, ascending, one-based layer indices")
        if bool(sites) != bool(selection):
            raise ValueError("Specify a selection rule exactly when merge layers are enabled")
        self.frontend = VGGSubsampling(input_dim, width)
        self.layers = nn.ModuleList([
            AttentionMergeLayer(width, num_heads, ffn_dim, dropout,
                                AdjacentTokenMerge(**selection) if i in sites else None)
            for i in range(1, num_layers + 1)])
        self.final_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, output_dim)

    def forward(self, frames, lengths):
        states, lengths = self.frontend(frames, lengths)
        states = add_positions(states)
        for layer in self.layers:
            states, lengths = layer(states, lengths)
        states = self.output(self.final_norm(states))
        return states.masked_fill(padding(lengths, states.size(1))[:, :, None], 0.0), lengths

    def infer(self, frames, lengths, states=None):
        encoded, lengths = self(frames, lengths)
        return encoded, lengths, []
