"""A-ToMe on the native Phone69 Conformer, immediately after self-attention."""

from itertools import chain

from torch import Tensor, nn
from torch.nn import functional as F
from torchaudio.models.conformer import ConformerLayer

from conformer_rnnt.compression.atome import AdjacentTokenMerge, padding
from conformer_rnnt.encoder import ConformerEncoder


def attention_with_keys(attention: nn.MultiheadAttention, x: Tensor, pad: Tensor):
    """Run the native module's packed self-attention and expose that same K."""
    time, batch, dim = x.shape
    query, key, value = F.linear(x, attention.in_proj_weight, attention.in_proj_bias).chunk(3, dim=-1)

    def heads(tensor):
        return tensor.reshape(time, batch, attention.num_heads, attention.head_dim).permute(1, 2, 0, 3)

    attended = F.scaled_dot_product_attention(
        heads(query), heads(key), heads(value), attn_mask=~pad[:, None, None, :],
        dropout_p=attention.dropout if attention.training else 0.0,
    )
    attended = attended.permute(2, 0, 1, 3).reshape(time, batch, dim)
    return attention.out_proj(attended), key.transpose(0, 1)


def forward_merge_layer(layer: ConformerLayer, merge: AdjacentTokenMerge,
                        x: Tensor, lengths: Tensor, pad: Tensor):
    # The Phone69 Conformer runs FFN1, MHSA, convolution and FFN2, in that order.
    x = x + 0.5 * layer.ffn1(x)
    attended, keys = attention_with_keys(layer.self_attn, layer.self_attn_layer_norm(x), pad)
    x = x + layer.self_attn_dropout(attended)
    x, lengths = merge(x.transpose(0, 1), keys, lengths, preserve_padding=True)
    x = layer._apply_convolution(x.transpose(0, 1))
    return layer.final_layer_norm(x + 0.5 * layer.ffn2(x)), lengths


class ConformerAToMeEncoder(ConformerEncoder):
    """Reuse the native modules and parameter names at all depths, including merge sites."""

    def __init__(self, *, merge_layers, selection, **backbone):
        super().__init__(**backbone)
        depth = len(self.conformer1.conformer_layers) + len(self.conformer2.conformer_layers)
        if (any(type(i) is not int or not 1 <= i <= depth for i in merge_layers)
                or list(merge_layers) != sorted(set(merge_layers))):
            raise ValueError("A-ToMe merge_layers must be unique, ascending, one-based Conformer layers")
        if bool(merge_layers) != bool(selection):
            raise ValueError("Specify a selection rule exactly when merge layers are enabled")
        self.merges = nn.ModuleDict({str(i): AdjacentTokenMerge(**selection) for i in merge_layers})

    def _forward_offline(self, input: Tensor, lengths: Tensor):
        if not self.merges:
            return super()._forward_offline(input, lengths)
        pad = padding(lengths, input.size(1))
        x, lengths = self.time_reduction(self.input_linear(input.masked_fill(pad.unsqueeze(-1), 0)), lengths)
        x = x.transpose(0, 1)
        layers = chain(self.conformer1.conformer_layers, self.conformer2.conformer_layers)
        for index, layer in enumerate(layers, 1):
            site = str(index)
            if site in self.merges:
                x, lengths = forward_merge_layer(layer, self.merges[site], x, lengths, pad)
                pad = padding(lengths, x.size(0))
            else:
                x = layer(x, pad)
        return self.output_norm(self.output_linear(x.transpose(0, 1))), lengths
