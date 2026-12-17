"""Training-only attention-decoder and CTC objectives for the A-ToMe recipe."""

import torch
from torch import nn
from torch.nn import functional as F

from conformer_rnnt.compression.atome import padding
from conformer_rnnt.position_encoding import add_positions


class AuxiliaryPhoneDecoders(nn.Module):
    def __init__(self, width, heads, ffn, dropout, layers, vocabulary):
        super().__init__()
        self.blank = vocabulary - 1
        self.ctc = nn.Linear(width, vocabulary)
        self.embedding = nn.Embedding(vocabulary, width)
        layer = nn.TransformerDecoderLayer(width, heads, ffn, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(width))
        self.classifier = nn.Linear(width, vocabulary)

    def forward(self, encoded, lengths, targets, target_lengths):
        """Return per-utterance sums so all three likelihoods share a reduction."""
        ctc_loss = F.ctc_loss(self.ctc(encoded).float().log_softmax(-1).transpose(0, 1),
                              targets, lengths, target_lengths, blank=self.blank,
                              reduction="none", zero_infinity=True)
        # A separate AED softmax reuses the otherwise unused blank ID as SOS/EOS.
        tokens = F.pad(targets, (1, 0), value=self.blank).long()
        gold = F.pad(targets, (0, 1), value=self.blank).long()
        gold.scatter_(1, target_lengths.long()[:, None], self.blank)
        pad = padding(target_lengths + 1, tokens.size(1))
        causal = torch.ones((tokens.size(1), tokens.size(1)), dtype=torch.bool, device=tokens.device).triu(1)
        decoded = self.decoder(add_positions(self.embedding(tokens)), encoded, tgt_mask=causal,
                               tgt_key_padding_mask=pad, memory_key_padding_mask=padding(lengths, encoded.size(1)))
        logits = self.classifier(decoded).float().transpose(1, 2)
        aed_loss = F.cross_entropy(logits, gold.masked_fill(pad, -100), reduction="none").sum(1)
        return aed_loss, ctc_loss
