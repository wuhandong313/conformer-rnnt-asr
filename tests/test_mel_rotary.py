"""Gate7 center coordinates and relative rotations for all Conformer layers."""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from common import Batch
from conformer_rnnt.compression.projected_gate import ProjectedGate7
from conformer_rnnt.compression.segment_attention import SegmentAttention
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config
from conformer_rnnt.position_encoding import MelRotaryPositions


RECIPE = Path(
    "configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_rope_mel_"
    "l4_d256_ctc_bf16_f192k_ssd_batched_s42_earlystop.yaml"
)


class MelRotaryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)

    def test_rotary_logits_depend_on_relative_original_times(self):
        centers = torch.tensor([[0, 3, 7, 11, 21]])
        cuts = torch.tensor([[0, 2, 5]])
        q, k = torch.randn(1, 2, 5, 4), torch.randn(1, 2, 2, 4)

        def logits(times):
            rotary = MelRotaryPositions(times, 4)
            query, key = rotary.rotate(q, k, cuts, cuts.diff(dim=1))
            return query @ key.transpose(-2, -1)

        # Direct relative-angle formula, including fractional segment centroids.
        delta = torch.tensor([1.5, 13.0]) - centers[:, :, None]
        angle = delta[:, None, :, :, None] * torch.tensor([1.0, 0.01])
        a, b = q[..., None, 0::2], q[..., None, 1::2]
        c, d = k[:, :, None, :, 0::2], k[:, :, None, :, 1::2]
        expected = ((a * c + b * d) * angle.cos() + (b * c - a * d) * angle.sin()).sum(-1)
        torch.testing.assert_close(logits(centers), expected)
        torch.testing.assert_close(logits(centers + 1200), expected, rtol=1e-5, atol=5e-6)
        self.assertFalse(torch.allclose(logits(torch.arange(5)[None]), expected))
        with self.assertRaisesRegex(ValueError, "even"):
            MelRotaryPositions(centers, 3)

    def test_retained_indices_and_ragged_attention_without_device_readback(self):
        gate = ProjectedGate7(16, 8, 4, .75).eval()
        attn = SegmentAttention(torch.nn.MultiheadAttention(16, 4), static_capacity=True).eval()
        x = torch.randn(5, 117, 16, requires_grad=True)
        n = torch.tensor([117, 72, 4, 1, 0], dtype=torch.int32)
        gate.record_indices = True
        expected, lengths = gate(x, n)
        ids = gate.last_indices["retained"]
        gate.record_indices = False
        with patch.object(torch.Tensor, "item", side_effect=AssertionError), \
                patch.object(torch.Tensor, "__int__", side_effect=AssertionError), \
                patch.object(torch.Tensor, "tolist", side_effect=AssertionError), \
                patch.object(torch.Tensor, "nonzero", side_effect=AssertionError):
            bank, sizes, centers = gate(x, n, device_padded=True, return_positions=True)
            pad = torch.arange(bank.size(1))[None, :] >= sizes[:, None]
            q = bank.transpose(0, 1)
            y, _ = attn(q, q, q, key_padding_mask=pad, rotary=MelRotaryPositions(centers, 4))
        torch.testing.assert_close(sizes, lengths)
        torch.testing.assert_close(bank[:, :expected.size(1)], expected)
        self.assertEqual(centers[~pad].tolist(), [i for row in ids for i in row])
        self.assertEqual(centers[pad].count_nonzero(), 0)
        self.assertEqual(y.transpose(0, 1)[pad].count_nonzero(), 0)
        y.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[1, 72:].count_nonzero(), 0)

    @unittest.skipUnless(importlib.util.find_spec("sentencepiece"), "Requires word BPE")
    def test_all_layers_ctc_gradients_backends_and_checkpoint(self):
        cfg = yaml.safe_load(RECIPE.read_text())
        cfg["paths"]["global_stats_path"] = "assets/statistics/global_stats.json"
        self.assertIsNone(cfg["paths"]["from_checkpoint"])
        module = LibriSpeechRNNTModule.from_config(cfg)
        enc = module.model.transcriber
        self.assertIsNone(enc.position_encoding)
        self.assertEqual(sum(p.numel() for p in module.model.parameters()), 7323683)
        x = torch.randn(3, 167, 80)
        n = torch.tensor([167, 122, 72], dtype=torch.int32)
        batch = Batch(x, n, torch.tensor([[5, 5], [3, 6], [2, 4000]]), torch.tensor([2, 2, 1]))
        original = MelRotaryPositions.rotate
        with patch.object(MelRotaryPositions, "rotate", autospec=True, side_effect=original) as rotate, \
                patch.object(module, "log"):
            loss = module.training_step(batch, 0)
        self.assertEqual(rotate.call_count, 4)
        for call, layer in zip(rotate.call_args_list, enc.conformer_blocks[0].conformer_layers):
            _, q, k, cuts, counts = call.args
            self.assertEqual(q.shape[-1], 32)
            self.assertEqual(k.size(2), counts.size(1))
            torch.testing.assert_close(cuts.diff(dim=1), counts)
            torch.testing.assert_close((counts > 0).sum(1), layer.self_attn.last_segment_counts)
        loss.backward()
        for part in [enc.compression.stages[0].score_head[-1], enc.compression.stages[0].weight_head[-1]]:
            self.assertTrue(torch.isfinite(part.weight.grad).all() and part.weight.grad.norm() > 0)
        for layer in enc.conformer_blocks[0].conformer_layers:
            grad = layer.self_attn.in_proj_weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

        cfg["model"]["compression"]["execution_backend"] = "reference"
        reference = conformer_rnnt_model_from_config(cfg).eval()
        reference.load_state_dict(module.model.state_dict(), strict=True)
        with torch.no_grad():
            expected, lengths = reference(x, n)
            actual, sizes = module.model.eval()(x, n)
        torch.testing.assert_close(lengths, sizes)
        torch.testing.assert_close(actual, expected, rtol=3e-5, atol=6e-6)
        # Identity rotations must recover the original torchaudio layer sequence.
        unpositioned = conformer_rnnt_model_from_config(dict(cfg["model"], position_encoding="none")).eval()
        unpositioned.load_state_dict(reference.state_dict(), strict=True)
        with torch.no_grad(), patch.object(MelRotaryPositions, "rotate", lambda self, q, k, cuts, counts: (q, k)):
            identity, _ = reference(x, n)
            plain, _ = unpositioned(x, n)
        torch.testing.assert_close(identity, plain)
        self.assertFalse(torch.allclose(actual, plain))
        ckpt = {}
        module.on_save_checkpoint(ckpt)
        self.assertEqual(ckpt["offline_native_definition"]["position_encoding"], "rope_mel")
        module.on_load_checkpoint(ckpt)
        for kind in ("none", "sinusoidal"):
            cfg["model"]["position_encoding"] = kind
            other = LibriSpeechRNNTModule.from_config(cfg)
            with self.assertRaisesRegex(ValueError, "offline"):
                other.on_load_checkpoint(ckpt)

    def test_incompatible_encoder_rejected(self):
        cfg = yaml.safe_load(RECIPE.read_text())["model"]
        cfg.pop("segment_attention")
        with self.assertRaisesRegex(ValueError, "segment_attention"):
            conformer_rnnt_model_from_config(cfg)
