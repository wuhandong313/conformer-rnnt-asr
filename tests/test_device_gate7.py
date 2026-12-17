"""Device-only Gate7 planning, padded extrema attention and encoder parity."""

from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

from conformer_rnnt.compression.batched_cosine import extrema_capacity, frame_mask_from_cosine_distances
from conformer_rnnt.compression.coverage_gate import coverage_anchors, coverage_plan, device_anchors, device_plan
from conformer_rnnt.compression.projected_gate import ProjectedGate7
from conformer_rnnt.compression.segment_attention import SegmentAttention
from conformer_rnnt.model import conformer_rnnt_model_from_config


class TestDeviceGate7(unittest.TestCase):
    def test_exact_anchor_chain(self):
        for n in range(1, 12):
            mask = torch.tensor(list(product([False, True], repeat=n)))
            lengths = torch.full((mask.size(0),), n)
            actual = device_anchors(mask, lengths)
            expected = torch.zeros_like(mask)
            for i, row in enumerate(mask):
                c = row.nonzero().flatten().tolist()
                expected[i, [c[k] for k in coverage_anchors(c, n)]] = True
            self.assertTrue(torch.equal(actual, expected), n)

    def test_extrema_capacity_plateaus_short_and_ragged_rows(self):
        torch.manual_seed(51)
        for time in (1, 2, 3, 4, 5, 6, 7, 8, 9, 77, 349, 3257):
            if time <= 9:
                d = torch.tensor(list(product(range(3), repeat=time - 1)), dtype=torch.float)
                lengths = torch.full((len(d),), time, dtype=torch.int32)
            else:
                d = torch.randint(0, 7, (19, time - 1)).float()
                lengths = torch.linspace(0, time, 19).int()
                d[3] = torch.nan
                d[7] = 1
            mask = frame_mask_from_cosine_distances(d, lengths)
            self.assertTrue((mask.sum(1) <= extrema_capacity(time)).all())
            mask[:, 0] = lengths > 0
            self.assertTrue((mask.sum(1) <= 1 + extrema_capacity(max(0, time - 2))).all())
            for fraction in (0.03, 0.75, 1.0):
                centers, valid, required, counts = device_plan(d, lengths, fraction)
                c, a, y = coverage_plan(d, lengths, lengths.tolist(), fraction)
                self.assertEqual(counts.tolist(), y)
                self.assertEqual(centers[valid].tolist(), [v for row in c for v in row])
                self.assertEqual(centers[required].tolist(), [row[k] for row, idx in zip(c, a) for k in idx])
                self.assertFalse((required & ~valid).any())

    def test_no_scalar_readback_inside_device_gate_and_attention(self):
        gate = ProjectedGate7(16, 8, 4, .75)
        attn = SegmentAttention(torch.nn.MultiheadAttention(16, 4), static_capacity=True)
        x = torch.randn(6, 99, 16, requires_grad=True)
        n = torch.tensor([99, 80, 39, 6, 1, 0], dtype=torch.int32)
        with patch.object(torch.Tensor, "item", side_effect=AssertionError), \
                patch.object(torch.Tensor, "__int__", side_effect=AssertionError), \
                patch.object(torch.Tensor, "tolist", side_effect=AssertionError), \
                patch.object(torch.Tensor, "cpu", side_effect=AssertionError), \
                patch.object(torch.Tensor, "nonzero", side_effect=AssertionError):
            out, sizes = gate(x, n, device_padded=True)
            pad = torch.arange(out.shape[1])[None, :] >= sizes[:, None]
            q = out.transpose(0, 1)
            y, _ = attn(q, q, q, key_padding_mask=pad)
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(y.transpose(0, 1)[pad].count_nonzero(), 0)
        (y.square().sum() + gate.policy_log_prob.sum()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for head in (gate.score_head, gate.weight_head):
            self.assertGreater(head[0].weight.grad.norm().item(), 0)

    def test_same_selected_centers_pooled_values_and_gradients(self):
        torch.manual_seed(45)
        gate = ProjectedGate7(8, 8, 4, .75).eval()
        gate.record_indices = True
        x = torch.randn(6, 126, 8, requires_grad=True)
        n = torch.tensor([126, 100, 34, 2, 1, 0], dtype=torch.int32)
        empty, empty_sizes = gate(x[:, :0], torch.zeros_like(n), device_padded=True)
        self.assertEqual(empty.shape, (6, 0, 8))
        self.assertEqual(empty_sizes.count_nonzero(), 0)
        y, lengths = gate(x, n)
        ids = gate.last_indices
        z, actual = gate(x, n, device_padded=True)
        self.assertEqual(ids, gate.last_indices)
        torch.testing.assert_close(lengths, actual)
        torch.testing.assert_close(y, z[:, :y.size(1)])
        self.assertEqual(z[:, y.size(1):].count_nonzero(), 0)
        inputs = (x, gate.shared[0].weight, gate.weight_head[0].weight)
        for a, b in zip(torch.autograd.grad(y.sum(), inputs), torch.autograd.grad(z.sum(), inputs)):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)

    def test_four_layer_batched_matches_dense_width_with_strict_checkpoint(self):
        cfg = yaml.safe_load(Path("configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_bf16_f192k_ssd_batched_s42_earlystop.yaml").read_text())
        torch.manual_seed(28)
        new = conformer_rnnt_model_from_config(cfg).eval()
        cfg["model"]["compression"]["execution_backend"] = "reference"
        old = conformer_rnnt_model_from_config(cfg).eval()
        new.load_state_dict(old.state_dict(), strict=True)
        x = torch.randn(3, 167, 80, requires_grad=True)
        n = torch.tensor([167, 120, 77], dtype=torch.int32)
        expected, lengths = old(x, n)
        actual, sizes = new(x, n)
        torch.testing.assert_close(lengths, sizes)
        torch.testing.assert_close(expected, actual, rtol=3e-5, atol=5e-6)
        for a, b in zip(old.transcriber.conformer_blocks[0].conformer_layers,
                        new.transcriber.conformer_blocks[0].conformer_layers):
            self.assertTrue(b.self_attn.static_capacity)
            torch.testing.assert_close(a.self_attn.last_segment_counts, b.self_attn.last_segment_counts)
        for tensor in [expected, actual]:
            grad, = torch.autograd.grad(tensor.square().mean(), x)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(grad[2, 77:].count_nonzero(), 0)
