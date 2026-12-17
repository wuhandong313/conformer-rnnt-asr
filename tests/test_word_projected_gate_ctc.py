"""Projected Gate7 and natural segment attention in the four-layer CTC recipe."""

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

from common import Batch
from conformer_rnnt.compression.coverage_gate import CoverageGate
from conformer_rnnt.compression.projected_gate import ProjectedGate7, pool_by_center
from conformer_rnnt.compression.segment_attention import SegmentAttention
from conformer_rnnt.compression.stages import normalize_compression_stages
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config


RECIPE = Path("configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_s42_e50.yaml")


class WordProjectedGateTests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load(RECIPE.read_text())
        self.cfg["paths"]["global_stats_path"] = "assets/statistics/global_stats.json"

    def test_pooling_includes_noncenters_and_excludes_padding(self):
        frames = torch.tensor([[[0.], [2.], [4.], [6.], [8.], [1000.]]], requires_grad=True)
        selected = torch.tensor([[False, True, False, True, False, False]])
        valid = torch.tensor([[True, True, True, True, True, False]])
        out = pool_by_center(frames, torch.zeros_like(selected, dtype=torch.float), valid, selected, 2)
        torch.testing.assert_close(out.flatten(), torch.tensor([2., 7.]))
        out.sum().backward()
        self.assertTrue((frames.grad[0, :5] > 0).all())
        self.assertEqual(frames.grad[0, 5].item(), 0)

    def test_budget_matches_legacy_candidates_even_with_padding(self):
        torch.manual_seed(11)
        x = torch.randn(3, 101, 8)
        lengths = torch.tensor([101, 67, 1])
        gate = ProjectedGate7(8, 64, 16, 0.75).eval()
        gate.record_indices = True
        ref = CoverageGate(8, 0.75).eval()
        output, lengths_out = gate(x, lengths)
        _, expected = ref(x, lengths)
        torch.testing.assert_close(lengths_out, expected)
        self.assertEqual(gate.last_candidate_lengths, ref.last_candidate_lengths)
        for candidates, chosen in zip(gate.last_indices["centres"], gate.last_indices["retained"]):
            self.assertTrue(set(chosen).issubset(candidates))
        self.assertLess(lengths_out[0].item(), 75)
        x[1, 67:] = -200
        x[2, 1:] = 200
        torch.testing.assert_close(gate(x, lengths)[0], output)

    def test_only_projected_extrema_are_accepted(self):
        stage = self.cfg["model"]["compression"]["stages"][0]
        for change in ({"placement": "before_projection"}, {"detector": {"type": "all_frames"}},
                       {"window_size": 5}, {"after_layer": 1},
                       {"mixer": dict(stage["mixer"], keep_fraction=0.75)}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                normalize_compression_stages([dict(stage, **change)], 4)

    @unittest.skipUnless(importlib.util.find_spec("sentencepiece"), "Requires word BPE")
    def test_ctc_score_and_pool_heads_train_before_four_attention_layers(self):
        torch.manual_seed(11)
        module = LibriSpeechRNNTModule.from_config(self.cfg)
        model = conformer_rnnt_model_from_config(self.cfg)
        model.load_state_dict(module.model.state_dict(), strict=True)
        self.assertEqual((module.blank_idx, model.decoder.out_features), (4000, 4001))
        enc = module.model.transcriber
        self.assertTrue(module.has_gate)
        self.assertEqual(enc.block_sizes, [4])
        self.assertEqual(enc.time_reduction_stride, 1)
        self.assertEqual(enc.compression.definitions[0]["input_domain"], "projected_mel")
        gate, = enc.compression.stages
        self.assertEqual((gate.shared[0].in_features, gate.shared[0].out_features), (7 * 256, 64))
        self.assertEqual(gate.candidate_fraction, 0.75)
        x = torch.randn(2, 160, 80)
        lengths = torch.tensor([160, 117], dtype=torch.int32)
        batch = Batch(x, lengths, torch.tensor([[3, 3], [5, 4000]]), torch.tensor([2, 1]))
        seen = []
        hook = gate.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0].detach()))
        with patch.object(module, "log"):
            loss = module.training_step(batch, 0)
        hook.remove()
        torch.testing.assert_close(seen[0][0], enc.input_linear(x)[0])
        self.assertEqual(enc.compression.last_lengths["output"], gate.last_lengths["output"])
        for layer in enc.conformer_blocks[0].conformer_layers:
            self.assertIsInstance(layer.self_attn, SegmentAttention)
            self.assertIsNone(layer.self_attn.reference)
            self.assertTrue((layer.self_attn.last_segment_counts > 0).all())
        loss.backward()
        for head in (gate.score_head, gate.weight_head):
            grad = head[-1].weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0)
        self.cfg["model"]["time_reduction_stride"] = 4
        with self.assertRaisesRegex(ValueError, "stride=1"):
            conformer_rnnt_model_from_config(self.cfg)
