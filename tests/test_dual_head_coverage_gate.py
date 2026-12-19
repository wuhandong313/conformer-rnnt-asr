"""L1 Gate7 with separate window-weight and retention-score heads."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn
import yaml

from common import Batch
from conformer_rnnt.compression.coverage_gate import CoverageGate, DualHeadCoverageMixer
from conformer_rnnt.compression.stages import normalize_compression_stages
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config
from scripts.evaluation.theoretical_phone69_macs import encoder_macs, observed_trace


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "configs/server_phone69_460h_l1_gate7_extrema_attention_scratch_s42_e50.yaml"
DUAL = ROOT / "configs/server_phone69_460h_l1_gate7_dual_head_extrema_attention_scratch_s42_e50.yaml"


class DualHeadCoverageTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.cfg = yaml.safe_load(DUAL.read_text())
        self.stage = self.cfg["model"]["compression"]["stages"][0]
        self.dims = self.stage["mixer"]["dual_head"]

    def test_recipe_and_legacy_checkpoint_identity(self):
        old = yaml.safe_load(ORIGINAL.read_text())
        expected = deepcopy(old)
        expected["paths"]["exp_dir"] = self.cfg["paths"]["exp_dir"]
        expected["model"]["compression"]["stages"][0]["mixer"]["dual_head"] = {
            "hidden_dim": 64, "weight_head_dim": 32, "score_head_dim": 16,
        }
        self.assertEqual(self.cfg, expected)
        self.assertNotEqual(self.cfg["paths"]["exp_dir"], old["paths"]["exp_dir"])
        self.assertIsNone(self.cfg["paths"]["from_checkpoint"])
        self.assertNotIn("initial_weights", self.cfg["paths"])
        for cfg in (self.cfg, old):
            cfg["paths"]["global_stats_path"] = str(ROOT / "assets/statistics/global_stats.json")
        original = LibriSpeechRNNTModule.from_config(old)
        revised = LibriSpeechRNNTModule.from_config(self.cfg)
        standalone = conformer_rnnt_model_from_config(self.cfg)
        standalone.load_state_dict(revised.model.state_dict(), strict=True)
        self.assertEqual(sum(p.numel() for p in revised.parameters()), 4_276_782)
        legacy, current = {}, {}
        original.on_save_checkpoint(legacy)
        revised.on_save_checkpoint(current)
        revised.on_load_checkpoint(current)
        original.on_load_checkpoint(legacy)
        with self.assertRaises(ValueError):
            revised.on_load_checkpoint(legacy)
        with self.assertRaises(ValueError):
            original.on_load_checkpoint(current)

    def test_logits_and_masked_fusion(self):
        gate = CoverageGate(128, .75, dual_head=self.dims).eval()
        m = gate.mixer
        self.assertIsInstance(m, DualHeadCoverageMixer)
        for branch in (m.shared, m.weight_head, m.score_head):
            self.assertIsInstance(branch[1], nn.SiLU)
        self.assertEqual(sum(p.numel() for p in m.parameters()), 61_160)
        features = torch.randn(2, 11, 902)
        y = m(features)
        self.assertEqual(y.shape, (2, 11, 8))
        h = torch.nn.functional.silu(m.shared[0](features))
        torch.testing.assert_close(y[..., :7], m.weight_head(h))
        torch.testing.assert_close(y[..., 7:], m.score_head(h))

        gate.record_indices = True
        x = torch.randn(5, 97, 128)
        lengths = torch.tensor([97, 37, 4, 1, 0], dtype=torch.int32)
        with torch.no_grad():
            m.weight_head[-1].weight.zero_()
            m.weight_head[-1].bias.zero_()
            pooled, out = gate(x, lengths)
            for i, n in enumerate(lengths.tolist()):
                kept = gate.last_indices["retained"][i]
                self.assertEqual(len(kept), int(out[i]))
                self.assertEqual(kept, sorted(set(kept)))
                for j, center in enumerate(kept):
                    window = x[i, max(0, center - 3):min(n, center + 4)]
                    torch.testing.assert_close(pooled[i, j], window.mean(0))
                self.assertEqual(pooled[i, len(kept):].count_nonzero(), 0)
                x[i, n:] = 1e5
            torch.testing.assert_close(gate(x, lengths), (pooled, out))

    def test_rnnt_gradients_and_per_candidate_macs(self):
        with patch.object(sys, "path", [str(ROOT / "scripts/evaluation"), *sys.path]):
            from measure_phone69_460h_compute import observe

        self.cfg["paths"]["global_stats_path"] = str(ROOT / "assets/statistics/global_stats.json")
        model = LibriSpeechRNNTModule.from_config(self.cfg)
        enc = model.model.transcriber
        gate, = enc.compression.stages
        batch = Batch(
            torch.randn(3, 147, 80), torch.tensor([147, 121, 93], dtype=torch.int32),
            torch.tensor([[1, 4, 3], [8, 8, 69], [5, 3, 69]], dtype=torch.int32),
            torch.tensor([3, 2, 2], dtype=torch.int32),
        )
        with patch.object(model, "log"):
            loss = model.training_step(batch, 0)
        self.assertTrue(loss.isfinite())
        loss.backward()
        for name, p in gate.mixer.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all(), name)
            self.assertGreater(p.grad.norm().item(), 0, name)

        model.eval()
        counts, lengths = Counter(), []
        observe(model, counts, lengths)
        with torch.no_grad():
            _, out = enc(batch.features[:1], batch.feature_lengths[:1])
        candidates = gate.last_candidate_lengths[0]
        memory = [int(layer.self_attn.last_segment_counts.item())
                  for block in enc.conformer_blocks for layer in block.conformer_layers]
        self.assertGreater(candidates, out.item())
        self.assertEqual(lengths, [147] + [out.item()] * 9)
        row = dict(layer_frames=lengths, output_steps=out.item(),
                   candidate_counts={"1": candidates}, attention_segments=memory)
        cfg = self.cfg["model"]
        expected = encoder_macs(cfg, observed_trace(cfg, 147, row))
        self.assertEqual(counts["fusion_mlp"], candidates * 61_040)
        self.assertEqual({k: counts[k] for k in expected}, expected)

    def test_invalid_dual_head_options(self):
        for bad in (None, {}, dict(self.dims, hidden_dim=0), dict(self.dims, score_head_dim=True),
                    dict(self.dims, weight_head_dim=2.5), dict(self.dims, extra=16)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "dual_head"):
                stage = deepcopy(self.stage)
                stage["mixer"]["dual_head"] = bad
                normalize_compression_stages([stage], 10)
