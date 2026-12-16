"""Regression coverage for all-frame Gate7 before and after Conformer layer one."""

from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from common import Batch
from conformer_rnnt.compression.coverage_gate import CoverageGate, coverage_anchors
from conformer_rnnt.compression.projected_gate import ProjectedGate7, pool_by_center
from conformer_rnnt.compression.stages import normalize_compression_stages
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
from measure_phone69_460h_compute import observe
from theoretical_phone69_macs import calibrate, encoder_macs, observed_trace, projected_trace

RECIPE = ROOT / "configs/server_phone69_460h_projected_gate7_h64_keep25_s42_e50.yaml"
L1_RECIPE = ROOT / "configs/server_phone69_460h_l1_dual_gate7_h64_keep25_s42_e50.yaml"
CANDIDATE_RECIPE = ROOT / "configs/server_phone69_460h_projected_gate7_h64_candidate75_s42_converge.yaml"


class ProjectedGateTests(unittest.TestCase):
    def test_dual_head_uses_the_legacy_candidate_budget_and_all_frame_pooling(self):
        torch.manual_seed(42)
        gate = ProjectedGate7(8, 64, 16, candidate_fraction=.75).eval()
        legacy = CoverageGate(8, .75).eval()
        gate.record_indices = legacy.record_indices = True
        lengths = torch.tensor([101, 52, 30, 2, 1, 0], dtype=torch.int32)
        x = torch.randn(6, 101, 8)
        x[2].fill_(1.)  # A flat distance curve falls back to frame zero.
        valid = torch.arange(101)[None, :] < lengths[:, None]
        x[~valid] = 1e5
        _, expected = legacy(x, lengths)
        y, k = gate(x, lengths)
        self.assertEqual(gate.last_indices["centres"], legacy.last_indices["centres"])
        self.assertEqual(gate.last_anchor_lengths, legacy.last_anchor_lengths)
        self.assertEqual(k.tolist(), expected.tolist())
        self.assertEqual(k[2:].tolist(), [1, 1, 1, 0])
        self.assertLess(k[0], int(101 * .75))
        for b, n in enumerate(lengths.tolist()):
            c = gate.last_indices["centres"][b]
            chosen = gate.last_indices["retained"][b]
            required = {c[i] for i in coverage_anchors(c, n)}
            self.assertTrue(required <= set(chosen) <= set(c))
            self.assertEqual(len(chosen), max(len(required), int(len(c) * .75 + .5)))
            self.assertEqual(y[b, k[b]:].count_nonzero(), 0)
            if not n:
                continue
            frames = x[b, :n]
            padded = torch.nn.functional.pad(frames, (0, 0, 3, 3))
            hidden = gate.shared(torch.stack([padded[i:i + 7].flatten() for i in range(n)]))
            scores = gate.score_head(hidden).flatten()
            optional = sorted(set(c) - required, key=lambda i: (-scores[i].item(), i))
            self.assertEqual(chosen, sorted(required.union(optional[:len(chosen) - len(required)])))
            logits = gate.weight_head(hidden).flatten()
            group = (torch.arange(n)[:, None] - torch.tensor(chosen)).abs().argmin(dim=1)
            for j in range(len(chosen)):
                local = group == j
                torch.testing.assert_close(y[b, j], logits[local].softmax(0) @ frames[local])
        self.assertEqual(gate(x[:, :0], lengths * 0)[0].shape, (6, 0, 8))
        gate.train()
        x.requires_grad_()
        result, sampled = gate(x, lengths)
        self.assertTrue(torch.equal(sampled, k))
        for c, retained, n in zip(gate.last_indices["centres"], gate.last_indices["retained"], lengths.tolist()):
            self.assertTrue({c[i] for i in coverage_anchors(c, n)} <= set(retained) <= set(c))
        (result.sum() + gate.policy_log_prob.sum()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[~valid].count_nonzero(), 0)
        for head in (gate.score_head, gate.weight_head):
            self.assertGreater(head[-1].weight.grad.norm().item(), 0.)

    def test_candidate_gate_recipe_and_accounting(self):
        cfg = yaml.safe_load(CANDIDATE_RECIPE.read_text())
        model = cfg["model"]
        stage = model["compression"]["stages"][0]
        self.assertEqual(stage["detector"], {"type": "cosine_diff"})
        self.assertEqual(stage["mixer"]["candidate_fraction"], .75)
        self.assertNotIn("keep_fraction", stage["mixer"])
        self.assertNotIn("segment_attention", model)
        for change in ({"detector": {"type": "all_frames"}},
                       {"mixer": dict(stage["mixer"], keep_fraction=.75)},
                       {"mixer": dict(stage["mixer"], candidate_fraction=0)}):
            with self.assertRaises(ValueError):
                normalize_compression_stages([{**stage, **change}], 10)
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmp:
            stats = Path(tmp) / "stats.json"
            stats.write_text(json.dumps(dict(mean=[0.] * 80, invstddev=[1.] * 80)))
            cfg["paths"].update(global_stats_path=str(stats), exp_dir=tmp, dataset_path=tmp)
            module = LibriSpeechRNNTModule.from_config(cfg).eval()
        encoder = module.model.transcriber
        self.assertTrue(encoder.compression.after_projection)
        self.assertEqual(encoder.block_sizes, [10])
        gate = encoder.compression.stages[0]
        self.assertEqual(sum(p.numel() for p in gate.parameters()), 59522)
        self.assertIsNone(gate.keep_fraction)
        self.assertEqual(gate.candidate_fraction, .75)
        counts, lengths = Counter(), []
        observe(module, counts, lengths)
        with torch.no_grad():
            _, k = encoder(torch.randn(1, 101, 80), torch.tensor([101], dtype=torch.int32))
        c = gate.last_candidate_lengths[0]
        self.assertEqual(lengths, [k.item()] * 10)
        self.assertEqual(counts["fusion_mlp"], 101 * 896 * 64 + (101 + c) * (64 * 16 + 16))
        self.assertEqual(counts["detector_dots"], 100 * 128)
        row = dict(layer_frames=lengths, output_steps=k.item(), candidate_counts={"0": c})
        trace = observed_trace(model, 101, row)
        for key, value in encoder_macs(model, trace).items():
            self.assertEqual(counts[key], value, key)
        rates = calibrate(model, [101], [row])
        projected = projected_trace(model, 3001, rates)
        self.assertEqual(projected["output_frames"], int(3001 * k.item() / 101 + .5))
        self.assertEqual(projected["stages"][0]["candidates"], int(3001 * c / 101 + .5))

    def test_adaptive_midpoints_and_local_softmax(self):
        # Ties go left. Isolating two adjacent centers leaves a one-frame group.
        x = torch.arange(20.).view(2, 10, 1).requires_grad_()
        logits = torch.linspace(-4, 4, 20).view(2, 10).requires_grad_()
        valid = torch.arange(10)[None, :] < torch.tensor([[10], [5]])
        chosen = torch.zeros_like(valid)
        chosen[0, [1, 5, 6, 7]] = True
        chosen[1, [2]] = True
        y = pool_by_center(x, logits, valid, chosen, 4)
        for b, cuts in enumerate(((0, 4, 6, 7, 10), (0, 5))):
            for i, (left, right) in enumerate(zip(cuts, cuts[1:])):
                w = logits[b, left:right].softmax(0)
                torch.testing.assert_close(y[b, i, 0], w @ x[b, left:right, 0])
        self.assertEqual(y[1, 1:].count_nonzero(), 0)
        y.sum().backward()
        self.assertTrue((x.grad[valid] > 0).all())
        self.assertEqual(x.grad[~valid].count_nonzero(), 0)
        self.assertEqual(logits.grad[~valid].count_nonzero(), 0)

    def test_all_frame_topk_lengths_padding_and_training(self):
        torch.manual_seed(42)
        gate = ProjectedGate7(8, 64, 16, .25).eval()
        gate.record_indices = True
        lengths = torch.tensor([31, 26, 6, 3, 1, 0], dtype=torch.int32)
        x = torch.randn(6, 31, 8)
        valid = torch.arange(31)[None, :] < lengths[:, None]
        x[~valid] = 1e4
        y, k = gate(x, lengths)
        self.assertEqual(k.tolist(), [8, 7, 2, 1, 1, 0])
        self.assertEqual(y.shape, (6, 8, 8))
        self.assertEqual(gate.last_candidate_lengths, lengths.tolist())
        self.assertEqual(gate.last_anchor_lengths, [0] * 6)
        self.assertIsNone(gate.policy_log_prob)
        indices = gate.last_indices
        for b, n in enumerate(lengths.tolist()):
            self.assertEqual(y[b, k[b]:].count_nonzero(), 0)
            if n:
                padded = torch.nn.functional.pad(x[b, :n], (0, 0, 3, 3))
                windows = torch.stack([padded[i:i + 7].flatten() for i in range(n)])
                scores = gate.score_head(gate.shared(windows)).flatten()
                expected = scores.argsort(descending=True, stable=True)[:k[b]].sort().values
                self.assertEqual(indices["retained"][b], expected.tolist())
                single, _ = gate(x[b:b + 1, :n], lengths[b:b + 1])
                torch.testing.assert_close(y[b, :k[b]], single[0])
        self.assertEqual(gate(x[:, :0], lengths * 0)[0].shape, (6, 0, 8))
        gate.train()
        x.requires_grad_()
        train_y, train_k = gate(x, lengths)
        self.assertTrue(torch.equal(k, train_k))
        self.assertTrue(torch.isfinite(gate.policy_log_prob).all())
        (train_y.sum() + gate.policy_log_prob.sum()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[~valid].count_nonzero(), 0)

    def test_projection_before_gate_rnnt_gradients_and_accounting(self):
        self._check_gate(RECIPE, 0, "projected_mel", [10])

    def test_l1_before_gate_rnnt_gradients_and_accounting(self):
        self._check_gate(L1_RECIPE, 1, "encoder", [1, 9])

    def test_l1_recipe_only_moves_the_gate(self):
        baseline = yaml.safe_load(RECIPE.read_text())
        experiment = yaml.safe_load(L1_RECIPE.read_text())
        self.assertNotEqual(baseline["paths"].pop("exp_dir"), experiment["paths"].pop("exp_dir"))
        stage = baseline["model"]["compression"]["stages"][0]
        self.assertEqual(stage.pop("placement"), "after_projection")
        stage["after_layer"] = 1
        self.assertEqual(baseline, experiment)
        with self.assertRaises(ValueError):
            normalize_compression_stages([{**stage, "after_layer": 0}], 10)

    def _check_gate(self, recipe, site, domain, block_sizes):
        torch.manual_seed(42)
        cfg = yaml.safe_load(recipe.read_text())
        self.assertIsNone(cfg["paths"]["from_checkpoint"])
        self.assertNotIn("initial_weights", cfg["paths"])
        self.assertNotIn("segment_attention", cfg["model"])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "stats.json"
            p.write_text(json.dumps(dict(mean=[0.] * 80, invstddev=[1.] * 80)))
            cfg["paths"].update(global_stats_path=str(p), exp_dir=tmp, dataset_path=tmp)
            module = LibriSpeechRNNTModule.from_config(cfg)
        encoder = module.model.transcriber
        gate = encoder.compression.stages[0]
        self.assertIsInstance(gate, ProjectedGate7)
        self.assertEqual(sum(p.numel() for p in gate.parameters()), 59522)
        self.assertTrue(module.has_gate)
        self.assertEqual(encoder.compression.after_projection, site == 0)
        self.assertEqual(encoder.block_sizes, block_sizes)
        standalone = conformer_rnnt_model_from_config(cfg)
        standalone.load_state_dict(module.model.state_dict(), strict=True)
        self.assertEqual(encoder.placement_definition, standalone.transcriber.placement_definition)
        batch = Batch(torch.randn(2, 101, 80), torch.tensor([101, 79], dtype=torch.int32),
                      torch.tensor([[3, 2, 1], [2, 1, 69]], dtype=torch.int32),
                      torch.tensor([3, 2], dtype=torch.int32))
        with patch.object(module, "log"):
            module._step(batch, 0, "train").backward()
        observed = encoder.compression.last_lengths
        self.assertEqual(observed["encoder_input"], [101, 79] if site else [25, 20])
        self.assertEqual(observed["stages"][0]["after_layer"], site)
        self.assertEqual(observed["stages"][0]["candidates"], [101, 79])
        self.assertEqual(observed["output"], [25, 20])
        for layer in (encoder.input_linear, gate.shared[0], gate.weight_head[-1], gate.score_head[-1]):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.norm().item(), 0.)
        ckpt = {}
        module.on_save_checkpoint(ckpt)
        module.on_load_checkpoint(ckpt)
        stage = ckpt["offline_native_definition"]["compression_stages"][0]
        self.assertEqual((stage["input_domain"], stage["feature_dim"]), (domain, 128))
        counts, lengths = Counter(), []
        module.eval()
        observe(module, counts, lengths)
        with torch.no_grad():
            _, k = encoder(batch.features[:1], batch.feature_lengths[:1])
        self.assertEqual(lengths, [101] * site + [25] * (10 - site))
        self.assertEqual(k.tolist(), [25])
        model = cfg["model"]
        row = dict(layer_frames=lengths, output_steps=25, candidate_counts={str(site): 101})
        trace = observed_trace(model, 101, row)
        self.assertEqual(trace["projected_frames"], 101)
        self.assertEqual(counts["fusion_mlp"], 101 * 59424)
        self.assertEqual(counts["fusion_weighted_sum"], 101 * 128)
        self.assertEqual(counts["detector_dots"], 0)
        for key, value in encoder_macs(model, trace).items():
            self.assertEqual(counts[key], value, key)
        rates = calibrate(model, [101], [row])
        self.assertEqual(projected_trace(model, 3001, rates)["layer_frames"],
                         [3001] * site + [750] * (10 - site))

    def test_invalid_layout_and_options(self):
        cfg = yaml.safe_load(RECIPE.read_text())
        stage = cfg["model"]["compression"]["stages"][0]
        for change in ({"placement": "pre_projection"}, {"after_layer": 1},
                       {"window_size": 5}, {"detector": {"type": "cosine_diff"}},
                       {"mixer": dict(stage["mixer"], keep_fraction=0)},
                       {"mixer": dict(stage["mixer"], head_dim=False)}):
            with self.assertRaises(ValueError):
                normalize_compression_stages([{**stage, **change}], 10)
        cfg["model"]["time_reduction_stride"] = 4
        with self.assertRaisesRegex(ValueError, "stride"):
            conformer_rnnt_model_from_config(cfg)
