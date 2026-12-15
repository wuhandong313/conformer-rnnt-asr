"""Check single and cascaded gates, including candidate and output MAC counts."""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from common import Batch
from conformer_rnnt.compression.coverage_gate import (
    CoverageGate, choose_centers, coverage_anchors, gate_objective,
)
from conformer_rnnt.compression.stages import normalize_compression_stages
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
from measure_phone69_460h_compute import observe
from theoretical_phone69_macs import calibrate, encoder_macs, observed_trace, projected_trace


def union(centers, radius, length):
    return {i for c in centers for i in range(max(0, c - radius), min(length, c + radius + 1))}


RECIPE = ROOT / "configs/server_phone69_460h_placement_layer1_gate7_coverage75_stride1_s42_e50.yaml"
MEL_L5 = ROOT / "configs/server_phone69_460h_placement_mel_layer5_gate7_coverage75_stride1_s42_e50.yaml"


class CoverageGateTests(unittest.TestCase):
    def test_anchor_coverage_and_minimality(self):
        for n in range(1, 9):
            for k in range(n + 1):
                for c in combinations(range(n), k):
                    anchors = [c[i] for i in coverage_anchors(list(c), n)]
                    goal = union(c, 2, n)
                    self.assertTrue(goal <= union(anchors, 3, n))
                    if anchors:
                        self.assertFalse(any(goal <= union(p, 3, n)
                                             for p in combinations(c, len(anchors) - 1)))
        self.assertEqual(coverage_anchors([0, 12, 30], 31), [0, 1, 2])

    def test_lengths_masks_and_repeated_inference(self):
        torch.manual_seed(42)
        gate = CoverageGate(8, .75).eval()
        gate.record_indices = True
        x = torch.randn(6, 81, 8)
        lengths = torch.tensor([81, 48, 4, 2, 1, 0], dtype=torch.int32)
        y, k = gate(x, lengths)
        self.assertEqual(y.size(), (6, int(k.max()), 8))
        self.assertEqual(k.dtype, lengths.dtype)
        centers = gate.last_indices['centres']
        for b, n in enumerate(lengths.tolist()):
            chosen = gate.last_indices['retained'][b]
            self.assertEqual(chosen, sorted(set(chosen)))
            self.assertTrue(set(chosen).issubset(centers[b]))
            self.assertTrue(union(centers[b], 2, n) <= union(chosen, 3, n))
            self.assertEqual(len(chosen), max(int(len(centers[b]) * .75 + .5), gate.last_anchor_lengths[b]))
            self.assertEqual(k[b], len(chosen))
            self.assertEqual(y[b, len(chosen):].count_nonzero(), 0)
            x[b, n:] = 1e5
        torch.testing.assert_close(y[4, 0], x[4, 0])
        torch.testing.assert_close(gate(x, lengths)[0], y)
        self.assertIsNone(gate.policy_log_prob)
        self.assertEqual(gate(x[:, :0], torch.zeros_like(lengths))[0].shape, (6, 0, 8))
        gate.train()
        single = torch.randn(1, 1, 8, requires_grad=True)
        gate(single, torch.tensor([1]))[0].sum().backward()
        torch.testing.assert_close(single.grad, torch.ones_like(single))
        x.requires_grad_()
        training_y, training_k = gate(x, lengths)
        self.assertTrue(torch.equal(k, training_k))
        (training_y.sum() + gate.policy_log_prob.sum()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(gate.mixer[-1].weight.grad).all())
        self.assertEqual(x.grad[1, 48:].count_nonzero(), 0)

    def test_scores_and_policy_gradient(self):
        torch.manual_seed(7)
        scores = torch.zeros(2, 5, requires_grad=True)
        optional = torch.tensor([[True, False, True, True, True], [False] * 5])
        draws = torch.tensor([2, 0])
        selected, lp = choose_centers(scores, optional, draws, True)
        self.assertFalse((selected & ~optional).any())
        self.assertEqual(selected.sum(1).tolist(), [2, 0])
        torch.testing.assert_close(lp.exp(), torch.tensor([1. / 12, 1.]))
        nll = torch.tensor([12., 9.], requires_grad=True)
        total = gate_objective(nll, torch.tensor([2, 3]), lp)
        self.assertEqual(total.item(), 21.)
        total.backward()
        torch.testing.assert_close(nll.grad, torch.ones_like(nll))
        self.assertTrue(scores.grad[0].abs().sum() > 0)
        self.assertEqual(scores.grad[~optional].count_nonzero(), 0)
        selected, _ = choose_centers(torch.arange(5.).repeat(2, 1), optional, draws, False)
        self.assertEqual(selected[0].tolist(), [False, False, False, True, True])

    def test_recipe_loss_checkpoint_and_mac_accounting(self):
        torch.manual_seed(42)
        cfg = yaml.safe_load(RECIPE.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'stats.json'
            p.write_text(json.dumps(dict(mean=[0.] * 80, invstddev=[1.] * 80)))
            cfg['paths'].update(global_stats_path=str(p), dataset_path=tmp, exp_dir=tmp)
            module = LibriSpeechRNNTModule.from_config(cfg)
        self.assertEqual(module.offline_native_definition['layers'], [1, 9])
        self.assertEqual(sum(p.numel() for p in module.parameters()), 4244782)
        schedule = module.model.transcriber.compression
        stage = schedule.stages[0]
        x = torch.randn(2, 100, 80)
        batch = Batch(x, torch.tensor([100, 78], dtype=torch.int32),
                      torch.tensor([[3, 2, 1], [2, 1, 69]], dtype=torch.int32),
                      torch.tensor([3, 2], dtype=torch.int32))
        with patch.object(module, 'log'):
            module._step(batch, 0, 'train').backward()
        grad = stage.mixer[-1].weight.grad
        self.assertTrue(grad[-1].norm() > 0 and grad[:-1].norm() > 0)
        ck = {}
        module.on_save_checkpoint(ck)
        module.on_load_checkpoint(ck)
        self.assertEqual(ck['offline_native_definition']['compression_stages'][0]['mixer']['candidate_fraction'], .75)
        counts, lengths = Counter(), []
        module.eval()
        observe(module, counts, lengths)
        with torch.no_grad():
            _, k = module.model.transcriber(x[:1], batch.feature_lengths[:1])
        c = stage.last_candidate_lengths[0]
        self.assertGreater(c, int(k.item()))
        self.assertEqual(lengths, [100] + [int(k.item())] * 9)
        row = dict(layer_frames=lengths, output_steps=k.item(), candidate_counts={'1': c})
        trace = observed_trace(cfg['model'], 100, row)
        rates = calibrate(cfg['model'], [100], [row])
        self.assertEqual(trace, projected_trace(cfg['model'], 100, rates))
        for key, value in encoder_macs(cfg['model'], trace).items():
            self.assertEqual(value, counts[key], key)
        self.assertEqual(counts['fusion_mlp'], c * (902 * 32 + 32 * 8))
        self.assertEqual(counts['fusion_weighted_sum'], k.item() * 7 * 128)

    def test_mel_layer5_both_gates_learn_and_chain_lengths(self):
        torch.manual_seed(42)
        cfg = yaml.safe_load(MEL_L5.read_text())
        original = yaml.safe_load(RECIPE.read_text())['model']['compression']['stages'][0]
        self.assertEqual(cfg['model']['compression']['stages'],
                         [dict(original, after_layer=i) for i in (0, 5)])
        self.assertIsNone(cfg['paths']['from_checkpoint'])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'stats.json'
            p.write_text(json.dumps(dict(mean=[0.] * 80, invstddev=[1.] * 80)))
            cfg['paths'].update(global_stats_path=str(p), dataset_path=tmp, exp_dir=tmp)
            module = LibriSpeechRNNTModule.from_config(cfg)
        encoder = module.model.transcriber
        self.assertEqual(encoder.block_sizes, [5, 5])
        self.assertEqual(sum(p.numel() for p in module.parameters()), 4263190)
        batch = Batch(torch.randn(2, 240, 80), torch.tensor([240, 165], dtype=torch.int32),
                      torch.tensor([[3, 2, 1], [2, 1, 69]], dtype=torch.int32),
                      torch.tensor([3, 2], dtype=torch.int32))
        with patch.object(module, 'log'):
            module._step(batch, 0, 'train').backward()
        for gate in encoder.compression.stages:
            grad = gate.mixer[-1].weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad[-1].norm().item(), 0)
            self.assertGreater(grad[:-1].norm().item(), 0)
        counts, lengths = Counter(), []
        module.eval()
        observe(module, counts, lengths)
        with torch.no_grad():
            _, k = encoder(batch.features[:1], batch.feature_lengths[:1])
        mel, layer5 = encoder.compression.last_lengths['stages']
        self.assertEqual(mel['output'], layer5['input'])
        self.assertEqual(lengths, mel['output'] * 5 + layer5['output'] * 5)
        self.assertEqual(layer5['output'], k.tolist())
        row = dict(layer_frames=lengths, output_steps=k.item(),
                   candidate_counts={'0': mel['candidates'][0], '5': layer5['candidates'][0]})
        trace = observed_trace(cfg['model'], 240, row)
        self.assertEqual(trace, projected_trace(cfg['model'], 240, calibrate(cfg['model'], [240], [row])))
        for key, value in encoder_macs(cfg['model'], trace).items():
            self.assertEqual(counts[key], value, key)

    def test_invalid_options(self):
        stage = yaml.safe_load(RECIPE.read_text())['model']['compression']['stages'][0]
        for change in ({'window_size': 5}, {'weight_predictor_mode': 'five_frames'},
                       {'detector': {'type': 'cosine_diff_peaks_only'}},
                       {'mixer': {'type': 'coverage_gate', 'candidate_fraction': 1.5}}):
            with self.assertRaises(ValueError):
                normalize_compression_stages([{**stage, **change}], 10)
