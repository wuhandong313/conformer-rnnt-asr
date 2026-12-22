"""L06 control changes only the positions offered to the learned Gate7 selector."""

from collections import Counter
from copy import deepcopy
import sys
import unittest
from unittest.mock import patch

import torch
import yaml

from common import Batch
from conformer_rnnt.compression.coverage_gate import coverage_plan, device_plan
from conformer_rnnt.compression.segment_attention import SegmentAttention
from conformer_rnnt.compression.stages import normalize_compression_stages
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config
from scripts.evaluation.theoretical_phone69_macs import encoder_macs, observed_trace
from scripts.server import phone69_depth_sweep as sweep


class UniformGate7Tests(unittest.TestCase):
    def test_length_only_midpoints_with_padding_protected_anchors_and_rounding(self):
        sizes = list(range(101)) + [129, 991, 3001]
        lengths = torch.tensor(sizes, dtype=torch.int32)
        d = torch.randn(len(sizes), max(sizes) - 1)
        with patch('conformer_rnnt.compression.coverage_gate.frame_mask_from_cosine_distances',
                   side_effect=AssertionError('uniform candidates must not read extrema')):
            candidates, anchors, outputs = coverage_plan(d, lengths, sizes, .75, uniform_rate=.4)
            packed, valid, protected, kept = device_plan(torch.zeros_like(d), lengths, .75, uniform_rate=.4)
        self.assertEqual(kept.tolist(), outputs)
        self.assertEqual(candidates[10], [1, 3, 6, 8])
        self.assertEqual((len(candidates[-1]), outputs[-1]), (1200, 900))
        for i, n in enumerate(sizes):
            k = max(1, (2 * n + 2) // 5) if n else 0
            grid = [(2 * j + 1) * n // (2 * k) for j in range(k)]
            self.assertEqual(candidates[i], grid)
            self.assertEqual(packed[i, valid[i]].tolist(), grid)
            mandatory = [grid[j] for j in anchors[i]]
            self.assertEqual(packed[i, protected[i]].tolist(), mandatory)
            self.assertEqual(outputs[i], max(len(mandatory), int(.75 * k + .5)))
            covered = {t for c in mandatory for t in range(max(0, c - 3), min(c + 4, n))}
            self.assertEqual(covered, set(range(n)))

    def test_original_recipe_and_seeded_weights_match_except_detector_and_directory(self):
        original = yaml.safe_load(sweep.GATE6.read_text())
        cfg = yaml.safe_load(sweep.UNIFORM6.read_text())
        expected = deepcopy(original)
        self.assertNotEqual(cfg['paths']['exp_dir'], original['paths']['exp_dir'])
        expected['paths']['exp_dir'] = cfg['paths']['exp_dir']
        expected['model']['compression']['stages'][0]['detector'] = dict(type='uniform', candidate_rate=.4)
        self.assertEqual(cfg, expected)
        torch.manual_seed(42)
        old = conformer_rnnt_model_from_config(original)
        torch.manual_seed(42)
        model = conformer_rnnt_model_from_config(cfg)
        torch.testing.assert_close(old.state_dict(), model.state_dict(), atol=0, rtol=0)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2738222)
        self.assertEqual(sum(isinstance(m, SegmentAttention) for m in model.modules()), 6)
        self.assertIsNone(old.transcriber.compression.stages[0].uniform_rate)
        self.assertEqual(model.transcriber.compression.stages[0].uniform_rate, .4)

    def test_both_heads_receive_gradients_and_original_checkpoint_is_distinct(self):
        with patch.object(sys, 'path', [str(sweep.ROOT / 'scripts/evaluation'), *sys.path]):
            from measure_phone69_460h_compute import observe

        torch.manual_seed(42)
        cfg = yaml.safe_load(sweep.UNIFORM6.read_text())
        cfg['paths']['global_stats_path'] = 'assets/statistics/global_stats.json'
        module = LibriSpeechRNNTModule.from_config(cfg)
        enc = module.model.transcriber
        gate = enc.compression.stages[0]
        batch = Batch(torch.randn(2, 100, 80), torch.tensor([100, 61], dtype=torch.int32),
                      torch.tensor([[1, 2, 3], [4, 5, 69]], dtype=torch.int32),
                      torch.tensor([3, 2], dtype=torch.int32))
        with patch.object(module, 'log'):
            module._step(batch, 0, 'train').backward()
        for head in (gate.mixer.weight_head, gate.mixer.score_head):
            grad = head[-1].weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
        self.assertEqual(gate.last_candidate_lengths, [40, 24])
        self.assertEqual(gate.last_lengths['output'], [30, 18])
        ck = {}
        module.on_save_checkpoint(ck)
        module.on_load_checkpoint(ck)
        original = yaml.safe_load(sweep.GATE6.read_text())
        original['paths']['global_stats_path'] = cfg['paths']['global_stats_path']
        with self.assertRaises(ValueError):
            LibriSpeechRNNTModule.from_config(original).on_load_checkpoint(ck)

        module.eval()
        counts, layers = Counter(), []
        observe(module, counts, layers)
        with torch.no_grad():
            _, k = enc(batch.features[:1], batch.feature_lengths[:1])
        memory = [int(layer.self_attn.last_segment_counts.item())
                  for block in enc.conformer_blocks for layer in block.conformer_layers]
        self.assertEqual(layers, [100] + [30] * 5)
        row = dict(layer_frames=layers, output_steps=int(k.item()), attention_segments=memory,
                   candidate_counts={'1': gate.last_candidate_lengths[0]})
        costs = encoder_macs(cfg['model'], observed_trace(cfg['model'], 100, row))
        self.assertEqual(costs, {key: counts[key] for key in costs})
        self.assertEqual(costs['fusion_mlp'], 40 * (902 * 64 + 71 * 32 + 65 * 16))
        with self.assertRaisesRegex(ValueError, 'uniform grid'):
            observed_trace(cfg['model'], 100, dict(row, candidate_counts={'1': 41}))

    def test_reject_invalid_rates_and_other_mixers(self):
        stage = yaml.safe_load(sweep.UNIFORM6.read_text())['model']['compression']['stages'][0]
        for rate in (0, -1, None, '0.4', True, 1.01, float('nan')):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                normalize_compression_stages([dict(stage, detector=dict(type='uniform', candidate_rate=rate))], 6)
        with self.assertRaises(ValueError):
            normalize_compression_stages([dict(stage, mixer=dict(type='hard'))], 6)
