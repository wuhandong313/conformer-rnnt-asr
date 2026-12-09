"""Regression tests for using fixed standardized distance thresholds independently of rate."""

from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np
import torch
import yaml

from conformer_rnnt.compression.detectors import build_detector, standardized_cosine_diff
from conformer_rnnt.compression.stages import CompressionSchedule, placement_options_from_config
from scripts.diagnostics.mel_selection_alignment import acoustic_hits, one_to_one

ROOT = Path(__file__).resolve().parents[1]
DETECTOR = {'type': 'cosine_diff_threshold', 'params': {'low_z': -0.5, 'high_z': 0.5}}


class DiffThresholdTests(unittest.TestCase):
    def test_population_z_excludes_padding_and_handles_degenerate_curves(self):
        d = torch.tensor(
            [[0.0, 1.0, 1.0, 2.0], [2.0, 4.0, float('nan'), 98.0], [2.0, 2.0, 2.0, 2.0], [float('nan')] * 4]
        )
        result = standardized_cosine_diff(d, torch.tensor([5, 3, 5, 0]))
        expected = torch.tensor(
            [[-(2**0.5), 0.0, 0.0, 2**0.5], [-1.0, 1.0, 0.0, 0.0], [0.0] * 4, [0.0] * 4]
        )
        torch.testing.assert_close(result, expected)
        for dtype in [torch.float16, torch.bfloat16]:
            torch.testing.assert_close(
                standardized_cosine_diff(d.to(dtype), torch.tensor([5, 3, 5, 0])), expected
            )

    def test_strict_tails_select_right_frame_including_adjacent_hits(self):
        threshold = build_detector(DETECTOR)
        # Adjacent edges can all pass. A tied threshold is excluded.
        scores = torch.tensor([[-0.6, -0.7, -0.5, 0.5, 0.6, 0.7], [0.0] * 6, [9.0] * 6])
        mask = threshold.mask_from_scores(scores, torch.tensor([7, 7, 0]))
        self.assertEqual([row.nonzero().flatten().tolist() for row in mask], [[1, 2, 5, 6], [0], []])
        d = torch.tensor([[0.0, 2.0, 0.0, 2.0], [1.0] * 4])
        mask = threshold.frame_mask(d, torch.tensor([5, 5]))
        self.assertEqual(mask.sum(dim=1).tolist(), [4, 1])

    def test_amount_of_padding_does_not_change_valid_outputs_or_gradients(self):
        stage = {
            'after_layer': 0,
            'detector': DETECTOR,
            'mixer': {'type': 'learned', 'input_normalization': 'layer_norm'},
        }
        ref = CompressionSchedule([stage], 1, 3, 3)
        bat = CompressionSchedule([stage], 1, 3, 3, execution_backend='batched')
        bat.load_state_dict(ref.state_dict())
        lengths = torch.tensor([13, 7, 2, 1, 0])
        x = torch.randn(5, 13, 3, generator=torch.Generator().manual_seed(42))
        results = []
        for schedule in (ref, bat):
            inputs = x.clone().requires_grad_()
            schedule.record_indices = True
            schedule.start_batch(lengths)
            output, count = schedule.at_layer(0, inputs, lengths)
            output.square().sum().backward()
            results.append(
                (output, count, schedule.last_indices, inputs.grad, [p.grad for p in schedule.parameters()])
            )
        a, b = results
        self.assertEqual(a[2], b[2])
        self.assertEqual(a[2][0]['centres'][-3:], [[0], [0], []])
        for left, right in [(a[0], b[0]), (a[1], b[1]), (a[3], b[3]), *zip(a[4], b[4])]:
            torch.testing.assert_close(left, right)

    def test_no_quota_or_extrema_routing_and_checkpoint_retains_thresholds(self):
        cfg = yaml.safe_load(
            (
                ROOT / 'configs/server_phone69_460h_placement_mel_diff_threshold25_stride1_s42_e50.yaml'
            ).read_text()
        )
        stage = placement_options_from_config(cfg['model'])['compression_stages'][0]
        self.assertEqual(stage['detector']['params'], {'low_z': -0.544414, 'high_z': 0.394746})
        self.assertEqual(stage['mixer'], {'type': 'learned', 'input_normalization': 'layer_norm'})
        original = deepcopy(cfg['model'])
        original['compression']['keep_rate'] = 0.25
        with self.assertRaises(ValueError):
            placement_options_from_config(original)
        original = deepcopy(cfg['model'])
        original['compression']['stages'][0]['mixer']['routing'] = 'extrema_type'
        with self.assertRaises(ValueError):
            placement_options_from_config(original)
        with self.assertRaises(ValueError):
            build_detector(DETECTOR, keep_rate=0.25)
        for params in (
            {'low_z': 0.0, 'high_z': 1.0},
            {'low_z': -1.0, 'high_z': float('inf')},
            {'low_z': -1.0},
            {'low_z': -1.0, 'high_z': 1.0, 'rate': 0.25},
        ):
            with self.subTest(params=params), self.assertRaises(ValueError):
                build_detector({'type': 'cosine_diff_threshold', 'params': params})

    def test_alignment_uses_positive_phone_overlap_and_distinct_boundary_matches(self):
        points = np.array([20.0, 30.0])
        result = acoustic_hits(
            points,
            np.array([0.0, 7.5, 42.5]),
            np.array([7.5, 42.5, 50.0]),
            np.array([7.5, 42.5]),
            np.array([20.0]),
            50.0,
        )
        self.assertEqual(result, dict(phones=1, short_phones=1, boundary=2, center=1, audio_ms=35.0))
        self.assertEqual(one_to_one(points, [25.0]), 1)
        self.assertEqual(one_to_one([], [25.0]), 0)


if __name__ == '__main__':
    unittest.main()
