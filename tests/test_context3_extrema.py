"""Regression coverage for the Mel context-change extrema experiment."""

from pathlib import Path
import unittest

import numpy as np
from scipy.signal import find_peaks
import torch
import yaml

from conformer_rnnt.compression.detectors import (
    build_detector, context3_cosine_distances,
)
from conformer_rnnt.compression.stages import CompressionSchedule, placement_options_from_config


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NEW_RECIPE = "server_phone69_460h_placement_mel_context3_extrema_heads_stride1_s42_e50.yaml"
BASE_RECIPE = "server_phone69_460h_placement_mel_mixer_extrema_heads_stride1_s42_e50.yaml"
DETECTOR = {"type": "cosine_context3_extrema"}


def numpy_context_curve(frames):
    padded = np.pad(frames.astype(np.float64), ((2, 2), (0, 0)), mode="edge")
    left = np.stack([padded[i:i+3].mean(axis=0) for i in range(len(frames)-1)])
    right = np.stack([padded[i+3:i+6].mean(axis=0) for i in range(len(frames)-1)])
    left /= np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-12)
    right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-12)
    return 1 - (left * right).sum(axis=1)


class Context3ExtremaTests(unittest.TestCase):
    def test_curve_matches_left_and_right_three_frame_reference(self):
        frames = np.random.default_rng(21).normal(size=(93, 9)).astype("float32")
        expected = numpy_context_curve(frames)
        actual = context3_cosine_distances(torch.from_numpy(frames)).numpy()
        np.testing.assert_allclose(actual, expected, atol=3e-7, rtol=1e-6)
        detector = build_detector(DETECTOR)
        indices, _ = detector.detect(torch.from_numpy(frames), None, None, len(frames))
        np.testing.assert_array_equal(
            indices.numpy(), np.union1d(find_peaks(expected)[0] + 1, find_peaks(-expected)[0]),
        )

    def test_peaks_map_right_and_valleys_map_left(self):
        frames = torch.tensor([[1., 0.]] * 5 + [[0., 1.]] * 5 + [[1., 0.]] * 5)
        detector = build_detector(DETECTOR)
        indices, _, types = detector.detect_typed(frames, None, None, len(frames))
        self.assertEqual(indices.tolist(), [5, 6, 10])
        self.assertEqual(types.tolist(), [1, 2, 1])
        indices, _ = detector.detect(frames[:3], None, None, 3)
        self.assertEqual(indices.tolist(), [0])

    def test_centers_are_routed_by_context_extrema_types(self):
        frames = torch.randn((500, 8), generator=torch.Generator().manual_seed(32))
        detector = build_detector(DETECTOR)
        chosen, _ = detector.detect(frames, None, None, len(frames))
        typed, _, types = detector.detect_typed(frames, None, None, len(frames))
        raw = numpy_context_curve(frames.numpy())
        expected = np.zeros(len(frames), dtype=np.int64)
        expected[find_peaks(raw)[0] + 1] |= 1
        expected[find_peaks(-raw)[0]] |= 2
        self.assertEqual(set(types.tolist()), {1, 2, 3})
        torch.testing.assert_close(typed, chosen)
        np.testing.assert_array_equal(types.numpy(), expected[chosen.numpy()])

    def test_padded_batch_preserves_valid_centers_and_fusion(self):
        generator = torch.Generator().manual_seed(177)
        data = torch.randn((5, 24, 6), generator=generator)
        lengths = torch.tensor([24, 11, 4, 1, 0])
        stage = {
            "after_layer": 0,
            "detector": DETECTOR,
            "mixer": {"type": "learned", "input_normalization": "layer_norm", "routing": "extrema_type"},
        }
        reference = CompressionSchedule([stage], 2, 6, 6)
        batched = CompressionSchedule([stage], 2, 6, 6, execution_backend="batched")
        with torch.no_grad():
            mixer = reference.stages[0].mixer
            mixer.valley_head.bias.add_(torch.linspace(1, 0, 5))
            mixer.overlap_head.bias.add_(torch.linspace(0, 1, 5))
        batched.load_state_dict(reference.state_dict())
        for module in (reference, batched):
            module.record_indices = True
            module.start_batch(lengths)
        expected, expected_lengths = reference.at_layer(0, data, lengths)
        actual, actual_lengths = batched.at_layer(0, data, lengths)
        self.assertEqual(batched.last_indices, reference.last_indices)
        self.assertEqual(batched.last_lengths, reference.last_lengths)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_lengths, expected_lengths)

    def test_recipe_changes_only_detector_and_output_directory(self):
        original = yaml.safe_load((CONFIGS / BASE_RECIPE).read_text())
        changed = yaml.safe_load((CONFIGS / NEW_RECIPE).read_text())
        placement = placement_options_from_config(changed["model"])
        self.assertEqual(placement["compression_stages"][0]["detector"]["type"], DETECTOR["type"])
        self.assertEqual(placement["compression_stages"][0]["mixer"]["routing"], "extrema_type")
        self.assertNotEqual(changed["paths"]["exp_dir"], original["paths"]["exp_dir"])
        changed["paths"]["exp_dir"] = original["paths"]["exp_dir"]
        changed["model"]["compression"]["stages"][0]["detector"] = (
            original["model"]["compression"]["stages"][0]["detector"]
        )
        self.assertEqual(changed, original)


if __name__ == "__main__":
    unittest.main()
