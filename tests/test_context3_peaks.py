"""Regression coverage for the Mel context-change peak experiment."""

from pathlib import Path
import unittest

import numpy as np
from scipy.signal import find_peaks
import torch
import yaml

from conformer_rnnt.compression.detectors import build_detector, context3_cosine_distances
from conformer_rnnt.compression.stages import CompressionSchedule, placement_options_from_config


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NEW_RECIPE = "server_phone69_460h_placement_mel_context3_peaks_stride1_s42_e50.yaml"
BASE_RECIPE = "server_phone69_460h_placement_mel_stride1_s42_e50.yaml"
DETECTOR = {"type": "cosine_context3_peaks"}


def numpy_context_curve(frames):
    padded = np.pad(frames.astype(np.float64), ((2, 2), (0, 0)), mode="edge")
    left = np.stack([padded[i:i+3].mean(axis=0) for i in range(len(frames)-1)])
    right = np.stack([padded[i+3:i+6].mean(axis=0) for i in range(len(frames)-1)])
    left /= np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-12)
    right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-12)
    return 1 - (left * right).sum(axis=1)


class Context3PeakTests(unittest.TestCase):
    def test_curve_matches_left_and_right_three_frame_reference(self):
        frames = np.random.default_rng(21).normal(size=(93, 9)).astype("float32")
        expected = numpy_context_curve(frames)
        actual = context3_cosine_distances(torch.from_numpy(frames)).numpy()
        np.testing.assert_allclose(actual, expected, atol=3e-7, rtol=1e-6)
        detector = build_detector(DETECTOR)
        indices, _ = detector.detect(torch.from_numpy(frames), None, None, len(frames))
        np.testing.assert_array_equal(indices.numpy(), find_peaks(expected)[0] + 1)

    def test_selects_right_frames_at_both_changes(self):
        frames = torch.tensor([[1., 0.]] * 5 + [[0., 1.]] * 5 + [[1., 0.]] * 5)
        detector = build_detector(DETECTOR)
        indices, _ = detector.detect(frames, None, None, len(frames))
        self.assertEqual(indices.tolist(), [5, 10])
        indices, _ = detector.detect(frames[:3], None, None, 3)
        self.assertEqual(indices.tolist(), [0])

    def test_padded_batch_preserves_valid_centers_and_fusion(self):
        generator = torch.Generator().manual_seed(177)
        data = torch.randn((5, 24, 6), generator=generator)
        lengths = torch.tensor([24, 11, 4, 1, 0])
        stage = {"after_layer": 0, "detector": DETECTOR}
        reference = CompressionSchedule([stage], 2, 6, 6)
        batched = CompressionSchedule([stage], 2, 6, 6, execution_backend="batched")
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
        self.assertNotEqual(changed["paths"]["exp_dir"], original["paths"]["exp_dir"])
        changed["paths"]["exp_dir"] = original["paths"]["exp_dir"]
        changed["model"]["compression"]["stages"][0]["detector"] = (
            original["model"]["compression"]["stages"][0]["detector"]
        )
        self.assertEqual(changed, original)


if __name__ == "__main__":
    unittest.main()
