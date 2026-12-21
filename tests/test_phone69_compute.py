import hashlib
import sys
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import nn

from conformer_rnnt.compression.natural import NaturalPeakCompression
from conformer_rnnt.compression.stages import CompressionSchedule

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/evaluation"))
from eval_phone69_placement_checkpoint import sha as placement_sha, summarize_extrema_weights
from measure_phone69_460h_compute import COMPONENTS, observe, validate_result
import run_phone69_460h_cpu_batch as timing


class ComputeCounterTest(unittest.TestCase):
    def test_fingerprints_and_incomplete_center_types(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'weights'
            data = b'x' * (2**20 + 17)
            p.write_bytes(data)
            for digest in (placement_sha, timing.sha):
                self.assertEqual(digest(p), hashlib.sha256(data).hexdigest())
        with self.assertRaisesRegex(ValueError, "center type"):
            summarize_extrema_weights({1: dict(counts=torch.zeros(4), sums=torch.zeros(3, 5))})

    def test_snapshot_and_live_timing_runner_are_fingerprinted_separately(self):
        key = str(Path(timing.__file__).resolve().relative_to(timing.ROOT))
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            for name in ("common.py", "phone69_tokenizer.py", key):
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# Historical snapshot\n")
            archived = timing.code_fingerprints(source)
            live = timing.execution_fingerprints(source)
            self.assertEqual(archived[key], timing.sha(source / key))
            self.assertEqual(live[key], timing.sha(Path(timing.__file__)))
            self.assertNotEqual(archived[key], live[key])

    def test_fusion_counts_valid_frames_and_the_single_frame_bypass(self):
        encoder = nn.Module()
        encoder.input_linear = nn.Linear(4, 4)
        encoder.output_linear = nn.Linear(4, 4)
        encoder.compression = NaturalPeakCompression(
            detector={"type": "cosine_diff"}, mixer={"type": "learned"},
            feature_dim=4, window_size=5, weight_predictor_mode="five_frames",
        )
        network = SimpleNamespace(transcriber=encoder, predictor=nn.Linear(4, 4),
                                  joiner=SimpleNamespace(linear=nn.Linear(4, 4)))
        counts = Counter()
        observe(SimpleNamespace(model=network), counts, [])
        frames = torch.arange(32, dtype=torch.float32).reshape(1, 8, 4)
        encoder.compression(frames, torch.tensor([1]))
        self.assertEqual(sum(counts.values()), 0)
        _, lengths = encoder.compression(frames, torch.tensor([4]))
        outputs = lengths.item()
        self.assertEqual(counts["detector_dots"], 3 * 4)
        self.assertEqual(counts["fusion_weighted_sum"], outputs * 5 * 4)
        self.assertEqual(counts["fusion_mlp"], outputs * (5 * 4 * 32 + 32 * 5))

    def test_routed_fusion_counts_one_head_per_center_including_fallback(self):
        encoder = nn.Module()
        encoder.input_linear = nn.Linear(4, 4)
        encoder.output_linear = nn.Linear(4, 4)
        encoder.compression = CompressionSchedule([{
            "after_layer": 0,
            "mixer": {"type": "learned", "input_normalization": "layer_norm", "routing": "extrema_type"},
        }], num_layers=10, input_dim=4, hidden_dim=4)
        network = SimpleNamespace(transcriber=encoder, predictor=nn.Linear(4, 4),
                                  joiner=SimpleNamespace(linear=nn.Linear(4, 4)))
        counts, weights = Counter(), {}
        observe(SimpleNamespace(model=network), counts, [], extrema_weights=weights)
        mixer = encoder.compression.stages[0].mixer
        for parameter in mixer.parameters():
            nn.init.zeros_(parameter)

        # Distances 2,0,2,0,2,0,0 produce valley-only center 1,
        # an overlap at 3, and peak-only center 5.
        signs = torch.tensor([1, -1, -1, 1, 1, -1, -1, -1], dtype=torch.float32)
        features = signs.view(1, -1, 1).expand(-1, -1, 4)
        stage = encoder.compression.stages[0]
        with torch.no_grad():
            _, lengths = stage(features, torch.tensor([8]))
            self.assertEqual(lengths.tolist(), [3])
            stage(torch.ones(1, 3, 4), torch.tensor([3]))
            stage(torch.ones(1, 1, 4), torch.tensor([1]))
        self.assertEqual(counts["fusion_mlp"], 4 * (5 * 4 * 32 + 32 * 5))
        self.assertEqual(counts["fusion_weighted_sum"], 4 * 5 * 4)
        result, = summarize_extrema_weights(weights)
        self.assertEqual(result["after_layer"], 0)
        self.assertEqual(result["offsets"], [-2, -1, 0, 1, 2])
        for kind, expected in {
            "peak_only": [.2] * 5,
            "valley_only": [0., .25, .25, .25, .25],
            "peak_and_valley": [.2] * 5,
            "fallback": [0., 0., 1 / 3, 1 / 3, 1 / 3],
        }.items():
            self.assertEqual(result["types"][kind]["centers"], 1)
            torch.testing.assert_close(torch.tensor(result["types"][kind]["mean_weights"]),
                                       torch.tensor(expected))

    def test_cached_result_requires_complete_traces_and_consistent_sums(self):
        entry = dict(id="E09", config_sha256="cfg", checkpoint_sha256="weights")
        audio = [dict(uid="a", samples=16000, sample_rate=16000)]
        counts = dict(encoder_weights=3, predictor=2, joiner=1)
        row = dict(idx=0, uid="a", layer_frames=[1] * 10, output_steps=1, predictor_tokens=1,
                   joiner_rows=1, joiner_calls=1, **counts)
        result = dict(**entry, rows=[row], utterances=1, predictions_checked=1, audio_seconds=1,
                      encoder_output_steps=1, predictor_tokens=1, joiner_rows=1, joiner_calls=1,
                      components_macs={k: counts.get(k, 0) for k in COMPONENTS}, total_major_macs=6,
                      gmac_per_audio_second=6e-9, provenance={})
        validate_result(result, entry, audio, [0], {})
        for change in (dict(rows=[]), dict(rows=[row, row]), dict(rows=[dict(row, uid="b")]),
                       dict(total_major_macs=5)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_result(dict(result, **change), entry, audio, [0], {})


if __name__ == "__main__":
    unittest.main()
