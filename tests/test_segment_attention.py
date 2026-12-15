import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.signal import find_peaks
import torch
import yaml

from common import Batch
from conformer_rnnt.checkpoint_utils import initialize_phone69_weights
from conformer_rnnt.compression.detectors import adjacent_cosine_distances
from conformer_rnnt.compression.segment_attention import (
    SegmentAttention,
    segment_boundaries,
    segment_options,
)
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config
from scripts.evaluation.theoretical_phone69_macs import (
    calibrate,
    encoder_macs,
    observed_trace,
    pooled_attention_totals,
    projected_trace,
)

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs/server_phone69_460h_l1_gate7_extrema_attention_ft_s42_e20.yaml"
FIXED4 = ROOT / "configs/server_phone69_460h_l1_gate7_fixed4_attention_ft_s42_e20.yaml"
STRIDE4 = ROOT / "configs/server_phone69_460h_offline_stride4_fixed4_attention_dim192_s42_e50.yaml"


def reference_cuts(x):
    if len(x) < 2:
        return [0, len(x)]
    curve = adjacent_cosine_distances(x.detach()[None])[0].numpy()
    return sorted({0, len(x), *(find_peaks(curve)[0] + 1), *find_peaks(-curve)[0]})


class TestSegmentAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)

    def test_every_real_extremum_and_no_quota(self):
        x = torch.randn(5, 77, 8)
        x[1] = 1
        n = torch.tensor([77, 77, 31, 1, 0])
        cuts, counts = segment_boundaries(x, n)
        for i, length in enumerate(n.tolist()):
            real = cuts[i, : counts[i] + 1].tolist()
            self.assertEqual(real, reference_cuts(x[i, :length]) if length else [0])
        self.assertEqual(counts[1].item(), 1)
        self.assertGreater(counts[0].item(), 1)
        self.assertEqual(counts[4].item(), 0)
        # The inherited detector maps a peak to t+1 and a valley to t, including plateaus.
        seq = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
        bounds, total = segment_boundaries(seq[None], torch.tensor([len(seq)]))
        self.assertEqual(bounds[0, : total[0] + 1].tolist(), reference_cuts(seq))

    def test_fixed_four_frame_boundaries(self):
        n = torch.arange(14)
        cuts, counts = segment_boundaries(torch.randn(14, 13, 8), n, segment_size=4)
        for i in n.tolist():
            expected = list(range(0, i, 4)) + [i]
            self.assertEqual(counts[i].item(), len(expected) - 1)
            self.assertEqual(cuts[i, :len(expected)].tolist(), expected)
            self.assertTrue(cuts[i, len(expected):].eq(i).all())
        for size in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                segment_options(dict(method="fixed", segment_size=size), 10)
        with self.assertRaises(ValueError):
            segment_options(dict(method="fixed", segment_size=4, reference_counts=[[4, 1]]), 1)

    def test_batched_forward_and_gradients_match_independent_attention(self):
        base = torch.nn.MultiheadAttention(16, 4, dropout=0)
        x = torch.randn(41, 4, 16, requires_grad=True)
        n = torch.tensor([41, 26, 1, 0])
        mask = torch.arange(41)[None] >= n[:, None]
        weights = torch.randn_like(x)
        for ref, size in [(None, None), ([40, 13], None), (None, 4)]:
            model = SegmentAttention(base, ref, segment_size=size)
            y, _ = model(x, x, x, key_padding_mask=mask)
            reference = []
            for i, length in enumerate(n.tolist()):
                if not length:
                    reference.append(x[:, i : i + 1] * 0)
                    continue
                q = x[:length, i : i + 1]
                cuts = reference_cuts(q[:, 0])
                if size:
                    cuts = list(range(0, length, size)) + [length]
                elif ref:
                    m = max(1, min(length, (2 * length * ref[1] + ref[0]) // (2 * ref[0])))
                    cuts = [k * length // m for k in range(m + 1)]
                sizes = q.new_tensor(np.diff(cuts))
                bank = torch.stack([q[a:b].mean(0) for a, b in zip(cuts, cuts[1:])])
                actual = base(
                    q, bank, bank, attn_mask=sizes.log()[None].expand(length, -1), need_weights=False
                )[0]
                reference.append(torch.cat([actual, x[length:, i : i + 1] * 0], 0))
            expected = torch.cat(reference, 1)
            torch.testing.assert_close(y, expected, rtol=1e-5, atol=5e-7)
            targets = (x, base.in_proj_weight, base.out_proj.weight)
            actual_grad = torch.autograd.grad((y * weights).sum(), targets)
            expected_grad = torch.autograd.grad((expected * weights).sum(), targets)
            for a, b in zip(actual_grad, expected_grad):
                torch.testing.assert_close(a, b, rtol=3e-5, atol=4e-6)
            self.assertEqual(actual_grad[0].transpose(0, 1)[mask].count_nonzero(), 0)
        empty = x[:0]
        self.assertEqual(model(empty, empty, empty)[0].shape, empty.shape)

    def test_training_checkpoint_and_profile(self):
        self.check_recipe(RECIPE)

    def test_fixed4_training_checkpoint_and_profile(self):
        self.check_recipe(FIXED4)

    def test_stride4_fixed4_without_detector_or_gate(self):
        import sys

        with patch.object(sys, "path", [str(ROOT / "scripts/evaluation"), *sys.path]):
            from eval_phone69_placement_checkpoint import evaluation_layout
            from measure_phone69_460h_compute import observe
        torch.set_num_threads(2)
        cfg = yaml.safe_load(STRIDE4.read_text())
        model = cfg["model"]
        self.assertEqual(evaluation_layout({"stride": 4}, model), {"stride": 4})
        with self.assertRaises(ValueError):
            evaluation_layout({"stride": 2}, model)
        with self.assertRaises(ValueError):
            conformer_rnnt_model_from_config({k: v for k, v in model.items() if k != "segment_attention"})
        standalone = conformer_rnnt_model_from_config(cfg)
        with tempfile.TemporaryDirectory() as directory:
            stats = Path(directory) / "stats.json"
            stats.write_text(json.dumps(dict(mean=[0.0] * 80, invstddev=[1.0] * 80)))
            cfg["paths"].update(global_stats_path=str(stats), dataset_path=directory)
            module = LibriSpeechRNNTModule.from_config(cfg)
        enc = module.model.transcriber
        self.assertEqual(standalone.transcriber.placement_definition, enc.placement_definition)
        self.assertEqual(enc.placement_definition["compression_stages"], [])
        self.assertFalse(enc.compression.has_gate)
        self.assertEqual(len(enc.compression.stages), 0)
        layers = [layer.self_attn for b in enc.conformer_blocks for layer in b.conformer_layers]
        self.assertEqual([a.segment_size for a in layers], [4] * 10)
        ck = {}
        module.on_save_checkpoint(ck)
        module.on_load_checkpoint(ck)
        wrong = dict(ck["offline_native_definition"], segment_attention={"method": "fixed", "segment_size": 3})
        with self.assertRaises(ValueError):
            module.on_load_checkpoint(dict(ck, offline_native_definition=wrong))

        batch = Batch(
            torch.randn(2, 65, 80), torch.tensor([65, 46], dtype=torch.int32),
            torch.tensor([[1, 3, 5], [6, 2, 69]], dtype=torch.int32),
            torch.tensor([3, 2], dtype=torch.int32),
        )
        with patch.object(module, "log"):
            module._step(batch, 0, "train").backward()
        self.assertEqual(enc.compression.last_lengths["output"], [17, 12])
        self.assertEqual([a.last_segment_counts.tolist() for a in layers], [[5, 3]] * 10)
        for attn in layers:
            grad = attn.in_proj_weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

        module.eval()
        counts, lengths = Counter(), []
        observe(module, counts, lengths)
        with torch.no_grad():
            y, n = enc(torch.randn(1, 3001, 80), torch.tensor([3001]))
        self.assertEqual(y.shape, (1, 751, 256))
        self.assertEqual(n.item(), 751)
        self.assertEqual(lengths, [751] * 10)
        segments = [a.last_segment_counts.item() for a in layers]
        self.assertEqual(segments, [188] * 10)
        row = dict(layer_frames=lengths, output_steps=n.item(), attention_segments=segments)
        trace = observed_trace(model, 3001, row)
        self.assertEqual(trace, projected_trace(model, 3001, []))
        macs = encoder_macs(model, trace)
        self.assertEqual(macs, {k: counts[k] for k in macs})
        self.assertEqual(macs["detector_dots"], 0)
        self.assertEqual(macs["fusion_mlp"], 0)
        self.assertEqual(sum(macs.values()), 5_210_694_912)
        # Calibrated on all of test-clean with the fixed-four Gate7 step 5560.
        self.assertLess(abs(sum(macs.values()) / 5_209_576_320 - 1), 0.001)

    def check_recipe(self, recipe):
        import sys

        with patch.object(sys, "path", [str(ROOT / "scripts/evaluation"), *sys.path]):
            from measure_phone69_460h_compute import observe
        cfg = yaml.safe_load(recipe.read_text())
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            stats = Path(directory) / "stats.json"
            stats.write_text(json.dumps(dict(mean=[0.0] * 80, invstddev=[1.0] * 80)))
            cfg["paths"].update(global_stats_path=str(stats), dataset_path=directory)
            module = LibriSpeechRNNTModule.from_config(cfg)
            dense_cfg = dict(cfg, model={k: v for k, v in cfg["model"].items() if k != "segment_attention"})
            dense = LibriSpeechRNNTModule.from_config(dense_cfg)
            ck = {"state_dict": dense.state_dict(), "global_step": 72680}
            dense.on_save_checkpoint(ck)
            path = Path(directory) / "dense.ckpt"
            torch.save(ck, path)
            initial = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            with self.assertRaises(ValueError):
                module.on_load_checkpoint(ck)
            with self.assertRaises(ValueError):
                initialize_phone69_weights(module, dict(initial, sha256="bad"))
            self.assertEqual(initialize_phone69_weights(module, initial)["source_step"], 72680)
            self.assertEqual(set(module.state_dict()), set(dense.state_dict()))
        x = torch.randn(2, 61, 80)
        n = torch.tensor([61, 45], dtype=torch.int32)
        batch = Batch(
            x,
            n,
            torch.tensor([[1, 3, 5], [6, 2, 69]], dtype=torch.int32),
            torch.tensor([3, 2], dtype=torch.int32),
        )
        with patch.object(module, "log"):
            module._step(batch, 0, "train").backward()
        enc = module.model.transcriber
        for block in enc.conformer_blocks:
            for layer in block.conformer_layers:
                grad = layer.self_attn.in_proj_weight.grad
                self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
        self.assertGreater(enc.compression.stages[0].mixer[-1].weight.grad.norm().item(), 0)
        own = {}
        module.on_save_checkpoint(own)
        module.on_load_checkpoint(own)
        with self.assertRaises(ValueError):
            dense.on_load_checkpoint(own)
        module.eval()
        counts, lengths = Counter(), []
        observe(module, counts, lengths)
        with torch.no_grad():
            _, k = enc(x[:1], n[:1])
        memory = [
            int(layer.self_attn.last_segment_counts.item())
            for b in enc.conformer_blocks
            for layer in b.conformer_layers
        ]
        row = dict(
            layer_frames=lengths,
            output_steps=k.item(),
            attention_segments=memory,
            candidate_counts={"1": enc.compression.stages[0].last_candidate_lengths[0]},
        )
        m = cfg["model"]
        trace = observed_trace(m, 61, row)
        self.assertEqual(encoder_macs(m, trace), {key: counts[key] for key in encoder_macs(m, trace)})
        self.assertEqual(pooled_attention_totals(m, [row]), [list(pair) for pair in zip(lengths, memory)])
        self.assertIsNone(pooled_attention_totals(dense_cfg["model"], [row]))
        rates = calibrate(m, [61], [row])
        if recipe == FIXED4:
            self.assertEqual(m["segment_attention"], {"method": "fixed", "segment_size": 4})
            self.assertEqual(memory, [(n + 3) // 4 for n in lengths])
            self.assertEqual(len(memory), 10)
            self.assertEqual(projected_trace(m, 3001, rates)["attention_segments"][0], 751)
            with self.assertRaises(ValueError):
                observed_trace(m, 61, dict(row, attention_segments=[15, *memory[1:]]))
        else:
            with self.assertRaises(ValueError):
                projected_trace(m, 3001, rates)
        self.assertEqual(projected_trace(m, 61, rates, list(zip(lengths, memory))), trace)
        self.assertRaises(ValueError, segment_options, {"method": "extrema", "group_size": 4}, 10)
        self.assertRaises(ValueError, segment_options, {"method": "fixed", "reference_counts": [[2, 3]]}, 1)
