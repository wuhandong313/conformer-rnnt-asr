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
from scripts.evaluation.theoretical_phone69_macs import (
    calibrate,
    encoder_macs,
    observed_trace,
    pooled_attention_totals,
    projected_trace,
)

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs/server_phone69_460h_l1_gate7_extrema_attention_ft_s42_e20.yaml"
PEAK_RECIPE = ROOT / "configs/server_phone69_460h_l1_gate7_c75_peak_centers_gate7kv_h64_c75_ft_s42_e20.yaml"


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

    def test_batched_forward_and_gradients_match_independent_attention(self):
        base = torch.nn.MultiheadAttention(16, 4, dropout=0)
        x = torch.randn(41, 4, 16, requires_grad=True)
        n = torch.tensor([41, 26, 1, 0])
        mask = torch.arange(41)[None] >= n[:, None]
        weights = torch.randn_like(x)
        for ref in [None, [40, 13]]:
            model = SegmentAttention(base, ref)
            y, _ = model(x, x, x, key_padding_mask=mask)
            reference = []
            for i, length in enumerate(n.tolist()):
                if not length:
                    reference.append(x[:, i : i + 1] * 0)
                    continue
                q = x[:length, i : i + 1]
                cuts = reference_cuts(q[:, 0])
                if ref:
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

    def test_peak_gates_start_from_dense_l1_and_receive_rnnt_gradients(self):
        cfg = yaml.safe_load(PEAK_RECIPE.read_text())
        old = yaml.safe_load(RECIPE.read_text())
        self.assertEqual(cfg["paths"]["initial_weights"], old["paths"]["initial_weights"])
        self.assertNotEqual(cfg["paths"]["exp_dir"], old["paths"]["exp_dir"])
        self.assertEqual(cfg["model"]["compression"], old["model"]["compression"])
        cfg["paths"]["global_stats_path"] = str(ROOT / "assets/statistics/global_stats.json")
        dense_cfg = dict(cfg, model={k: v for k, v in cfg["model"].items() if k != "segment_attention"})
        dense = LibriSpeechRNNTModule.from_config(dense_cfg)
        module = LibriSpeechRNNTModule.from_config(cfg)
        fresh = {k: v.clone() for k, v in module.state_dict().items() if ".self_attn.center_gate." in k}
        ck = {"state_dict": dense.state_dict(), "global_step": 72680}
        dense.on_save_checkpoint(ck)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dense.ckpt"

            def initialize():
                torch.save(ck, path)
                return initialize_phone69_weights(
                    module, {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
                )

            self.assertEqual(initialize()["new_center_gate_parameters"], 584650)
            torch.testing.assert_close(module.state_dict(), {**ck["state_dict"], **fresh}, rtol=0, atol=0)
            # All original weights are still required, even with a valid digest.
            del ck["state_dict"]["model.transcriber.input_linear.weight"]
            with self.assertRaisesRegex(RuntimeError, "input_linear"):
                initialize()
        gates = [layer.self_attn.center_gate for block in module.model.transcriber.conformer_blocks
                 for layer in block.conformer_layers]
        self.assertEqual(len(set(gates)), 10)
        self.assertEqual(len(module._gate_modules), 11)
        batch = Batch(torch.randn(3, 420, 80), torch.tensor([420, 350, 310], dtype=torch.int32),
                      torch.randint(0, 69, (3, 24), dtype=torch.int32), torch.tensor([24, 20, 18], dtype=torch.int32))
        with patch.object(module, "log"):
            module._step(batch, 0, "train").backward()
        for gate in gates:
            grad = gate.score_head[-1].weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

    def test_training_checkpoint_and_profile(self):
        import sys

        with patch.object(sys, "path", [str(ROOT / "scripts/evaluation"), *sys.path]):
            from measure_phone69_460h_compute import observe
        cfg = yaml.safe_load(RECIPE.read_text())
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
        with self.assertRaises(ValueError):
            projected_trace(m, 3001, rates)
        self.assertEqual(projected_trace(m, 61, rates, list(zip(lengths, memory))), trace)
        self.assertRaises(ValueError, segment_options, {"method": "extrema", "group_size": 4}, 10)
        self.assertRaises(ValueError, segment_options, {"method": "fixed", "reference_counts": [[2, 3]]}, 1)
