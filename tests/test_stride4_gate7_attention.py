"""Fixed stride queries with per-layer Gate7 selection of peak centers."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

from common import Batch
from scipy.signal import find_peaks

from conformer_rnnt.compression.coverage_gate import coverage_anchors
from conformer_rnnt.compression.detectors import adjacent_cosine_distances
from conformer_rnnt.compression.projected_gate import Gate7Selector, ProjectedGate7
from conformer_rnnt.compression.segment_attention import SegmentAttention, segment_boundaries, segment_options
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config
from conformer_rnnt.position_encoding import MelRotaryPositions


RECIPE = Path(
    "configs/server_word_960h_stride4_peak_centers_gate7kv_h64_c75_rope_mel_"
    "l4_d256_ctc_bf16_f192k_ssd_s42_earlystop.yaml"
)
BASELINE = Path(
    "configs/server_word_960h_stride4_full_attention_rope_mel_l4_d256_ctc_"
    "bf16_f192k_ssd_s42_earlystop.yaml"
)


class StrideGateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(51)
        self.cfg = yaml.safe_load(RECIPE.read_text())

    def test_peaks_only_budget_anchors_and_nearest_center_boundaries(self):
        gate = Gate7Selector(8, 16, 4, .75).eval()
        # Equal scores choose the earliest non-protected peaks in evaluation.
        with torch.no_grad():
            gate.score_head[-1].weight.zero_()
        for size in (1, 2, 3, 4, 5, 6, 9, 53, 211):
            lengths = torch.tensor([size, size - 1, size // 2, 1, 0])
            x = torch.randn(5, size, 8)
            x[1].fill_(1)
            x[torch.arange(size)[None, :] >= lengths[:, None]] = 0
            distances = adjacent_cosine_distances(x)
            actual = gate(x, lengths, distances)
            cuts, counts = segment_boundaries(x, lengths, center_gate=gate, static_capacity=True)
            self.assertEqual(cuts.size(1), 1 + max(1, (size - 2) // 2))
            for i, n in enumerate(lengths.tolist()):
                peaks = (find_peaks(distances[i, :max(0, n - 1)].numpy())[0] + 1).tolist()
                if n and not peaks:
                    peaks = [0]
                required = {peaks[j] for j in coverage_anchors(peaks, n)}
                extra = max(0, int(len(peaks) * .75 + .5) - len(required))
                retained = sorted(required.union([p for p in peaks if p not in required][:extra]))
                self.assertEqual(actual[i].nonzero().flatten().tolist(), retained)
                self.assertEqual(counts[i].item(), len(retained))
                expected = [0] + [(a + b) // 2 + 1 for a, b in zip(retained, retained[1:])]
                if n:
                    expected.append(n)
                self.assertEqual(cuts[i, :len(expected)].tolist(), expected)
                self.assertTrue((cuts[i, len(expected):] == n).all())
            self.assertIsNone(gate.policy_log_prob)

    def test_valleys_are_excluded_and_ties_stay_left(self):
        gate = Gate7Selector(8, 16, 4, .75).eval()
        x = torch.randn(1, 8, 8)
        n = torch.tensor([8])
        # Distance peaks at 1 and 5 map to frames 2 and 6. The valley at 3 is ignored.
        d = torch.tensor([[0., 1., .6, .1, .3, 1., .2]])
        self.assertEqual(gate(x, n, d)[0].nonzero().flatten().tolist(), [2, 6])
        with patch("conformer_rnnt.compression.segment_attention.adjacent_cosine_distances", return_value=d):
            cuts, counts = segment_boundaries(x, n, center_gate=gate)
        self.assertEqual(counts.item(), 2)
        self.assertEqual(cuts.tolist(), [[0, 5, 8]])

    def test_gated_spans_still_mean_pool_and_keep_queries(self):
        opts = self.cfg["model"]["segment_attention"]["center_gate"]
        base = torch.nn.MultiheadAttention(16, 4, dropout=0)
        attn = SegmentAttention(base, center_gate=opts, static_capacity=True).eval()
        x = torch.randn(93, 1, 16)
        n = torch.tensor([len(x)])
        cuts, count = segment_boundaries(x.transpose(0, 1), n, center_gate=attn.center_gate)
        all_count = segment_boundaries(x.transpose(0, 1), n)[1]
        self.assertLess(count.item(), all_count.item())
        actual, _ = attn(x, x, x)
        positions = cuts[0].tolist()
        bank = torch.stack([x[i:j].mean(0) for i, j in zip(positions, positions[1:])])
        bias = cuts.diff(dim=1).float().log().expand(len(x), -1)
        expected = base(x, bank, bank, attn_mask=bias, need_weights=False)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        pad = torch.randn(15, 1, 16)
        y = torch.cat([x, pad])
        masked = attn(y, y, y, key_padding_mask=torch.arange(len(y))[None, :] >= n)[0]
        torch.testing.assert_close(masked[:len(x)], actual)
        self.assertFalse(masked[len(x):].any())

    def test_reject_invalid_gate_config(self):
        for field, value in (("type", "other"), ("candidate_fraction", 0), ("hidden_dim", True), ("bad", 1)):
            options = deepcopy(self.cfg["model"]["segment_attention"])
            options["center_gate"][field] = value
            with self.assertRaises(ValueError):
                segment_options(options, 4)
        with self.assertRaisesRegex(ValueError, "rope_mel"):
            conformer_rnnt_model_from_config(dict(self.cfg["model"], position_encoding="none"))

    @unittest.skipUnless(importlib.util.find_spec("sentencepiece"), "Requires word BPE")
    def test_four_gate_policies_train_and_checkpoints_are_distinct(self):
        cfg = self.cfg
        baseline = yaml.safe_load(BASELINE.read_text())
        self.assertIsNone(cfg["paths"]["from_checkpoint"])
        self.assertNotEqual(cfg["paths"]["exp_dir"], baseline["paths"]["exp_dir"])
        diff = deepcopy(cfg)
        diff["model"].pop("segment_attention")
        diff["paths"]["exp_dir"] = baseline["paths"]["exp_dir"]
        self.assertEqual(diff, baseline)
        for recipe in (cfg, baseline):
            recipe["paths"]["global_stats_path"] = "assets/statistics/global_stats.json"
        module = LibriSpeechRNNTModule.from_config(cfg)
        other = conformer_rnnt_model_from_config(cfg)
        other.load_state_dict(module.model.state_dict(), strict=True)
        enc = module.model.transcriber
        self.assertTrue(enc.compression.passthrough)
        self.assertTrue(module.has_gate)
        self.assertFalse(any(isinstance(m, ProjectedGate7) for m in enc.modules()))
        gates = [layer.self_attn.center_gate for b in (enc.conformer1, enc.conformer2)
                 for layer in b.conformer_layers]
        self.assertEqual(len(set(gates)), 4)
        self.assertTrue(all(not hasattr(gate, "weight_head") for gate in gates))
        batch = Batch(torch.randn(3, 423, 80), torch.tensor([423, 351, 266], dtype=torch.int32),
                      torch.tensor([[5, 5, 7], [6, 7, 4000], [8, 4000, 4000]]), torch.tensor([3, 2, 1]))
        with patch.object(module, "log"), patch.object(
            MelRotaryPositions, "rotate", autospec=True, side_effect=MelRotaryPositions.rotate,
        ) as rotary:
            loss = module.training_step(batch, 0)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(rotary.call_count, 4)
        for call in rotary.call_args_list:
            _, q, k, cuts, counts = call.args
            self.assertEqual(q.shape, (3, 8, 106, 32))
            self.assertLess(k.shape[2], q.shape[2])
            self.assertEqual(counts.sum(1).tolist(), [106, 88, 67])
        loss.backward()
        for gate in gates:
            self.assertIsNone(gate.policy_log_prob)
            for param in (gate.shared[0].weight, gate.score_head[-1].weight):
                self.assertTrue(torch.isfinite(param.grad).all() and param.grad.norm() > 0)
        module.eval()
        with torch.no_grad():
            logits, lengths = module.model(batch.features, batch.feature_lengths)
            self.assertEqual(lengths.tolist(), [106, 88, 67])
            self.assertEqual(logits.shape, (3, 106, 4001))
            torch.testing.assert_close(logits, module.model(batch.features, batch.feature_lengths)[0])
        ckpt = {}
        module.on_save_checkpoint(ckpt)
        module.on_load_checkpoint(ckpt)
        self.assertEqual(ckpt["offline_native_definition"]["segment_attention"], cfg["model"]["segment_attention"])
        with self.assertRaises(ValueError):
            LibriSpeechRNNTModule.from_config(baseline).on_load_checkpoint(ckpt)
        cfg["model"]["segment_attention"]["center_gate"]["candidate_fraction"] = .65
        with self.assertRaises(ValueError):
            LibriSpeechRNNTModule.from_config(cfg).on_load_checkpoint(ckpt)
