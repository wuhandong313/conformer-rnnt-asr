"""Numerical and scheduling checks for the BF16 Word-BPE training recipe."""

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
import yaml

from common import Batch
from conformer_rnnt.compression.coverage_gate import coverage_anchors
from conformer_rnnt.compression.projected_gate import project_windows
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from train import build_trainer


OLD = Path("configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_s42_e50.yaml")
NEW = Path("configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_bf16_f192k_s42_e50.yaml")


class WordCTCEfficiencyTests(unittest.TestCase):
    def test_window_projection_and_gradients(self):
        torch.manual_seed(45)
        layer = torch.nn.Linear(7 * 16, 8).double()
        for time in (1, 3, 23):
            x = torch.randn(3, time, 16, dtype=torch.double, requires_grad=True)
            windows = F.pad(x, (0, 0, 3, 3)).unfold(1, 7, 1).transpose(2, 3)
            expected = layer(windows.reshape(3, time, 7 * 16))
            actual = project_windows(x, layer)
            torch.testing.assert_close(actual, expected)
            signal = torch.randn_like(actual)
            inputs = (x, layer.weight, layer.bias)
            for a, b in zip(torch.autograd.grad(actual, inputs, signal),
                            torch.autograd.grad(expected, inputs, signal)):
                torch.testing.assert_close(a, b)

    def test_skipping_covered_candidates_keeps_original_anchor_indices(self):
        from bisect import bisect_right

        generator = torch.Generator().manual_seed(6)
        for length in (0, 1, 2, 7, 8, 81, 1731):
            for fraction in (0., 0.03, 0.4, 1.):
                centers = (torch.rand(length, generator=generator) < fraction).nonzero().flatten().tolist()
                expected, right = [], -1
                for c in centers:
                    if min(length - 1, c + 2) > right:
                        i = bisect_right(centers, max(right + 1, c - 2) + 3) - 1
                        expected.append(i)
                        right = centers[i] + 3
                self.assertEqual(coverage_anchors(centers, length), expected)

    def test_new_run_preserves_model_and_rescales_step_intervals(self):
        old, new = [yaml.safe_load(p.read_text()) for p in (OLD, NEW)]
        for key in ("model", "tokenizer", "decoding", "seed"):
            self.assertEqual(old[key], new[key])
        self.assertNotEqual(old["paths"]["exp_dir"], new["paths"]["exp_dir"])
        self.assertIsNone(new["paths"]["from_checkpoint"])
        for k in ("train_subset", "val_subset", "test_subset"):
            self.assertEqual(new["data"][k], old["data"][k])
        for k in ("max_padded_frames", "max_token_limit"):
            self.assertEqual(new["data"][k], 4 * old["data"][k])
        for section, k in (("training", "warmup_steps"), ("trainer", "val_check_interval")):
            self.assertEqual(4 * new[section][k], old[section][k])
        for k in ("train_checkpoint_interval", "val_checkpoint_interval"):
            self.assertEqual(4 * new["trainer"]["checkpoint"][k], old["trainer"]["checkpoint"][k])
        with patch("train.Trainer") as trainer:
            for cfg, precision in ((old, "32-true"), (new, "bf16-mixed")):
                build_trainer(cfg)
                self.assertEqual(trainer.call_args.kwargs["precision"], precision)

    @unittest.skipUnless(importlib.util.find_spec("sentencepiece"), "Requires word BPE")
    def test_bf16_ctc_and_policy_gradients(self):
        cfg = yaml.safe_load(NEW.read_text())
        cfg["paths"]["global_stats_path"] = "assets/statistics/global_stats.json"
        torch.manual_seed(52)
        module = LibriSpeechRNNTModule.from_config(cfg)
        gate = module.model.transcriber.compression.stages[0]
        batch = Batch(torch.randn(3, 161, 80), torch.tensor([161, 126, 91], dtype=torch.int32),
                      torch.tensor([[2, 3, 1], [4, 4, 4000], [7, 8, 4000]], dtype=torch.int32),
                      torch.tensor([3, 2, 2], dtype=torch.int32))
        with patch.object(module, "log"), torch.autocast("cpu", dtype=torch.bfloat16):
            loss = module._step(batch, 0, "train")
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for layer in (gate.shared[0], gate.score_head[0], gate.weight_head[0], module.model.decoder):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.norm().item(), 0)
        lengths = module.model.transcriber.compression.last_lengths
        self.assertEqual(lengths["encoder_input"], gate.last_lengths["output"])
        self.assertEqual(lengths["output"], lengths["encoder_input"])
