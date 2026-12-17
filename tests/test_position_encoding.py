"""Offline Conformer input positions, padding and checkpoint compatibility."""

import importlib.util
import math
import unittest
from pathlib import Path

import torch
import yaml

from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config
from conformer_rnnt.position_encoding import SinusoidalPositionEncoding, make_position_encoding


RECIPE = Path(
    "configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_sinusoidal_"
    "l4_d256_ctc_bf16_f192k_ssd_batched_s42_earlystop.yaml"
)


class PositionEncodingTests(unittest.TestCase):
    def test_formula_precision_padding_and_dropout(self):
        module = SinusoidalPositionEncoding(1.0).eval()
        states = torch.zeros(3, 301, 4, requires_grad=True)
        lengths = torch.tensor([301, 1, 0])
        out = module(states, lengths)
        for t in (0, 1, 299):
            expected = torch.tensor([math.sin(t), math.cos(t), math.sin(t / 100), math.cos(t / 100)])
            torch.testing.assert_close(out[0, t], expected)
        torch.testing.assert_close(out[0, 0], out[1, 0])
        self.assertEqual(out[1, 1:].count_nonzero(), 0)
        self.assertEqual(out[2].count_nonzero(), 0)
        out.sum().backward()
        self.assertEqual(states.grad[1, 1:].count_nonzero(), 0)
        torch.testing.assert_close(module(states.bfloat16(), lengths), out.bfloat16())
        self.assertEqual(module.train()(states, lengths).count_nonzero(), 0)
        self.assertEqual(module(states[:, :0], lengths * 0).shape, (3, 0, 4))
        with self.assertRaisesRegex(ValueError, "position_encoding"):
            make_position_encoding("typo", 0.1)

    def test_fixed_stride_adds_positions_after_stacking(self):
        cfg = dict(decoder="ctc", sequence_mode="offline", input_dim=8, time_reduction_stride=4,
                   time_reduction_input_dim=4, num_heads=2, ffn_dim=32, num_layers_block1=1,
                   num_layers_block2=1, encoding_dim=16, num_symbols=8, compression={"filter": "none"},
                   position_encoding="sinusoidal")
        enc = conformer_rnnt_model_from_config(cfg).transcriber.eval()
        seen = []
        enc.conformer1.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        _, lengths = enc(torch.zeros(2, 9, 8), torch.tensor([9, 4]))
        self.assertEqual(lengths.tolist(), [3, 1])
        self.assertEqual(seen[0].shape, (2, 3, 16))
        self.assertAlmostEqual(seen[0][0, 2, 0].item(), math.sin(2), places=6)
        self.assertEqual(seen[0][1, 1:].count_nonzero(), 0)

    @unittest.skipUnless(importlib.util.find_spec("sentencepiece"), "Requires word BPE")
    def test_gate7_positions_and_checkpoint_compatibility(self):
        cfg = yaml.safe_load(RECIPE.read_text())
        cfg["paths"]["global_stats_path"] = "assets/statistics/global_stats.json"
        self.assertIsNone(cfg["paths"]["from_checkpoint"])
        torch.manual_seed(11)
        module = LibriSpeechRNNTModule.from_config(cfg).eval()
        enc = module.model.transcriber
        self.assertEqual(enc.position_encoding.dropout.p, cfg["model"]["dropout"])
        self.assertEqual(sum(p.numel() for p in module.model.parameters()), 7323683)
        legacy_cfg = yaml.safe_load(Path(str(RECIPE).replace("_sinusoidal", "")).read_text())
        legacy_cfg["paths"]["global_stats_path"] = cfg["paths"]["global_stats_path"]
        self.assertNotEqual(legacy_cfg["paths"]["exp_dir"], cfg["paths"]["exp_dir"])
        legacy = LibriSpeechRNNTModule.from_config(legacy_cfg).eval()
        legacy.model.load_state_dict(module.model.state_dict(), strict=True)
        old, new = {}, {}
        legacy.on_save_checkpoint(old)
        module.on_save_checkpoint(new)
        self.assertNotIn("position_encoding", old["offline_native_definition"])
        self.assertEqual(new["offline_native_definition"]["position_encoding"], "sinusoidal")
        for current, own, wrong in ((legacy, old, new), (module, new, old)):
            current.on_load_checkpoint(own)
            with self.assertRaisesRegex(ValueError, "position_encoding"):
                current.on_load_checkpoint(wrong)

        x = torch.randn(2, 113, 80, requires_grad=True)
        n = torch.tensor([113, 57], dtype=torch.int32)
        baseline, original_lengths = legacy.model(x.detach(), n)
        pooled, first = [], []
        enc.compression.stages[0].register_forward_hook(lambda _, args, out: pooled.append(out[0]))
        enc.conformer_blocks[0].conformer_layers[0].register_forward_pre_hook(
            lambda _, args: first.append(args[0].transpose(0, 1))
        )
        logits, lengths = module.model(x, n)
        torch.testing.assert_close(original_lengths, lengths)
        self.assertFalse(torch.allclose(baseline, logits))
        self.assertEqual(len(first), 1)
        for i, size in enumerate(lengths.tolist()):
            delta = first[0][i, :size, 0] - pooled[0][i, :size, 0]
            torch.testing.assert_close(delta, torch.arange(size).float().sin())
            self.assertEqual(first[0][i, size:].count_nonzero(), 0)
        logits.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[1, 57:].count_nonzero(), 0)
        cfg["model"]["compression"]["execution_backend"] = "reference"
        reference = conformer_rnnt_model_from_config(cfg).eval()
        reference.load_state_dict(module.model.state_dict(), strict=True)
        with torch.no_grad():
            expected, sizes = reference(x, n)
        torch.testing.assert_close(lengths, sizes)
        torch.testing.assert_close(logits, expected, rtol=3e-5, atol=5e-6)
