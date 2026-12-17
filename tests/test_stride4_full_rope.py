"""Full self-attention at fixed stride four on the original Mel time axis."""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from common import Batch
from conformer_rnnt.encoder import _dense_rotary_attention
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config
from conformer_rnnt.position_encoding import MelRotaryPositions


RECIPE = Path(
    "configs/server_word_960h_stride4_full_attention_rope_mel_l4_d256_ctc_"
    "bf16_f192k_ssd_s42_earlystop.yaml"
)
GATE = Path(
    "configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_rope_mel_"
    "l4_d256_ctc_bf16_f192k_ssd_batched_s42_earlystop.yaml"
)


class Stride4FullTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(49)
        self.cfg = yaml.safe_load(RECIPE.read_text())

    def test_dense_values_and_gradients_match_full_multihead_attention(self):
        attn = torch.nn.MultiheadAttention(32, 4, dropout=0)
        x = torch.randn(11, 3, 32, requires_grad=True)
        mask = torch.arange(11)[None, :] >= torch.tensor([11, 7, 1])[:, None]
        # Equal time coordinates give the ordinary full attention result.
        rotary = MelRotaryPositions(torch.zeros(3, 11), 8)
        actual = _dense_rotary_attention(attn, x, mask, rotary)
        expected = attn(x, x, x, key_padding_mask=mask, need_weights=False)[0]
        expected = expected.masked_fill(mask.T.unsqueeze(-1), 0)
        torch.testing.assert_close(actual, expected)
        inputs = (x, attn.in_proj_weight, attn.out_proj.weight)
        for a, b in zip(torch.autograd.grad(actual.square().sum(), inputs),
                        torch.autograd.grad(expected.square().sum(), inputs)):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)

    def test_four_layers_use_valid_stack_centers_and_keep_tail(self):
        cfg = self.cfg["model"]
        self.assertNotIn("segment_attention", cfg)
        model = conformer_rnnt_model_from_config(cfg).eval()
        self.assertTrue(model.transcriber.compression.passthrough)
        x = torch.randn(4, 12, 80, requires_grad=True)
        lengths = torch.tensor([12, 9, 6, 3], dtype=torch.int32)
        with patch.object(MelRotaryPositions, "rotate_dense", autospec=True,
                          side_effect=MelRotaryPositions.rotate_dense) as rotate:
            out, sizes = model(x, lengths)
        self.assertEqual(sizes.tolist(), [3, 3, 2, 1])
        self.assertEqual(out.shape, (4, 3, 4001))
        self.assertEqual(rotate.call_count, 4)
        times = torch.tensor([[1.5, 5.5, 9.5], [1.5, 5.5, 8.0], [1.5, 4.5, 0.], [1., 0., 0.]])
        for call in rotate.call_args_list:
            rotary, q, k = call.args
            self.assertEqual(q.shape, (4, 8, 3, 32))
            self.assertEqual(q.shape, k.shape)
            torch.testing.assert_close(rotary.query_phases[0][:, 0, :, 0], times.cos())
        out[1, 2, 0].backward()
        self.assertGreater(x.grad[1, 8].abs().sum(), 0)
        self.assertEqual(x.grad[1, 9:].count_nonzero(), 0)
        bad = dict(cfg, compression={"filter": "hanning"})
        with self.assertRaisesRegex(ValueError, "fixed stride"):
            conformer_rnnt_model_from_config(bad)

    @unittest.skipUnless(importlib.util.find_spec("sentencepiece"), "Requires word BPE")
    def test_matched_training_ctc_and_checkpoint(self):
        gate = yaml.safe_load(GATE.read_text())
        cfg = self.cfg
        for key in ("tokenizer", "data", "trainer", "training", "seed", "decoding"):
            self.assertEqual(cfg[key], gate[key])
        self.assertNotEqual(cfg["paths"]["exp_dir"], gate["paths"]["exp_dir"])
        self.assertIsNone(cfg["paths"]["from_checkpoint"])
        cfg["paths"]["global_stats_path"] = "assets/statistics/global_stats.json"
        m = LibriSpeechRNNTModule.from_config(cfg)
        self.assertFalse(m.has_gate)
        self.assertEqual(sum(p.numel() for p in m.model.parameters()), 7191457)
        other = conformer_rnnt_model_from_config(cfg)
        other.load_state_dict(m.model.state_dict(), strict=True)
        batch = Batch(torch.randn(3, 119, 80), torch.tensor([119, 111, 82], dtype=torch.int32),
                      torch.tensor([[3, 3], [4, 5], [2, 4000]]), torch.tensor([2, 2, 1]))
        with patch.object(m, "log"):
            loss = m.training_step(batch, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for block in (m.model.transcriber.conformer1, m.model.transcriber.conformer2):
            for layer in block.conformer_layers:
                grad = layer.self_attn.in_proj_weight.grad
                self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
        ckpt = {}
        m.on_save_checkpoint(ckpt)
        m.on_load_checkpoint(ckpt)
        self.assertEqual(ckpt["offline_native_definition"]["position_encoding"], "rope_mel")
        cfg["model"]["position_encoding"] = "none"
        with self.assertRaisesRegex(ValueError, "offline"):
            LibriSpeechRNNTModule.from_config(cfg).on_load_checkpoint(ckpt)
