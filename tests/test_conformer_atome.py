import copy
import unittest
from pathlib import Path

import torch
import yaml

from conformer_rnnt.compression.atome_conformer import attention_with_keys
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config
from scripts.evaluation.eval_phone69_paper_control import Observations, encoder_cost, reference_cost


ROOT = Path(__file__).resolve().parents[1]


def config(name="l5_ratio010"):
    path = ROOT / "configs" / f"phone69_460h_conformer_atome_{name}_s42_e50.yaml"
    return yaml.safe_load(path.read_text())


def small(sites, selection):
    cfg = config()
    cfg["paths"]["global_stats_path"] = str(ROOT / "assets/statistics/global_stats.json")
    model = cfg["model"]
    model.update(time_reduction_input_dim=8, encoding_dim=8, num_layers_block1=2, num_layers_block2=1,
                 num_heads=2, ffn_dim=16, depthwise_conv_kernel_size=3, dropout=0.0)
    model["paper_control"].update(merge_layers=sites, selection=selection)
    return cfg


class ConformerAToMeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_study_recipes_match_wwzip_l5(self):
        reference = yaml.safe_load((ROOT / "configs/server_phone69_460h_placement_layer5_stride1_s42_e50.yaml").read_text())
        runs = set()
        for name, sites, rule in (("l5_threshold085", [5], {"threshold": .85, "candidates": "all_neighbors"}),
                                  ("l5_ratio010", [5], {"ratio": .10, "candidates": "all_neighbors"}),
                                  ("l2_l5_l8_threshold085", [2, 5, 8], {"threshold": .85, "candidates": "all_neighbors"}),
                                  ("l2_l5_l8_ratio010", [2, 5, 8], {"ratio": .10, "candidates": "all_neighbors"}),
                                  ("unmerged", [], {})):
            cfg = config(name)
            for key in ("tokenizer", "training", "trainer", "data", "decoding", "seed"):
                self.assertEqual(cfg[key], reference[key])
            m, ref = cfg["model"], reference["model"]
            for key in ref.keys() - {"compression", "num_layers"}:
                self.assertEqual(m[key], ref[key])
            self.assertEqual(m["num_layers_block1"] + m["num_layers_block2"], ref["num_layers"])
            self.assertEqual(m["paper_control"], dict(method="atome_conformer", merge_layers=sites, selection=rule))
            self.assertEqual(m["compression"], dict(filter="none", execution_backend="atome_conformer"))
            self.assertIsNone(cfg["paths"]["from_checkpoint"])
            runs.add(cfg["paths"]["exp_dir"])
        self.assertEqual(len(runs), 5)

    def test_attention_reuses_native_keys_and_matches_native_gradients(self):
        torch.manual_seed(14)
        attention = torch.nn.MultiheadAttention(8, 2).double().eval()
        x = torch.randn(11, 2, 8, dtype=torch.double, requires_grad=True)
        pad = torch.arange(11) >= torch.tensor([11, 6])[:, None]
        native, _ = attention(x, x, x, key_padding_mask=pad, need_weights=False)
        actual, keys = attention_with_keys(attention, x, pad)
        gold_keys = torch.nn.functional.linear(x, attention.in_proj_weight[8:16], attention.in_proj_bias[8:16])
        torch.testing.assert_close(keys, gold_keys.transpose(0, 1))
        torch.testing.assert_close(actual, native)
        probe = torch.randn_like(native)
        params = [x, *attention.parameters()]
        native_grads = torch.autograd.grad(native, params, probe)
        for got, expected in zip(torch.autograd.grad(actual, params, probe), native_grads):
            torch.testing.assert_close(got, expected)

    def test_no_merge_reproduces_native_backbone_and_rejects_mismatched_checkpoints(self):
        native_cfg = small([], {})
        native_cfg["model"].pop("paper_control")
        native_cfg["model"]["compression"] = {"filter": "none"}
        native = conformer_rnnt_model_from_config(native_cfg).eval()
        x, lengths = torch.randn(2, 13, 80), torch.tensor([13, 9])
        control = LibriSpeechRNNTModule.from_config(small([], {})).eval()
        self.assertIs(type(control.optimizer), torch.optim.Adam)
        self.assertIsNone(control.auxiliary)
        control.model.load_state_dict(native.state_dict(), strict=True)
        actual, kept = control.model.transcriber(x, lengths)
        gold, _ = native.transcriber(x, lengths)
        torch.testing.assert_close(actual, gold)
        torch.testing.assert_close(kept, lengths)
        # Even on ragged batches, an empty matching preserves the native convolution input.
        with_site = conformer_rnnt_model_from_config(small([2], {"ratio": 0})).eval()
        with_site.load_state_dict(native.state_dict(), strict=True)
        no_pairs, kept = with_site.transcriber(x, lengths)
        torch.testing.assert_close(no_pairs, gold)
        torch.testing.assert_close(kept, lengths)
        checkpoint = {}
        control.on_save_checkpoint(checkpoint)
        different = LibriSpeechRNNTModule.from_config(small([2], {"ratio": .1}))
        with self.assertRaises(ValueError):
            different.on_load_checkpoint(checkpoint)
        native_cfg["model"]["compression"] = {"filter": "none", "execution_backend": "atome_conformer"}
        for build in (conformer_rnnt_model_from_config, LibriSpeechRNNTModule.from_config):
            with self.assertRaisesRegex(ValueError, "requires paper_control.method"):
                build(native_cfg)
        for invalid in ([0], [4], [1, 1], [3, 2]):
            with self.assertRaisesRegex(ValueError, "one-based"):
                conformer_rnnt_model_from_config(small(invalid, {"ratio": .1}))

    def test_valid_lengths_padding_and_gradient_across_both_blocks(self):
        model = conformer_rnnt_model_from_config(small([1, 3], {"ratio": .2})).eval()
        x = torch.randn(2, 13, 80, requires_grad=True)
        lengths = torch.tensor([13, 7], dtype=torch.int32)
        outputs, kept = model.transcriber(x, lengths)
        self.assertEqual(kept.tolist(), [9, 5])
        self.assertEqual(tuple(outputs.shape), (2, 9, 8))
        padded = x.detach().clone()
        padded[1, 7:] = 1.e5
        decoded, decoded_lengths, _ = model.transcriber.infer(padded, lengths)
        torch.testing.assert_close(decoded, outputs)
        torch.testing.assert_close(decoded_lengths, kept)
        outputs[:, 0, 0].sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[1, 7:].abs().sum().item(), 0)
        self.assertGreater(x.grad[1, :7].abs().sum().item(), 0)

    def test_macs_match_executed_sublayer_lengths_and_weight_shapes(self):
        cfg = small([1, 3], {"ratio": .2})
        model = conformer_rnnt_model_from_config(cfg).eval()
        encoder = model.transcriber
        blocks = [*encoder.conformer1.conformer_layers, *encoder.conformer2.conformer_layers]
        # Independently count all non-attention linear and convolutional weights at runtime.
        weighted = []
        handles = []
        for block in blocks:
            for part in (block.ffn1, block.conv_module, block.ffn2):
                for module in part.modules():
                    if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
                        def count(m, args, output):
                            steps = output.numel() // (m.out_features if isinstance(m, torch.nn.Linear) else m.out_channels)
                            weighted.append(steps * m.weight.numel())
                        handles.append(module.register_forward_hook(count))
        attention_lengths = []
        for block in blocks:
            handles.append(block.self_attn_layer_norm.register_forward_pre_hook(
                lambda _, args: attention_lengths.append(args[0].size(0))))
        obs = Observations(model)
        try:
            encoder(torch.randn(1, 13, 80), torch.tensor([13]))
        finally:
            for handle in handles:
                handle.remove()
            obs.close()
        self.assertEqual(obs.sites, {1: (13, 11), 3: (11, 9)})
        self.assertEqual(attention_lengths, [13, 11, 11])
        costs, end = encoder_cost(cfg["model"], 13, {i: pair[1] for i, pair in obs.sites.items()})
        self.assertEqual(end, obs.final)
        self.assertEqual(costs["encoder_weights"], sum(weighted) + sum(attention_lengths) * 4 * 8**2)
        self.assertEqual(costs["attention_products"], 2 * 8 * sum(t**2 for t in attention_lengths))
        self.assertEqual(costs["projections"], 13 * 80 * 8 + 9 * 8 * 8)
        self.assertEqual(costs["key_dots"], (12 + 10) * 8)
        self.assertEqual(costs["pair_means"], 2 * 4 * 8)
        self.assertEqual(reference_cost(cfg["model"], 13, {})["output_frames"], 9)
        threshold = copy.deepcopy(cfg["model"])
        threshold["paper_control"]["selection"] = {"threshold": .85}
        self.assertEqual(reference_cost(threshold, 13, {1: (100, 80), 3: (100, 90)})["site_outputs"],
                         {1: 10, 3: 9})
        self.assertEqual(reference_cost(config("unmerged")["model"], 3001, {})["output_frames"], 3001)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            encoder_cost(cfg["model"], 13, {1: 11})
        with self.assertRaisesRegex(ValueError, "Impossible"):
            encoder_cost(cfg["model"], 13, {1: 6, 3: 5})
