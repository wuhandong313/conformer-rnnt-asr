import copy
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from common import Batch
from conformer_rnnt.compression.atome import AdjacentTokenMerge, AttentionMergeLayer, VGGSubsampling
from conformer_rnnt.compression.tadastride import TadaStride, TadaStrideEncoder
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config
from scripts.evaluation.eval_phone69_paper_control import Observations, encoder_cost, reference_cost

ROOT = Path(__file__).resolve().parents[1]


def recipe(name, small=False):
    cfg = yaml.safe_load((ROOT / "configs" / f"phone69_460h_{name}_s42.yaml").read_text())
    cfg["paths"]["global_stats_path"] = str(ROOT / "assets/statistics/global_stats.json")
    if small:
        m = cfg["model"]
        m.update(time_reduction_input_dim=8, num_heads=2, ffn_dim=16, encoding_dim=8, dropout=0.0)
        m["predictor"].update(symbol_embedding_dim=8, lstm_hidden_dim=8, lstm_dropout=0.0)
        if m["paper_control"]["method"] == "atome":
            m["paper_control"]["num_layers"] = 3
            if m["paper_control"]["merge_layers"]:
                m["paper_control"]["merge_layers"] = [2]
            cfg["training"]["atome_auxiliary"]["decoder_layers"] = 1
        else:
            m.update(num_layers_block1=1, num_layers_block2=1, depthwise_conv_kernel_size=3)
    return cfg


class PaperControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_dense_aligner_matches_release_equations_and_gradients(self):
        torch.manual_seed(13)
        align = TadaStride(5, 3).double()
        self.assertEqual(int(align.score.weight.count_nonzero()), 0)
        with torch.no_grad():
            align.score.weight.normal_(0, 1.3)
        frames = torch.randn(2, 13, 5, dtype=torch.double, requires_grad=True)
        lengths = torch.tensor([13, 8])
        combined, new_lengths, score_loss = align(frames, lengths)
        self.assertEqual(new_lengths.tolist(), [5, 3])
        scores = align.score(frames.transpose(1, 2)).squeeze(1)
        mask = torch.arange(13) < lengths[:, None]
        cum = (scores.exp() * mask).cumsum(-1)
        pos = (cum - cum[:, :1]) / (cum[:, -1:] - cum[:, :1]) * (new_lengths[:, None] - 1)
        dist = -5 * (torch.arange(5)[None, :, None] - pos[:, None, :]).square()
        weights = dist.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
        weights = weights * (torch.arange(5) < new_lengths[:, None])[:, :, None]
        expected = weights @ frames
        penalties = (torch.diff(pos).sub(1).relu() * mask[:, 1:]).sum(1) / (lengths - 1)
        torch.testing.assert_close(combined, expected)
        torch.testing.assert_close(score_loss, penalties)
        self.assertGreater(float(penalties.detach().max()), 0)
        actual_grad = torch.autograd.grad(combined.square().sum() + score_loss.sum(), (frames, align.score.weight))
        gold_grad = torch.autograd.grad(expected.square().sum() + penalties.sum(), (frames, align.score.weight))
        for actual, gold in zip(actual_grad, gold_grad):
            torch.testing.assert_close(actual, gold)

    def test_dense_aligner_singleton_padding_and_long_input(self):
        align = TadaStride(2, 4)
        frames = torch.randn(2, 4101, 2)
        frames[1, 1:] = 9999
        output, lengths, loss = align(frames, torch.tensor([4101, 1]))
        self.assertEqual(lengths.tolist(), [1026, 1])
        torch.testing.assert_close(output[1, 0], frames[1, 0])
        self.assertEqual(float(output[1, 1:].detach().abs().sum()), 0)
        self.assertTrue(torch.isfinite(loss).all())

    def test_neighbors_can_cross_pair_boundaries_and_only_keys_select(self):
        keys = torch.tensor([[[1., 0.], [0., 1.], [0., 1.], [-1., 0.], [0., -1.]]])
        states = torch.tensor([[[0.], [10.], [2.], [100.], [80.]]], requires_grad=True)
        out, lengths = AdjacentTokenMerge(threshold=.85)(states, keys, torch.tensor([5]))
        self.assertEqual(lengths.tolist(), [4])
        self.assertEqual(out.flatten().tolist(), [0., 6., 100., 80.])
        out.sum().backward()
        self.assertEqual(states.grad.flatten().tolist(), [1., .5, .5, 1., 1.])
        out, lengths = AdjacentTokenMerge(threshold=.85, candidates="fixed_pairs")(states, keys, torch.tensor([5]))
        self.assertEqual(lengths.tolist(), [5])

    def test_ratio_counts_valid_input_tokens_and_threshold_is_strict(self):
        states = torch.arange(26.).reshape(2, 13, 1)
        keys = torch.ones(2, 13, 1)
        lengths = torch.tensor([13, 5])
        out, k = AdjacentTokenMerge(ratio=.2)(states, keys, lengths)
        self.assertEqual(k.tolist(), [11, 4])
        self.assertEqual(out[0, :3, 0].tolist(), [.5, 2.5, 4.])
        self.assertEqual(out[1, :4, 0].tolist(), [13.5, 15., 16., 17.])
        out2, k2 = AdjacentTokenMerge(threshold=1.)(states, keys, lengths)
        self.assertEqual(k2.tolist(), lengths.tolist())
        self.assertEqual(out2[1, 5:].count_nonzero().item(), 0)
        merge = AdjacentTokenMerge(ratio=0.5)
        self.assertEqual(merge.select(torch.tensor([[.1, .99, .2]]), torch.tensor([4])).tolist(),
                         [[True, False, True]])
        with self.assertRaises(ValueError):
            AdjacentTokenMerge(ratio=.1, threshold=.85)

    def test_layer_uses_projected_mhsa_keys_and_merges_before_ffn(self):
        merge = AdjacentTokenMerge(ratio=.25)
        layer = AttentionMergeLayer(8, 2, 16, 0, merge).eval()
        states = torch.randn(1, 8, 8)
        qkv = layer.qkv(layer.attn_norm(states))
        calls = []
        merge.register_forward_pre_hook(lambda mod, args: calls.append(args[1].detach()))
        layer.ffn.register_forward_pre_hook(lambda mod, args: calls.append(args[0].size(1)))
        out, k = layer(states, torch.tensor([8]))
        torch.testing.assert_close(calls[0], qkv.chunk(3, dim=-1)[1])
        self.assertEqual((calls[1], k.tolist(), out.shape[1]), (6, [6], 6))

    def test_vgg_padding_and_odd_utterances(self):
        encoder = VGGSubsampling(80, 8).eval()
        batch = torch.randn(2, 21, 80)
        solo = batch[1:2, :13].clone()
        batch[1, 13:] = -999
        both, lens = encoder(batch, torch.tensor([21, 13]))
        alone, _ = encoder(solo, torch.tensor([13]))
        self.assertEqual(lens.tolist(), [6, 4])
        torch.testing.assert_close(both[1, :4], alone[0], rtol=1e-5, atol=1e-6)

    def test_production_recipes_and_reference_cost(self):
        for name in ("atome_ratio010", "atome_threshold085", "atome_unmerged"):
            c = recipe(name)
            m, train = c["model"], c["training"]
            rule = m["paper_control"]
            self.assertEqual((rule["num_layers"], m["time_reduction_input_dim"], m["num_heads"], m["ffn_dim"]),
                             (18, 512, 8, 2048))
            self.assertEqual(rule["merge_layers"], [] if name.endswith("unmerged") else [2, 5, 8, 11, 14, 17])
            self.assertEqual((train["max_steps"], m["predictor"]["lstm_hidden_dim"]), (400000, 1024))
            totals = {i: (1000, 800) for i in rule["merge_layers"]}
            trace = reference_cost(m, 3001, totals)
            self.assertEqual(trace["output_frames"], {"atome_ratio010": 402, "atome_threshold085": 197,
                                                     "atome_unmerged": 751}[name])
        m = recipe("tadastride_s4")["model"]
        result = reference_cost(m, 3001, {})
        self.assertEqual(result["encoder_components_macs"]["dense_alignment"], 3001 * 751 * 80)
        self.assertEqual(result["output_frames"], 751)

    def test_cpu_feature_cache_loads_checkpoints_from_single_process_training(self):
        module = LibriSpeechRNNTModule.from_config(recipe("tadastride_s4", small=True))
        state = module.state_dict()
        mel = module._get_mel_transform()
        self.assertNotIn("_mel_transform.spectrogram.window", module.state_dict())
        state.update({"_mel_transform." + key: value for key, value in mel.state_dict().items()})
        target = LibriSpeechRNNTModule.from_config(recipe("tadastride_s4", small=True))
        target.load_state_dict(state, strict=True)
        self.assertIsNone(target._mel_transform)

    def test_tadastride_guard_and_legacy_weights(self):
        guarded = recipe("tadastride_s4", small=True)
        self.assertEqual(guarded["model"]["compression"]["execution_backend"], "tadastride_dense")
        legacy = copy.deepcopy(guarded)
        del legacy["model"]["compression"]["execution_backend"]
        old = LibriSpeechRNNTModule.from_config(legacy).eval()
        current = LibriSpeechRNNTModule.from_config(guarded).eval()
        self.assertIsInstance(current.model.transcriber, TadaStrideEncoder)
        ckpt = {}
        old.on_save_checkpoint(ckpt)
        current.on_load_checkpoint(ckpt)
        current.load_state_dict(old.state_dict(), strict=True)
        standalone = conformer_rnnt_model_from_config(guarded).eval()
        standalone.load_state_dict(old.model.state_dict(), strict=True)
        frames = torch.randn(2, 36, 80)
        lengths = torch.tensor([36, 21])
        with torch.no_grad():
            expected, expected_lengths = old.model.transcriber(frames, lengths)
            for encoder in (current.model.transcriber, standalone.transcriber):
                self.assertIsInstance(encoder, TadaStrideEncoder)
                encoded, out_lengths = encoder(frames, lengths)
                self.assertEqual(out_lengths.tolist(), [9, 6])
                torch.testing.assert_close(out_lengths, expected_lengths)
                torch.testing.assert_close(encoded, expected)

    def test_guard_rejects_missing_or_conflicting_control_at_both_factories(self):
        for build in (conformer_rnnt_model_from_config, LibriSpeechRNNTModule.from_config):
            for method in (None, "atome", "unknown"):
                with self.subTest(factory=build.__name__, method=method):
                    cfg = recipe("tadastride_s4", small=True)
                    if method is None:
                        del cfg["model"]["paper_control"]
                    else:
                        cfg["model"]["paper_control"]["method"] = method
                    with self.assertRaisesRegex(ValueError, "requires paper_control.method"):
                        build(cfg)
            cfg = recipe("tadastride_s4", small=True)
            cfg["model"]["compression"]["execution_backend"] = "batched"
            with self.assertRaisesRegex(ValueError, "Unsupported paper-control compression backend"):
                build(cfg)

    def test_controls_cannot_silently_enable_segment_attention(self):
        for name in ("tadastride_s4", "atome_ratio010"):
            cfg = recipe(name, small=True)
            cfg["model"]["segment_attention"] = {"method": "extrema"}
            for build in (conformer_rnnt_model_from_config, LibriSpeechRNNTModule.from_config):
                with self.subTest(name=name, factory=build.__name__):
                    with self.assertRaisesRegex(ValueError, "segment_attention"):
                        build(cfg)

    def test_rnnt_training_decoding_and_checkpoint_identity(self):
        torch.manual_seed(123)
        batch = Batch(torch.randn(2, 49, 80), torch.tensor([49, 39], dtype=torch.int32),
                      torch.tensor([[1, 2, 3], [3, 5, 0]], dtype=torch.int32),
                      torch.tensor([3, 2], dtype=torch.int32))
        for name in ("tadastride_s4", "atome_threshold085", "atome_ratio010", "atome_unmerged"):
            with self.subTest(name=name):
                cfg = recipe(name, small=True)
                module = LibriSpeechRNNTModule.from_config(cfg)
                self.assertFalse(module.has_gate)
                standalone = conformer_rnnt_model_from_config(cfg)
                standalone.load_state_dict(module.model.state_dict(), strict=True)
                with patch.object(module, "log") as logger:
                    loss = module.training_step(batch, 0)
                    loss.backward()
                self.assertTrue(torch.isfinite(loss))
                grad = (module.model.transcriber.aligner.score.weight.grad if name.startswith("tada")
                        else module.auxiliary.ctc.weight.grad)
                self.assertGreater(float(grad.abs().sum()), 0)
                if name.startswith("atome"):
                    self.assertTrue(isinstance(module.optimizer, torch.optim.AdamW))
                    self.assertGreater(float(module.auxiliary.classifier.weight.grad.abs().sum()), 0)
                vals = {args.args[0]: args.args[1] for args in logger.call_args_list}
                torch.testing.assert_close(loss, sum(vals.values()) * 2)
                ckpt = {}
                module.on_save_checkpoint(ckpt)
                module.on_load_checkpoint(ckpt)
                bad = copy.deepcopy(ckpt)
                bad["offline_native_definition"]["control"]["method"] = "other"
                with self.assertRaises(ValueError):
                    module.on_load_checkpoint(bad)
                module.eval()
                module.beam_width = 2
                obs = Observations(module.model)
                with torch.no_grad():
                    hyp = module(Batch(*(t[:1] for t in batch)))
                obs.close()
                self.assertIsInstance(hyp, str)
                self.assertEqual(set(obs.decoder), {"joiner", "predictor"})
                costs, end = encoder_cost(cfg["model"], 49, {i: k for i, (_, k) in obs.sites.items()})
                self.assertEqual(end, obs.final)
                self.assertGreater(sum(costs.values()), 0)
