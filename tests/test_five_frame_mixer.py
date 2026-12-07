import copy
import math
from pathlib import Path
import unittest

import torch
import yaml

from conformer_rnnt.compression.mixers import LearnedWeightMixer
from conformer_rnnt.compression.natural import NaturalPeakCompression
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config


ROOT = Path(__file__).resolve().parents[1]


def compressor(backend, **options):
    return NaturalPeakCompression(
        detector={"type": "cosine_diff"}, mixer={"type": "learned", **options}, feature_dim=2,
        window_size=5, weight_predictor_mode="five_frames", execution_backend=backend,
    )


class FiveFrameMixerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_extreme_scores_outside_window_leave_finite_weights_and_gradients(self):
        for backend in ("reference", "batched"):
            with self.subTest(backend=backend):
                module = compressor(backend)
                final = module.mixer.weight_predictor[-1]
                with torch.no_grad():
                    final.weight.zero_()
                    final.bias.copy_(torch.tensor([1000., 900., 0., math.log(2), -1000.]))
                frames = torch.full((3, 4, 2), torch.nan)
                frames[0, :2] = torch.tensor([[1., 3.], [7., 9.]])
                frames[1, 0] = torch.tensor([11., 17.])
                frames.requires_grad_()
                out, lengths = module(frames, torch.tensor([2, 1, 0]))
                self.assertEqual(lengths.tolist(), [1, 1, 0])
                torch.testing.assert_close(out, torch.tensor([[[5., 7.]], [[11., 17.]], [[0., 0.]]]))
                out.sum().backward()
                self.assertTrue(torch.isfinite(frames.grad).all())
                self.assertTrue(torch.isfinite(final.bias.grad).all())
                self.assertEqual(frames.grad[torch.isnan(frames)].count_nonzero().item(), 0)
                self.assertEqual(final.bias.grad[[0, 1, 4]].count_nonzero().item(), 0)
                self.assertGreater(final.bias.grad[2:4].abs().sum().item(), 0)

    def test_low_precision_cosine_detection_matches_fp32_on_zero_frames(self):
        base = torch.tensor([[[1., 0.], [1., 0.], [0., 0.], [0., 1.], [0., 1.], [-1., 0.], [-1., 0.]]])
        lengths = torch.tensor([base.size(1)])
        for backend in ("reference", "batched"):
            module = compressor(backend)
            module.record_indices = True
            expected, _ = module(base, lengths)
            self.assertEqual(module.last_indices["centres"], [[2, 3, 5]])
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(backend=backend, dtype=dtype):
                    low_precision = copy.deepcopy(module).to(dtype)
                    frames = base.to(dtype).requires_grad_()
                    output, kept = low_precision(frames, lengths)
                    self.assertEqual(kept.tolist(), [3])
                    self.assertEqual(low_precision.last_indices, module.last_indices)
                    torch.testing.assert_close(output.float(), expected, rtol=0.02, atol=0.02)
                    output.sum().backward()
                    self.assertTrue(torch.isfinite(frames.grad).all())

    def test_input_layernorm_only_normalizes_the_weight_prediction(self):
        torch.manual_seed(461)
        mixer = LearnedWeightMixer(2, weight_predictor_mode="five_frames",
                                   input_normalization="layer_norm").double()
        frames = torch.randn(9, 2, dtype=torch.float64)
        indices = torch.tensor([0, 4, 8])
        positions = indices.unsqueeze(-1) + torch.arange(-2, 3)
        valid = (positions >= 0) & (positions < frames.size(0))
        windows = frames[positions.clamp(0, frames.size(0) - 1)]
        features = windows.flatten(1)
        reference = torch.softmax(mixer.weight_predictor(mixer.input_norm(features)).masked_fill(~valid, -torch.inf), dim=-1)
        actual = mixer.mix(frames, indices, torch.empty(0), frames.size(0))
        torch.testing.assert_close(actual, (windows * reference.unsqueeze(-1)).sum(1))
        torch.testing.assert_close(mixer.predict_weights(features * 3 + 5, valid), reference, rtol=3e-5, atol=3e-6)
        self.assertEqual(dict(mixer.input_norm.named_parameters()), {})

    def test_normalization_backend_parity_and_checkpoint_identity(self):
        reference = compressor("reference", input_normalization="layer_norm")
        batched = compressor("batched", input_normalization="layer_norm")
        batched.load_state_dict(reference.state_dict(), strict=True)
        torch.manual_seed(507)
        frames = torch.randn(2, 20, 2)
        lengths = torch.tensor([20, 13])
        a = frames.clone().requires_grad_()
        b = frames.clone().requires_grad_()
        expected, expected_lengths = reference(a, lengths)
        actual, actual_lengths = batched(b, lengths)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_lengths, expected_lengths)
        for x, y in zip(torch.autograd.grad(expected.square().sum(), (a, *reference.parameters())),
                        torch.autograd.grad(actual.square().sum(), (b, *batched.parameters()))):
            torch.testing.assert_close(x, y, rtol=2e-5, atol=2e-6)

        paths = ROOT / "configs"
        base = yaml.safe_load((paths / "server_phone69_460h_placement_mel_stride1_s42_e50.yaml").read_text())
        cfg = yaml.safe_load((paths / "server_phone69_460h_placement_mel_mixer_layernorm_stride1_s42_e50.yaml").read_text())
        for recipe in (base, cfg):
            recipe["paths"]["global_stats_path"] = str(ROOT / "assets/statistics/global_stats.json")
        self.assertNotEqual(cfg["paths"]["exp_dir"], base["paths"]["exp_dir"])
        fixed = copy.deepcopy(cfg)
        fixed["paths"]["exp_dir"] = base["paths"]["exp_dir"]
        norm = fixed["model"]["compression"]["stages"][0]["mixer"].pop("input_normalization")
        self.assertEqual(norm, "layer_norm")
        self.assertEqual(fixed, base)

        old = LibriSpeechRNNTModule.from_config(base)
        new = LibriSpeechRNNTModule.from_config(cfg)
        for model in (new.model, conformer_rnnt_model_from_config(cfg)):
            self.assertIsInstance(model.transcriber.compression.stages[0].mixer.input_norm, torch.nn.LayerNorm)
            self.assertEqual(set(model.state_dict()), set(old.model.state_dict()))
        checkpoint = {}
        old.on_save_checkpoint(checkpoint)
        old.on_load_checkpoint(checkpoint)
        with self.assertRaisesRegex(ValueError, "compression definition"):
            new.on_load_checkpoint(checkpoint)
        new.on_save_checkpoint(checkpoint)
        new.on_load_checkpoint(checkpoint)
        self.assertEqual(checkpoint["offline_native_definition"]["compression_stages"][0]["mixer"]["input_normalization"],
                         "layer_norm")
        with self.assertRaisesRegex(ValueError, "compression definition"):
            old.on_load_checkpoint(checkpoint)

    def test_extrema_routing_aligns_types_and_keeps_the_original_centers(self):
        # Distances for the first row: [0,2,2,0,0,2,0,2,0].
        # Frame 6 is selected by both the peak at 5 and the valley at 6.
        signs = torch.tensor([1., 1., -1., 1., 1., 1., -1., -1., 1., 1.])
        first = torch.stack((signs, torch.zeros_like(signs)), dim=-1)
        frames = first.repeat(4, 1, 1)
        lengths = torch.tensor([10, 4, 1, 0])
        shared = compressor("reference", input_normalization="layer_norm")
        reference = compressor("reference", input_normalization="layer_norm", routing="extrema_type")
        batched = compressor("batched", input_normalization="layer_norm", routing="extrema_type")
        batched.load_state_dict(reference.state_dict(), strict=True)

        for module in (shared, reference, batched):
            module.record_indices = True
        _, shared_lengths = shared(frames, lengths)
        self.assertEqual(shared.last_indices["centres"], [[2, 3, 6, 8], [0], [0], []])
        diff = (first[1:] - first[:-1]).abs().sum(dim=-1)
        with torch.no_grad():
            indices, _, types = reference.detector.detect_typed(first, diff, diff.numpy(), len(first))
        self.assertEqual(indices.tolist(), [2, 3, 6, 8])
        self.assertEqual(types.tolist(), [1, 2, 3, 1])

        inputs = [frames.clone().requires_grad_() for _ in range(2)]
        outputs, gradients = [], []
        for module, input in zip((reference, batched), inputs):
            out, kept = module(input, lengths)
            self.assertEqual(module.last_indices, shared.last_indices)
            torch.testing.assert_close(kept, shared_lengths)
            torch.testing.assert_close(out[2, 0], first[0])
            self.assertEqual(out[3].count_nonzero().item(), 0)
            outputs.append(out)
            gradients.append(torch.autograd.grad(out.square().sum(), (input, *module.parameters())))
        torch.testing.assert_close(outputs[0], outputs[1])
        for a, b in zip(*gradients):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)

    def test_extrema_heads_recipe_only_changes_routing(self):
        paths = ROOT / "configs"
        prefix = "server_phone69_460h_placement_mel_mixer_"
        shared = yaml.safe_load((paths / f"{prefix}layernorm_stride1_s42_e50.yaml").read_text())
        routed = yaml.safe_load((paths / f"{prefix}extrema_heads_stride1_s42_e50.yaml").read_text())
        comparison = copy.deepcopy(routed)
        options = comparison["model"]["compression"]["stages"][0]["mixer"]
        self.assertEqual(options.pop("routing"), "extrema_type")
        self.assertNotEqual(comparison["paths"]["exp_dir"], shared["paths"]["exp_dir"])
        comparison["paths"]["exp_dir"] = shared["paths"]["exp_dir"]
        self.assertEqual(comparison, shared)
        for cfg in (shared, routed):
            cfg["paths"]["global_stats_path"] = str(ROOT / "assets/statistics/global_stats.json")
        torch.manual_seed(42)
        old = LibriSpeechRNNTModule.from_config(shared)
        torch.manual_seed(42)
        new = LibriSpeechRNNTModule.from_config(routed)
        self.assertEqual(sum(p.numel() for p in new.parameters()) - sum(p.numel() for p in old.parameters()), 330)
        new_state = new.state_dict()
        for name, parameter in old.state_dict().items():
            torch.testing.assert_close(parameter, new_state[name], rtol=0, atol=0)
        checkpoint = {}
        new.on_save_checkpoint(checkpoint)
        new.on_load_checkpoint(checkpoint)
        self.assertEqual(checkpoint["offline_native_definition"]["compression_stages"][0]["mixer"]["routing"],
                         "extrema_type")
        with self.assertRaisesRegex(ValueError, "compression definition"):
            old.on_load_checkpoint(checkpoint)

    def test_extrema_heads_have_independent_weights_and_handle_fallback(self):
        mixer = compressor("reference", input_normalization="layer_norm", routing="extrema_type").mixer
        heads = (mixer.weight_predictor[2], mixer.valley_head, mixer.overlap_head)
        with torch.no_grad():
            for index, head in enumerate(heads):
                head.weight.zero_()
                head.bias.zero_()
                head.bias[index] = 3.
        features = torch.arange(10, dtype=torch.float32).repeat(5, 1)
        valid = torch.ones(5, 5, dtype=torch.bool)
        valid[3, 0] = False
        valid[4] = False
        weights = mixer.predict_weights(features, valid, torch.tensor([1, 2, 3, 0, 0]))
        self.assertEqual(weights[:3].argmax(dim=-1).tolist(), [0, 1, 2])
        logits = torch.stack([head.bias for head in heads]).mean(0)
        torch.testing.assert_close(weights[3], logits.masked_fill(~valid[3], -torch.inf).softmax(0))
        torch.testing.assert_close(weights.sum(-1), torch.tensor([1., 1., 1., 1., 0.]))
