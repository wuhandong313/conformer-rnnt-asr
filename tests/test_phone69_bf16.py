"""FP32 transducer loss, compact mixed-precision joiner and L1 Gate7 planning."""

from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

from common import Batch
from conformer_rnnt.compression.coverage_gate import CoverageGate
from conformer_rnnt.joiner import Joiner
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config


class Phone69MixedPrecisionTests(unittest.TestCase):
    def test_joiner_reuses_sum_and_preserves_inputs_and_gradients(self):
        torch.manual_seed(19)
        joiner = Joiner(16, 70)
        src = torch.randn(3, 12, 16, requires_grad=True)
        tgt = torch.randn(3, 7, 16, requires_grad=True)
        before = src.clone(), tgt.clone()
        times, phones = torch.tensor([12, 9, 7]), torch.tensor([7, 4, 3])
        for bf16 in (False, True):
            seen = []
            hook = joiner.activation.register_forward_hook(
                lambda layer, x, y: seen.append((x[0].dtype, x[0].data_ptr() == y.data_ptr())))
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                actual, t, u = joiner(src, times, tgt, phones)
                dtype = torch.bfloat16 if bf16 else torch.float32
                expected = joiner.linear(torch.relu(src.to(dtype)[:, :, None] + tgt.to(dtype)[:, None, :]))
            hook.remove()
            self.assertEqual(seen, [(dtype, True)])
            self.assertIs(t, times)
            self.assertIs(u, phones)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close((src, tgt), before)
            inputs = (src, tgt, *joiner.parameters())
            torch.testing.assert_close(torch.autograd.grad(actual.float().sum(), inputs),
                                       torch.autograd.grad(expected.float().sum(), inputs))

    def test_batched_dual_head_matches_sampling_anchors_lengths_and_gradients(self):
        torch.manual_seed(11)
        dims = dict(hidden_dim=64, score_head_dim=16, weight_head_dim=32)
        old = CoverageGate(16, 0.75, dual_head=dims)
        new = CoverageGate(16, 0.75, dual_head=dims, batched_plan=True)
        new.load_state_dict(old.state_dict(), strict=True)
        lengths = torch.tensor([161, 85, 66, 12, 2, 1, 0], dtype=torch.int32)
        data = torch.randn(len(lengths), 161, 16)
        data[1, 11:28] = 0
        data[2] = 1
        for training in (False, True):
            def run(gate):
                torch.manual_seed(33)
                gate.train(training)
                gate.record_indices = True
                x = data.clone().requires_grad_()
                y, n = gate(x, lengths)
                objective = y.square().sum()
                if training:
                    objective = objective + gate.policy_log_prob.sum()
                grad = torch.autograd.grad(objective, (x, *gate.parameters()), allow_unused=True)
                return y, n, gate.policy_log_prob, grad

            reference = run(old)
            with patch("conformer_rnnt.compression.coverage_gate.coverage_plan", side_effect=AssertionError):
                actual = run(new)
            torch.testing.assert_close(actual, reference)
            for key in ("last_candidate_lengths", "last_anchor_lengths", "last_lengths", "last_indices"):
                self.assertEqual(getattr(new, key), getattr(old, key))
            self.assertEqual(actual[0].shape[1], int(actual[1].max()))
            self.assertEqual(actual[3][0][1, 85:].count_nonzero(), 0)
        for time in (0, 1):
            n = lengths.clamp_max(time)
            torch.testing.assert_close(new(data[:, :time], n), old(data[:, :time], n))
        with self.assertRaises(ValueError):
            new(data, lengths + 1)

    def test_mask_reuse_matches_torchaudio_blocks_with_ragged_batches(self):
        def original_block(block, x, padding):
            return block(x, (~padding).sum(1))[0]

        for family, mixed in (("gate7", True), ("stride4", True), ("stride4", False)):
            with self.subTest(family=family, mixed=mixed):
                torch.manual_seed(53)
                path = Path(f"configs/server_phone69_460h_depth_{family}_d128_l08_s42_e80.yaml")
                encoder = conformer_rnnt_model_from_config(yaml.safe_load(path.read_text())).transcriber.eval()
                x = torch.randn(3, 159, 80, requires_grad=True)
                n = torch.tensor([159, 123, 69], dtype=torch.int32)
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed):
                    with patch("conformer_rnnt.encoder._masked_conformer", original_block), \
                            patch("conformer_rnnt.staged_encoder._masked_conformer", original_block):
                        ref, sizes = encoder(x, n)
                    with patch("torchaudio.models.conformer._lengths_to_padding_mask", side_effect=AssertionError):
                        out, actual = encoder(x, n)
                torch.testing.assert_close((out, actual), (ref, sizes), rtol=0, atol=0)
                dx, = torch.autograd.grad(out.float().square().sum(), x)
                baseline, = torch.autograd.grad(ref.float().square().sum(), x)
                torch.testing.assert_close(dx, baseline)
                self.assertEqual(dx[2, 69:].count_nonzero(), 0)

    def test_fp32_gate7_reuses_the_single_length_transfer_for_diagnostics(self):
        path = Path("configs/server_phone69_460h_depth_gate7_d128_l08_s42_e80.yaml")
        encoder = conformer_rnnt_model_from_config(yaml.safe_load(path.read_text())).transcriber.eval()
        lengths = torch.tensor([159, 81, 33], dtype=torch.int32)
        shapes = []
        tolist = torch.Tensor.tolist

        def trace(tensor):
            shapes.append(tuple(tensor.shape))
            return tolist(tensor)

        with torch.no_grad(), patch.object(torch.Tensor, "tolist", trace):
            _, sizes = encoder(torch.randn(3, 159, 80), lengths)
        self.assertEqual(shapes, [(4, 3)])
        stats = encoder.compression.last_lengths
        for key in ("input", "encoder_input"):
            self.assertEqual(stats[key], lengths.tolist())
        self.assertEqual(stats["output"], sizes.tolist())

    def test_both_families_use_real_fp32_loss_and_receive_gradients(self):
        for family in ("gate7", "stride4"):
            with self.subTest(family=family):
                torch.manual_seed(42)
                path = Path(f"configs/server_phone69_460h_depth_{family}_d128_l08_s42_e80.yaml")
                cfg = yaml.safe_load(path.read_text())
                cfg["paths"]["global_stats_path"] = "assets/statistics/global_stats.json"
                module = LibriSpeechRNNTModule.from_config(cfg)
                batch = Batch(
                    torch.randn(3, 147, 80), torch.tensor([147, 121, 93], dtype=torch.int32),
                    torch.tensor([[1, 4, 3], [8, 8, 69], [5, 3, 69]], dtype=torch.int32),
                    torch.tensor([3, 2, 2], dtype=torch.int32),
                )
                seen = []

                def check_loss(layer, args, output):
                    seen.append((args[0].dtype, args[0].is_contiguous(), output.dtype))

                module.loss.register_forward_hook(check_loss)
                with patch.object(module, "log"), torch.autocast("cpu", dtype=torch.bfloat16):
                    loss = module.training_step(batch, 0)
                self.assertEqual(module.last_rnnt_dtypes, (torch.bfloat16, torch.float32))
                self.assertEqual(loss.dtype, torch.float32)
                self.assertTrue(loss.isfinite())
                loss.backward()
                for name, p in module.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(p.grad.isfinite().all(), name)
                if family == "gate7":
                    mixer = module.model.transcriber.compression.stages[0].mixer
                    for head in (mixer.weight_head, mixer.score_head):
                        self.assertGreater(head[0].weight.grad.norm().item(), 0)
                module.optimizer.step()
                module.eval()
                with torch.no_grad(), patch.object(module, "log"), torch.autocast("cpu", dtype=torch.bfloat16):
                    val = module.validation_step(batch, 0)
                self.assertTrue(val.isfinite())
                self.assertEqual(seen, [(torch.float32, True, torch.float32)] * 2)
                with torch.no_grad(), patch.object(module, "log"):
                    self.assertTrue(module.validation_step(batch, 0).isfinite())
                self.assertEqual(module.last_rnnt_dtypes, (torch.float32, torch.float32))
