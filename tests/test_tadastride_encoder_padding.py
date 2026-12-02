import copy
import unittest

import torch

from conformer_rnnt.compression.tadastride import TadaStrideEncoder


def small_encoder():
    return TadaStrideEncoder(
        stride=4, sigma_square=5.0, input_dim=4, output_dim=8, right_context_length=0,
        time_reduction_input_dim=8, time_reduction_stride=1, num_heads=2, ffn_dim=16,
        num_layers_block1=1, num_layers_block2=1, dropout=0, depthwise_conv_kernel_size=3,
        compression_filter="none", sequence_mode="offline",
    )


class TadaStrideEncoderPaddingTests(unittest.TestCase):
    def check_training_padding(self, device):
        torch.manual_seed(407)
        compact_model = small_encoder().to(device).train()
        with torch.no_grad():
            compact_model.aligner.score.weight.normal_(0, 0.9)
        padded_model = copy.deepcopy(compact_model)
        lengths = torch.tensor([49, 31, 1], dtype=torch.int32, device=device)
        valid = torch.arange(64, device=device)[None, :] < lengths[:, None]
        frames = torch.randn(3, 64, 4, device=device)
        compact = frames[:, :49].masked_fill(~valid[:, :49, None], 0).requires_grad_()
        padded = frames.masked_fill(~valid[:, :, None], torch.nan).requires_grad_()

        encoded, out_lengths, penalty = compact_model.forward_with_penalty(compact, lengths)
        actual, actual_lengths, actual_penalty = padded_model.forward_with_penalty(padded, lengths)
        self.assertEqual(actual.shape, (3, 13, 8))
        self.assertEqual(actual_lengths.tolist(), [13, 8, 1])
        torch.testing.assert_close(actual_lengths, out_lengths)
        torch.testing.assert_close(actual, encoded)
        torch.testing.assert_close(actual_penalty, penalty)
        self.assertEqual(actual_penalty[-1].item(), 0)

        weights = torch.randn_like(encoded)
        ((encoded * weights).sum() + penalty.sum()).backward()
        ((actual * weights).sum() + actual_penalty.sum()).backward()
        self.assertGreater(compact_model.aligner.score.weight.grad.abs().sum().item(), 0)
        torch.testing.assert_close(padded.grad[:, :49], compact.grad)
        self.assertEqual(padded.grad[~valid].count_nonzero().item(), 0)
        for (name, parameter), (_, reference) in zip(
            padded_model.named_parameters(), compact_model.named_parameters()
        ):
            with self.subTest(parameter=name):
                torch.testing.assert_close(parameter.grad, reference.grad)

    def test_padded_training_cpu(self):
        self.check_training_padding("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is unavailable")
    def test_padded_training_mps(self):
        self.check_training_padding("mps")

    def test_forward_and_infer_use_valid_frames_for_alignment_and_attention(self):
        model = small_encoder().eval()
        for valid_lengths in ([48, 39], [1]):
            with self.subTest(lengths=valid_lengths), torch.inference_mode():
                frames = torch.randn(len(valid_lengths), 64, 4)
                lengths = torch.tensor(valid_lengths)
                tight, expected_lengths = model(frames[:, :max(valid_lengths)], lengths)
                widths = []

                def capture_width(_module, args):
                    widths.append(args[0].shape[1])

                with (
                    model.aligner.register_forward_pre_hook(capture_width),
                    model.conformer1.register_forward_pre_hook(capture_width),
                ):
                    actual, actual_lengths, state = model.infer(frames, lengths)
                self.assertEqual(widths, [max(valid_lengths), (max(valid_lengths) + 3) // 4])
                self.assertEqual(state, [])
                torch.testing.assert_close(actual_lengths, expected_lengths)
                torch.testing.assert_close(actual, tight)
