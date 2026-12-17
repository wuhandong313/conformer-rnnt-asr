"""Pure CTC loss, best-path decoding, frame batching, and RNN-T isolation."""

import csv
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml

from common import Batch
from conformer_rnnt.ctc import ConformerCTC, ctc_loss_per_utterance, greedy_ctc_decode
from conformer_rnnt.lightning_module import CustomDataset, LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config
from eval import run_eval


class CTCTests(unittest.TestCase):
    def test_best_path_keeps_first_label_and_blank_separated_repeats(self):
        paths = torch.tensor([[0, 0, 3, 0, 1, 1, 2], [3, 3, 3, 0, 1, 2, 0]])
        logits = torch.nn.functional.one_hot(paths, 4).float()
        self.assertEqual(greedy_ctc_decode(logits, torch.tensor([6, 3]), 3), [[0, 0, 1], []])
        self.assertEqual(greedy_ctc_decode(logits[:1], torch.tensor([0]), 3), [[]])
        with self.assertRaisesRegex(ValueError, "length"):
            greedy_ctc_decode(logits[:1], torch.tensor([8]), 3)

    def test_ctc_exact_paths_padding_and_repeated_target_constraints(self):
        loss = torch.nn.CTCLoss(blank=2, reduction="none")
        logits = torch.randn(2, 4, 3, requires_grad=True)
        targets = torch.tensor([[0, 0, 2], [1, 2, 2]], dtype=torch.int32)
        sizes = torch.tensor([2, 1], dtype=torch.int32)
        nll = ctc_loss_per_utterance(loss, logits, torch.tensor([3, 1]), targets, sizes)
        # A repeated token in three frames has exactly one alignment, 0 blank 0.
        logp = logits.log_softmax(-1)
        torch.testing.assert_close(nll[0], -(logp[0, 0, 0] + logp[0, 1, 2] + logp[0, 2, 0]))
        torch.testing.assert_close(nll[1], -logp[1, 0, 1])
        nll.sum().backward()
        self.assertEqual(logits.grad[1, 1:].abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(logits.grad).all())
        with self.assertRaisesRegex(ValueError, "minimum 3"):
            ctc_loss_per_utterance(loss, logits, torch.tensor([2, 1]), targets, sizes)
        with self.assertRaisesRegex(ValueError, "blank"):
            ctc_loss_per_utterance(loss, logits, torch.tensor([3, 3]), targets, torch.tensor([2, 2]))

    def test_frame_and_piece_budgets_do_not_use_joint_tensor_estimate(self):
        records = {"a": ("a", 16000, 1), "b": ("b", 8000, 2), "c": ("c", 4000, 2)}
        base = SimpleNamespace(_walker=list(records), word_index=records)
        with patch.object(CustomDataset, "_apply_numel_guard", side_effect=AssertionError):
            grouped = CustomDataset(base, max_token_limit=4, max_padded_frames=102)
            self.assertEqual(grouped.batches, [[0], [1, 2]])
            grouped = CustomDataset(base, max_token_limit=3, max_padded_frames=102)
            self.assertEqual(grouped.batches, [[0], [1], [2]])
            with self.assertRaisesRegex(ValueError, "exceeds"):
                CustomDataset(base, max_token_limit=4, max_padded_frames=100)

    def test_training_factories_and_checkpoint_boundary(self):
        cfg = yaml.safe_load(Path("configs/server_phone69_460h_offline_native_stride4_none_dim152_s42_e50.yaml").read_text())
        cfg["paths"]["global_stats_path"] = "assets/statistics/global_stats.json"
        cfg["model"].update(decoder="ctc", num_layers_block1=1, num_layers_block2=1)
        cfg.pop("decoding", None)
        with patch("conformer_rnnt.model.Predictor", side_effect=AssertionError), \
                patch("conformer_rnnt.model.Joiner", side_effect=AssertionError), \
                patch("torchaudio.transforms.RNNTLoss", side_effect=AssertionError):
            module = LibriSpeechRNNTModule.from_config(cfg)
            model = conformer_rnnt_model_from_config(cfg)
        self.assertIsInstance(module.model, ConformerCTC)
        self.assertIsInstance(module.loss, torch.nn.CTCLoss)
        self.assertEqual((module.loss.blank, module.beam_width), (69, 0))
        model.load_state_dict(module.model.state_dict(), strict=True)
        batch = Batch(torch.randn(2, 41, 80), torch.tensor([41, 29], dtype=torch.int32),
                      torch.tensor([[0, 0], [12, 69]], dtype=torch.int32),
                      torch.tensor([2, 1], dtype=torch.int32))
        logits, lengths = model(batch.features, batch.feature_lengths)
        self.assertEqual(tuple(logits.shape), (2, 11, 70))
        self.assertEqual(lengths.tolist(), [11, 8])
        with patch.object(module, "log"):
            loss = module.training_step(batch, 0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(module.model.decoder.weight.grad.abs().sum().item(), 0)
        self.assertGreater(module.model.transcriber.input_linear.weight.grad.abs().sum().item(), 0)
        saved = {}
        module.on_save_checkpoint(saved)
        module.on_load_checkpoint(saved)
        with self.assertRaisesRegex(ValueError, "decoder"):
            module.on_load_checkpoint({k: v for k, v in saved.items() if k != "decoder_type"})
        cfg["model"].pop("decoder")
        rnnt = LibriSpeechRNNTModule.from_config(cfg)
        with self.assertRaisesRegex(ValueError, "decoder"):
            rnnt.on_load_checkpoint(saved)

    @unittest.skipUnless(importlib.util.find_spec("sentencepiece"), "Requires word BPE")
    def test_word_wer_uses_ctc_best_path_and_only_valid_frames(self):
        cfg = yaml.safe_load(Path("configs/server_word_960h_offline_stride4_dim152_ctc.yaml").read_text())
        cfg["paths"]["global_stats_path"] = "assets/statistics/global_stats.json"
        module = LibriSpeechRNNTModule.from_config(cfg)
        self.assertEqual(module.model.decoder.out_features, 4001)
        tokens = module.tokenizer.encode("THE THE")
        self.assertEqual(len(tokens), 2)
        self.assertEqual(tokens[0], tokens[1])
        path = torch.tensor([[tokens[0], tokens[0], 4000, tokens[1], 9]])
        logits = torch.nn.functional.one_hot(path, 4001).float()
        batch = Batch(torch.zeros(1, 16, 80), torch.tensor([16]), None, None)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(module.model, "forward", return_value=(logits, torch.tensor([4]))), \
                patch.object(module, "test_dataloader", return_value=[(batch, ["THE THE"])]), \
                patch("conformer_rnnt.lightning_module.RNNTBeamSearch", side_effect=AssertionError):
            output = Path(tmp) / "wer.csv"
            result = run_eval(module, torch.device("cpu"), str(output))
            with output.open() as stream:
                self.assertEqual(next(csv.DictReader(stream))["hyp"], "the the")
        self.assertEqual(result["wer"], 0)
        cfg["decoding"]["beam_width"] = 20
        with self.assertRaisesRegex(ValueError, "greedy"):
            LibriSpeechRNNTModule.from_config(cfg)


if __name__ == "__main__":
    unittest.main()
