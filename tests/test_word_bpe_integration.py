"""Keep the English LibriSpeech route separate from Phone69."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
    import sentencepiece
    import soundfile as sf
    import torch
    import yaml
    from common import Batch, post_process_hypos
    from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
    from conformer_rnnt.model import conformer_rnnt_model_from_config
    from eval import run_eval
    from scripts.data.prepare_word import AUDIO_COUNTS, prepare_subset
    from word_bpe_tokenizer import WordBPETokenizer
    RUNTIME_AVAILABLE = True
except ModuleNotFoundError:
    RUNTIME_AVAILABLE = False


@unittest.skipUnless(RUNTIME_AVAILABLE, "Requires the training and word BPE dependencies")
class WordBPEIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = yaml.safe_load(Path("configs/server_word_960h_offline_stride4_dim152.yaml").read_text())
        self.cfg["paths"].update(dataset_path=str(self.root),
                                 global_stats_path="assets/statistics/global_stats.json")
        self.cfg["data"]["num_workers"] = 0

    def test_word_recipe_uses_official_labels_and_enforces_model(self):
        self.cfg["data"].pop("word_manifest_dir")  # Direct chapter reader fallback.
        model = LibriSpeechRNNTModule.from_config(self.cfg)
        self.assertEqual(model.train_subsets, ["train-clean-100", "train-clean-360", "train-other-500"])
        self.assertEqual(model.val_subsets, ["dev-clean", "dev-other"])
        self.assertEqual(model.test_subsets, ["test-other"])
        self.assertEqual(model.blank_idx, 4000)
        for subset in model.train_subsets + model.val_subsets:
            chapter = self.root / "LibriSpeech" / subset / "3/4"
            chapter.mkdir(parents=True)
            (chapter / "3-4-0000.flac").touch()
            (chapter / "3-4.trans.txt").write_text("3-4-0000 HOW ARE YOU\n")
            (chapter / "3-4-ph.trans.txt").write_text("3-4-0000 ɛ\n")
        self.assertEqual(len(model.train_dataloader().dataset), 3)
        self.assertEqual(len(model.val_dataloader().dataset), 2)
        tokens, lengths = model._extract_labels([(None, 16000, "HOW ARE YOU")])
        ids = tokens[0, :lengths[0]].tolist()
        decoded = post_process_hypos([([4000, 0, 1, *ids, 2, 4000], None, None, 0.0)], model.tokenizer)
        self.assertEqual(decoded[0][0], "how are you")
        ckpt = {}
        model.on_save_checkpoint(ckpt)
        model.on_load_checkpoint(ckpt)
        with self.assertRaisesRegex(ValueError, "word BPE vocabulary"):
            model.on_load_checkpoint({"phone69_tokenizer": {}})
        underlying = conformer_rnnt_model_from_config(self.cfg)
        underlying.load_state_dict(model.model.state_dict(), strict=True)
        self.assertEqual(underlying.joiner.linear.out_features, 4001)
        self.cfg["model"]["num_symbols"] = 69
        for factory in [LibriSpeechRNNTModule.from_config, conformer_rnnt_model_from_config]:
            with self.assertRaisesRegex(ValueError, "does not match"):
                factory(self.cfg)

    def test_indexed_batches_respect_actual_duration_and_preserve_every_example(self):
        subset = "train-other-500"
        chapter = self.root / "LibriSpeech" / subset / "3/4"
        chapter.mkdir(parents=True)
        (chapter / "3-4.trans.txt").write_text("3-4-0000 IT\n3-4-0001 IT\n")
        for i in range(2):
            sf.write(str(chapter / f"3-4-000{i}.flac"), np.zeros(16000), 16000)
        index = self.root / "word_960h"
        tokenizer = WordBPETokenizer()
        with patch.dict(AUDIO_COUNTS, {subset: 2}):
            prepare_subset(self.root, subset, index, tokenizer, workers=1)
        # Each file has 101 centered Mel frames and ceil(101 / 4) = 26 outputs.
        one = 26 * (len(tokenizer.encode("IT")) + 1) * 4001
        self.cfg["data"].update(train_subset=subset, rnnt_numel_limit=2 * one)
        model = LibriSpeechRNNTModule.from_config(self.cfg)
        custom = model.train_dataloader().dataset.datasets[0]
        self.assertEqual(custom.batches, [[0], [1]])
        self.assertEqual(custom.base_dataset.get_metadata(0)[2], "it")
        self.assertEqual(model._valid_collate_fn(custom[0]).feature_lengths.tolist(), [101])
        model.rnnt_numel_limit = one
        with self.assertRaisesRegex(ValueError, "exceeds"):
            model.train_dataloader()
        with (index / f"{subset}.jsonl").open("ab") as stream:
            stream.write((index / f"{subset}.jsonl").read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            model.train_dataloader()

    def test_rejects_phone_files_and_lost_boundaries(self):
        for key, value in [("transcript_suffix", "-ph"), ("strip_spaces", True)]:
            with self.subTest(key=key), patch.dict(self.cfg["data"], {key: value}):
                with self.assertRaisesRegex(ValueError, key):
                    LibriSpeechRNNTModule.from_config(self.cfg)

    def test_wer_uses_words_and_corpus_denominator(self):
        class FakeModel(torch.nn.Module):
            tokenizer_type = "word_bpe"
            tokenizer = WordBPETokenizer()
            _mel_kwargs = {"hop_length": 160, "sample_rate": 16000}

            def test_dataloader(self):
                batch = Batch(None, torch.tensor([100]), None, None)
                return [(batch, ["HELLO"]), (batch, ["HELLO MY FRIEND"])]

            def forward(self, batch):
                return "hello"

        result = run_eval(FakeModel(), torch.device("cpu"), str(self.root / "wer.csv"))
        self.assertEqual(result["wer"], 0.5)
        self.assertEqual((result["word_errors"], result["reference_words"]), (2, 4))
        self.assertNotIn("per", result)
        with self.assertRaisesRegex(ValueError, "WER"):
            run_eval(FakeModel(), torch.device("cpu"), metric="per")


if __name__ == "__main__":
    unittest.main()
