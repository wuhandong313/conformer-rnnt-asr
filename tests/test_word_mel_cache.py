"""Check shard integrity and the boundary between cached and random transforms."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from scripts.data.cache_word_mel import prepare
from word_bpe_tokenizer import WordBPETokenizer


@unittest.skipUnless(importlib.util.find_spec("sentencepiece") and importlib.util.find_spec("soundfile"),
                     "Requires English audio dependencies")
class WordMelCacheTests(unittest.TestCase):
    def test_shard_integrity_and_stochastic_masks(self):
        import soundfile as sf

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "word_960h"
            manifest.mkdir()
            subset = "dev-clean"
            chapter = root / "LibriSpeech" / subset / "1" / "2"
            chapter.mkdir(parents=True)
            tokenizer = WordBPETokenizer()
            rng = np.random.default_rng(4)
            records = []
            for i, samples in enumerate((31999, 16160, 21097)):
                uid = f"1-2-{i:04d}"
                sf.write(chapter / (uid + ".flac"), rng.normal(0, 0.1, samples), 16000)
                records.append(dict(id=uid, text="these are words", num_samples=samples,
                                    num_pieces=len(tokenizer.encode("these are words"))))
            index = "".join(json.dumps(r) + "\n" for r in records).encode()
            (manifest / f"{subset}.jsonl").write_bytes(index)
            summary = dict(subset=subset, tokenizer_sha256=tokenizer.fingerprint,
                           utterances=len(records), sha256=hashlib.sha256(index).hexdigest())
            (manifest / f"{subset}.json").write_text(json.dumps(summary))
            cfg = yaml.safe_load(Path("configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_bf16_f192k_ssd_batched_s42_earlystop.yaml").read_text())
            cfg["paths"].update(dataset_path=directory, global_stats_path="assets/statistics/global_stats.json",
                                from_checkpoint=None)
            cache = root / "cache"
            cfg["data"].update(train_subset=[subset], val_subset=[subset], test_subset=subset, num_workers=0,
                               word_mel_cache_dir=str(cache))
            with patch.dict(cfg["trainer"], precision="32-true"), self.assertRaisesRegex(ValueError, "bf16"):
                LibriSpeechRNNTModule.from_config(cfg)
            prepare(cfg, cache, [subset], workers=1)
            cached = LibriSpeechRNNTModule.from_config(cfg)
            del cfg["data"]["word_mel_cache_dir"]
            live = LibriSpeechRNNTModule.from_config(cfg)
            val = next(iter(live.val_dataloader()))
            torch.manual_seed(6)
            train = next(iter(live.train_dataloader()))
            with patch.object(cached, "_get_mel_transform", side_effect=AssertionError), \
                    patch("conformer_rnnt.lightning_module._load_waveform", side_effect=AssertionError):
                actual = next(iter(cached.val_dataloader()))
                torch.manual_seed(6)
                augmented = next(iter(cached.train_dataloader()))
                again = next(iter(cached.train_dataloader()))
                test_batch, words = next(iter(cached.test_dataloader()))
            for ref, result in [(val, actual), (train, augmented)]:
                torch.testing.assert_close(ref.features.bfloat16().float(), result.features, rtol=0, atol=0)
                for a, b in zip(ref[1:], result[1:]):
                    torch.testing.assert_close(a, b)
            self.assertFalse(torch.equal(again.features, augmented.features))
            self.assertEqual(words, ["these are words"])
            self.assertEqual(test_batch.features.shape, (1, 200, 80))
            shard = next(cache.glob("*/*/*.bf16"))
            original = shard.read_bytes()
            shard.write_bytes(original[:-2])
            with self.assertRaisesRegex(ValueError, "Truncated"):
                cached.val_dataloader()
            prepare(cfg, cache, [subset], workers=1)
            self.assertEqual(shard.read_bytes(), original)
            cached._mel_kwargs["hop_length"] += 1
            with self.assertRaises(FileNotFoundError):
                cached.val_dataloader()
