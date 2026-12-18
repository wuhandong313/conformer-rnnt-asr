"""Projected Gate7 training and reuse of acoustic shards with independent phone labels."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from common import Batch
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config
from conformer_rnnt.position_encoding import MelRotaryPositions
from scripts.data.cache_word_mel import prepare
from word_bpe_tokenizer import WORD_MODEL_SHA256


RECIPE = Path(
    "configs/server_phone69_460h_projected_gate7_h64_c75_full_attention_rope_mel_"
    "l10_d128_rnnt_cached_t6500_s42_e50.yaml"
)


class ProjectedPhoneTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)
        self.cfg = yaml.safe_load(RECIPE.read_text())
        self.cfg["paths"]["global_stats_path"] = "assets/statistics/global_stats.json"

    def test_phone_loss_and_origins_reach_all_ten_layers(self):
        module = LibriSpeechRNNTModule.from_config(self.cfg)
        self.assertEqual((module.decoder_type, module.blank_idx, module.beam_width), ("rnnt", 69, 20))
        self.assertEqual(module.train_subsets, ["train-clean-100", "train-clean-360"])
        self.assertEqual((module.val_subsets, module.test_subsets), (["dev-clean"], ["test-clean"]))
        self.assertIsNone(self.cfg["paths"]["from_checkpoint"])
        self.assertNotIn("segment_attention", self.cfg["model"])
        gate, = module.model.transcriber.compression.stages
        self.assertEqual(gate.candidate_fraction, 0.75)
        self.assertEqual(gate.shared[0].weight.shape, (64, 7 * 128))
        batch = Batch(torch.randn(3, 158, 80), torch.tensor([158, 121, 86], dtype=torch.int32),
                      torch.tensor([[1, 4, 3], [8, 8, 69], [5, 69, 69]], dtype=torch.int32),
                      torch.tensor([3, 2, 1], dtype=torch.int32))
        outputs = []
        gate.register_forward_hook(lambda layer, inputs, out: outputs.append(out))
        with patch.object(module, "log"), patch.object(
            MelRotaryPositions, "rotate_dense", autospec=True, side_effect=MelRotaryPositions.rotate_dense,
        ) as rotate:
            loss = module.training_step(batch, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        (_, lengths, centers), = outputs
        width = int(lengths.max())
        self.assertEqual(rotate.call_count, 10)
        for call in rotate.call_args_list:
            rotary, q, k = call.args
            self.assertEqual(q.shape, (3, 8, width, 16))
            self.assertEqual(q.shape, k.shape)
            torch.testing.assert_close(rotary.query_phases[0][:, 0, :, 0], centers[:, :width].float().cos())
        for head in (gate.score_head, gate.weight_head):
            self.assertGreater(head[0].weight.grad.norm().item(), 0)
        for layer in module.model.transcriber.conformer_blocks[0].conformer_layers:
            grad = layer.self_attn.in_proj_weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
        model = conformer_rnnt_model_from_config(self.cfg)
        model.load_state_dict(module.model.state_dict(), strict=True)
        checkpoint = {}
        module.on_save_checkpoint(checkpoint)
        module.on_load_checkpoint(checkpoint)
        self.assertEqual(checkpoint["offline_native_definition"]["position_encoding"], "rope_mel")

    def test_cache_preserves_phones_batches_and_raw_test_audio(self):
        import soundfile as sf

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chapter = root / "LibriSpeech/dev-clean/1/2"
            chapter.mkdir(parents=True)
            manifest = root / "word_960h"
            manifest.mkdir()
            rows, phones = [], []
            for i, text in enumerate(("B AH0 spn", "AH1 D T", "AH2")):
                uid = f"1-2-{i:04d}"
                samples = 21000 - 2000 * i
                sf.write(chapter / f"{uid}.flac", (torch.randn(samples) * .1).numpy(), 16000)
                rows.append(dict(id=uid, text="unrelated", num_samples=samples, num_pieces=1))
                phones.append(f"{uid} {text}\n")
            ph = chapter / "1-2-ph.trans.txt"
            ph.write_text("".join(reversed(phones)))
            raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
            (manifest / "dev-clean.jsonl").write_bytes(raw)
            meta = dict(subset="dev-clean", utterances=3, sha256=hashlib.sha256(raw).hexdigest(),
                        tokenizer_sha256=WORD_MODEL_SHA256)
            (manifest / "dev-clean.json").write_text(json.dumps(meta))
            cache = root / "cache"
            self.cfg["paths"]["dataset_path"] = directory
            data = self.cfg["data"]
            data.update(train_subset="dev-clean", test_subset="dev-clean", num_workers=0, max_token_limit=5)
            data["phone69_mel_cache"]["root"] = str(cache)
            prepare(self.cfg, cache, ["dev-clean"], workers=1)
            cached = LibriSpeechRNNTModule.from_config(self.cfg)
            del data["phone69_mel_cache"]
            live = LibriSpeechRNNTModule.from_config(self.cfg)
            expected = list(live.val_dataloader())
            with patch.object(cached, "_get_mel_transform", side_effect=AssertionError), \
                    patch("conformer_rnnt.lightning_module._load_waveform", side_effect=AssertionError):
                actual = list(cached.val_dataloader())
                torch.manual_seed(2)
                augmented = list(cached.train_dataloader())
            self.assertEqual(len(expected), 2)
            self.assertEqual(len(expected), len(actual))
            for a, b in zip(expected, actual):
                torch.testing.assert_close(a.features.bfloat16().float(), b.features, rtol=0, atol=0)
                torch.testing.assert_close(a[1:], b[1:])
            torch.manual_seed(2)
            for a, b in zip(live.train_dataloader(), augmented):
                torch.testing.assert_close(a.features.bfloat16().float(), b.features, rtol=0, atol=0)
                torch.testing.assert_close(a[1:], b[1:])
            a, ref = next(iter(cached.test_dataloader()))
            b, _ = next(iter(live.test_dataloader()))
            self.assertEqual(ref, ["B AH0 spn"])
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            ph.write_text(phones[0])
            with self.assertRaisesRegex(ValueError, "labels and Mel cache"):
                cached.val_dataloader()
            ph.write_text("".join(phones + phones[:1]))
            with self.assertRaisesRegex(ValueError, "duplicate Phone69"):
                cached.val_dataloader()
