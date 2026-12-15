import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from conformer_rnnt.checkpoint_utils import initialize_phone69_weights
from conformer_rnnt.compression.segment_attention import SegmentAttention
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from scripts.evaluation.theoretical_phone69_macs import encoder_macs, projected_trace


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "configs/server_phone69_460h_offline_native_stride4_none_dim152_s42_e50.yaml"
TARGET = ROOT / "configs/server_phone69_460h_offline_stride4_fixed4_attention_dim152_ft_s42_e20.yaml"


class StrideWarmStartTests(unittest.TestCase):
    def test_fixed4_recipe_budget(self):
        cfg = yaml.safe_load(TARGET.read_text())
        self.assertIsNone(cfg["paths"]["from_checkpoint"])
        self.assertEqual(cfg["paths"]["initial_weights"]["transform"], "widen_stride_ffn")
        model = cfg["model"]
        self.assertEqual(model["compression"]["stages"], [])
        trace = projected_trace(model, 3001, [])
        self.assertEqual(trace["layer_frames"], [751] * 10)
        self.assertEqual(trace["attention_segments"], [188] * 10)
        total = sum(encoder_macs(model, trace).values())
        self.assertEqual(total, 5_211_830_112)
        self.assertLess(abs(total / 5_209_576_320 - 1), 0.001)

    def test_transfer_preserves_network_with_same_attention(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmp:
            stats = Path(tmp) / "stats.json"
            stats.write_text(json.dumps(dict(mean=[0.0] * 80, invstddev=[1.0] * 80)))

            def build(recipe):
                cfg = yaml.safe_load(recipe.read_text())
                cfg["paths"].update(global_stats_path=str(stats), dataset_path=tmp)
                return LibriSpeechRNNTModule.from_config(cfg).eval()

            source = build(SOURCE)
            target = build(TARGET)
            ckpt = dict(state_dict=source.state_dict(), hyper_parameters=dict(source.hparams), global_step=42)
            source.on_save_checkpoint(ckpt)
            path = Path(tmp) / "source.ckpt"

            def save():
                torch.save(ckpt, path)
                return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

            info = save()
            with self.assertRaises(ValueError):
                initialize_phone69_weights(target, info)
            with self.assertRaises(ValueError):
                initialize_phone69_weights(target, dict(info, transform="unknown"))
            result = initialize_phone69_weights(target, dict(info, transform="widen_stride_ffn"))
            self.assertEqual((result["source_step"], result["source_ffn_dim"], result["target_ffn_dim"]),
                             (42, 512, 822))
            for name, value in source.state_dict().items():
                if not name.startswith("model.transcriber.conformer"):
                    self.assertTrue(torch.equal(value, target.state_dict()[name]), name)

            # Hold the pooling rule constant so only remapping and widening are tested.
            encoder = source.model.transcriber
            for block in (encoder.conformer1, encoder.conformer2):
                for layer in block.conformer_layers:
                    layer.self_attn = SegmentAttention(layer.self_attn, segment_size=4)
            encoder.eval()  # Newly attached attention modules otherwise still apply dropout.
            x, lengths = torch.randn(2, 123, 80), torch.tensor([123, 81])
            with torch.no_grad():
                expected, sizes = encoder(x, lengths)
                actual, output_lengths = target.model.transcriber(x, lengths)
            self.assertEqual(sizes.tolist(), [31, 21])
            torch.testing.assert_close(output_lengths, sizes)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            ckpt["offline_native_definition"] = dict(ckpt["offline_native_definition"], stride=2)
            with self.assertRaises(ValueError):
                initialize_phone69_weights(target, dict(save(), transform="widen_stride_ffn"))
