import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from scripts.evaluation import eval_phone69_paper_control as paper_eval


class PaperControlEvalProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = paper_eval.load_manifest()
        cls.stats = paper_eval.ARCHIVE / "inputs/global_stats.json"

    def recipe(self, name="tadastride_s4"):
        path = paper_eval.ROOT / "configs" / f"phone69_460h_{name}_s42.yaml"
        cfg = yaml.safe_load(path.read_text())
        cfg["paths"]["global_stats_path"] = str(self.stats)
        return cfg

    def test_official_frontend_for_both_controls_and_implicit_defaults(self):
        for name in ("tadastride_s4", "atome_ratio010"):
            with self.subTest(name=name):
                cfg = self.recipe(name)
                for key in ("n_fft", "sample_rate", "n_mels"):
                    del cfg["data"][key]
                module, details = paper_eval.build_evaluation_module(cfg, self.manifest)
                mel = module._get_mel_transform()
                self.assertEqual((mel.sample_rate, mel.n_fft, mel.n_mels, mel.hop_length),
                                 (16000, 400, 80, 160))
                self.assertEqual(details["global_stats_sha256"], paper_eval.sha(self.stats))

    def test_tadastride_30s_cost_with_new_and_legacy_backend_configs(self):
        for width, expected in ((128, 4516489728), (208, 8101223008)):
            for backend in (None, "tadastride_dense"):
                with self.subTest(width=width, backend=backend):
                    model = self.recipe()["model"]
                    model["time_reduction_input_dim"] = width
                    model["compression"] = {"filter": "none"}
                    if backend:
                        model["compression"]["execution_backend"] = backend
                    report = paper_eval.reference_cost(model, paper_eval.mel_frames(30), {})
                    costs = report["encoder_components_macs"]
                    self.assertEqual(report["output_frames"], 751)
                    self.assertEqual(costs["stride_scores"], 3001 * 80)
                    self.assertEqual(costs["dense_alignment"], 751 * 3001 * 80)
                    self.assertEqual(sum(costs.values()), expected)

    def test_legacy_controls_cannot_be_reported_as_plain_stride(self):
        from scripts.evaluation.eval_phone69_placement_checkpoint import evaluation_layout
        from scripts.evaluation.theoretical_phone69_macs import stages

        for name in ("tadastride_s4", "atome_unmerged", "atome_ratio010"):
            with self.subTest(name=name):
                model = self.recipe(name)["model"]
                model["compression"] = {"filter": "none"}
                with self.assertRaisesRegex(ValueError, "eval_phone69_paper_control"):
                    evaluation_layout({"stride": 1}, model)
                with self.assertRaisesRegex(ValueError, "eval_phone69_paper_control"):
                    stages(model)

    def test_equivalent_json_produces_identical_normalized_features(self):
        cfg = self.recipe()
        wave = torch.linspace(-0.5, 0.5, 1001).unsqueeze(0)
        frozen, _ = paper_eval.build_evaluation_module(cfg, self.manifest)
        expected, lengths = frozen._valid_extract_features([(wave,)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "different-format.json"
            path.write_text(json.dumps(json.loads(self.stats.read_bytes()), indent=1, sort_keys=True))
            cfg["paths"]["global_stats_path"] = str(path)
            module, details = paper_eval.build_evaluation_module(cfg, self.manifest)
            actual, actual_lengths = module._valid_extract_features([(wave,)])
            self.assertEqual(details["configured_global_stats_sha256"], paper_eval.sha(path))
            self.assertNotEqual(details["configured_global_stats_sha256"], details["global_stats_sha256"])
            torch.testing.assert_close(actual_lengths, lengths)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_rejects_changed_malformed_and_missing_normalization(self):
        cfg = self.recipe()
        original = json.loads(self.stats.read_bytes())
        cases = [(key, value) for key in ("mean", "invstddev") for value in
                 ([0] * 80, original[key][:-1], [float("nan")] + original[key][1:],
                  [str(original[key][0])] + original[key][1:], None)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "modified.json"
            cfg["paths"]["global_stats_path"] = str(path)
            for key, value in cases:
                with self.subTest(key=key, first=value[0] if value else None):
                    altered = dict(original)
                    if value is None:
                        del altered[key]
                    else:
                        altered[key] = value
                    path.write_text(json.dumps(altered))
                    with self.assertRaisesRegex(ValueError, f"Normalization {key}"):
                        paper_eval.build_evaluation_module(cfg, self.manifest)

    def test_actual_mel_parameters_must_match_including_omitted_hop(self):
        for key, value in (("n_fft", 320), ("sample_rate", 8000), ("n_mels", 64),
                           ("hop_length", 320), ("hop_length", None)):
            with self.subTest(key=key, value=value):
                cfg = self.recipe()
                if value is None:
                    del cfg["data"][key]
                else:
                    cfg["data"][key] = value
                with self.assertRaisesRegex(ValueError, f"requires {key}="):
                    paper_eval.build_evaluation_module(cfg, self.manifest)

    def test_frozen_config_and_stats_must_match_manifest_checksums(self):
        baseline = self.manifest["primary_baseline"]
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)
            for name in (f"{baseline}/config.yaml", "inputs/global_stats.json"):
                (archive / name).parent.mkdir(parents=True)
                shutil.copyfile(paper_eval.ARCHIVE / name, archive / name)
            cfg = self.recipe()
            with patch.object(paper_eval, "ARCHIVE", archive):
                for name in (f"{baseline}/config.yaml", "inputs/global_stats.json"):
                    with self.subTest(name=name):
                        path = archive / name
                        original = path.read_bytes()
                        path.write_bytes(original + b"\n")
                        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                            paper_eval.build_evaluation_module(cfg, self.manifest)
                        path.write_bytes(original)

    def test_cli_rejects_fake_stats_and_wrong_fft_before_decoding_or_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fake = tmp / "unit-normalization.json"
            fake.write_text(json.dumps({"mean": [0.0] * 80, "invstddev": [1.0] * 80}))
            cfg = self.recipe()
            bad_stats = copy.deepcopy(cfg)
            bad_stats["paths"]["global_stats_path"] = str(fake)
            cfg["data"]["n_fft"] = 320
            for invalid, message in ((bad_stats, "Normalization mean"), (cfg, "requires n_fft=400")):
                with self.subTest(message=message):
                    config = tmp / "invalid.yaml"
                    config.write_text(yaml.safe_dump(invalid))
                    out = tmp / "unverified.json"
                    command = [sys.executable, paper_eval.__file__, str(config), "--checkpoint",
                               str(tmp / "unopened.ckpt"), "--out", str(out), "--max-utts", "1"]
                    result = subprocess.run(command, cwd=paper_eval.ROOT, capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("ValueError:", result.stderr.splitlines()[-1])
                    self.assertIn(message, result.stderr.splitlines()[-1])
                    self.assertFalse(out.exists())
