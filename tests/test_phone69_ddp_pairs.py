"""Local CPU verification for the D128 rerun and four D96 pairs."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from scripts.server import phone69_ddp_queue as queue


class PairedDepthTests(unittest.TestCase):
    def test_recipes_match_main_protocol_and_run_forward(self):
        expected = [('gate7', 128, 12)] + [
            (method, 96, depth) for depth in (6, 8, 10, 12) for method in ('stride4', 'gate7')
        ]
        self.assertEqual(len(set(queue.PAIRED_RECIPES)), len(expected))
        reference = yaml.safe_load(queue.RECIPES[1].read_text())
        out = Path(reference['paths']['exp_dir']).parents[1] / queue.PAIRED_OUT.name
        jobs = queue.plan(out, queue.PAIRED_RECIPES, 8300)
        for (recipe, cfg, folder, _), (method, width, depth) in zip(jobs, expected):
            with self.subTest(recipe=recipe):
                gate = method == 'gate7'
                name = f'server_phone69_460h_depth_{method}_d{width}_l{depth:02d}_b8300_s42_e80_ddp4.yaml'
                self.assertEqual(recipe, Path('configs') / out.name / name)
                source = Path(f'configs/server_phone69_460h_depth_{method}_d128_l12_b8300_s42_e80.yaml')
                ref = yaml.safe_load(source.read_text())
                ref['paths'] = dict(reference['paths'], exp_dir=str(folder))
                ref['data'].update(num_workers=4, phone69_mel_cache=reference['data']['phone69_mel_cache'])
                ref['trainer'].update(strategy='ddp', devices=4, sync_batchnorm=True, split_phone69_batches=True)
                model = ref['model']
                model.update(num_heads=width // 16, ffn_dim=4 * width,
                             time_reduction_input_dim=width if gate else width // 4)
                model['num_layers' if gate else 'num_layers_block2'] = depth if gate else depth - 2
                self.assertEqual(cfg, ref)
                self.assertEqual(cfg['training']['learning_rate'], 0.0005)
                self.assertEqual(cfg['training']['warmup_steps'], 10000)
                cfg['paths']['global_stats_path'] = 'assets/statistics/global_stats.json'
                module = LibriSpeechRNNTModule.from_config(cfg).eval()
                self.assertEqual(module.offline_native_definition['layers'],
                                 [1, depth - 1] if gate else [2, depth - 2])
                with torch.no_grad():
                    logits, sizes, _, _ = module.model(
                        torch.randn(2, 53, 80), torch.tensor([53, 39]),
                        torch.randint(0, 69, (2, 6)), torch.tensor([6, 4]))
                self.assertEqual(logits.shape[2:], (6, 70))
                self.assertTrue(torch.isfinite(logits).all() and (sizes > 0).all())

    def test_serial_job_order_and_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'queue'
            jobs = [(p, yaml.safe_load(p.read_text()), out / p.stem, queue.sha(p))
                    for p in queue.PAIRED_RECIPES]

            def launch(recipe, cfg, folder, digest, devices, commit, state):
                self.assertEqual(devices, ['GPU-4', 'GPU-5', 'GPU-6', 'GPU-7'])
                self.assertEqual(queue.read_json(out / 'queue_state.json')['active'], str(recipe))
                return dict(config=str(recipe), epoch=40, global_step=40 * 1980)

            with (patch.object(queue, 'PAIRED_OUT', out), patch.object(queue, 'LOCKS', root),
                  patch.object(queue, 'plan', return_value=jobs), patch.object(queue, 'head', return_value='abc'),
                  patch.object(queue, 'gpu_query', side_effect=lambda g, q: f'GPU-{g}' if q == 'gpu=uuid' else ''),
                  patch.object(queue.subprocess, 'check_output', return_value=b''),
                  patch.object(queue, 'launch', side_effect=launch) as run):
                queue.main('abc', paired_depths=True)
                with self.assertRaises(FileExistsError):
                    queue.main('abc', paired_depths=True)
                self.assertEqual(run.call_count, 9)
            state = queue.read_json(out / 'queue_state.json')
            self.assertEqual((state['status'], state['queued']), ('complete', []))
            rows = queue.read_json(out / 'deployment.json')['jobs']
            for records in (rows, state['completed']):
                self.assertEqual([r['config'] for r in records], list(map(str, queue.PAIRED_RECIPES)))
