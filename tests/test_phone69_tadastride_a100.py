"""Local checks for the A100 reruns. Do not require CUDA or the training corpus."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from conformer_rnnt.lightning_module import Batch, LibriSpeechRNNTModule
from scripts.server import phone69_tadastride_a100 as queue


class TadaStrideA100Tests(unittest.TestCase):
    def test_single_gpu_recipe_and_control(self):
        model = yaml.safe_load(Path('configs/phone69_460h_tadastride_s4_s42.yaml').read_text())['model']
        for depth, count, recipe in zip((10, 12), (4215702, 4984982), queue.RECIPES):
            with self.subTest(depth=depth):
                ref = Path(f'configs/server_phone69_460h_depth_stride4_d128_l{depth}_s42_e80.yaml')
                expected = yaml.safe_load(ref.read_text())
                expected['model'].update(model, num_layers_block2=depth - 2)
                expected['paths']['exp_dir'] = f'/test21/conformer-rnnt-asr/output/{queue.OUT.name}/l{depth}'
                cfg = yaml.safe_load(recipe.read_text())
                self.assertEqual(cfg, expected)
                self.assertEqual(cfg['data']['max_token_limit'], 6500)
                self.assertEqual(cfg['trainer']['devices'], 1)
                cfg['paths']['global_stats_path'] = (
                    'artifacts/evaluations/phone69_460h_stride_sweep_local_cpu_20261111/inputs/global_stats.json')
                module = LibriSpeechRNNTModule.from_config(cfg)
                self.assertEqual(sum(p.numel() for p in module.parameters() if p.requires_grad), count)
                self.assertIsNone(module.global_batch_seed)
                batch = Batch(torch.randn(2, 53, 80), torch.tensor([53, 39], dtype=torch.int32),
                              torch.tensor([[1, 2, 3], [3, 5, 0]], dtype=torch.int32),
                              torch.tensor([3, 2], dtype=torch.int32))
                with patch.object(module, 'log'):
                    loss = module.training_step(batch, 0)
                    loss.backward()
                self.assertTrue(torch.isfinite(loss))
                grad = module.model.transcriber.aligner.score.weight.grad
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().sum().item(), 0)

    def test_serial_launch_and_exclusive_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = [(p, yaml.safe_load(p.read_text()), queue.sha(p)) for p in queue.RECIPES]
            out = root / 'runs'
            launched = []

            def launch(recipe, cfg, snapshot, uuid, lock, state):
                self.assertEqual(snapshot, recipe)
                self.assertEqual(uuid, 'GPU-test')
                self.assertFalse(lock.closed)
                current = json.loads((out / 'queue_state.json').read_text())
                self.assertEqual(current['active'], str(recipe))
                self.assertEqual([r['config'] for r in current['completed']], launched)
                launched.append(str(recipe))
                self.assertEqual(current['queued'], list(map(str, queue.RECIPES[len(launched):])))
                return dict(code_commit='hash', config=str(recipe))

            with (patch.object(queue, 'OUT', out), patch.object(queue, 'LOCK', root / 'lock'),
                  patch.object(queue, 'check_checkout'), patch.object(queue.lanes, 'wait_card'),
                  patch.object(queue, 'preflight', return_value=(jobs, 'GPU-test')),
                  patch.object(queue, 'gpu_query', side_effect=['GPU-test', '', 'GPU-test', '']),
                  patch.object(queue.lanes, 'run_transfer', side_effect=launch)):
                queue.dispatch('hash')
                self.assertEqual(launched, list(map(str, queue.RECIPES)))
                self.assertEqual(json.loads((out / 'queue_state.json').read_text())['status'], 'complete')
                self.assertFalse(json.loads((out / 'deployment.json').read_text())['resume'])
                with self.assertRaises(FileExistsError):
                    queue.dispatch('hash')
