"""Local recipe parity and backward pass for both four-rank TadaStride models."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from conformer_rnnt.lightning_module import Batch, LibriSpeechRNNTModule
from scripts.server import phone69_tadastride_ddp as queue


class TadaStrideDDPTests(unittest.TestCase):
    def test_fresh_control_parity_and_gradients(self):
        jobs = queue.plan()
        self.assertEqual(len(jobs), 2)
        for depth, (recipe, cfg, folder, digest) in zip((10, 12), jobs):
            with self.subTest(depth=depth):
                self.assertIn(f'_tadastride_d128_l{depth}_', recipe.name)
                self.assertEqual(digest, queue.sha(recipe))
                self.assertEqual(folder.parent, queue.OUT)
                self.assertIsNone(cfg['paths']['from_checkpoint'])
                ref = Path(f'configs/server_phone69_460h_depth_stride4_d128_l{depth}_b8300_s42_e80.yaml')
                baseline = yaml.safe_load(ref.read_text())
                for key in ('training', 'tokenizer', 'seed', 'decoding'):
                    self.assertEqual(cfg[key], baseline[key])
                other = baseline['model'].copy()
                other.update(time_reduction_input_dim=128, time_reduction_stride=1,
                             compression=dict(filter='none', execution_backend='tadastride_dense'),
                             paper_control=dict(method='tadastride', stride=4, sigma_square=5.0))
                self.assertEqual(cfg['model'], other)
                self.assertEqual(cfg['data']['phone69_batching']['per_rank_token_limit'], 8500)
                self.assertEqual(cfg['data']['phone69_batching']['validation_token_limit'], 6500)
                self.assertEqual(cfg['trainer']['val_check_interval'], 52)
                cfg['paths']['global_stats_path'] = 'assets/statistics/global_stats.json'
                module = LibriSpeechRNNTModule.from_config(cfg)
                self.assertEqual(module.offline_native_definition['conformer'], [2, depth - 2, 31])
                self.assertEqual(module.global_batch_seed, 42)
                batch = Batch(torch.randn(2, 53, 80), torch.tensor([53, 39], dtype=torch.int32),
                              torch.tensor([[1, 2, 3], [3, 5, 0]], dtype=torch.int32),
                              torch.tensor([3, 2], dtype=torch.int32))
                with patch.object(module, 'log'):
                    loss = module.training_step(batch, 0)
                    loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertGreater(module.model.transcriber.aligner.score.weight.grad.abs().sum().item(), 0)
                for name, p in module.named_parameters():
                    if p.requires_grad:
                        self.assertIsNotNone(p.grad, name)
                        self.assertTrue(torch.isfinite(p.grad).all(), name)

    def test_both_jobs_run_serially_without_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, locks = Path(tmp) / 'runs', Path(tmp) / 'locks'
            locks.mkdir()
            for gpu in queue.ddp.GPUS:
                (locks / f'gpu{gpu}.lock').touch()
            jobs = [(p, cfg, out / folder.name, h) for p, cfg, folder, h in queue.plan()]
            jobs[0][1]['paths'].update(dataset_path=tmp, global_stats_path='assets/statistics/global_stats.json')
            jobs[0][1]['data']['phone69_mel_cache'] = dict(root=tmp, manifest_dir=tmp)
            launched = []

            def launch(recipe, cfg, folder, digest, devices, commit, state, resume):
                self.assertIsNone(resume)
                snapshot = json.loads((out / 'queue_state.json').read_text())
                self.assertEqual(snapshot['active'], str(recipe))
                self.assertEqual([j['config'] for j in snapshot['completed']], launched)
                self.assertEqual(snapshot['queued'], list(map(str, queue.RECIPES[len(launched) + 1:])))
                launched.append(str(recipe))
                folder.mkdir()
                queue.save(folder / 'run.json', dict(last_epoch_throughput=dict(epoch_utterances=132553),
                                                      phone69_batching=cfg['data']['phone69_batching']))
                return dict(config=str(recipe), epoch=80, global_step=41280)

            with (patch.object(queue, 'ROOT', queue.ddp.ROOT), patch.object(queue, 'OUT', out),
                  patch.object(queue.ddp, 'LOCKS', locks), patch.object(queue, 'check_checkout'),
                  patch.object(queue, 'plan', return_value=jobs), patch.object(queue.os, 'umask'),
                  patch.object(queue.batch, 'check_checkout'), patch.object(queue.ddp, 'launch', side_effect=launch),
                  patch.object(queue.ddp, 'gpu_query', side_effect=lambda g, q: f'GPU-{g}' if q == 'gpu=uuid' else '')):
                queue.main('test')
                with self.assertRaises(FileExistsError):
                    queue.main('test')
            self.assertEqual(launched, list(map(str, queue.RECIPES)))
            self.assertEqual(json.loads((out / 'queue_state.json').read_text())['status'], 'complete')
