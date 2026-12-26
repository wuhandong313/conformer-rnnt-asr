"""Keep single-GPU Phone69 budgets and selection semantics across four ranks."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml

from conformer_rnnt.compression.coverage_gate import gate_objective
from conformer_rnnt.lightning_module import split_phone69_batches
from scripts.server import phone69_ddp_queue as queue


class GlobalBatchTests(unittest.TestCase):
    def test_same_batch_order_no_repeat_or_drop(self):
        batches = [list(range(i, i + n)) for i, n in [(0, 9), (9, 11), (20, 7), (27, 4)]]
        parts = []
        for rank in range(4):
            subset = SimpleNamespace(batches=deepcopy(batches))
            ds = torch.utils.data.ConcatDataset([range(len(batches))])
            ds.datasets = [subset]
            sampler = split_phone69_batches(ds, rank, 4, 42, shuffle=True)
            sampler.set_epoch(3)
            parts.append((list(sampler), subset.batches))
        for order, shard in parts:
            self.assertEqual(order, parts[0][0])
            self.assertEqual(sorted(order), list(range(len(batches))))
            self.assertTrue(all(shard))
        for i, batch in enumerate(batches):
            self.assertEqual(sorted(j for _, shard in parts for j in shard[i]), batch)

    def test_gate_policy_uses_global_leave_one_out_cost(self):
        nll = torch.arange(1., 12.)
        lengths = torch.arange(1, 12).remainder(4) + 1
        logp = torch.zeros_like(nll, requires_grad=True)
        gate_objective(nll, lengths, logp).backward()
        expected = logp.grad.clone()
        logp.grad = None
        totals = torch.tensor([(nll / lengths).sum(), len(nll)])
        with patch('torch.distributed.all_reduce', side_effect=lambda t: t.copy_(totals)):
            for rank in range(4):
                idx = slice(rank, None, 4)
                gate_objective(nll[idx], lengths[idx], logp[idx], distributed=True).backward()
        torch.testing.assert_close(expected, logp.grad)

    def test_main_recipe_parity(self):
        self.assertEqual(queue.GPUS, (4, 5, 6, 7))
        recipes = list(queue.RECIPES)
        for recipe, method in zip(recipes, ['stride4', 'gate7']):
            base = Path(f'configs/server_phone69_460h_depth_{method}_d128_l12_b8300_s42_e80.yaml')
            ref = yaml.safe_load(base.read_text())
            cfg = yaml.safe_load(recipe.read_text())
            if method == 'stride4':
                ref['model']['num_layers_block2'] = 12
            ref['trainer'].update(devices=4, strategy='ddp', sync_batchnorm=True, split_phone69_batches=True)
            ref['data']['num_workers'] = 4
            paths = Path('artifacts/runs/phone69_transfer_20261222/configs/stride4_d128_l12.yaml.log')
            env = yaml.safe_load(paths.read_text())
            ref['data']['phone69_mel_cache'] = env['data']['phone69_mel_cache']
            ref['paths'] = env['paths']
            ref['paths']['exp_dir'] = str(Path(ref['paths']['exp_dir']).parents[1] /
                                          queue.OUT.name / recipe.stem.replace('server_', 'exp_', 1))
            self.assertEqual(cfg, ref)

    def test_queue_order_and_stop_on_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as root:
                out = Path(root) / 'new'
                jobs = [(r, {}, out, 'sha') for r in queue.RECIPES]
                calls = []

                def run(recipe, *args):
                    calls.append(str(recipe))
                    if fail:
                        raise RuntimeError('failed job')
                    return dict(config=str(recipe))

                with (patch.object(queue, 'OUT', out), patch.object(queue, 'LOCKS', Path(root)),
                      patch.object(queue, 'head', return_value='abc'), patch.object(queue, 'plan', return_value=jobs),
                      patch.object(queue, 'gpu_query', side_effect=lambda g, q: f'GPU-{g}' if q == 'gpu=uuid' else ''),
                      patch.object(queue, 'launch', side_effect=run), patch.object(queue.subprocess, 'check_output', return_value=b'')):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, 'failed job'):
                            queue.main('abc')
                    else:
                        queue.main('abc')
                self.assertEqual(calls, list(map(str, queue.RECIPES))[:1 if fail else 2])
                state = json.loads((out / 'queue_state.json').read_text())
                self.assertEqual(state['status'], 'failed' if fail else 'complete')
                self.assertEqual(len(state['completed']), 0 if fail else 2)
