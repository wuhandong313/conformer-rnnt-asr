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
from conformer_rnnt.lightning_module import CustomDataset, LibriSpeechRNNTModule, split_phone69_batches
from phone69_tokenizer import FixedPhone69Tokenizer
from scripts.server import phone69_ddp_queue as queue


class GlobalBatchTests(unittest.TestCase):
    def test_training_guard_shares_a_two_utterance_remainder_without_changing_step_count(self):
        # Simulate the first train-clean-100 batch at B8300. The guard splits 38 into 36 + 2.
        labels = {str(i): 'HH AH0 L' for i in range(38)}
        source = SimpleNamespace(_walker=list(labels), phone_transcripts=labels,
                                 word_index=None, _url='train-clean-100')
        cfg = yaml.safe_load(queue.RECIPES[1].read_text())
        cfg['paths']['global_stats_path'] = 'assets/statistics/global_stats.json'
        cfg['data'].update(train_subset=[source._url], num_workers=0, max_token_limit=114,
                           rnnt_numel_limit=37 * len('HH AH0 L') * 3.5 * 4 * 70)
        model = LibriSpeechRNNTModule.from_config(cfg)
        shards = []
        with patch.object(model, '_dataset', return_value=source):
            for rank in range(4):
                model.trainer = SimpleNamespace(global_rank=rank, world_size=4)
                loader = model.train_dataloader()
                self.assertEqual(len(loader), 2)
                part = loader.dataset.datasets[0].batches
                self.assertTrue(all(part))
                shards.append(part)
            model.global_batch_seed = None
            original = model.train_dataloader().dataset.datasets[0].batches
            self.assertEqual(list(map(len, original)), [36, 2])
        for step, expected in enumerate((range(34), range(34, 38))):
            self.assertEqual(sorted(i for part in shards for i in part[step]), list(expected))

    def test_validation_guard_keeps_every_utterance_once_on_four_ranks(self):
        # Each original 21-utterance batch hits the joint guard after 20.
        labels = {str(i): 'HH AH0 L' for i in range(42)}
        source = SimpleNamespace(_walker=list(labels), phone_transcripts=labels, word_index=None, _url='dev-clean')
        unit = len('HH AH0 L') * 3.5 * 4 * 70

        def pack(ranks=1, limit=21 * unit):
            return CustomDataset(source, 63, FixedPhone69Tokenizer(), rnnt_vocab=70,
                                 strip_spaces=False, frames_per_char=3.5, numel_limit=limit,
                                 min_shard_batch=ranks)

        self.assertEqual(list(map(len, pack().batches)), [20, 1, 20, 1])
        balanced = pack(4).batches
        self.assertEqual(list(map(len, balanced)), [17, 4, 17, 4])
        self.assertEqual([i for group in balanced for i in group], list(range(42)))
        parts = []
        for rank in range(4):
            ds = torch.utils.data.ConcatDataset([pack(4)])
            sampler = split_phone69_batches(ds, rank, 4, 42, shuffle=False)
            self.assertEqual(list(sampler), list(range(4)))
            self.assertTrue(all(ds.datasets[0].batches))
            parts.append(ds.datasets[0].batches)
        for b, expected in enumerate(balanced):
            self.assertEqual(sorted(i for part in parts for i in part[b]), expected)
        # An infeasible guard must still fail instead of silently violating it.
        ds = torch.utils.data.ConcatDataset([pack(4, 4 * unit)])
        with self.assertRaisesRegex(ValueError, 'too small'):
            split_phone69_batches(ds, 0, 4, 42, shuffle=False)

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

    def test_wide_gate_uses_only_the_requested_model_and_global_batch(self):
        snapshot = Path('artifacts/runs/phone69_transfer_20261222/configs/gate7_d256_l08.yaml.log')
        ref = yaml.safe_load(snapshot.read_text())
        ref['model']['ffn_dim'] = 1024
        heads = ref['model']['compression']['stages'][0]['mixer']['dual_head']
        self.assertEqual(heads, dict(hidden_dim=64, weight_head_dim=32, score_head_dim=16))
        for key in heads:
            heads[key] *= 2
        # The original L8 run completed after an OOM retry at 6500 phones.
        ref['data'].update(max_token_limit=6500, num_workers=4)
        ref['trainer'].update(devices=4, strategy='ddp', sync_batchnorm=True, split_phone69_batches=True)
        ref['paths']['exp_dir'] = str(Path(ref['paths']['exp_dir']).parents[1] /
                                      queue.WIDE_OUT.name / queue.WIDE_GATE.stem.replace('server_', 'exp_', 1))
        self.assertEqual(yaml.safe_load(queue.WIDE_GATE.read_text()), ref)
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / 'wide'
            recipe = Path(root) / queue.WIDE_GATE.name
            ref['paths']['exp_dir'] = str(out / recipe.stem.replace('server_', 'exp_', 1))
            recipe.write_text(yaml.safe_dump(ref))
            with (patch.object(queue, 'WIDE_OUT', out), patch.object(queue, 'WIDE_GATE', recipe),
                  patch.object(queue, 'LOCKS', Path(root)), patch.object(queue, 'head', return_value='abc'),
                  patch.object(queue, 'gpu_query', side_effect=lambda g, q: f'GPU-{g}' if q == 'gpu=uuid' else ''),
                  patch.object(queue.subprocess, 'check_output', return_value=b''),
                  patch.object(queue, 'launch', return_value={'config': str(recipe)}) as launch):
                queue.main('abc', wide_gate=True)
                launch.assert_called_once()
                self.assertEqual(launch.call_args.args[:2], (recipe, ref))
                self.assertEqual(launch.call_args.args[4], ['GPU-4', 'GPU-5', 'GPU-6', 'GPU-7'])
                state = json.loads((out / 'queue_state.json').read_text())
                self.assertEqual(state['queued'], [])
                self.assertEqual(state['completed'], [{'config': str(recipe)}])
                with self.assertRaises(FileExistsError):
                    queue.main('abc', wide_gate=True)
                launch.assert_called_once()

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
