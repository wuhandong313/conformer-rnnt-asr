"""Validate the approved width/depth matrix and its serial dispatch locally."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.server import phone69_main_sweep as sweep


class MainSweepTests(unittest.TestCase):
    def test_matrix_and_training_protocol(self):
        plan = sweep.load_plan()
        self.assertEqual(list(sweep.RECIPES.values()), [
            (m, d, n) for d in (128, 256) for n in (6, 8, 10, 12) for m in ('gate7', 'stride4')])
        self.assertEqual(list(plan)[:2], list(sweep.REUSED))
        self.assertEqual(len({v['paths']['exp_dir'] for v in plan.values()}), 16)
        for path, cfg in plan.items():
            with self.subTest(recipe=path):
                method, width, n = sweep.RECIPES[path]
                model, training = cfg['model'], cfg['training']
                self.assertEqual(model['time_reduction_input_dim'] * model['time_reduction_stride'], width)
                self.assertEqual((model['ffn_dim'], model['num_heads'], model['encoding_dim']), (512, 8, 256))
                self.assertEqual((training['min_epochs'], training['epochs'], cfg['seed']), (40, 80, 42))
                self.assertEqual(cfg['data']['max_token_limit'], 6500)
                self.assertTrue(cfg['data']['phone69_mel_cache'])
                self.assertEqual(cfg['trainer'].get('precision', '32-true'), '32-true')
                if path != sweep.depth.GATE6:
                    self.assertEqual(training['early_stopping'], dict(
                        monitor='Losses/val_loss', patience_epochs=12, min_delta=0.03))
                if method == 'gate7':
                    self.assertEqual((model['num_layers'], model['time_reduction_stride']), (n, 1))
                    self.assertEqual(model['segment_attention'], {'method': 'extrema'})
                    stage, = model['compression']['stages']
                    self.assertEqual(stage['detector'], {'type': 'cosine_diff'})
                    self.assertEqual((stage['after_layer'], stage['window_size']), (1, 7))
                    self.assertEqual(stage['mixer']['candidate_fraction'], 0.75)
                    self.assertEqual(stage['mixer']['dual_head'],
                                     dict(hidden_dim=64, weight_head_dim=32, score_head_dim=16))
                else:
                    self.assertEqual(model['num_layers_block1'] + model['num_layers_block2'], n)
                    self.assertEqual(model['time_reduction_stride'], 4)
                    self.assertNotIn('segment_attention', model)
                    self.assertEqual(model['compression'], {'filter': 'none'})

    def test_accept_only_the_two_pinned_checkpoints(self):
        plan = sweep.load_plan()
        records = [dict(config=str(p), best_checkpoint=v) for p, v in sweep.REUSED.items()]
        old = dict(status='paused', resume_plan={'source': 'stride4'}, completed=records,
                   queued=['uniform40', 'gate7_l14'])
        with patch.object(sweep.depth, 'read_json', return_value=old), \
                patch.object(sweep.depth, 'finished', side_effect=lambda p, *_: records[list(plan).index(p)]) as done, \
                patch.object(sweep, 'sha', side_effect=lambda path: path):
            self.assertEqual(sweep.verified_prefix(plan), records)
            self.assertIsNone(done.call_args_list[0].args[2])
            self.assertEqual(done.call_args_list[1].args[2], old['resume_plan'])
            records[0]['best_checkpoint'] = 'changed'
            with self.assertRaisesRegex(RuntimeError, 'winner changed'):
                sweep.verified_prefix(plan)
            old['status'] = 'training'
            with self.assertRaisesRegex(RuntimeError, 'retired'):
                sweep.verified_prefix(plan)

    def test_serial_order_and_failure(self):
        for failure in (True, False):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan = sweep.load_plan()
                for path, cfg in plan.items():
                    cfg['paths']['exp_dir'] = str(root / path.stem)
                expected = list(plan)[2:]
                completed = [dict(config=str(p)) for p in sweep.REUSED]
                audit = root / 'audit'
                calls = []

                def run(recipe, cfg, lock, state):
                    self.assertFalse(lock.closed)
                    self.assertEqual(recipe, expected[len(calls)])
                    calls.append(recipe)
                    state('training', active=str(recipe), pid=123)
                    current = sweep.depth.read_json(audit / 'queue_state.json')
                    self.assertEqual(current['queued'], list(map(str, expected[len(calls):])))
                    if failure and len(calls) == 2:
                        raise RuntimeError('simulated error')
                    return dict(config=str(recipe))

                mask = os.umask(0o077)
                self.addCleanup(os.umask, mask)
                with patch.object(sweep, 'AUDIT', audit), patch.object(sweep.serial, 'LOCK', root / 'lock'), \
                        patch.object(sweep, 'load_plan', return_value=plan), \
                        patch.object(sweep, 'verified_prefix', return_value=completed), \
                        patch.object(sweep.serial, 'wait_gpu') as wait, patch.object(sweep.depth, 'run_one', run):
                    if failure:
                        with self.assertRaisesRegex(RuntimeError, 'simulated error'):
                            sweep.main()
                    else:
                        sweep.main()
                    with self.assertRaises(FileExistsError):
                        sweep.main()
                    self.assertEqual(wait.call_count, len(calls))
                result = sweep.depth.read_json(audit / 'queue_state.json')
                self.assertEqual(calls, expected[:2] if failure else expected)
                self.assertEqual(result['status'], 'failed' if failure else 'complete')
                self.assertEqual(len(result['completed']), 3 if failure else 16)
                self.assertEqual(len(result['queued']), 12 if failure else 0)
