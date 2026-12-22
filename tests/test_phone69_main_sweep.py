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

    def test_larger_batches_keep_models_validation_and_completed_pair(self):
        import copy
        from conformer_rnnt.lightning_module import LibriSpeechRNNTModule

        old = sweep.load_plan()
        plan = sweep.large_plan(old)
        self.assertEqual(len(plan), 16)
        self.assertEqual(len({v['paths']['exp_dir'] for v in plan.values()}), 16)
        for source, target in zip(old, plan):
            with self.subTest(config=target):
                cfg = copy.deepcopy(old[source])
                if source in sweep.REUSED:
                    self.assertEqual((target, plan[target]), (source, cfg))
                    continue
                self.assertEqual(target.name, source.name.replace('_s42_', '_b8300_s42_'))
                cfg['data'].update(max_token_limit=8300, phone69_batching={'validation_token_limit': 6500})
                if source == sweep.GATE8:
                    cfg['paths']['from_checkpoint'] = cfg['paths']['exp_dir'] + '/checkpoints/batch-source.ckpt'
                else:
                    cfg['paths']['exp_dir'] = cfg['paths']['exp_dir'].replace('_s42_', '_b8300_s42_')
                self.assertEqual(plan[target], cfg)
        cfg = copy.deepcopy(list(plan.values())[2])
        cfg['paths']['global_stats_path'] = 'assets/statistics/global_stats.json'
        model = LibriSpeechRNNTModule.from_config(cfg)
        with patch.object(model, '_dataset', return_value=[]), \
                patch('conformer_rnnt.lightning_module.CustomDataset', return_value=[1]) as dataset:
            model.train_dataloader()
            self.assertEqual(dataset.call_args.kwargs['max_token_limit'], 8300)
            model.val_dataloader()
            self.assertEqual(dataset.call_args.kwargs['max_token_limit'], 6500)
        for bad in ({'validation_token_limit': 0}, {'validation_token_limit': 6500, 'phone_bucket_width': 8}):
            cfg['data']['phone69_batching'] = bad
            with self.assertRaises(ValueError):
                LibriSpeechRNNTModule.from_config(cfg)

    def test_switch_only_approved_live_l08_worker(self):
        original = sweep.load_plan()
        active = sweep.GATE8
        done = [dict(config=str(p)) for p in sweep.REUSED]
        queue = dict(status='training', active=str(active), completed=done, controller_pid=31, pid=44,
                     commit='old', queued=list(map(str, list(original)[3:])))
        run = dict(epoch=2, min_epochs=40, global_step=4100, pid=44, status='training', precision='32-true',
                   max_token_limit=6500, config=str(active), config_sha256=sweep.sha(active), code_commit='old',
                   resume_checkpoint=None, epoch_boundary_metadata=dict(resume_completed_epochs=1,
                                                                        resume_global_step=2531))
        commands = {31: ['python', '-u', 'scripts/server/phone69_main_sweep.py'],
                    44: ['python', '-u', sweep.serial.TRAIN, str(active)]}
        with patch.object(sweep, 'verified_prefix', return_value=done), \
                patch.object(sweep.depth, 'read_json', side_effect=lambda p: queue if p.name == 'queue_state.json' else run), \
                patch.object(sweep.handoff, 'process', side_effect=lambda pid: ('S', commands[pid])), \
                patch.object(sweep.handoff, 'retire_at_boundary') as pause:
            sweep.pause_main(31, 44)
            self.assertEqual(pause.call_args.args[:4], (31, 44, 2, 5062))
            for change in (dict(pid=55), dict(global_step=5062), dict(config_sha256='other')):
                with patch.dict(run, change), self.assertRaises(RuntimeError):
                    sweep.pause_main(31, 44)
            with patch.dict(queue, queued=queue['queued'][:-1]), self.assertRaises(RuntimeError):
                sweep.pause_main(31, 44)
            pause.assert_called_once()

    def test_only_first_job_resumes_the_selected_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = sweep.load_plan()
            plan = sweep.large_plan(original)
            for recipe, cfg in plan.items():
                folder = root / recipe.stem
                cfg['paths']['exp_dir'] = str(folder)
                if cfg['paths']['from_checkpoint']:
                    cfg['paths']['from_checkpoint'] = str(folder / 'checkpoints/batch-source.ckpt')
            pending = list(plan)[2:]
            old = [dict(config=str(p)) for p in sweep.REUSED]
            resume = dict(config=str(pending[0]), source_config=str(sweep.GATE8), checkpoint='e02.ckpt')
            calls = []

            def start(recipe, cfg, lock, state, *, resume=None):
                calls.append((recipe, cfg['data']['max_token_limit'], resume))
                return dict(config=str(recipe))

            mask = os.umask(0o077)
            self.addCleanup(os.umask, mask)
            with patch.object(sweep, 'AUDIT', root / 'audit'), patch.object(sweep.serial, 'LOCK', root / 'lock'), \
                    patch.object(sweep, 'large_plan', return_value=plan), \
                    patch.object(sweep, 'verified_prefix', return_value=old), \
                    patch.object(sweep, 'recovery', return_value=resume), \
                    patch.object(sweep.serial, 'wait_gpu'), patch.object(sweep.depth, 'run_one', side_effect=start):
                sweep.main(batch_after_pause=True)
            self.assertEqual(calls, [(p, 8300, resume if p == pending[0] else None) for p in pending])
            result = sweep.depth.read_json(root / 'audit/queue_state.json')
            self.assertEqual((result['status'], len(result['completed'])), ('complete', 16))
