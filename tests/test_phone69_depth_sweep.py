"""Check the actual encoder modules and simulate the serial queue locally."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.server import phone69_depth_sweep as sweep


class DepthSweepTests(unittest.TestCase):
    def test_pairs_and_protocol(self):
        gate = yaml.safe_load(sweep.previous.FRESH.read_text())
        plan = sweep.load_plan()
        self.assertEqual(list(sweep.RECIPES.values()), [
            (family, n) for n in (6, 8, 10, 12, 14) for family in ('gate7_d128', 'stride4_d128')])
        self.assertEqual(len({cfg['paths']['exp_dir'] for cfg in plan.values()}), 10)
        for recipe, cfg in plan.items():
            with self.subTest(config=recipe):
                self.assertEqual(cfg['data'], dict(gate['data'], max_token_limit=6500))
                already_started = sweep.RECIPES[recipe] == ('gate7_d128', 6)
                patience, delta = (15, 0.01) if already_started else (12, 0.03)
                stopping = dict(monitor='Losses/val_loss', patience_epochs=patience, min_delta=delta)
                self.assertEqual(cfg['training'], dict(gate['training'], min_epochs=40, epochs=80,
                                                       early_stopping=stopping))
                family, depth = sweep.RECIPES[recipe]
                expected = gate['trainer'] if depth == 6 else dict(gate['trainer'], precision='32-true')
                self.assertEqual(cfg['trainer'], expected)
                if family == 'gate7_d128':
                    self.assertEqual(cfg['model']['compression'].get('execution_backend', 'reference'),
                                     'reference' if depth == 6 else 'batched')
                self.assertEqual(cfg['seed'], 42)
                self.assertIsNone(cfg['paths']['from_checkpoint'])
                self.assertEqual(cfg['model']['position_encoding'], 'none')
                for key in ('tokenizer', 'decoding'):
                    self.assertEqual(cfg[key], gate[key])
                for key in ('predictor', 'joiner', 'ffn_dim', 'num_heads', 'dropout', 'encoding_dim',
                            'depthwise_conv_kernel_size', 'decoder', 'sequence_mode'):
                    self.assertEqual(cfg['model'][key], gate['model'][key])

    def test_actual_attention_and_width_at_every_depth(self):
        import torch
        from conformer_rnnt.compression.coverage_gate import DualHeadCoverageMixer
        from conformer_rnnt.compression.segment_attention import SegmentAttention
        from conformer_rnnt.lightning_module import LibriSpeechRNNTModule

        for recipe, cfg in sweep.load_plan().items():
            with self.subTest(config=recipe):
                family, n = sweep.RECIPES[recipe]
                gate = family == 'gate7_d128'
                cfg['paths']['global_stats_path'] = 'assets/statistics/global_stats.json'
                module = LibriSpeechRNNTModule.from_config(cfg)
                encoder = module.model.transcriber
                self.assertIsNone(encoder.position_encoding)
                self.assertFalse(encoder.rotary_mel)
                self.assertEqual(encoder.time_reduction_stride, 1 if gate else 4)
                self.assertEqual(module.offline_native_definition['layers'], [1, n - 1] if gate else [2, n - 2])
                layers = [m for name, m in encoder.named_modules() if name.endswith('.self_attn')]
                self.assertEqual(len(layers), n)
                for attention in layers:
                    self.assertIsInstance(attention, SegmentAttention if gate else torch.nn.MultiheadAttention)
                    self.assertEqual((attention.num_heads, attention.embed_dim), (8, 128))
                mixers = [m for m in encoder.modules() if isinstance(m, DualHeadCoverageMixer)]
                self.assertEqual(len(mixers), int(gate))
                if gate:
                    self.assertEqual(encoder.compression.stages[0].batched_plan, n > 6)
                    linears = [m for m in mixers[0].modules() if isinstance(m, torch.nn.Linear)]
                    self.assertEqual([(m.in_features, m.out_features) for m in linears],
                                     [(902, 64), (64, 32), (32, 7), (64, 16), (16, 1)])
                else:
                    frames = encoder.input_linear(torch.randn(2, 9, 80))
                    self.assertEqual(frames.shape, (2, 9, 32))
                    stacked, lengths = encoder.time_reduction(frames, torch.tensor([9, 4]))
                    self.assertEqual(stacked.shape, (2, 3, 128))
                    self.assertEqual(lengths.tolist(), [3, 1])
                    torch.testing.assert_close(stacked[:, 0], frames[:, :4].flatten(1))
                    torch.testing.assert_close(stacked[0, 2], torch.nn.functional.pad(frames[0, 8], (0, 96)))
                self.assertEqual(sum(p.numel() for p in module.parameters()),
                                 (430382 if gate else 361542) + n * 384640)

    def test_refuse_unfinished_predecessor(self):
        with patch.object(sweep, 'read_json', side_effect=[
                dict(status='failed', controller_pid=0), {}, dict(status='failed')]):
            with self.assertRaisesRegex(RuntimeError, 'predecessor stopped'):
                sweep.wait_for_nine(self.fail)

    def test_serial_execution_and_no_restarts(self):
        for failure in (False, True):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                plan = sweep.load_plan()
                for recipe, cfg in plan.items():
                    cfg['paths']['exp_dir'] = str(base / recipe.stem)
                audit = base / 'audit'
                calls = []

                def mock_run(recipe, cfg, lock, state):
                    calls.append(recipe)
                    state('training', active=str(recipe), pid=123)
                    if failure and len(calls) == 2:
                        raise RuntimeError('simulated failure')
                    return dict(config=str(recipe))

                old_mask = os.umask(0o077)
                try:
                    with patch.object(sweep, 'AUDIT', audit), patch.object(sweep.previous, 'LOCK', base / 'lock'), \
                            patch.object(sweep, 'load_plan', return_value=plan), \
                            patch.object(sweep, 'wait_for_nine', return_value={'epoch': 65}) as wait, \
                            patch.object(sweep.previous, 'wait_gpu') as gpu, \
                            patch.object(sweep, 'run_one', side_effect=mock_run):
                        if failure:
                            with self.assertRaisesRegex(RuntimeError, 'simulated failure'):
                                sweep.main()
                        else:
                            sweep.main()
                        wait.assert_called_once()
                        self.assertEqual(gpu.call_count, len(calls))
                        with self.assertRaises(FileExistsError):
                            sweep.main()
                finally:
                    os.umask(old_mask)
                self.assertEqual(calls, list(plan)[:2] if failure else list(plan))
                result = sweep.read_json(audit / 'queue_state.json')
                self.assertEqual(result['status'], 'failed' if failure else 'complete')
                self.assertEqual(len(result['completed']), 1 if failure else 10)
                self.assertEqual(len(result['queued']), 8 if failure else 0)

    def test_handoff_keeps_first_worker_and_checks_completion_before_dispatch(self):
        for mode in ('success', 'failed', 'wrong_pid'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                audit = base / 'audit'
                plan = sweep.load_plan()
                for recipe, cfg in plan.items():
                    cfg['paths']['exp_dir'] = str(base / recipe.stem)
                first, *pending = plan
                folder = Path(plan[first]['paths']['exp_dir'])
                folder.mkdir()
                (folder / 'train.pid').write_text('123\n')
                run = dict(config=str(first), config_sha256=sweep.sha(first), pid=123, status='training',
                           resume_checkpoint=None, epoch=80, global_step=100, best_validation_loss=10.,
                           stopped_early=False, max_token_limit=6500, code_commit='old')
                sweep.save(folder / 'run.json', run)

                def release_worker(lock, operation):
                    state = sweep.read_json(audit / 'queue_state.json')
                    self.assertTrue(state['adopted'])
                    self.assertEqual((state['active'], state['pid']), (str(first), 123))
                    self.assertEqual(state['queued'], list(map(str, pending)))
                    last = folder / 'checkpoints/epoch-boundary-epoch=80-step=100-abc.ckpt'
                    last.parent.mkdir()
                    last.touch()
                    best = last.parent / 'best.ckpt'
                    best.touch()
                    (folder / 'best_checkpoint.txt').write_text(str(best))
                    run.update(status='trained' if mode == 'success' else 'failed',
                               best_checkpoint=str(best), epoch_boundary_checkpoint=str(last),
                               epoch_boundary_metadata=dict(resume_at_epoch_boundary=True, resume_completed_epochs=80,
                                                            resume_global_step=100, previous_max_token_limit=6500))
                    sweep.save(folder / 'run.json', run)

                old_mask = os.umask(0o077)
                try:
                    with patch.object(sweep, 'AUDIT', audit), patch.object(sweep.previous, 'LOCK', base / 'lock'), \
                            patch.object(sweep, 'load_plan', return_value=plan), \
                            patch.object(sweep, 'wait_for_nine', return_value={}), \
                            patch.object(sweep.fcntl, 'flock', side_effect=release_worker) as flock, \
                            patch.object(sweep.previous, 'wait_gpu'), \
                            patch.object(sweep, 'run_one', side_effect=lambda path, *_: dict(config=str(path))) as start:
                        if mode == 'success':
                            sweep.main(adopt_first_pid=123)
                            self.assertEqual([call.args[0] for call in start.call_args_list], pending)
                            state = sweep.read_json(audit / 'queue_state.json')
                            self.assertEqual(state['status'], 'complete')
                            self.assertEqual([row['config'] for row in state['completed']], list(map(str, sweep.RECIPES)))
                        else:
                            with self.assertRaisesRegex(RuntimeError, 'handoff'):
                                sweep.main(adopt_first_pid=321 if mode == 'wrong_pid' else 123)
                            start.assert_not_called()
                        self.assertEqual(flock.call_count, int(mode != 'wrong_pid'))
                finally:
                    os.umask(old_mask)

    def test_mid_sweep_handoff_rechecks_finished_prefix_and_does_not_restart_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = sweep.load_plan()
            first, active, *pending = plan
            for recipe, cfg in plan.items():
                cfg['paths']['exp_dir'] = str(root / recipe.stem)
            folder = root / active.stem
            folder.mkdir()
            (folder / 'train.pid').write_text('124\n')
            run = dict(config=str(active), config_sha256=sweep.sha(active), pid=124, status='training',
                       resume_checkpoint=None)
            sweep.save(folder / 'run.json', run)
            snapshot = root / 'archived.json'
            record = dict(config=str(first), epoch=80, global_step=202480)
            old = dict(controller_pid=99999999, pid=124, active=str(active), status='training',
                       completed=[record], queued=list(map(str, pending)))
            sweep.save(snapshot, old)
            audit = root / 'audit'

            def release_worker(lock, operation):
                state = sweep.read_json(audit / 'queue_state.json')
                self.assertEqual(state['completed'], [record])
                self.assertEqual(state['active'], str(active))
                self.assertEqual(state['pid'], 124)
                self.assertEqual(state['queued'], old['queued'])
                sweep.save(folder / 'run.json', dict(run, status='trained'))

            with patch.object(sweep, 'finished', return_value=record):
                for change in [dict(pid=125), dict(queued=[]), dict(active=str(first)),
                               dict(completed=[dict(record, epoch=79)]), dict(status='failed')]:
                    sweep.save(snapshot, dict(old, **change))
                    with self.assertRaises(RuntimeError):
                        sweep.handoff(plan, snapshot)
            sweep.save(snapshot, old)
            mask = os.umask(0o077)
            try:
                with patch.object(sweep, 'AUDIT', audit), patch.object(sweep.previous, 'LOCK', root / 'lock'), \
                        patch.object(sweep, 'load_plan', return_value=plan), \
                        patch.object(sweep, 'wait_for_nine', return_value={}), \
                        patch.object(sweep.fcntl, 'flock', side_effect=release_worker), \
                        patch.object(sweep, 'finished', side_effect=[record, dict(config=str(active))]), \
                        patch.object(sweep.previous, 'wait_gpu'), \
                        patch.object(sweep, 'run_one', side_effect=lambda path, *_: dict(config=str(path))) as start:
                    sweep.main(adopt_queue=snapshot)
                    self.assertEqual([call.args[0] for call in start.call_args_list], pending)
                    state = sweep.read_json(audit / 'queue_state.json')
                    self.assertEqual(state['status'], 'complete')
                    self.assertEqual([r['config'] for r in state['completed']], list(map(str, sweep.RECIPES)))
                    self.assertEqual(sweep.read_json(snapshot), old)
            finally:
                os.umask(mask)

    def test_take_over_resumed_stride_preserves_priority_result_and_boundary(self):
        for uniform in (False, True):
            with self.subTest(uniform_after_stride6=uniform):
                self._take_over_resumed_stride(uniform)

    def _take_over_resumed_stride(self, uniform):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = sweep.load_plan()
            first, stride, *pending = plan
            expected = ([sweep.UNIFORM6] if uniform else []) + pending
            for recipe, cfg in plan.items():
                cfg['paths']['exp_dir'] = str(root / recipe.stem)
            folder = root / stride.stem
            folder.mkdir()
            checkpoint = folder / 'boundary.ckpt'
            checkpoint.write_bytes(b'pinned')
            resume = dict(config=str(stride), checkpoint=str(checkpoint), sha256=sweep.sha(checkpoint),
                          commit='initial', metadata=dict(resume_global_step=15186, resume_completed_epochs=6))
            (folder / 'train.pid').write_text('124\n')
            sweep.save(folder / 'train.resume.json', dict(pid=124, resume_plan=resume))
            run = dict(pid=124, config=str(stride), config_sha256=sweep.sha(stride), status='training',
                       code_commit='initial', resume_checkpoint=str(checkpoint), **resume['metadata'])
            sweep.save(folder / 'run.json', run)
            snapshot = root / 'archive.json'
            priority = dict(config=str(sweep.FROZEN_LARGE), epoch=20)
            completed = [dict(config=str(first))]
            old = dict(status='training', controller_pid=99999999, active=str(stride), pid=124,
                       completed=completed, queued=list(map(str, pending)), resume_plan=resume,
                       priority_resume=dict(config=str(sweep.FROZEN_LARGE)), priority_result=priority)

            def finish(recipe, cfg, restored=None):
                if recipe == first:
                    return completed[0]
                if recipe == sweep.FROZEN_LARGE:
                    self.assertEqual(restored, old['priority_resume'])
                    return priority
                self.assertEqual(recipe, stride)
                self.assertEqual(restored, resume)
                return dict(config=str(stride))

            def release_worker(*args):
                state = sweep.read_json(root / 'audit/queue_state.json')
                for key in ('active', 'pid', 'completed', 'resume_plan', 'priority_resume', 'priority_result'):
                    self.assertEqual(state[key], old[key])
                self.assertEqual(state['queued'], list(map(str, expected)))
                self.assertEqual(state['uniform_after_stride6'], uniform)
                deployment = sweep.read_json(root / 'audit/deployment.json')
                self.assertEqual(deployment['queued'], [str(stride), *state['queued']])
                self.assertEqual(str(sweep.UNIFORM6) in deployment['source_hashes'], uniform)
                if uniform:
                    self.assertEqual(deployment['source_hashes'][str(sweep.UNIFORM6)], sweep.sha(sweep.UNIFORM6))
                    # A subsequent handoff must keep the inserted job exactly once.
                    replay = root / 'queued.json'
                    sweep.save(replay, dict(state, controller_pid=99999999))
                    self.assertEqual(sweep.handoff(plan, replay)['queued'], state['queued'])
                sweep.save(folder / 'run.json', dict(run, status='trained'))

            mask = os.umask(0o077)
            try:
                with patch.object(sweep, 'AUDIT', root / 'audit'), patch.object(sweep.previous, 'LOCK', root / 'lock'), \
                        patch.object(sweep, 'load_plan', return_value=plan), \
                        patch.object(sweep, 'wait_for_nine', return_value={}), \
                        patch.object(sweep.fcntl, 'flock', side_effect=release_worker), \
                        patch.object(sweep, 'finished', side_effect=finish), \
                        patch.object(sweep.previous, 'wait_gpu'), \
                        patch.object(sweep, 'run_one', side_effect=lambda path, *_: dict(config=str(path))) as start:
                    for update in (dict(resume_plan=dict(resume, sha256='wrong')),
                                   dict(priority_result=None), dict(priority_result=dict(priority, epoch=19))):
                        sweep.save(snapshot, dict(old, **update))
                        with self.assertRaises(RuntimeError):
                            sweep.handoff(plan, snapshot)
                    sweep.save(snapshot, old)
                    sweep.main(adopt_queue=snapshot, uniform_after_stride6=uniform)
                    self.assertEqual([call.args[0] for call in start.call_args_list], expected)
                    state = sweep.read_json(root / 'audit/queue_state.json')
                    self.assertEqual(state['status'], 'complete')
                    self.assertEqual(state['priority_result'], priority)
                    self.assertEqual([r['config'] for r in state['completed']], list(map(str, [first, stride, *expected])))
                    self.assertEqual(sweep.read_json(snapshot), old)
            finally:
                os.umask(mask)

    def test_uniform_gate7_rejects_other_protocol_changes_and_duplicates(self):
        plan = sweep.load_plan()
        with self.assertRaises(ValueError):
            sweep.with_uniform_gate7(sweep.with_uniform_gate7(plan))
        cfg = yaml.safe_load(sweep.UNIFORM6.read_text())
        cfg['training']['early_stopping']['min_delta'] = 0.03
        with tempfile.TemporaryDirectory() as tmp:
            changed = Path(tmp) / sweep.UNIFORM6.name
            changed.write_text(yaml.safe_dump(cfg))
            with patch.object(sweep, 'UNIFORM6', changed), self.assertRaisesRegex(ValueError, 'original L06'):
                sweep.with_uniform_gate7(plan)

    def test_require_valid_early_stop_and_epoch_boundary(self):
        recipe, cfg = next(iter(sweep.load_plan().items()))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg['paths']['exp_dir'] = tmp
            last = folder / 'checkpoints/epoch-boundary-epoch=45-step=123-abc.ckpt'
            best = last.parent / 'best.ckpt'
            last.parent.mkdir()
            last.touch()
            best.touch()
            (folder / 'best_checkpoint.txt').write_text(str(best))
            run = dict(config=str(recipe), config_sha256=sweep.sha(recipe), epoch=45, global_step=123,
                       status='trained', resume_checkpoint=None, best_validation_loss=11., code_commit='abc',
                       stopped_early=True, epoch_stopping=dict(stopped_epoch=45), max_token_limit=6500,
                       epoch_boundary_checkpoint=str(last), best_checkpoint=str(best),
                       epoch_boundary_metadata=dict(resume_at_epoch_boundary=True, resume_completed_epochs=45,
                                                    resume_global_step=123, previous_max_token_limit=6500))
            sweep.save(folder / 'run.json', run)
            self.assertEqual(sweep.finished(recipe, cfg)['epoch'], 45)
            for change in (dict(epoch_stopping=dict(stopped_epoch=None)), dict(global_step=122),
                           dict(max_token_limit=8300), dict(resume_checkpoint='old.ckpt')):
                sweep.save(folder / 'run.json', dict(run, **change))
                with self.assertRaises(RuntimeError):
                    sweep.finished(recipe, cfg)
