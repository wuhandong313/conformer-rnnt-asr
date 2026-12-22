"""Local checks for the three historical continuations and live pending list."""

import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.server import phone69_main_history as history
from scripts.server.train_phone69_460h_one import start_history_phase
from conformer_rnnt.epoch_stopping import EpochValidationStop


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = history.sweep.large_plan(history.sweep.load_plan())
        cls.plan = history.history_plan(cls.original)

    def test_tail_preserves_matrix_and_early_stopping(self):
        self.assertEqual(len({c['paths']['exp_dir'] for c in self.plan.values()}), 16)
        self.assertEqual(list(self.plan)[:-3], [r for i, r in enumerate(self.original) if i not in (4, 5, 13)])
        for prior, target, epoch, step in zip((4, 5, 13), list(self.plan)[-3:], (65, 50, 50), (128700, 56900, 93250)):
            cfg = self.plan[target]
            base = list(self.original.values())[prior]
            self.assertEqual(dict(cfg, paths=base['paths']), base)
            self.assertEqual(cfg['training']['early_stopping'], history.sweep.STOPPING)
            self.assertEqual(cfg['training']['epochs'], 80)
            meta = cfg['paths']['history']['metadata']
            self.assertEqual((meta['resume_completed_epochs'], meta['resume_global_step']), (epoch, step))
            self.assertIn(f'epoch-boundary-epoch={epoch}-step={step}-', cfg['paths']['from_checkpoint'])
        changed = copy.deepcopy(self.original)
        list(changed.values())[4]['training']['epochs'] = 90
        with self.assertRaisesRegex(RuntimeError, 'Inconsistent'):
            history.history_plan(changed)

    def test_history_keeps_winner_restarts_patience_only_once(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            best, boundary = root / 'best.ckpt', root / 'epoch65.ckpt'
            best.write_bytes(b'best')
            boundary.write_bytes(b'last')
            (root / 'new' / 'checkpoints').mkdir(parents=True)
            meta = dict(resume_at_epoch_boundary=True, resume_completed_epochs=65)
            pins = dict(sha256=history.sha(boundary), best_sha256=history.sha(best), best_checkpoint=str(best),
                        metadata=meta, best_validation_loss=9.58)
            paths = dict(history=pins, exp_dir=str(root / 'new'), from_checkpoint=str(boundary))
            stopper = EpochValidationStop(**history.sweep.STOPPING)
            stopper.wait_epochs, stopper.stopped_epoch = 15, 65
            self.assertTrue(start_history_phase(paths, str(boundary), meta, stopper))
            self.assertEqual((stopper.wait_epochs, stopper.stopped_epoch, stopper.reference), (0, None, 9.58))
            copied = Path(stopper.previous_best['path'])
            self.assertNotEqual(copied, best)
            self.assertEqual(copied.read_bytes(), best.read_bytes())
            trainer = SimpleNamespace(min_epochs=40, should_stop=False)
            for epoch in range(66, 78):
                trainer.current_epoch = epoch - 1
                stopper.epoch_best = 9.56
                stopper.on_train_epoch_end(trainer, None)
                self.assertEqual(trainer.should_stop, epoch == 77)
                self.assertFalse(start_history_phase(paths, 'new/last.ckpt', meta, stopper))
                self.assertEqual(stopper.wait_epochs, epoch - 65)
            self.assertEqual(stopper.stopped_epoch, 77)
            boundary.write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError, 'mismatch'):
                start_history_phase(paths, str(boundary), meta, stopper)

    def test_live_queue_claims_only_remaining_jobs_in_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = copy.deepcopy(self.plan)
            active = str(list(plan)[2])
            old = dict(completed=[{}, {}], resume_plan={'config': active})
            with patch.object(history, 'AUDIT', root), patch.object(history, 'EDIT_LOCK', root / 'edit'), \
                    patch.object(history.sweep.serial, 'LOCK', root / 'serial'), \
                    patch.object(history.sweep.serial, 'wait_gpu'), patch.object(history, 'finished', return_value={}) as done, \
                    patch.object(history, 'check_archive') as check:
                queue = history.Queue(plan, old, 'new')
                queue.update('training', adopt=True, active=active, pid=12)
                initial = history.read_json(queue.file)
                self.assertEqual(len(initial['queued']), 13)
                for invalid in (initial['queued'][::-1], [active], [initial['queued'][0]] * 2):
                    history.save(queue.file, dict(initial, queued=invalid))
                    with self.assertRaisesRegex(RuntimeError, 'Unexpected queue'):
                        queue.update('between_runs')
                waiting = initial['queued'][1:]
                history.save(queue.file, dict(initial, queued=waiting))
                calls = []

                def run(recipe, cfg, lock, state):
                    calls.append(str(recipe))
                    self.assertFalse(lock.closed)
                    state('training', active=str(recipe), pid=13)
                    live = history.read_json(queue.file)
                    if len(calls) == 1:
                        live['queued'].pop(0)
                        history.save(queue.file, live)
                    return dict(config=str(recipe))

                with patch.object(history, 'run_one', side_effect=run):
                    history.dispatch(queue, plan, {}, active)
                done.assert_called_once_with(Path(active), plan[Path(active)], old['resume_plan'])
                self.assertEqual(calls, waiting[:1] + waiting[2:])
                self.assertEqual(check.call_count, 3)
                final = history.read_json(queue.file)
                self.assertEqual((final['status'], final['queued'], len(final['completed'])), ('complete', [], 14))
