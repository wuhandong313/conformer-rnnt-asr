"""Match the original L06 recipe, then preempt and resume only the uniform worker."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.server import phone69_batch_handoff as switch
from scripts.server import phone69_depth_sweep as sweep


class Gate7C60Tests(unittest.TestCase):
    def test_one_change_and_identical_initial_weights(self):
        import torch
        from conformer_rnnt.model import conformer_rnnt_model_from_config

        cfg = yaml.safe_load(sweep.C60.read_text())
        base = yaml.safe_load(sweep.GATE6.read_text())
        torch.manual_seed(42)
        ref = conformer_rnnt_model_from_config(base)
        torch.manual_seed(42)
        new = conformer_rnnt_model_from_config(cfg)
        torch.testing.assert_close(new.state_dict(), ref.state_dict(), rtol=0, atol=0)
        gate = new.transcriber.compression.stages[0]
        self.assertIsNone(gate.uniform_rate)
        self.assertEqual(gate.candidate_fraction, .60)
        self.assertNotEqual(cfg['paths']['exp_dir'], base['paths']['exp_dir'])
        base['paths']['exp_dir'] = cfg['paths']['exp_dir']
        base['model']['compression']['stages'][0]['mixer']['candidate_fraction'] = .60
        self.assertEqual(cfg, base)

    def test_switch_rejects_wrong_controller_or_worker(self):
        recipe = str(sweep.UNIFORM6)
        run = dict(pid=34, status='training', config=recipe, config_sha256=sweep.sha(sweep.UNIFORM6),
                   code_commit='a', precision='32-true', max_token_limit=6500)
        queue = dict(pid=34, controller_pid=12, commit='a', active=recipe, status='training')
        commands = {12: ['python', 'scripts/server/phone69_depth_sweep.py', '--adopt-queue',
                         'snapshot', '--uniform-after-stride6'],
                    34: ['python', sweep.previous.TRAIN, recipe]}
        with patch.object(switch, 'process', side_effect=lambda pid: ('S', commands[pid])):
            switch.verify_identity(queue, run, 12, 34, c60=True)
            for pid in commands:
                with self.subTest(pid=pid), patch.dict(commands, {pid: ['other']}):
                    with self.assertRaises(RuntimeError):
                        switch.verify_identity(queue, run, 12, 34, c60=True)

    def test_priority_run_resume_and_untouched_pairs(self):
        old = dict(completed=[dict(config=str(p)) for p in (sweep.GATE6, sweep.STRIDE6)],
                   resume_plan=dict(config=str(sweep.STRIDE6)), priority_resume=dict(config=str(sweep.FROZEN_LARGE)),
                   priority_result=dict(epoch=20))
        recovery = dict(config=str(sweep.UNIFORM6), checkpoint='uniform.ckpt')
        calls = []

        def train(recipe, cfg, lock, state, *, resume=None):
            calls.append((recipe, resume))
            state('training', active=str(recipe), pid=123)
            if recipe == sweep.C60:
                q = sweep.read_json(sweep.AUDIT / 'queue_state.json')
                self.assertEqual(q['queued'], [str(sweep.UNIFORM6)] + list(map(str, list(sweep.RECIPES)[2:])))
                self.assertEqual(q['uniform_resume'], recovery)
            return dict(config=str(recipe))

        mask = os.umask(0o077)
        self.addCleanup(os.umask, mask)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(sweep, 'AUDIT', root / 'audit'), patch.object(sweep.previous, 'LOCK', root / 'lock'), \
                    patch.object(sweep, 'uniform_handoff', return_value=(old, recovery)), \
                    patch.object(sweep, 'wait_for_nine', return_value={}), patch.object(sweep.previous, 'wait_gpu'), \
                    patch.object(sweep, 'run_one', side_effect=train):
                sweep.main(c60_after_pause=root)
            self.assertEqual(calls, [(sweep.C60, None), (sweep.UNIFORM6, recovery)]
                             + [(p, None) for p in list(sweep.RECIPES)[2:]])
            self.assertEqual(sweep.read_json(root / 'audit/queue_state.json')['status'], 'complete')
