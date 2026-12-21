"""Exercise duration-aware Phone69 training and both FP32 to BF16 transitions locally."""
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from common import Batch
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule, _cached_phone_batches
from scripts.server import phone69_bf16_handoff as handoff
from scripts.server import phone69_depth_sweep as sweep


class Phone69ContinuationTests(unittest.TestCase):
    def test_handoff_targets_only_a_matching_pair(self):
        queue = dict(status='training', active=str(sweep.FROZEN), commit='old', pid=34, controller_pid=23)
        run = dict(status='training', config=str(sweep.FROZEN), code_commit='old', pid=34, precision='32-true',
                   max_token_limit=6500, config_sha256=sweep.sha(sweep.FROZEN),
                   initial_weights=dict(frozen_parameters=394880))
        commands = {34: ['python', sweep.previous.TRAIN, str(sweep.FROZEN)],
                    23: ['python', 'scripts/server/phone69_depth_sweep.py', '--priority-after-pause', 'archive']}
        with patch.object(handoff, 'process', side_effect=lambda pid: ('S', commands[pid])):
            handoff.verify_identity(queue, run, 23, 34)
            for change in (dict(pid=35), dict(status='trained'), dict(config_sha256='other')):
                with self.assertRaises(RuntimeError):
                    handoff.verify_identity(queue, dict(run, **change), 23, 34)
            commands[34][-1] = str(sweep.STRIDE6)
            with self.assertRaises(RuntimeError):
                handoff.verify_identity(queue, run, 23, 34)

    def test_transition_waits_for_complete_epoch_and_thaws_on_verification_error(self):
        for valid in (True, False):
            with self.subTest(valid=valid), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                audit = root / 'audit'
                audit.mkdir()
                folder = root / 'training'
                folder.mkdir()
                source = root / 'source.yaml'
                source.write_text(yaml.safe_dump(dict(paths=dict(exp_dir=str(folder)))))
                old = dict(queued=list(map(str, list(sweep.RECIPES)[1:])), resume_plan=dict(config=str(sweep.STRIDE6)))
                sweep.save(audit / 'queue_state.json', old)
                before = dict(epoch=2, epochs=20, global_step=4900, status='training', pid=34,
                              epoch_boundary_metadata=dict(resume_completed_epochs=1, resume_global_step=2531))
                after = dict(before, epoch=3, global_step=5062, epoch_boundary_checkpoint='exact.ckpt')
                sweep.save(folder / 'run.json', before)
                signals = []

                def send(pid, sig):
                    signals.append((pid, sig))
                    if sig == signal.SIGTERM and pid == 34:
                        sweep.save(folder / 'run.json', dict(after, status='interrupted'))

                def validate(*args):
                    if not valid:
                        raise RuntimeError('missing Adam state')
                    return dict(completed_epochs=2, global_step=5062, boundary_sha256='digest')

                cfg = dict(paths=dict(exp_dir=str(folder), from_checkpoint=str(folder / 'link.ckpt')))
                with patch.object(sweep, 'AUDIT', audit), patch.object(sweep, 'FROZEN', source), \
                        patch.object(sweep, 'check_resume'), patch.object(sweep, 'continuation_recipe', return_value=cfg), \
                        patch.object(handoff, 'process', return_value=('T', [])), patch.object(handoff, 'verify_identity'), \
                        patch.object(handoff, 'wait_for'), patch.object(handoff, 'verify_boundary', side_effect=validate), \
                        patch.object(handoff.subprocess, 'check_output', return_value=b''), \
                        patch.object(handoff.time, 'sleep', side_effect=lambda _: sweep.save(folder / 'run.json', after)), \
                        patch.object(handoff.os, 'kill', side_effect=send):
                    if valid:
                        handoff.transition(23, 34, 2, 5062, root / 'archive')
                        proof = sweep.read_json(root / 'archive/paused_frozen.json')
                        self.assertEqual(proof['run']['global_step'], 5062)
                        self.assertEqual(signals[1:-1], [(23, signal.SIGTERM), (34, signal.SIGTERM)])
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'Adam'):
                            handoff.transition(23, 34, 2, 5062, root / 'archive')
                        self.assertTrue(audit.is_dir())
                        self.assertEqual(len(signals), 2)
                self.assertEqual(signals[0], (34, signal.SIGSTOP))
                self.assertEqual(signals[-1], (34, signal.SIGCONT))

    def test_full_rate_guards_and_exact_coverage(self):
        options = dict(phone_bucket_width=8, max_padded_frames=60)
        lengths = [20, 11, 21, 10, 20, 20, 8, 15]
        labels = [4, 6, 5, 6, 9, 8, 2, 3]

        def pack(tokens, limit):
            return _cached_phone_batches(list(enumerate(labels)), [(0, n) for n in lengths],
                                         tokens, options, 70, limit)

        for budget, limit in ((10, 1000000), (100, 1000000), (100, 28000)):
            batches = pack(budget, limit)
            self.assertEqual(sorted(i for batch in batches for i in batch), list(range(len(labels))))
            for batch in batches:
                padded = len(batch) * max(lengths[i] for i in batch)
                self.assertLessEqual(padded, 60)
                self.assertLessEqual(sum(labels[i] for i in batch), budget)
                self.assertLess(padded * (max(labels[i] for i in batch) + 1) * 70, limit)
        for tokens, limit in ((8, 1000000), (100, 14000)):
            with self.assertRaisesRegex(ValueError, 'exceeds'):
                pack(tokens, limit)
        lengths[0] = 61
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            pack(100, 1000000)

    def test_real_frontend_and_optimizer_dtypes(self):
        torch.manual_seed(42)
        cfg = sweep.continuation_recipe(sweep.FROZEN, sweep.FROZEN_BF16)
        cfg['paths']['global_stats_path'] = 'assets/statistics/global_stats.json'
        model = LibriSpeechRNNTModule.from_config(cfg)
        self.assertEqual(model.max_token_limit, 13000)
        self.assertEqual(model.phone69_batching['validation_token_limit'], 6500)
        encoder = model.model.transcriber
        seen = []
        gate = encoder.compression.stages[0]
        gate.register_forward_pre_hook(lambda layer, inputs: seen.append(inputs[0].detach().clone()))
        batch = Batch(torch.randn(3, 151, 80), torch.tensor([151, 131, 81], dtype=torch.int32),
                      torch.tensor([[4, 7, 2], [3, 2, 69], [6, 3, 69]], dtype=torch.int32),
                      torch.tensor([3, 2, 2], dtype=torch.int32))
        with torch.no_grad():
            model.eval()
            encoder(batch.features, batch.feature_lengths)
        model.train()
        with patch.object(model, 'log'), torch.autocast('cpu', dtype=torch.bfloat16):
            loss = model.training_step(batch, 0)
        self.assertEqual(encoder.last_frozen_dtype, torch.float32)
        torch.testing.assert_close(seen[0], seen[1], rtol=0, atol=0)
        self.assertEqual(model.last_rnnt_dtypes, (torch.bfloat16, torch.float32))
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        model.optimizer.step()
        self.assertTrue(model.optimizer.state)
        for param, state in model.optimizer.state.items():
            self.assertEqual(param.dtype, torch.float32)
            self.assertEqual(state['exp_avg'].dtype, torch.float32)
            self.assertEqual(state['exp_avg_sq'].dtype, torch.float32)
        self.assertTrue(all(p.grad is None for p in encoder.conformer_blocks[0].parameters()))
        self.assertTrue(all(p.grad is not None for p in gate.mixer.parameters()))

    def test_pair_continuation_uses_distinct_sources_then_unchanged_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'previous'
            archive.mkdir()
            first, stride, *remaining = sweep.RECIPES
            completed = [dict(config=str(first))]
            resume = dict(config=str(stride), commit='stride-start', pid=99999997, metadata=dict(
                resume_completed_epochs=6, resume_global_step=15186))
            old = dict(commit='ft-start', status='training', controller_pid=99999999, pid=99999998,
                       active=str(sweep.FROZEN), queued=list(map(str, [stride, *remaining])),
                       resume_plan=resume, completed=completed)
            run = dict(pid=old['pid'], code_commit=old['commit'], status='interrupted', config=old['active'],
                       epoch_boundary_checkpoint='ft.ckpt', initial_weights={'source_step': 136173},
                       epoch_boundary_metadata=dict(resume_completed_epochs=1, resume_global_step=2531))
            sweep.save(archive / 'queue_state.json', old)
            sweep.save(archive / 'paused_frozen.json', dict(run=run, boundary_sha256='ft', completed_epochs=1))
            calls = []

            def launch(path, config, lock, state, *, resume=None):
                calls.append((path, config['data']['max_token_limit'], resume))
                self.assertEqual(config['trainer']['precision'], 'bf16-mixed')
                return dict(config=str(path))

            mask = os.umask(0o077)
            try:
                with patch.object(sweep, 'AUDIT', root / 'current'), patch.object(sweep.previous, 'LOCK', root / 'lock'), \
                        patch.object(sweep, 'finished', return_value=completed[0]), patch.object(sweep, 'check_resume'), \
                        patch.object(sweep, 'wait_for_nine', return_value={}), patch.object(sweep.previous, 'wait_gpu'), \
                        patch.object(sweep, 'run_one', side_effect=launch):
                    sweep.main(bf16_after_pause=archive)
            finally:
                os.umask(mask)
            self.assertEqual([row[0] for row in calls], [sweep.FROZEN_BF16, sweep.STRIDE6_BF16, *remaining])
            self.assertEqual([row[1] for row in calls], [13000] + [6500] * 9)
            self.assertEqual([row[2]['metadata']['resume_global_step'] for row in calls[:2]], [2531, 15186])
            self.assertTrue(all(row[2] is None for row in calls[2:]))
            self.assertEqual(sweep.read_json(root / 'current/queue_state.json')['status'], 'complete')
            self.assertEqual(sweep.read_json(archive / 'queue_state.json'), old)

    def test_no_unrelated_config_changes(self):
        cfg = sweep.continuation_recipe(sweep.STRIDE6, sweep.STRIDE6_BF16)
        cfg['training']['learning_rate'] *= 2
        with tempfile.TemporaryDirectory() as tmp:
            altered = Path(tmp) / 'changed.yaml'
            altered.write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, 'Unexpected change'):
                sweep.continuation_recipe(sweep.STRIDE6, altered)
