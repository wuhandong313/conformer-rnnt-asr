"""Local CPU tests of the two new models and the handoff between checkouts."""
import fcntl
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
import yaml

from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from scripts.server import phone69_d96_l12 as l12
from scripts.server.phone69_placement_supplement import save, sha


DEVICES = [f'GPU-{g}' for g in l12.ddp.GPUS]


def source_state(n):
    names = list(map(str, l12.PREVIOUS))
    result = dict(commit=l12.SOURCE_COMMIT, controller_pid=17, devices=DEVICES, gpus=[4, 5, 6, 7],
                  completed=[dict(config=name, code_commit=l12.SOURCE_COMMIT) for name in names[:n]],
                  queued=names[n + 1:], status='complete')
    if n < len(names):
        result.update(active=names[n], status='training')
    return result


class D96L12Tests(unittest.TestCase):
    def test_configs_match_l10_and_held_l12_and_run_forward(self):
        jobs = l12.plan()
        self.assertEqual(len(jobs), 2)
        for method, (path, cfg, folder, digest) in zip(('stride4', 'gate7'), jobs):
            self.assertIn(f'_{method}_d96_l12_b34000_', path.name)
            held = Path('configs') / l12.ddp.PAIRED_OUT.name / path.name.replace('_b34000_', '_b8300_')
            old = yaml.safe_load(held.read_text())
            for key in ('training', 'model', 'tokenizer', 'seed', 'decoding'):
                self.assertEqual(cfg[key], old[key])
            self.assertEqual(folder.parent, l12.OUT)
            self.assertEqual(digest, sha(path))
            self.assertEqual(cfg['data']['phone69_batching']['per_rank_token_limit'], 8500)
            self.assertEqual(cfg['trainer']['val_check_interval'], 52)
            self.assertIsNone(cfg['paths']['from_checkpoint'])
            cfg['paths']['global_stats_path'] = 'assets/statistics/global_stats.json'
            module = LibriSpeechRNNTModule.from_config(cfg).eval()
            self.assertEqual(module.offline_native_definition['layers'], [2, 10] if method == 'stride4' else [1, 11])
            with torch.no_grad():
                scores, sizes, _, _ = module.model(torch.randn(2, 53, 80), torch.tensor([53, 39]),
                                                   torch.randint(0, 69, (2, 6)), torch.tensor([6, 4]))
            self.assertEqual(scores.shape[2:], (6, 70))
            self.assertTrue(torch.isfinite(scores).all() and (sizes > 0).all())

    def test_require_all_seven_successes_in_order(self):
        q = source_state(4)
        self.assertFalse(l12.check_predecessor(q, DEVICES))
        for change in (dict(status='failed'), dict(queued=q['queued'][::-1]), dict(commit='other'),
                       dict(devices=DEVICES[::-1]), dict(active='unknown'), dict(status='complete')):
            with self.assertRaises(RuntimeError):
                l12.check_predecessor(dict(q, **change), DEVICES)
        with (patch.object(l12, 'read_json', return_value=q), patch.object(l12, 'process', return_value=(None, []))):
            with self.assertRaisesRegex(RuntimeError, 'controller exited'):
                l12.wait_for_previous(DEVICES, Mock())
        with patch.object(l12.ddp, 'finished', return_value={}):
            with self.assertRaisesRegex(RuntimeError, 'Gate7 L10'):
                l12.check_predecessor(source_state(7), DEVICES)

    def test_wait_then_launch_both_under_the_original_locks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, locks = root / 'followup', root / 'locks'
            locks.mkdir()
            for gpu in l12.ddp.GPUS:
                (locks / f'gpu{gpu}.lock').touch()
            jobs = [(p, cfg, out / folder.name, h) for p, cfg, folder, h in l12.plan()]
            manifest = [dict(config=str(p), sha256=sha(p)) for p in l12.PREVIOUS]
            save(root / 'deployment.json', dict(commit=l12.SOURCE_COMMIT, devices=DEVICES, jobs=manifest))
            save(root / 'queue_state.json', source_state(4))
            done = source_state(7)
            launched = []

            def release(_):
                q = l12.read_json(out / 'queue_state.json')
                self.assertEqual(q['status'], 'waiting_for_predecessor')
                self.assertEqual(q['queued'], list(map(str, l12.RECIPES)))
                self.assertEqual(launched, [])
                save(root / 'queue_state.json', done)

            def launch(p, cfg, folder, digest, devices, commit, state, resume):
                self.assertIsNone(resume)
                self.assertEqual(l12.read_json(out / 'queue_state.json')['active'], str(p))
                for gpu in l12.ddp.GPUS:
                    with (locks / f'gpu{gpu}.lock').open('a') as lock:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                launched.append(str(p))
                folder.mkdir()
                save(folder / 'run.json', dict(last_epoch_throughput=dict(epoch_utterances=132553),
                                               phone69_batching=cfg['data']['phone69_batching']))
                return dict(config=str(p), epoch=80, global_step=41280)

            args = ['python', '-Bu', 'scripts/server/phone69_paired_batch.py', l12.SOURCE_COMMIT]
            with (patch.object(l12, 'SOURCE', root), patch.object(l12, 'OUT', out),
                  patch.object(l12, 'LOCKS', locks), patch.object(l12, 'check_checkout'),
                  patch.object(l12, 'plan', return_value=jobs), patch.object(l12.os, 'umask'),
                  patch.object(l12.batch, 'check_checkout'), patch.object(l12.time, 'sleep', side_effect=release),
                  patch.object(l12, 'process', return_value=('S', args)),
                  patch.object(l12.ddp, 'finished', return_value=done['completed'][-1]),
                  patch.object(l12.ddp, 'gpu_query', side_effect=lambda g, q: f'GPU-{g}' if q == 'gpu=uuid' else ''),
                  patch.object(l12.ddp, 'launch', side_effect=launch)):
                l12.main('test-revision')
                with self.assertRaises(FileExistsError):
                    l12.main('test-revision')
            self.assertEqual(launched, list(map(str, l12.RECIPES)))
            self.assertEqual(l12.read_json(root / 'queue_state.json'), done)
            state = l12.read_json(out / 'queue_state.json')
            self.assertEqual((state['status'], state['queued']), ('complete', []))
            self.assertEqual([j['config'] for j in state['completed']], launched)
            self.assertEqual([j['config'] for j in l12.read_json(out / 'deployment.json')['jobs']], launched)
