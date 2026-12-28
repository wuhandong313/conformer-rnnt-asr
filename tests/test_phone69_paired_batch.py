"""Verify the D128 epoch handoff and subsequent D96 jobs without GPU access."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
import yaml

from scripts.server import phone69_ddp_resize as resize, phone69_paired_batch as batch
from scripts.server.phone69_batch_handoff import verify_boundary
from scripts.server.phone69_placement_supplement import save, sha


class PairedBatchTests(unittest.TestCase):
    def test_batch_only_and_three_depth_pairs(self):
        out = Path(yaml.safe_load(batch.SOURCE.read_text())['paths']['exp_dir']).parent
        with patch.object(batch.ddp, 'PAIRED_OUT', out), patch.object(batch, 'OUT', out.parent / batch.OUT.name):
            jobs = batch.plan()
        self.assertEqual(len(jobs), 7)
        self.assertEqual([str(p).split('depth_')[1].split('_b')[0] for p, *_ in jobs],
                         ['gate7_d128_l12'] + [f'{method}_d96_l{depth:02d}' for depth in (6, 8, 10)
                                               for method in ('stride4', 'gate7')])
        for i, (path, cfg, folder, digest) in enumerate(jobs):
            source = yaml.safe_load(batch.ddp.PAIRED_RECIPES[i].read_text())
            self.assertEqual((source['training'], source['model']), (cfg['training'], cfg['model']))
            self.assertEqual(cfg['data']['phone69_batching']['per_rank_token_limit'] * 4, 26000)
            self.assertEqual(cfg['data']['phone69_batching']['validation_token_limit'], 6500)
            self.assertEqual(cfg['data']['max_token_limit'], 26000)
            self.assertEqual(640 // cfg['trainer']['val_check_interval'], 9)
            self.assertEqual(bool(cfg['paths']['from_checkpoint']), i == 0)
            self.assertEqual(digest, sha(path))

    def test_source_requires_all_six_pending_and_the_expected_launcher(self):
        ranks = [11, 12, 13, 14]
        recipe = str(batch.SOURCE)
        q = dict(status='training', controller_pid=9, pid=10, active=recipe, commit=batch.SOURCE_COMMIT,
                 completed=[], queued=list(map(str, batch.PENDING)), gpus=[4, 5, 6, 7], devices=list('abcd'))
        r = dict(status='training', pid=11, config=recipe, config_sha256=sha(recipe), world_size=4,
                 precision='32-true', max_token_limit=8300, split_phone69_batches=True, resume_checkpoint=None,
                 visible_devices='a,b,c,d', code_commit=batch.SOURCE_COMMIT)
        args = {9: ['python', '-Bu', 'scripts/server/phone69_ddp_queue.py', batch.SOURCE_COMMIT, '--paired-depths'],
                10: ['python', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc-per-node=4',
                     '--max-restarts=0', batch.ddp.TRAIN, recipe],
                **{pid: ['python', '-u', batch.ddp.TRAIN, recipe] for pid in ranks}}
        with patch.object(batch, 'process', side_effect=lambda pid: ('S', args[pid])):
            batch.identify(q, r, 10, ranks)
            for change in ({'queued': q['queued'][1:]}, {'queued': q['queued'][::-1]}, {'completed': ['other']},
                           {'commit': 'other'}, {'pid': 44}):
                with self.assertRaises(RuntimeError):
                    batch.identify(dict(q, **change), r, 10, ranks)
            args[12][-1] = 'unrelated'
            with self.assertRaises(RuntimeError):
                batch.identify(q, r, 10, ranks)

    def test_all_ranks_can_hold_contexts_on_first_gpu(self):
        devices = list('abcd')
        processes = dict(a='14 13 12 11', b='12', c='13', d='14')
        with patch.object(batch.ddp, 'gpu_query', side_effect=lambda uuid, query: processes[uuid]):
            args = (dict(devices=devices), devices, [11, 12, 13, 14])
            batch.check_devices(*args)
            for bad in ('12 13 14', '11 12 13 14 99', ''):
                processes['a'] = bad
                with self.assertRaises(RuntimeError):
                    batch.check_devices(*args)

    def test_resume_8300_and_rotate_full_checkpoint(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            src = root / 'source'
            out = root / 'target'
            out.mkdir()
            folder = src / 'model'
            cp = folder / 'checkpoints'
            cp.mkdir(parents=True)
            winner = cp / 'val-none-epoch=06-step=13680.ckpt'
            winner.write_bytes(b'validation')
            step = 7 * 1980
            boundary = cp / f'epoch-boundary-epoch=07-step={step}-fixture.ckpt'
            meta = dict(resume_at_epoch_boundary=True, resume_completed_epochs=7, resume_global_step=step,
                        previous_max_token_limit=8300)
            val = dict(monitor='Losses/val_loss', best_model_path=str(winner), best_model_score=16.0)
            torch.save(dict(epoch=7, global_step=step, phone69_epoch_boundary=meta, offline_native_definition={},
                            optimizer_states=[dict(state={0: dict(step=step)})], lr_schedulers=[dict(last_epoch=step)],
                            callbacks={'val': val}, hyper_parameters={'max_token_limit': 8300},
                            loops={'fit_loop': {'epoch_progress': {'current': {'completed': 7}}}}), boundary)
            q = dict(commit='previous', controller_pid=9, queued=['d96'])
            save(src / 'queue_state.json', q)
            old = dict(epoch=7, min_epochs=40, config=str(batch.SOURCE), status='training', pid=11,
                       global_step=step-80, offline_native_definition={},
                       epoch_boundary_metadata=dict(meta, resume_completed_epochs=6, resume_global_step=6*1980))
            new = dict(old, epoch_boundary_metadata=meta, epoch_boundary_checkpoint=str(boundary),
                       global_step=step, last_epoch_throughput=dict(epoch=7, epoch_utterances=132553))
            with self.assertRaises(RuntimeError):
                verify_boundary(new, folder, 7, step)
            save(folder / 'run.json', old)
            with (patch.object(resize, 'process', return_value=('T', [])),
                  patch.object(resize, 'revision'), patch.object(resize, 'wait_for'),
                  patch.object(resize.time, 'sleep', side_effect=lambda _: save(folder / 'run.json', new)),
                  patch.object(resize.os, 'kill') as kill):
                resume = resize.retire(folder, q, 10, [11, 12, 13, 14], 7, 'rev', Mock(), steps_per_epoch=1980,
                                       previous_limit=8300, source_dir=src, target_dir=out, verify=Mock())
            self.assertEqual(resume['metadata'], meta)
            self.assertEqual(resume['previous_best'], str(winner))
            self.assertEqual(resume['sha256'], sha(boundary))
            self.assertEqual(sha(out / 'before_resize' / winner.name), sha(winner))
            self.assertEqual([call.args for call in kill.call_args_list],
                             [(11, resize.signal.SIGSTOP), (10, resize.signal.SIGTERM), (11, resize.signal.SIGCONT)])
            self.assertEqual(batch.read_json(src / 'queue_state.json')['queued'], [])
            self.assertEqual(batch.read_json(out / 'verified_boundary.json')['queue'], q)

    def test_resume_only_first_then_validate_six_fresh_jobs(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            devices = list('abcd')
            old = root / '0/checkpoints/old.ckpt'
            old.parent.mkdir(parents=True)
            old.write_bytes(b'prior')
            resume = dict(checkpoint=str(old), sha256=sha(old), previous_best_loss=20.0,
                          metadata=dict(resume_global_step=13860, resume_completed_epochs=7))
            jobs = []
            for i, p in enumerate(batch.ddp.PAIRED_RECIPES):
                recipe = batch.target(p)
                cfg = yaml.safe_load(recipe.read_text())
                cfg['paths']['from_checkpoint'] = str(old.with_name('batch-source.ckpt')) if i == 0 else None
                jobs.append((recipe, cfg, root / str(i), sha(recipe)))
            pending = [str(j[0]) for j in jobs]
            done = []

            def launch(recipe, cfg, folder, digest, uuids, commit, state, resume=None):
                folder.mkdir(exist_ok=True)
                self.assertEqual(bool(resume), len(done) == 0)
                self.assertEqual(uuids, devices)
                if resume:
                    self.assertEqual(Path(cfg['paths']['from_checkpoint']).resolve(), old.resolve())
                save(folder / 'run.json', dict(last_epoch_throughput=dict(epoch_utterances=132553),
                                               restored_adam_step=13860, restored_scheduler_step=13860,
                                               phone69_batching=cfg['data']['phone69_batching']))
                steps = 13860 + 33 * 640 if resume else 40 * 640
                return dict(epoch=40, global_step=steps, best_validation_loss=12.0)

            def gpu(card, query):
                return devices[card - 4] if query == 'gpu=uuid' else ''

            with (patch.object(batch.ddp, 'LOCKS', root), patch.object(batch, 'check_checkout'),
                  patch.object(batch.ddp, 'gpu_query', side_effect=gpu),
                  patch.object(batch.ddp, 'launch', side_effect=launch)):
                batch.run_queue(jobs, resume, devices, 'rev', Mock(), pending, done)
            self.assertEqual((pending, len(done)), ([], 7))
