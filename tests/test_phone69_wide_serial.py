from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import Mock, patch

import yaml

from scripts.server import phone69_wide_serial as serial


class WideSerialTests(unittest.TestCase):
    def test_recipes_only_change_batching_and_devices(self):
        out = Path('/home/researcher/conformer-rnnt-asr-phone69-92cbf68/output')
        with (patch.object(serial, 'OUT', out / serial.OUT.name),
              patch.object(serial.single, 'OUT', out / serial.single.OUT.name),
              patch.object(serial.os.path, 'lexists', return_value=False)):
            jobs = serial.plan()
        self.assertEqual(list(jobs), [4, None, 7, 6, 5])
        self.assertEqual(len({job[2] for job in jobs.values()}), 5)
        for lane, (recipe, cfg, folder, digest) in jobs.items():
            source = yaml.safe_load(serial.single.recipe_for(lane or 0).read_text())
            self.assertEqual(serial.sha(recipe), digest)
            self.assertEqual(cfg['training'], source['training'])
            self.assertEqual(cfg['model'], source['model'])
            self.assertEqual(cfg['seed'], 42)
            self.assertEqual(cfg['trainer']['precision'], '32-true')
            self.assertEqual(cfg['trainer']['strategy'], 'ddp')
            self.assertTrue(cfg['trainer']['split_phone69_batches'])
            self.assertTrue(cfg['trainer']['sync_batchnorm'])
            self.assertEqual(cfg['trainer']['devices'], 4)
            self.assertEqual(cfg['trainer']['accumulate_grad_batches'], 1)
            self.assertEqual(cfg['data']['max_token_limit'], 26000)
            self.assertEqual(cfg['data']['phone69_batching']['per_rank_token_limit'], 6500)
            self.assertEqual(serial.DDP_STEPS // cfg['trainer']['val_check_interval'],
                             serial.SINGLE_STEPS // source['trainer']['val_check_interval'])
            if lane is None:
                self.assertIsNone(cfg['paths']['from_checkpoint'])
                self.assertEqual(folder.parent, out / serial.OUT.name)
                self.assertEqual(cfg['model']['num_layers'], 10)
            else:
                self.assertEqual(source['paths']['exp_dir'], str(folder))
                self.assertEqual(Path(cfg['paths']['from_checkpoint']), folder / 'checkpoints/ddp4-source.ckpt')
                self.assertEqual(cfg['data']['phone69_mel_cache'], source['data']['phone69_mel_cache'])

    def test_common_epoch_skips_published_boundary(self):
        rows = [dict(epoch=e, global_step=s, min_epochs=40) for e, s in
                [(2, 3900), (2, 4800), (3, 5200), (3, 5600)]]
        self.assertEqual(serial.common_epoch(rows), 3)
        rows[-1]['global_step'] = 3 * serial.SINGLE_STEPS
        self.assertEqual(serial.common_epoch(rows), 4)
        rows[-1]['epoch'] = 40
        with self.assertRaises(RuntimeError):
            serial.common_epoch(rows)

    def test_retirement_requires_verified_checkpoint_and_releases_pause(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            row = dict(epoch=1, global_step=serial.SINGLE_STEPS, status='training', pid=23,
                       epoch_boundary_metadata={'resume_completed_epochs': 1})
            serial.save(folder / 'run.json', row)
            with (patch.object(serial, 'identify', return_value=({}, row)),
                  patch.object(serial, 'process', return_value=('T', [])),
                  patch.object(serial, 'wait_for'), patch.object(serial.os, 'kill') as kill,
                  patch.object(serial, 'verify_source', side_effect=RuntimeError('bad checkpoint'))):
                with self.assertRaisesRegex(RuntimeError, 'bad checkpoint'):
                    serial.retire(7, 23, 'GPU-card', folder, 1, 'rev')
                self.assertEqual([c.args for c in kill.call_args_list],
                                 [(23, signal.SIGSTOP), (23, signal.SIGCONT)])
                kill.reset_mock()
                serial.save(folder / 'run.json', dict(row, pid=24))
                with self.assertRaises(RuntimeError):
                    serial.retire(7, 23, 'GPU-card', folder, 1, 'rev')
                kill.assert_not_called()

    def test_rotated_top_k_only_allowed_for_historical_inspection(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / 'checkpoints/epoch-boundary-epoch=01-step=2557-demo.ckpt'
            path.parent.mkdir()
            path.write_bytes(b'snapshot')
            winner = path.with_name('val-older.ckpt')
            meta = dict(resume_at_epoch_boundary=True, resume_completed_epochs=1, resume_global_step=2557,
                        previous_max_token_limit=6500)
            row = dict(epoch_boundary_metadata=meta, epoch_boundary_checkpoint=str(path),
                       config=str(serial.single.recipe_for(4)), offline_native_definition={'version': 2},
                       last_epoch_throughput=dict(epoch=1, epoch_utterances=132553))
            cp = dict(epoch=1, global_step=2557, phone69_epoch_boundary=meta, offline_native_definition={'version': 2},
                      hyper_parameters={'max_token_limit': 6500}, lr_schedulers=[{'last_epoch': 2557}],
                      optimizer_states=[dict(state={0: {'step': 2557}})],
                      loops={'fit_loop': {'epoch_progress': {'current': {'completed': 1}}}},
                      callbacks={'val': dict(monitor='Losses/val_loss', best_model_path=str(winner), best_model_score=8)})
            with patch('torch.load', return_value=cp):
                self.assertEqual(serial.verify_source(row, folder, 1, 4, historical=True)['global_step'], 2557)
                with self.assertRaisesRegex(RuntimeError, 'missing best'):
                    serial.verify_source(row, folder, 1, 4)
                winner.touch()
                self.assertEqual(serial.verify_source(row, folder, 1, 4)['best'], str(winner))
                cp['lr_schedulers'][0]['last_epoch'] -= 1
                with self.assertRaises(RuntimeError):
                    serial.verify_source(row, folder, 1, 4, historical=True)

    def test_check_source_pid_command_and_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = str(serial.single.recipe_for(4))
            batch = dict(pid=31, config=source, sha256=serial.sha(source), commit=serial.SOURCE_COMMIT, uuid='GPU-a')
            row = dict(pid=31, config=source, code_commit=batch['commit'], config_sha256=batch['sha256'],
                       status='training', max_token_limit=6500, precision='32-true', resume_checkpoint=None)
            queue = dict(pid=31, status='training', active=source, recipe=source, gpu=4, uuid=batch['uuid'],
                         controller_pid=30, commit=batch['commit'])
            commands = {30: ['python', 'scripts/server/phone69_wide_singles.py', batch['commit'], '--gpu', '4'],
                        31: ['python', '-u', serial.ddp.TRAIN, source]}
            for name, data in [('train.launch.json', batch), ('run.json', row), ('state.json', queue)]:
                serial.save(folder / name, data)
            with (patch.object(serial, 'process', side_effect=lambda pid: ('S', commands[pid])),
                  patch.object(serial, 'source_state', return_value=folder / 'state.json')):
                self.assertEqual(serial.identify(4, 31, 'GPU-a', folder), (queue, row))
                with self.assertRaises(RuntimeError):
                    serial.identify(4, 31, 'GPU-b', folder)
                commands[30][-1] = '5'
                with self.assertRaises(RuntimeError):
                    serial.identify(4, 31, 'GPU-a', folder)
                commands[31][-1] = 'unrelated'
                with self.assertRaises(RuntimeError):
                    serial.identify(4, 31, 'GPU-a', folder)

    def test_verified_boundary_is_archived_and_source_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'job'
            (folder / 'checkpoints').mkdir(parents=True)
            source = folder / 'checkpoints/epoch-boundary-epoch=03-step=7671-demo.ckpt'
            source.write_bytes(b'weights with optimizer')
            winner = source.with_name('val-best.ckpt')
            winner.write_bytes(b'best')
            last = source.with_name('last.ckpt')
            last.write_bytes(b'mutable')
            row = dict(epoch=3, global_step=7671, status='training', pid=31,
                       epoch_boundary_checkpoint=str(source), epoch_boundary_metadata=dict(
                           resume_completed_epochs=3, resume_global_step=7671))
            serial.save(folder / 'run.json', row)
            queue = dict(pid=31, controller_pid=30)
            serial.save(root / 'lane.json', queue)
            proof = dict(boundary_sha256=serial.sha(source), best=str(winner), best_loss=42)
            with (patch.object(serial, 'OUT', root), patch.object(serial, 'identify', return_value=(queue, row)),
                  patch.object(serial, 'source_state', return_value=root / 'lane.json'),
                  patch.object(serial, 'process', return_value=('T', [])), patch.object(serial, 'wait_for'),
                  patch.object(serial.os, 'kill') as kill, patch.object(serial.single, 'check_checkout'),
                  patch.object(serial, 'verify_source', return_value=proof)):
                resume = serial.retire(4, 31, 'GPU-a', folder, 3, 'rev')
                self.assertEqual(resume['sha256'], serial.sha(source))
                self.assertEqual([c.args for c in kill.call_args_list],
                                 [(31, signal.SIGSTOP), (31, signal.SIGTERM), (31, signal.SIGCONT)])
                self.assertEqual(serial.read_json(root / 'lane.json')['status'], 'superseded')
                self.assertTrue((root / 'gpu4' / winner.name).samefile(winner))
                last.write_bytes(b'changed')
                self.assertEqual((root / 'gpu4' / last.name).read_bytes(), b'mutable')

    def test_serial_order_and_no_resume_after_failure(self):
        for fail in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                jobs, resumes, completed, calls = {}, {}, [], []
                devices = [f'GPU-{g}' for g in serial.ddp.GPUS]
                for lane in serial.ORDER:
                    recipe = serial.recipe_for(lane)
                    folder = root / recipe.stem
                    leaf = folder / 'checkpoints'
                    if lane is not None:
                        leaf.mkdir(parents=True)
                        source = leaf / 'immutable.ckpt'
                        source.write_bytes(b'original')
                        resumes[lane] = dict(checkpoint=str(source), sha256=serial.sha(source), previous_best_loss=33,
                                             metadata={'resume_completed_epochs': 1, 'resume_global_step': 2557})
                        serial.save(folder / 'run.json', dict(restored_scheduler_step=2557, restored_adam_step=2557))
                    cfg = dict(paths=dict(from_checkpoint=str(leaf / 'ddp4-source.ckpt') if lane else None))
                    jobs[lane] = (recipe, cfg, folder, serial.sha(recipe))

                def launch(recipe, cfg, folder, digest, gpus, commit, state, resume=None):
                    calls.append(str(recipe))
                    if fail and len(calls) == 2:
                        raise RuntimeError('worker failed')
                    self.assertEqual(gpus, devices)
                    self.assertEqual(resume is None, len(calls) == 2)
                    if resume:
                        self.assertTrue(Path(cfg['paths']['from_checkpoint']).samefile(resume['checkpoint']))
                    return dict(epoch=40, global_step=2557+39*640 if resume else 40*640, best_validation_loss=21)

                def query(gpu, key):
                    return f'GPU-{gpu}' if key == 'gpu=uuid' else ''

                with (patch.object(serial.ddp, 'LOCKS', root), patch.object(serial.ddp, 'gpu_query', query),
                      patch.object(serial.ddp, 'launch', launch), patch.object(serial.single, 'check_checkout')):
                    expected = [str(job[0]) for job in jobs.values()]
                    args = (jobs, resumes, devices, 'main', Mock(), list(expected), completed)
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, 'worker failed'):
                            serial.run_queue(*args)
                        self.assertEqual(calls, expected[:2])
                        self.assertEqual(len(completed), 1)
                    else:
                        serial.run_queue(*args)
                        self.assertEqual(calls, expected)
                        self.assertEqual(len(completed), 5)
