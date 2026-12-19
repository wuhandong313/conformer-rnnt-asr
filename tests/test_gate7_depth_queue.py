"""Local-only regression checks for the L1 depth queue and epoch-level patience."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from scripts.server.phone69_gate7_depth_queue import CONTINUE, FRESH, SOURCE, completed_boundary

try:
    import torch
    from pytorch_lightning import LightningModule
    from torch.utils.data import DataLoader, TensorDataset
    from conformer_rnnt.epoch_stopping import EpochValidationStop
    from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
    from scripts.server import train_phone69_460h_one as entry
    RUNTIME = True
except ModuleNotFoundError:
    RUNTIME = False


class QueueTests(unittest.TestCase):
    def test_only_depth_schedule_and_paths_change(self):
        original = yaml.safe_load(SOURCE.read_text())
        for path, depth in [(CONTINUE, 10), (FRESH, 9)]:
            cfg = yaml.safe_load(path.read_text())
            expected = copy.deepcopy(original)
            folder = Path(cfg['paths']['exp_dir'])
            self.assertEqual(folder.name, path.stem.replace('server_', 'exp_'))
            expected['paths'].update(exp_dir=str(folder),
                                     from_checkpoint=str(folder / 'resume-epoch50.ckpt') if depth == 10 else None)
            expected['model']['num_layers'] = depth
            expected['training'].update(epochs=80, min_epochs=65, early_stopping=dict(
                monitor='Losses/val_loss', patience_epochs=15, min_delta=0.01))
            self.assertEqual(cfg, expected)

    def test_no_mid_epoch_handoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp)
            cp = exp / 'checkpoints' / 'epoch-boundary-epoch=50-step=99000-abc.ckpt'
            cp.parent.mkdir()
            cp.touch()
            best = exp / 'checkpoints' / 'val.ckpt'
            best.touch()
            (exp / 'best_checkpoint.txt').write_text(str(best))
            metadata = dict(resume_completed_epochs=50, resume_at_epoch_boundary=True,
                            resume_global_step=99000, previous_max_token_limit=8300)
            run = dict(status='trained', epoch=50, global_step=99000, epoch_boundary_metadata=metadata,
                       max_token_limit=8300, epoch_boundary_checkpoint=str(cp), best_checkpoint=str(best))
            self.assertEqual(completed_boundary(run, exp, 50), cp)
            for change in [dict(status='training'), dict(epoch=49), dict(global_step=98999),
                           dict(epoch_boundary_metadata=dict(metadata, resume_at_epoch_boundary=False))]:
                with self.assertRaises(RuntimeError):
                    completed_boundary(dict(run, **change), exp, 50)


@unittest.skipUnless(RUNTIME, 'Requires local Lightning')
class EpochStopTests(unittest.TestCase):
    def test_minimum_over_checks_once_per_epoch_and_resume(self):
        callback = EpochValidationStop('loss', patience_epochs=2, min_delta=.01)
        trainer = SimpleNamespace(sanity_checking=False, should_stop=False, min_epochs=5)
        for epoch, losses in enumerate([[10., 11.], [10.5, 10.1], [9.98, 20.], [9.975], [10.]], 1):
            trainer.current_epoch = epoch - 1
            for loss in losses:
                trainer.callback_metrics = {'loss': loss}
                callback.on_validation_end(trainer, None)
            self.assertFalse(trainer.should_stop)
            callback.on_train_epoch_end(trainer, None)
            self.assertEqual(callback.wait_epochs, [0, 1, 0, 1, 2][epoch - 1])
            restored = EpochValidationStop('loss', patience_epochs=2, min_delta=.01)
            restored.load_state_dict(callback.state_dict())
            callback = restored
        self.assertEqual(callback.stopped_epoch, 5)
        self.assertTrue(trainer.should_stop)

    def test_both_models_and_real_checkpoint_compatibility(self):
        def make(path):
            config = yaml.safe_load(path.read_text())
            config['paths']['global_stats_path'] = 'assets/statistics/global_stats.json'
            return LibriSpeechRNNTModule.from_config(config)
        old, ten, nine = map(make, (SOURCE, CONTINUE, FRESH))
        self.assertEqual(old.offline_native_definition, ten.offline_native_definition)
        ten.load_state_dict(old.state_dict(), strict=True)
        self.assertEqual(nine.offline_native_definition['layers'], [1, 8])
        self.assertEqual(sum(p.numel() for p in nine.parameters()), 3892142)
        self.assertEqual(nine.phone69_mel_cache, old.phone69_mel_cache)

    def test_full_trainer_continuation_preserves_previous_winner(self):
        class Tiny(LightningModule):
            def __init__(self):
                super().__init__()
                self.save_hyperparameters({'max_token_limit': 8300})
                self.w = torch.nn.Parameter(torch.tensor(1.0))

            def training_step(self, batch, batch_idx):
                loss = self.w.square()
                self.log('Losses/train_loss', loss)
                return loss

            def validation_step(self, batch, batch_idx):
                self.log('Losses/val_loss', 1. if self.current_epoch == 0 else 2.)

            def configure_optimizers(self):
                optimizer = torch.optim.Adam(self.parameters(), lr=.001)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
                return dict(optimizer=optimizer, lr_scheduler=dict(scheduler=scheduler, interval='step'))

            def train_dataloader(self):
                return DataLoader(TensorDataset(torch.ones(5)), batch_size=1)

            def val_dataloader(self):
                return DataLoader(TensorDataset(torch.ones(1)), batch_size=1)

        with tempfile.TemporaryDirectory() as tmp, patch.dict('sys.modules', {'s3fs': None}), \
                patch.object(entry.LibriSpeechRNNTModule, 'from_config', side_effect=lambda _: Tiny()):
            cfg = yaml.safe_load(CONTINUE.read_text())
            cfg['model'].pop('segment_attention')
            cfg['model']['compression'] = {'filter': 'none'}
            cfg['trainer'].update(accelerator='cpu', val_check_interval=2, log_every_n_steps=1)
            path = Path(tmp) / 'config.yaml'
            old = Path(tmp) / 'old'
            new = Path(tmp) / 'new'
            cfg['paths'].update(exp_dir=str(old), from_checkpoint=None)
            cfg['training'] = dict(epochs=1)
            path.write_text(yaml.safe_dump(cfg))
            entry.main(str(path))
            source = json.loads((old / 'run.json').read_text())
            ckpt = completed_boundary(source, old, 1)
            new.mkdir()
            link = new / 'resume.ckpt'
            link.symlink_to(ckpt)
            cfg['paths'].update(exp_dir=str(new), from_checkpoint=str(link))
            cfg['training'] = dict(epochs=6, min_epochs=4, early_stopping=dict(
                monitor='Losses/val_loss', patience_epochs=2, min_delta=.01))
            path.write_text(yaml.safe_dump(cfg))
            entry.main(str(path))
            info = json.loads((new / 'run.json').read_text())
            self.assertEqual(info['resume_global_step'], 5)
            self.assertEqual(info['resume_checkpoint'], str(ckpt.resolve()))
            self.assertTrue(info['stopped_early'])
            self.assertEqual(info['epoch_stopping']['wait_epochs'], 3)
            self.assertEqual(info['best_checkpoint'], source['best_checkpoint'])
            last = torch.load(completed_boundary(info, new, 4), map_location='cpu', weights_only=False)
            self.assertEqual(last['global_step'], 20)
            self.assertEqual(last['lr_schedulers'][0]['last_epoch'], 20)
            self.assertEqual(last['callbacks']['EpochValidationStop']['stopped_epoch'], 4)
