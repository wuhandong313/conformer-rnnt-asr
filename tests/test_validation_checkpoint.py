"""Ensure the baseline saves the model at the validation producing its score."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    from pytorch_lightning import LightningModule
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
    from torch.utils.data import DataLoader, TensorDataset
    from train import build_trainer
    RUNTIME_AVAILABLE = True
except ModuleNotFoundError:
    RUNTIME_AVAILABLE = False


@unittest.skipUnless(RUNTIME_AVAILABLE, "Requires the training runtime")
class ValidationCheckpointTests(unittest.TestCase):
    def test_improved_validation_saves_that_step(self):
        class TinyModel(LightningModule):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.0))

            def training_step(self, batch, batch_idx):
                self.log("Losses/train_loss", self.weight.square(), batch_size=1)
                return self.weight.square()

            def validation_step(self, batch, batch_idx):
                self.log("Losses/val_loss", float(10 - self.global_step), batch_size=1)

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=0.01)

        # This local-filesystem check does not need optional cloud storage SDKs.
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", {"s3fs": None}):
            cfg = {
                "paths": {"exp_dir": directory}, "training": {"epochs": 1},
                "model": {"compression": {"filter": "none"}},
                "trainer": {
                    "accelerator": "cpu", "devices": 1, "val_check_interval": 2,
                    "num_sanity_val_steps": 0,
                    "checkpoint": {"save_on_validation_end": True, "save_last": True,
                                   "train_checkpoint_interval": 100},
                },
            }
            trainer = build_trainer(cfg)
            self.assertFalse(any(isinstance(c, EarlyStopping) for c in trainer.callbacks))
            loader = DataLoader(TensorDataset(torch.ones(4)), batch_size=1)
            trainer.fit(TinyModel(), loader, DataLoader(TensorDataset(torch.ones(1)), batch_size=1))
            callback = next(c for c in trainer.callbacks if isinstance(c, ModelCheckpoint)
                            and c.monitor == "Losses/val_loss")
            self.assertEqual(float(callback.best_model_score), 6.0)
            checkpoint = torch.load(callback.best_model_path, map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["global_step"], 4)
            self.assertTrue(Path(callback.last_model_path).is_file())
            self.assertIn("optimizer_states", checkpoint)

    def test_bf16_continuation_stops_on_validation_plateau(self):
        import yaml

        class TinyModel(LightningModule):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.0))

            def training_step(self, batch, batch_idx):
                self.log("Losses/train_loss", self.weight.square(), batch_size=1)
                return self.weight.square()

            def validation_step(self, batch, batch_idx):
                # A tiny change inside min_delta must not reset patience.
                self.log("Losses/val_loss", 2.0 - 0.0001 * self.global_step, batch_size=1)

            def configure_optimizers(self):
                optimizer = torch.optim.Adam(self.parameters(), lr=0.001)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.99)
                return {"optimizer": optimizer,
                        "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

        cfg = yaml.safe_load(Path("configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_bf16_f192k_s42_earlystop.yaml").read_text())
        base = yaml.safe_load(Path("configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_bf16_f192k_s42_e50.yaml").read_text())
        self.assertEqual(cfg["model"], base["model"])
        self.assertEqual(cfg["data"], base["data"])
        self.assertEqual(cfg["trainer"], base["trainer"])
        self.assertEqual(cfg["paths"]["from_checkpoint"], base["paths"]["exp_dir"] + "/checkpoints/last.ckpt")
        self.assertNotEqual(cfg["paths"]["exp_dir"], base["paths"]["exp_dir"])
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", {"s3fs": None}):
            for i, config in enumerate((base, cfg)):
                config["paths"]["exp_dir"] = str(Path(directory) / str(i))
                config["trainer"].update(accelerator="cpu", val_check_interval=2, log_every_n_steps=1)
            base["training"]["epochs"] = 1
            first = build_trainer(base)
            train = DataLoader(TensorDataset(torch.ones(5)), batch_size=1)
            val = DataLoader(TensorDataset(torch.ones(1)), batch_size=1)
            first.fit(TinyModel(), train, val)
            path = Path(base["paths"]["exp_dir"]) / "checkpoints/last.ckpt"
            trainer = build_trainer(cfg)
            self.assertEqual((trainer.max_epochs, trainer.max_steps), (-1, -1))
            stop = next(c for c in trainer.callbacks if isinstance(c, EarlyStopping))
            self.assertEqual((stop.monitor, stop.patience, abs(stop.min_delta)), ("Losses/val_loss", 18, 0.01))
            self.assertTrue(stop.check_finite)
            trainer.fit(TinyModel(), train, val, ckpt_path=str(path))
            self.assertTrue(trainer.should_stop)
            self.assertEqual(stop.wait_count, 18)
            self.assertLess(trainer.current_epoch, 13)
            self.assertGreater(trainer.global_step, 4)
            state = next(iter(trainer.optimizers[0].state.values()))
            self.assertEqual(int(state["step"]), trainer.global_step)
            self.assertEqual(trainer.lr_scheduler_configs[0].scheduler.last_epoch, trainer.global_step)
            last = Path(cfg["paths"]["exp_dir"]) / "checkpoints/last.ckpt"
            self.assertTrue(last.is_file())
            self.assertTrue(path.is_file())

    def test_cached_resume_keeps_patience_and_applies_new_threshold(self):
        import yaml

        cfg = yaml.safe_load(Path("configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_bf16_f192k_ssd_batched_s42_earlystop.yaml").read_text())
        paths = cfg["paths"]
        self.assertEqual(paths["from_checkpoint"], paths["exp_dir"] + "/checkpoints/last.ckpt")
        with patch("train.Trainer") as trainer:
            build_trainer(cfg)
        kwargs = trainer.call_args.kwargs
        self.assertEqual((kwargs["max_epochs"], kwargs["max_steps"]), (-1, -1))
        callbacks = kwargs["callbacks"]
        stop = next(c for c in callbacks if isinstance(c, EarlyStopping))
        old = EarlyStopping("Losses/val_loss", min_delta=0.01, patience=18)
        old.best_score = torch.tensor(31.60)
        old.wait_count = 2
        stop.load_state_dict(old.state_dict())
        self.assertEqual((stop.monitor, stop.patience, abs(stop.min_delta)), ("Losses/val_loss", 18, 0.1))
        stop._evaluate_stopping_criteria(torch.tensor(31.55))
        self.assertEqual(stop.wait_count, 3)
        stop._evaluate_stopping_criteria(torch.tensor(31.49))
        self.assertEqual(stop.wait_count, 0)
        val = next(c for c in callbacks if isinstance(c, ModelCheckpoint) and c.monitor == stop.monitor)
        self.assertEqual((val.save_top_k, val.save_last), (2, True))

    def test_epoch_boundary_resume_with_larger_batches(self):
        """Native loop state resumes the next epoch with optimizer momentum."""
        from pytorch_lightning import Trainer

        class TinyModel(LightningModule):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.0))

            def training_step(self, batch, batch_idx):
                return self.weight.square()

            def configure_optimizers(self):
                optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
                return {"optimizer": optimizer,
                        "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", {"s3fs": None}):
            options = dict(accelerator="cpu", devices=1, logger=False,
                           enable_checkpointing=False, enable_progress_bar=False,
                           enable_model_summary=False)
            trainer = Trainer(max_epochs=1, **options)
            data = TensorDataset(torch.ones(4))
            trainer.fit(TinyModel(), DataLoader(data, batch_size=1))
            path = Path(directory) / "boundary.ckpt"
            trainer.save_checkpoint(path)
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            progress = checkpoint["loops"]["fit_loop"]["epoch_progress"]["current"]
            self.assertEqual(progress["ready"], progress["completed"])
            self.assertEqual(progress["completed"], 1)
            trainer = Trainer(max_epochs=2, **options)
            trainer.fit(TinyModel(), DataLoader(data, batch_size=2), ckpt_path=path)
            self.assertEqual(trainer.global_step, 6)
            self.assertEqual(trainer.current_epoch, 2)
            state = next(iter(trainer.optimizers[0].state.values()))
            self.assertEqual(int(state["step"]), 6)
            self.assertEqual(trainer.lr_scheduler_configs[0].scheduler.last_epoch, 6)
