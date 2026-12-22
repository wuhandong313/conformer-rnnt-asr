"""Patience over complete epochs with several validation passes per epoch."""

import math

from pytorch_lightning.callbacks import Callback


class EpochValidationStop(Callback):
    """Compare the lowest validation loss of each epoch with a persistent reference."""

    def __init__(self, monitor: str, patience_epochs: int, min_delta: float = 0.0):
        if type(patience_epochs) is not int or patience_epochs < 1 or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("Expected positive patience_epochs and finite nonnegative min_delta")
        self.monitor = monitor
        self.patience_epochs = patience_epochs
        self.min_delta = min_delta
        self.reference = None
        self.epoch_best = None
        self.last_epoch_best = None
        self.wait_epochs = 0
        self.stopped_epoch = None
        self.previous_best = None

    def state_dict(self):
        return dict(reference=self.reference, epoch_best=self.epoch_best, last_epoch_best=self.last_epoch_best,
                    wait_epochs=self.wait_epochs, stopped_epoch=self.stopped_epoch, previous_best=self.previous_best)

    def load_state_dict(self, state_dict):
        for key in self.state_dict():
            setattr(self, key, state_dict[key])

    def restart_from_best(self, path: str, score: float):
        """Start a new patience window after a completed historical training phase."""
        if not math.isfinite(score):
            raise ValueError("Expected a finite historical validation loss")
        self.reference = score
        self.previous_best = dict(path=path, score=score)
        self.epoch_best = self.last_epoch_best = self.stopped_epoch = None
        self.wait_epochs = 0

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        # The first phase may have no early stopper. Carry its raw validation
        # winner forward even when Lightning changes the checkpoint directory.
        callbacks = checkpoint.get("callbacks", {})
        if self.state_key in callbacks:
            return
        for key, state in callbacks.items():
            if "ModelCheckpoint" in key and state.get("monitor") == self.monitor and state.get("best_model_path"):
                score = float(state["best_model_score"])
                self.previous_best = dict(path=state["best_model_path"], score=score)
                self.reference = score
                break

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        loss = float(trainer.callback_metrics[self.monitor])
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite {self.monitor}")
        if self.epoch_best is None or loss < self.epoch_best:
            self.epoch_best = loss

    def on_train_epoch_end(self, trainer, pl_module):
        if self.epoch_best is None:
            return
        self.last_epoch_best, self.epoch_best = self.epoch_best, None
        if self.reference is None or self.last_epoch_best < self.reference - self.min_delta:
            self.reference = self.last_epoch_best
            self.wait_epochs = 0
        else:
            self.wait_epochs += 1
        epoch = trainer.current_epoch + 1
        if epoch >= (trainer.min_epochs or 0) and self.wait_epochs >= self.patience_epochs:
            self.stopped_epoch = epoch
            trainer.should_stop = True
        print(f"Epoch {epoch} best {self.monitor}={self.last_epoch_best:.6f}, "
              f"reference={self.reference:.6f}, patience={self.wait_epochs}/{self.patience_epochs} epochs",
              flush=True)
