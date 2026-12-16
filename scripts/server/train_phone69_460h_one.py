#!/usr/bin/env python3
"""Train one phone69 experiment and write its best validation checkpoint."""

import glob
import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch
import yaml
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint

import train as train_entry
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.checkpoint_utils import initialize_phone69_weights, select_phone69_resume_checkpoint
from scripts.server.phone69_epoch_checkpoint import Phone69EpochCheckpoint


def main(config_path):
    os.chdir(REPO)
    with open(config_path, "r") as stream:
        config = yaml.safe_load(stream)

    paths = config.get("paths", {})
    exp_dir = paths["exp_dir"]
    checkpoint_dir = os.path.join(exp_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    seed_everything(config.get("seed", 42), workers=True)
    torch.set_float32_matmul_precision(
        config.get("trainer", {}).get("matmul_precision", "high")
    )

    model = LibriSpeechRNNTModule.from_config(config)
    trainer = train_entry.build_trainer(config)

    candidates = []
    if paths.get('from_checkpoint'):
        candidates.append(paths['from_checkpoint'])
    if os.environ.get("RESUME_LAST", "1") == "1":
        candidates.extend(glob.glob(os.path.join(checkpoint_dir, "last*.ckpt")))
        if config['model'].get('sequence_mode') == 'offline':
            candidates.extend(glob.glob(os.path.join(checkpoint_dir, "epoch-boundary-*.ckpt")))
    checkpoint_path, resume_info = select_phone69_resume_checkpoint(
        candidates, config['data']['max_token_limit'],
        expected_definition=(model.offline_native_definition
                             if config['model'].get('compression', {}).get('stages') is not None else None))
    initial = None
    if checkpoint_path:
        print("Resuming from {}".format(checkpoint_path), flush=True)
    elif paths.get("initial_weights"):
        initial = initialize_phone69_weights(model, paths["initial_weights"])
        print(f"Initialized from {initial}", flush=True)
    else:
        print("Starting from scratch", flush=True)

    stopping = next((c for c in trainer.callbacks if isinstance(c, EarlyStopping)), None)
    state_path = Path(exp_dir) / 'run.json'
    state = {
        'status': 'training', 'config': config_path,
        'config_sha256': hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'pid': os.getpid(), 'started_at': datetime.now(timezone.utc).isoformat(),
        'epochs': config['training']['epochs'], 'early_stopping': stopping is not None,
        **({'early_stopping_config': config['training']['early_stopping']} if stopping else {}),
        'max_token_limit': config['data']['max_token_limit'],
        'train_subset': config['data']['train_subset'],
        'val_subset': config['data']['val_subset'], 'test_subset': config['data']['test_subset'],
        'tokenizer': config['tokenizer']['type'], 'resume_checkpoint': checkpoint_path,
        'internal_dim': config['model']['time_reduction_input_dim'] * config['model']['time_reduction_stride'],
        'num_heads': config['model']['num_heads'],
        'sequence_mode': config['model'].get('sequence_mode', 'legacy'),
        'compression': config['model'].get('compression', {}),
        'output_dim': config['model']['encoding_dim'],
        'ffn_dim': config['model']['ffn_dim'],
        'time_reduction_stride': config['model']['time_reduction_stride'],
        **({"initial_weights": initial} if initial else {}),
        **resume_info,
    }
    if config['model'].get('compression', {}).get('stages') is not None:
        state['offline_native_definition'] = model.offline_native_definition

    def save_status(**updates):
        state.update(updates, updated_at=datetime.now(timezone.utc).isoformat())
        temporary = state_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(state_path)

    class ProgressState(Callback):
        def on_train_epoch_start(self, trainer, pl_module):
            save_status(epoch=trainer.current_epoch + 1, global_step=trainer.global_step)

        def on_validation_end(self, trainer, pl_module):
            if stopping is None or trainer.sanity_checking:
                return
            loss = float(trainer.callback_metrics[stopping.monitor])
            if not math.isfinite(loss):
                raise RuntimeError(f"Non-finite validation loss at step {trainer.global_step}")
            save_status(
                global_step=trainer.global_step,
                validation_loss=loss,
                early_stopping_wait=stopping.wait_count,
                early_stopping_best=float(stopping.best_score),
            )

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if trainer.global_step % 100 == 0:
                observed = getattr(pl_module.model.transcriber.compression, 'last_lengths', None)
                updates = {}
                if config['model'].get('segment_attention'):
                    layers = [layer.self_attn for block in pl_module.model.transcriber.conformer_blocks
                              for layer in block.conformer_layers]
                    updates['attention_segments_batch_totals'] = [
                        int(attn.last_segment_counts.sum()) for attn in layers
                    ]
                save_status(epoch=trainer.current_epoch + 1, global_step=trainer.global_step,
                            observed_compression_lengths=observed, **updates)

    trainer.callbacks.append(ProgressState())
    if config['model'].get('sequence_mode') == 'offline':
        trainer.callbacks.append(Phone69EpochCheckpoint(
            checkpoint_dir, save_initial=checkpoint_path is None,
            on_saved=lambda path, metadata: save_status(
                epoch_boundary_checkpoint=path, epoch_boundary_metadata=metadata
            ),
        ))
    save_status()
    try:
        trainer.fit(model, ckpt_path=checkpoint_path)
        if trainer.interrupted:
            save_status(status='interrupted', global_step=trainer.global_step)
            raise SystemExit(130)
    except BaseException as error:
        save_status(status='interrupted' if trainer.interrupted else 'failed', error=repr(error))
        raise

    validation_checkpoints = [
        callback
        for callback in trainer.callbacks
        if isinstance(callback, ModelCheckpoint)
        and (callback.monitor or "").endswith("val_loss")
    ]
    if not validation_checkpoints or not validation_checkpoints[0].best_model_path:
        raise RuntimeError("Training ended without a best validation checkpoint")

    best_path = validation_checkpoints[0].best_model_path
    marker_path = os.path.join(exp_dir, "best_checkpoint.txt")
    temporary_path = marker_path + ".tmp"
    with open(temporary_path, "w") as stream:
        stream.write(best_path + "\n")
    os.replace(temporary_path, marker_path)
    save_status(status='trained', best_checkpoint=best_path, global_step=trainer.global_step,
                best_validation_loss=float(validation_checkpoints[0].best_model_score),
                stopped_early=bool(stopping and trainer.should_stop))
    print("BEST_CKPT: {}".format(best_path), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/server/train_phone69_460h_one.py CONFIG.yaml")
    main(sys.argv[1])
