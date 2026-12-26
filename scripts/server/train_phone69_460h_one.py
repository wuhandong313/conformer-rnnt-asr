#!/usr/bin/env python3
"""Train one phone69 experiment and write its best validation checkpoint."""

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch
import yaml
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import Callback, ModelCheckpoint

import train as train_entry
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.epoch_stopping import EpochValidationStop
from conformer_rnnt.checkpoint_utils import initialize_phone69_weights, select_phone69_resume_checkpoint
from scripts.server.phone69_epoch_checkpoint import Phone69EpochCheckpoint
from scripts.server.phone69_placement_supplement import sha


def start_history_phase(paths, checkpoint, metadata, stopper):
    """Apply the new stopping rule exactly once, after Lightning restores callbacks."""
    history = paths.get('history')
    if not history or checkpoint != str(Path(paths['from_checkpoint']).resolve(strict=True)):
        return False  # A later restart within this phase must keep its own patience.
    if (stopper is None or metadata != history['metadata'] or not metadata['resume_at_epoch_boundary']
            or sha(checkpoint) != history['sha256']):
        raise RuntimeError('Historical checkpoint or stopping policy mismatch')
    source = Path(history['best_checkpoint'])
    best = Path(paths['exp_dir']) / 'checkpoints' / ('history-' + source.name)
    if not best.exists():
        with source.open('rb') as src, best.open('xb') as dst:
            shutil.copyfileobj(src, dst)
    if sha(best) != history['best_sha256']:
        raise RuntimeError('Historical validation winner changed')
    stopper.restart_from_best(str(best), history['best_validation_loss'])
    return True


def main(config_path):
    os.chdir(REPO)
    with open(config_path, "r") as stream:
        config = yaml.safe_load(stream)

    distributed = config['trainer'].get('split_phone69_batches', False)
    if distributed:
        if (config['trainer']['strategy'] != 'ddp' or not config['data'].get('phone69_mel_cache')
                or int(os.environ.get('WORLD_SIZE', 0)) != config['trainer']['devices']):
            raise RuntimeError("Use torchrun with the configured world size and cached Phone69 batches")
    writer = not distributed or int(os.environ['RANK']) == 0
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
    stopper = next((c for c in trainer.callbacks if isinstance(c, EpochValidationStop)), None)

    candidates = []
    if paths.get('from_checkpoint'):
        candidates.append(str(Path(paths['from_checkpoint']).resolve(strict=True)))
    if os.environ.get("RESUME_LAST", "1") == "1":
        candidates.extend(glob.glob(os.path.join(checkpoint_dir, "last*.ckpt")))
        if config['model'].get('sequence_mode') == 'offline':
            candidates.extend(glob.glob(os.path.join(checkpoint_dir, "epoch-boundary-*.ckpt")))
    check_definition = (config['model'].get('compression', {}).get('stages') is not None
                        or config['model'].get('paper_control') is not None)
    checkpoint_path, resume_info = select_phone69_resume_checkpoint(
        candidates, config['data']['max_token_limit'],
        expected_definition=model.offline_native_definition if check_definition else None)
    initial = None
    if checkpoint_path:
        print("Resuming from {}".format(checkpoint_path), flush=True)
    elif paths.get("initial_weights"):
        initial = initialize_phone69_weights(model, paths["initial_weights"])
        print(f"Initialized from {initial}", flush=True)
    else:
        print("Starting from scratch", flush=True)

    state_path = Path(exp_dir) / 'run.json'
    state = {
        'status': 'training', 'config': config_path,
        'config_sha256': hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'pid': os.getpid(), 'started_at': datetime.now(timezone.utc).isoformat(),
        'epochs': config['training']['epochs'],
        'precision': trainer.precision,
        'early_stopping': config['training'].get('early_stopping') or False,
        'min_epochs': config['training'].get('min_epochs', 0),
        'max_token_limit': config['data']['max_token_limit'],
        **({'phone69_batching': config['data']['phone69_batching']} if config['data'].get('phone69_batching') else {}),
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
    if distributed:
        state.update(world_size=trainer.num_devices, split_phone69_batches=True,
                     visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    if check_definition or distributed:
        state['offline_native_definition'] = model.offline_native_definition

    def save_status(**updates):
        if not writer:
            return
        if stopper:
            updates['epoch_stopping'] = stopper.state_dict()
        state.update(updates, updated_at=datetime.now(timezone.utc).isoformat())
        temporary = state_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(state_path)

    class ProgressState(Callback):
        def on_train_start(self, trainer, pl_module):
            if distributed:
                self.start_step = trainer.global_step
                if checkpoint_path and (config['data'].get('phone69_batching') or {}).get('per_rank_token_limit'):
                    optimizer = trainer.optimizers[0]
                    adam_step = max(int(s['step']) for s in optimizer.state.values())
                    scheduler_step = trainer.lr_scheduler_configs[0].scheduler.last_epoch
                    if not (self.start_step == adam_step == scheduler_step == resume_info['resume_global_step']
                            and trainer.current_epoch == resume_info['resume_completed_epochs']
                            and resume_info['resume_at_epoch_boundary']):
                        raise RuntimeError('Unexpected restored DDP epoch, optimizer or scheduler progress')
                    save_status(restored_adam_step=adam_step, restored_scheduler_step=scheduler_step,
                                restored_learning_rate=optimizer.param_groups[0]['lr'],
                                train_batches_per_epoch=trainer.num_training_batches)
                print(f'DDP rank={trainer.global_rank}/{trainer.world_size} pid={os.getpid()} '
                      f'device={pl_module.device} batches={trainer.num_training_batches}', flush=True)
                # The sampler has its own shared seed. Use independent dropout
                # and Gate7 sampling streams after initializing identical weights.
                torch.manual_seed(config['seed'] + trainer.global_rank + self.start_step * trainer.world_size)
            if start_history_phase(paths, checkpoint_path, resume_info, stopper):
                save_status(history=paths['history'])

        def on_train_epoch_start(self, trainer, pl_module):
            self.epoch_start = time.monotonic()
            self.frames = self.utterances = 0
            save_status(epoch=trainer.current_epoch + 1, global_step=trainer.global_step,
                        epoch_elapsed_seconds=0, epoch_steps_per_second=0,
                        epoch_utterances=0, epoch_utterances_per_second=0,
                        epoch_mel_frames=None, epoch_mel_frames_per_second=None)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if not hasattr(batch, 'feature_lengths'):
                return
            initial_batch = distributed and trainer.global_step == self.start_step + 1
            if initial_batch:
                phones = batch.target_lengths.sum().to(device=pl_module.device, dtype=torch.long).reshape(1)
                totals = [torch.empty_like(phones) for _ in range(trainer.world_size)]
                torch.distributed.all_gather(totals, phones)
                counts = torch.cat(totals).tolist()
                limit = (config['data'].get('phone69_batching') or {}).get('per_rank_token_limit')
                if max(counts) > (limit or config['data']['max_token_limit']) or sum(counts) > config['data']['max_token_limit']:
                    raise RuntimeError('Observed DDP batch exceeds the configured Phone69 budget')
                save_status(first_step_phones_per_rank=counts, first_step_global_phones=sum(counts))
                print(f'DDP rank={trainer.global_rank} step={trainer.global_step} utterances={batch.target_lengths.numel()} '
                      f'phones={counts[trainer.global_rank]} global_phones={sum(counts)}', flush=True)
            encoder = pl_module.model.transcriber
            compression = getattr(encoder, 'compression', None)
            observed = getattr(compression, 'last_lengths', None)
            # Shapes are available without waiting for the device. Gate7
            # also has the original Mel counts in its existing CPU trace.
            self.utterances += batch.feature_lengths.numel()
            lengths = observed.get('input') if isinstance(observed, dict) else None
            if isinstance(lengths, list) and 'stages' in observed:
                self.frames += sum(lengths)
            if trainer.global_step % 100 == 0 or trainer.is_last_batch or initial_batch:
                utterances, frames = self.utterances, self.frames
                if distributed:
                    counts = torch.tensor([utterances, frames], device=pl_module.device)
                    torch.distributed.all_reduce(counts)
                    utterances, frames = counts.tolist()
                    if writer:
                        print(f'Epoch {trainer.current_epoch + 1} batch {batch_idx + 1}/{trainer.num_training_batches} '
                              f'step={trainer.global_step} utterances={utterances}', flush=True)
                elapsed = max(time.monotonic() - self.epoch_start, 1e-6)
                updates = dict(epoch_elapsed_seconds=round(elapsed, 2),
                               epoch_steps_per_second=round((batch_idx + 1) / elapsed, 3),
                               epoch_utterances=utterances,
                               epoch_utterances_per_second=round(utterances / elapsed, 2))
                if frames:
                    updates.update(epoch_mel_frames=frames,
                                   epoch_mel_frames_per_second=round(frames / elapsed, 1))
                if trainer.is_last_batch:
                    updates['last_epoch_throughput'] = dict(epoch=trainer.current_epoch + 1, **updates)
                if hasattr(encoder, 'last_frozen_dtype'):
                    updates['frozen_frontend_dtype'] = str(encoder.last_frozen_dtype)
                if trainer.precision == 'bf16-mixed' and 'adam_moment_dtypes' not in state:
                    updates['adam_moment_dtypes'] = sorted({
                        str(values[key].dtype) for values in trainer.optimizers[0].state.values()
                        for key in ('exp_avg', 'exp_avg_sq') if key in values
                    })
                if hasattr(pl_module, 'last_rnnt_dtypes'):
                    joiner, criterion = pl_module.last_rnnt_dtypes
                    updates.update(joiner_dtype=str(joiner), rnnt_loss_input_dtype=str(criterion))
                if pl_module.device.type == 'cuda':
                    updates.update(peak_allocated_mib=torch.cuda.max_memory_allocated(pl_module.device) // 2**20,
                                   peak_reserved_mib=torch.cuda.max_memory_reserved(pl_module.device) // 2**20)
                if config['model'].get('segment_attention'):
                    layers = [layer.self_attn for block in pl_module.model.transcriber.conformer_blocks
                              for layer in block.conformer_layers]
                    updates['attention_segments_batch_totals'] = torch.stack(
                        [attn.last_segment_counts.sum() for attn in layers]
                    ).tolist()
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

    if not writer:
        return
    validation_checkpoints = [
        callback
        for callback in trainer.callbacks
        if isinstance(callback, ModelCheckpoint)
        and (callback.monitor or "").endswith("val_loss")
    ]
    if not validation_checkpoints or not validation_checkpoints[0].best_model_path:
        raise RuntimeError("Training ended without a best validation checkpoint")

    best_path = validation_checkpoints[0].best_model_path
    best_score = float(validation_checkpoints[0].best_model_score)
    if stopper and stopper.previous_best and stopper.previous_best['score'] <= best_score:
        best_path = stopper.previous_best['path']
        best_score = stopper.previous_best['score']
    if not Path(best_path).is_file():
        raise FileNotFoundError(best_path)
    marker_path = os.path.join(exp_dir, "best_checkpoint.txt")
    temporary_path = marker_path + ".tmp"
    with open(temporary_path, "w") as stream:
        stream.write(best_path + "\n")
    os.replace(temporary_path, marker_path)
    save_status(status='trained', best_checkpoint=best_path, best_validation_loss=best_score,
                stopped_early=bool(stopper and stopper.stopped_epoch and trainer.current_epoch < state['epochs']),
                global_step=trainer.global_step)
    print("BEST_CKPT: {}".format(best_path), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/server/train_phone69_460h_one.py CONFIG.yaml")
    main(sys.argv[1])
