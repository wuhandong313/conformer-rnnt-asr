#!/usr/bin/env python3
"""Train a Conformer CTC or RNN-T ASR model.

All configuration comes from a single YAML file. No other arguments.

Usage::

    python train.py configs/server_phone69_460h_offline_native_stride4_none_s42_e50.yaml
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any, Dict

import yaml
import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from conformer_rnnt.lightning_module import LibriSpeechRNNTModule


# ═══════════════════════════════════════════════════════════════════════════
# Config helpers
# ═══════════════════════════════════════════════════════════════════════════


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Config file '{path}' is empty.")
    return cfg


# ═══════════════════════════════════════════════════════════════════════════
# Trainer builder
# ═══════════════════════════════════════════════════════════════════════════


def build_trainer(config: Dict[str, Any]) -> Trainer:
    paths = config.get("paths", {})
    trainer_cfg = config.get("trainer", {})
    training_cfg = config.get("training", {})
    ckpt = trainer_cfg.get("checkpoint", {})

    exp_dir = paths.get("exp_dir", "./exp")
    checkpoint_dir = os.path.join(exp_dir, "checkpoints")
    model_cfg = config.get("model", {})
    compression = model_cfg.get("compression", {})
    filt = compression.get("filter", "none")
    if "stages" in compression and "center_gate" in model_cfg.get("segment_attention", {}):
        gate = model_cfg["segment_attention"]["center_gate"]
        layers = "-".join(f"l{s['after_layer']}" for s in compression["stages"])
        filt = f"{layers}-peak-gate7kv-h{gate['hidden_dim']}-c{100 * gate['candidate_fraction']:g}"
    elif "segment_attention" in model_cfg and "stages" not in compression:
        segment = model_cfg["segment_attention"]
        filt = f"stride{model_cfg.get('time_reduction_stride', 4)}-{segment['method']}"
        if "center_gate" in segment:
            filt += "-gate7kv"
    save_last = ckpt.get("save_last", False)
    # Opt in to selecting the checkpoint at the validation that produced its
    # score, rather than selecting a later training step with a stale score.
    save_on_validation_end = ckpt.get("save_on_validation_end", False)
    val_schedule = (
        {"every_n_train_steps": 0, "every_n_epochs": 1, "save_on_train_epoch_end": False}
        if save_on_validation_end
        else {"every_n_train_steps": ckpt.get("val_checkpoint_interval", 500)}
    )

    val_ckpt = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename=f"val-{filt}-{{epoch:02d}}-{{step}}",
        monitor="Losses/val_loss",
        mode="min",
        save_top_k=ckpt.get("save_top_k", 2),
        # last.ckpt must carry optimizer state: fit(ckpt_path=...) raises
        # KeyError("optimizer_states") on weights-only checkpoints (PL 2.x).
        save_weights_only=ckpt.get("save_weights_only", True) and not save_last,
        save_last=save_last,
        **val_schedule,
        verbose=True,
    )
    train_ckpt = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename=f"train-{filt}-{{epoch:02d}}-{{step}}",
        monitor="Losses/train_loss",
        mode="min",
        save_top_k=ckpt.get("save_top_k", 2),
        save_weights_only=ckpt.get("save_weights_only", True),
        every_n_train_steps=ckpt.get("train_checkpoint_interval", 100),
        verbose=True,
    )

    # Legacy patience counts validation checks. With patience_epochs the
    # minimum of all checks in a complete epoch counts once.
    callbacks = [val_ckpt, train_ckpt]
    es_cfg = training_cfg.get("early_stopping")
    if es_cfg and "patience_epochs" in es_cfg:
        from conformer_rnnt.epoch_stopping import EpochValidationStop

        callbacks.insert(0, EpochValidationStop(**es_cfg))
    elif es_cfg:
        callbacks.insert(
            0,
            EarlyStopping(
                monitor=es_cfg.get("monitor", "Losses/val_loss"),
                mode="min",
                patience=es_cfg.get("patience", 10),
                min_delta=es_cfg.get("min_delta", 0.0),
                strict=True,
                verbose=True,
            ),
        )

    strategy = trainer_cfg.get("strategy", "auto")
    if "ddp_bucket_cap_mb" in trainer_cfg:
        from pytorch_lightning.strategies import DDPStrategy
        cap = trainer_cfg["ddp_bucket_cap_mb"]
        if strategy != "ddp" or type(cap) is not int or cap <= 0:
            raise ValueError("ddp_bucket_cap_mb requires DDP and a positive integer")
        # Overlap reductions with the rest of backward on the small D128 model.
        strategy = DDPStrategy(bucket_cap_mb=cap, gradient_as_bucket_view=True, find_unused_parameters=False)

    return Trainer(
        log_every_n_steps=trainer_cfg.get("log_every_n_steps", 10),
        default_root_dir=exp_dir,
        max_epochs=training_cfg.get("epochs", 120),
        max_steps=training_cfg.get("max_steps", -1),
        min_epochs=training_cfg.get("min_epochs", 0),
        num_nodes=trainer_cfg.get("num_nodes", 1),
        devices=trainer_cfg.get("devices", 1),
        accelerator=trainer_cfg.get("accelerator", "cuda"),
        strategy=strategy,
        use_distributed_sampler=not trainer_cfg.get("split_phone69_batches", False),
        sync_batchnorm=trainer_cfg.get("sync_batchnorm", False),
        # A rank-zero-only TQDM hook can trigger a metric all-reduce while
        # the other ranks are already entering the epoch checkpoint hook.
        enable_progress_bar=not trainer_cfg.get("split_phone69_batches", False),
        precision=trainer_cfg.get("precision", "32-true"),
        gradient_clip_val=training_cfg.get("gradient_clip_val", 10.0),
        accumulate_grad_batches=trainer_cfg.get("accumulate_grad_batches", 1),
        callbacks=callbacks,
        num_sanity_val_steps=trainer_cfg.get("num_sanity_val_steps", 0),
        val_check_interval=trainer_cfg.get("val_check_interval", 500),
        fast_dev_run=trainer_cfg.get("fast_dev_run", False),
    )


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════


def main(config_path: str) -> None:
    # 1. Load config
    config = load_config(config_path)

    # 2. Logging
    debug = config.get("debug", False)
    fmt = "%(asctime)s %(message)s" if debug else "%(message)s"
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(format=fmt, level=level, datefmt="%Y-%m-%d %H:%M:%S")

    # 3. Seed
    seed = config.get("seed", 42)
    seed_everything(seed, workers=True)
    logging.info(f"Config: {config_path}  |  seed: {seed}")

    # 4. Tensor Core optimization (A100 / H100)
    precision = config.get("trainer", {}).get("matmul_precision", "medium")
    torch.set_float32_matmul_precision(precision)
    logging.info(f"Float32 matmul precision: {precision}")

    # 5. Build model
    logging.info("Building model …")
    model = LibriSpeechRNNTModule.from_config(config)
    logging.info("Decoder: %s, blank ID: %d", model.decoder_type, model.blank_idx)

    # 6. Build trainer
    logging.info("Building trainer …")
    trainer = build_trainer(config)
    logging.info(
        "Trainer: accelerator=%s  devices=%s  nodes=%s  epochs=%s",
        config["trainer"].get("accelerator", "cuda"),
        config["trainer"].get("devices", 1),
        config["trainer"].get("num_nodes", 1),
        config["training"].get("epochs", 120),
    )

    for callback in trainer.callbacks:
        if isinstance(callback, EarlyStopping):
            logging.info(
                "Early stopping monitor=%s min_delta=%g patience=%d checks",
                callback.monitor, abs(callback.min_delta), callback.patience,
            )

    # 7. Train
    ckpt_path = config.get("paths", {}).get("from_checkpoint", None)
    if not ckpt_path and config["paths"].get("initial_weights"):
        from conformer_rnnt.checkpoint_utils import initialize_phone69_weights
        logging.info("Initialized from %s", initialize_phone69_weights(model, config["paths"]["initial_weights"]))
    logging.info("Starting training …")
    trainer.fit(model, ckpt_path=ckpt_path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} <config.yaml>")
        sys.exit(1)
    main(sys.argv[1])
