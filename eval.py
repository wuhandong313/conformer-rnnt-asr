#!/usr/bin/env python3
"""Evaluate an offline Conformer CTC or RNN-T checkpoint.

Usage:
    python eval.py configs/server_phone69_460h_offline_native_stride4_none_s42_e50.yaml --checkpoint /path/to/model.ckpt --cpu
    python eval.py configs/server_phone69_460h_offline_native_stride4_none_s42_e50.yaml --checkpoint /path/to/model.ckpt --metric per
"""

from __future__ import annotations

import glob
import logging
import os
import sys
import time
from argparse import ArgumentParser
from typing import Any, Dict

import torch
import torchaudio
import yaml

from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.metrics import token_error_counts


# ═══════════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════════


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Config file '{path}' is empty.")
    return cfg


# ═══════════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════════




# ═══════════════════════════════════════════════════════════════════════════
# Eval loop
# ═══════════════════════════════════════════════════════════════════════════


def run_eval(
    model: LibriSpeechRNNTModule,
    device: torch.device,
    per_sample_file: str = "artifacts/evaluations/eval_per_sample.csv",
    max_utts: int = 0,
    metric: str = "auto",
) -> Dict[str, Any]:
    """Score corpus PER on Phone69 or corpus WER on decoded English words."""
    expected = {"phone69": "per", "word_bpe": "wer"}[model.tokenizer_type]
    if metric not in ("auto", expected):
        raise ValueError(f"{model.tokenizer_type} requires {expected.upper()}")
    metric = expected
    unit = "phone" if metric == "per" else "word"
    error_field = f"{unit}_errors"
    ref_field = f"reference_{unit}s"
    model = model.to(device)
    model.eval()
    total_errors = total_units = 0
    total_rtf = 0.0
    per_sample = []
    with torch.no_grad():
        for idx, (batch, transcripts) in enumerate(model.test_dataloader()):
            if max_utts and len(per_sample) >= max_utts:
                break
            actual = " ".join(model.tokenizer.tokenize(transcripts[0]))
            started = time.perf_counter()
            predicted = model(batch)
            elapsed = time.perf_counter() - started
            frame_seconds = model._mel_kwargs["hop_length"] / model._mel_kwargs["sample_rate"]
            audio_seconds = batch.feature_lengths[0].item() * frame_seconds
            rtf = elapsed / audio_seconds if audio_seconds > 0 else 0.0
            errors, units = token_error_counts(actual, predicted)
            rate = errors / units if units else (0.0 if errors == 0 else float("inf"))
            total_errors += errors
            total_units += units
            total_rtf += rtf
            per_sample.append({"idx": idx, metric.upper(): rate, error_field: errors,
                               ref_field: units, "RTF": rtf, "ref": actual, "hyp": predicted})
            cumulative = total_errors / total_units if total_units else 0.0
            logging.info("[%4d] %s: %.3f (cum: %.3f) RTF: %.4f | ref: %s | hyp: %s",
                         idx, metric.upper(), rate, cumulative, rtf, actual[:60], predicted[:60])
    count = len(per_sample)
    corpus_rate = total_errors / total_units if total_units else (0.0 if total_errors == 0 else float("inf"))
    mean_rtf = total_rtf / count if count else 0.0
    logging.info("Evaluation complete: %d samples, corpus %s %.4f (%d / %d)",
                 count, metric.upper(), corpus_rate, total_errors, total_units)
    logging.info("Mean utterance RTF: %.4f (feature-duration denominator)", mean_rtf)
    import csv
    os.makedirs(os.path.dirname(os.path.abspath(per_sample_file)), exist_ok=True)
    with open(per_sample_file, "w", newline="") as stream:
        fields = ["idx", metric.upper(), error_field, ref_field, "RTF", "ref", "hyp"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_sample)
    return {metric: corpus_rate, "rtf": mean_rtf, "num_samples": count,
            error_field: total_errors, ref_field: total_units}


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════


def _find_latest_val_ckpt(checkpoint_dir: str) -> str | None:
    """Find the latest val-*.ckpt in the checkpoint directory."""
    pattern = os.path.join(checkpoint_dir, "val-*.ckpt")
    files = glob.glob(pattern)
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def main():
    parser = ArgumentParser(description="Evaluate a Conformer CTC or RNN-T checkpoint.")
    parser.add_argument("config", help="Path to YAML config file.")
    parser.add_argument(
        "--checkpoint", "-c", default=None,
        help="Path to .ckpt checkpoint. If not given, auto-loads latest val-*.ckpt.",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if config says cuda.")
    parser.add_argument("--max-utts", type=int, default=0, help="Evaluate only the first N utterances (0 = full set).")
    parser.add_argument("--out", default="artifacts/evaluations/eval_per_sample.csv", help="Path for the per-sample CSV.")
    parser.add_argument(
        "--metric",
        choices=("auto", "per", "wer"),
        default="auto",
        help="Report corpus PER for Phone69 or corpus WER for English word BPE.",
    )
    parser.add_argument("--subset", choices=("dev-clean", "dev-other", "test-clean", "test-other"),
                        help="Evaluate this split instead of data.test_subset.")
    args = parser.parse_args()

    # Config
    config = load_config(args.config)
    if args.subset:
        config.setdefault("data", {})["test_subset"] = args.subset

    # Logging
    debug = config.get("debug", False)
    fmt = "%(asctime)s %(message)s" if debug else "%(message)s"
    logging.basicConfig(format=fmt, level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S")

    # Build model from config (architecture, paths — all from YAML)
    logging.info("Building model from config …")
    model = LibriSpeechRNNTModule.from_config(config)
    logging.info("Evaluation subsets: %s", model.test_subsets)
    logging.info(
        "Decoding: %s beam_width=%s (%s)",
        model.decoder_type,
        model.beam_width,
        "greedy" if model.beam_width == 0 else f"beam={model.beam_width}",
    )

    # Resolve checkpoint path
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        exp_dir = config.get("paths", {}).get("exp_dir", "./exp")
        checkpoint_dir = os.path.join(exp_dir, "checkpoints")
        ckpt_path = _find_latest_val_ckpt(checkpoint_dir)
        if ckpt_path is None:
            logging.error("No val-*.ckpt found in %s. Specify --checkpoint.", checkpoint_dir)
            sys.exit(1)
        logging.info("Auto-selected checkpoint: %s", ckpt_path)

    # Load checkpoint
    logging.info("Loading checkpoint: %s", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if (model.decoder_type == "ctc"
            or config["model"].get("position_encoding", "none") != "none"
            or "position_encoding" in (ckpt.get("offline_native_definition") or {})
            or config["model"].get("paper_control") is not None
            or config["model"].get("compression", {}).get("stages") is not None
            or (ckpt.get("offline_native_definition") or {}).get("version") == 3):
        model.on_load_checkpoint(ckpt)
    else:
        model.validate_tokenizer_checkpoint(ckpt)
    state_dict = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state_dict, strict=True)

    # Eval
    device = torch.device("cpu" if args.cpu else config.get("trainer", {}).get("accelerator", "cuda"))
    run_eval(
        model,
        device,
        per_sample_file=args.out,
        max_utts=args.max_utts,
        metric=args.metric,
    )


if __name__ == "__main__":
    main()
