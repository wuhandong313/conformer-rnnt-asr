"""Calibrate natural K/V spans on dev-clean and produce a deterministic time-grid control."""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from conformer_rnnt.checkpoint_utils import initialize_phone69_weights
from conformer_rnnt.lightning_module import LIBRISPEECH, LibriSpeechRNNTModule
from scripts.evaluation.theoretical_phone69_macs import (
    calibrate,
    encoder_macs,
    mel_frames,
    pooled_attention_totals,
    projected_trace,
)


def evaluate(config_path, checkpoint, dataset_root=None, stats_path=None):
    recipe = yaml.safe_load(config_path.read_text())
    model_cfg = recipe["model"]
    if model_cfg.get("segment_attention") != {"method": "extrema"}:
        raise ValueError("Calibration requires the natural extrema model")
    stages = model_cfg["compression"]["stages"]
    if model_cfg["time_reduction_stride"] != 1 or len(stages) != 1 or stages[0]["after_layer"] != 1:
        raise ValueError("This calibration requires stride one and a single L1 compression stage")
    cfg = copy.deepcopy(recipe)
    if dataset_root:
        cfg["paths"]["dataset_path"] = str(dataset_root)
    if stats_path:
        cfg["paths"]["global_stats_path"] = str(stats_path)
    module = LibriSpeechRNNTModule.from_config(cfg).cpu().eval()
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if ck.get("offline_native_definition") == module.offline_native_definition:
        module.on_load_checkpoint(ck)
        module.load_state_dict(ck["state_dict"], strict=True)
    else:
        initial = {**cfg["paths"]["initial_weights"], "path": str(checkpoint)}
        initialize_phone69_weights(module, initial)
    del ck
    dataset = LIBRISPEECH(cfg["paths"]["dataset_path"], url="dev-clean", transcript_suffix="-ph")
    if len(dataset) != 2703 or len(set(dataset._walker)) != 2703:
        raise ValueError("Expected the complete LibriSpeech dev-clean inventory")
    encoder = module.model.transcriber
    attention = [layer.self_attn for block in encoder.conformer_blocks for layer in block.conformer_layers]
    rows, raw = [], []
    with torch.inference_mode():
        for i, sample in enumerate(dataset):
            batch = module._valid_collate_fn([sample])
            _, out = encoder(batch.features, batch.feature_lengths)
            n, k = int(batch.feature_lengths.item()), int(out.item())
            (stage,) = encoder.compression.last_lengths["stages"]
            rows.append(
                dict(
                    uid=dataset._walker[i],
                    layer_frames=[n] + [k] * (len(attention) - 1),
                    output_steps=k,
                    attention_segments=[int(a.last_segment_counts.item()) for a in attention],
                    candidate_counts={"1": stage["candidates"][0]},
                )
            )
            raw.append(n)
    stage_rates = calibrate(model_cfg, raw, rows)
    pairs = pooled_attention_totals(model_cfg, rows)
    trace = projected_trace(model_cfg, mel_frames(30), stage_rates, pairs)
    macs = encoder_macs(model_cfg, trace)
    fixed = copy.deepcopy(recipe)
    fixed["model"]["segment_attention"] = dict(method="fixed", reference_counts=pairs)
    fixed["paths"]["exp_dir"] = str(
        Path(recipe["paths"]["exp_dir"]).with_name(Path(recipe["paths"]["exp_dir"]).name + "_fixed")
    )
    fixed["paths"]["from_checkpoint"] = None
    return dict(
        split="dev-clean",
        utterances=len(rows),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        recipe_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        stage_rates=stage_rates,
        layer_query_segment_totals=pairs,
        trace_30s=trace,
        components_macs_30s=macs,
        encoder_compression_gmac_30s=sum(macs.values()) / 1e9,
    ), fixed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--stats", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--fixed-config", required=True, type=Path)
    args = p.parse_args()
    if (
        args.out.exists()
        or args.fixed_config.exists()
        or len({args.config.resolve(), args.out.resolve(), args.fixed_config.resolve()}) != 3
    ):
        p.error("Choose distinct unused output paths")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    result, fixed = evaluate(args.config, args.checkpoint, args.data_root, args.stats)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    args.fixed_config.write_text(yaml.safe_dump(fixed, sort_keys=False))
    print(
        f"dev-clean: {result['utterances']} utterances, {result['encoder_compression_gmac_30s']:.6f} GMAC/30 s"
    )
