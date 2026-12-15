"""Evaluate a trained paper control on the archived Phone69 test-clean inventory."""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import yaml

from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.metrics import phone_error_counts
from scripts.evaluation.theoretical_phone69_macs import ARCHIVE, encoder_macs, mel_frames


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_archive_bytes(path, expected_sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"Archived {path.name} checksum mismatch")
    return data


def load_manifest():
    authority = json.loads((ARCHIVE / "AUTHORITATIVE.json").read_bytes())
    archive = authority.get("retained_archive") or authority["original_verification"]
    return json.loads(verified_archive_bytes(ARCHIVE / "manifest.json", archive["manifest_sha256"]))


def build_evaluation_module(cfg, manifest):
    """Bind the control to the frozen test-clean frontend before opening its checkpoint."""
    baseline_id = manifest["primary_baseline"]
    baseline = next(row for row in manifest["models"] if row["id"] == baseline_id)
    baseline_config = verified_archive_bytes(ARCHIVE / baseline_id / "config.yaml", baseline["config_sha256"])
    reference_data = yaml.safe_load(baseline_config)["data"]
    stats_path = ARCHIVE / "inputs" / "global_stats.json"
    reference_stats = json.loads(verified_archive_bytes(stats_path, baseline["global_stats_sha256"]))
    paths = cfg.get("paths", {})
    configured_bytes = Path(paths.get("global_stats_path", "assets/statistics/global_stats.json")).read_bytes()
    configured_stats = json.loads(configured_bytes)
    for key in ("mean", "invstddev"):
        values = configured_stats.get(key) if isinstance(configured_stats, dict) else None
        if (not isinstance(values, list) or values != reference_stats[key]
                or any(type(v) not in (int, float) for v in values)):
            raise ValueError(f"Normalization {key} differs from the frozen Phone69 test-clean statistics")

    # Decode with the verified archive copy even if the configured file is subsequently replaced.
    module = LibriSpeechRNNTModule.from_config({**cfg, "paths": {**paths, "global_stats_path": str(stats_path)}})
    frontend = module._get_mel_transform()
    features = {}
    for key in ("sample_rate", "n_fft", "n_mels", "hop_length"):
        value = getattr(frontend, key)
        if type(value) is not int or value != reference_data[key]:
            raise ValueError(f"Phone69 test-clean requires {key}={reference_data[key]}, got {value!r}")
        features[key] = value
    return module, dict(**features, global_stats_sha256=baseline["global_stats_sha256"],
                        configured_global_stats_sha256=hashlib.sha256(configured_bytes).hexdigest())


def add_merge_macs(costs, n, k, width):
    if not (n + 1) // 2 <= k <= n:
        raise ValueError("Impossible A-ToMe output length")
    costs["key_dots"] += (n - 1) * width
    costs["pair_means"] += 2 * (n - k) * width


def encoder_cost(model, raw, site_outputs):
    """Unpadded single-utterance major MACs. Each site supplies its observed output."""
    # The common counter accounts for the bare Conformer only. The alignment
    # and merging operators are counted explicitly below.
    backbone = dict(model, compression={"filter": "none"})
    rule = backbone.pop("paper_control")
    width, features = model["time_reduction_input_dim"], model["input_dim"]
    if rule["method"] == "tadastride":
        n = (raw + rule["stride"] - 1) // rule["stride"]
        if site_outputs != {0: n}:
            raise ValueError("TadaStride output does not match its prescribed length")
        depth = model["num_layers_block1"] + model["num_layers_block2"]
        trace = dict(layer_frames=[n] * depth, projected_frames=n, output_frames=n, stages=[])
        # The downstream Conformer has no fusion stages. Account for the upstream aligner below.
        costs = encoder_macs(backbone, trace)
        costs.update(stride_scores=raw * features, dense_alignment=n * raw * features)
        return costs, n
    if set(site_outputs) != set(rule["merge_layers"]):
        raise ValueError("Incomplete A-ToMe trace")
    costs = Counter()
    if rule["method"] == "atome_conformer":
        depth = model.get("num_layers_block1", 2) + model.get("num_layers_block2", 8)
        n = raw
        before_attention = []
        for layer in range(1, depth + 1):
            before_attention.append(n)
            if layer in site_outputs:
                kept = site_outputs[layer]
                add_merge_macs(costs, n, kept, width)
                n = kept
        trace = dict(layer_frames=before_attention, projected_frames=raw, output_frames=n, stages=[])
        costs.update(encoder_macs(backbone, trace))
        # At a merge site only FFN1 and MHSA run at the incoming length.
        # The pointwise/depthwise convolutions and FFN2 run on the retained frames.
        after_attention_per_frame = width * (3 * width + model["depthwise_conv_kernel_size"] + 2 * model["ffn_dim"])
        costs["encoder_weights"] -= (raw - n) * after_attention_per_frame
        return dict(costs), n
    n, freq, channels = raw, features, 1
    for i, out_channels in enumerate((64, 64, 128, 128)):
        costs["vgg_convs"] += n * freq * channels * out_channels * 9
        channels = out_channels
        if i in (1, 3):
            n, freq = (n + 1) // 2, (freq + 1) // 2
    costs["projections"] += n * freq * channels * width
    for layer in range(1, rule["num_layers"] + 1):
        costs["attention_projections"] += 4 * n * width * width
        costs["attention_products"] += 2 * n * n * width
        if layer in site_outputs:
            k = site_outputs[layer]
            add_merge_macs(costs, n, k, width)
            n = k
        costs["ffn"] += 2 * n * width * model["ffn_dim"]
    costs["projections"] += n * width * model["encoding_dim"]
    return dict(costs), n


def reference_cost(model, raw, totals):
    rule = model["paper_control"]
    if rule["method"] == "tadastride":
        sites = {0: (raw + rule["stride"] - 1) // rule["stride"]}
    else:
        n = raw if rule["method"] == "atome_conformer" else (raw + 3) // 4
        sites = {}
        for site in rule["merge_layers"]:
            if "ratio" in rule["selection"]:
                k = n - math.floor(n * rule["selection"]["ratio"])
            else:
                seen, kept = totals[site]
                # Corpus-weighted retention; integer nearest with ties up.
                k = min(n, max((n + 1) // 2, (2 * n * kept + seen) // (2 * seen)))
            sites[site] = n = k
    components, last = encoder_cost(model, raw, sites)
    return dict(input_frames=raw, output_frames=last, site_outputs=sites,
                encoder_components_macs=components, encoder_and_reduction_gmac=sum(components.values()) / 1e9)


class Observations:
    """Hook actual beam calls and merge sites; detach after this evaluation."""

    def __init__(self, model):
        self.handles = []
        encoder = model.transcriber
        if hasattr(encoder, "aligner"):
            self.observe_site(0, encoder.aligner, 1)
        elif hasattr(encoder, "merges"):
            for site, merge in encoder.merges.items():
                self.observe_site(int(site), merge, 2)
        else:
            for i, layer in enumerate(encoder.layers, start=1):
                if layer.merge is not None:
                    self.observe_site(i, layer.merge, 2)
        predictor = model.predictor
        weights = sum(m.weight.numel() for m in predictor.modules() if isinstance(m, torch.nn.Linear))
        def predict(module, args):
            self.decoder["predictor"] += weights * args[0].numel()
        def join(module, args, output):
            self.decoder["joiner"] += output.numel() * module.in_features
        def output_length(module, args, result):
            self.final = int(result[1].item())
        self.handles.extend((predictor.register_forward_pre_hook(predict),
                             model.joiner.linear.register_forward_hook(join),
                             encoder.register_forward_hook(output_length)))
        self.reset()

    def observe_site(self, index, module, length_arg):
        def record(module, args, output):
            self.sites[index] = (int(args[length_arg].item()), int(output[1].item()))
        self.handles.append(module.register_forward_hook(record))

    def reset(self):
        self.sites, self.decoder, self.final = {}, Counter(), None

    def close(self):
        for handle in self.handles:
            handle.remove()


def evaluate(cfg_path, checkpoint, out, limit, beam):
    if out.exists():
        raise FileExistsError(out)
    cfg = yaml.safe_load(cfg_path.read_text())
    if not cfg["model"].get("paper_control") or cfg["data"]["test_subset"] != "test-clean" or limit < 0:
        raise ValueError("Expected a paper control and the 10-ms Phone69 test-clean protocol")
    manifest = load_manifest()
    module, preprocessing = build_evaluation_module(cfg, manifest)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    module.on_load_checkpoint(state)
    module.load_state_dict(state["state_dict"])
    if beam is not None:
        module.beam_width = beam
    if module.beam_width < 1:
        raise ValueError("Specify a positive beam width")
    module.cpu().float().eval()
    model = cfg["model"]
    inventory = manifest["audio"]
    baseline = json.loads((ARCHIVE / "E01" / "result.json").read_text())
    reference_file = ARCHIVE / baseline["csv"]
    if sha(reference_file) != baseline["csv_sha256"]:
        raise ValueError("Archived reference transcript checksum mismatch")
    with reference_file.open() as stream:
        references = list(csv.DictReader(stream))
    loader = module.test_dataloader()
    dataset = loader.dataset.datasets[0]
    if (len(inventory) != 2620 or len(references) != len(inventory)
            or list(dataset._walker) != [r["uid"] for r in inventory]):
        raise ValueError("Test-clean inventory does not match the 2,620 reference utterances")
    obs = Observations(module.model)
    rows, total, totals = [], Counter(), {}
    try:
        with torch.inference_mode():
            for idx, (batch, transcripts) in enumerate(loader):
                meta = inventory[idx]
                uid = meta["uid"]
                speaker, chapter, _ = uid.split("-")
                if sha(Path(dataset._path) / speaker / chapter / (uid + ".flac")) != meta["sha256"]:
                    raise ValueError(f"Audio checksum mismatch for {uid}")
                raw = int(batch.feature_lengths.item())
                if raw != meta["samples"] // 160 + 1 or meta["sample_rate"] != 16000:
                    raise ValueError(f"Feature length mismatch for {uid}")
                ref = " ".join(module.tokenizer.tokenize(transcripts[0]))
                if ref != references[idx]["ref"] or references[idx]["uid"] != uid:
                    raise ValueError(f"Phone reference mismatch for {uid}")
                obs.reset()
                hyp = module(batch)
                errors, phones = phone_error_counts(ref, hyp)
                costs, steps = encoder_cost(model, raw, {i: k for i, (_, k) in obs.sites.items()})
                if steps != obs.final or set(obs.decoder) != {"predictor", "joiner"}:
                    raise ValueError("Encoder trace or actual beam decoder calls are incomplete")
                costs.update(obs.decoder)
                total.update(costs)
                for site, (n, k) in obs.sites.items():
                    a, b = totals.get(site, (0, 0))
                    totals[site] = (a + n, b + k)
                rows.append(dict(uid=uid, samples=meta["samples"], raw_frames=raw, output_steps=steps,
                                 sites=obs.sites, errors=errors, phones=phones, ref=ref, hyp=hyp, macs=costs))
                if len(rows) == limit:
                    break
    finally:
        obs.close()
    full = len(rows) == len(inventory)
    phones = sum(r["phones"] for r in rows)
    if not phones or (full and phones != 189023):
        raise ValueError("Unexpected number of reference phones")
    seconds = sum(r["samples"] for r in rows) / 16000
    encoder = sum(total.values()) - total["predictor"] - total["joiner"]
    report = dict(scope="full-test-clean" if full else "pilot", utterances=len(rows), references=phones,
                  beam_width=module.beam_width, checkpoint_sha256=sha(checkpoint), config_sha256=sha(cfg_path),
                  preprocessing=preprocessing,
                  audio_seconds=seconds, corpus_per=sum(r["errors"] for r in rows) / phones,
                  encoder_gmac_per_audio_second=encoder / seconds / 1e9,
                  predictor_gmac_per_audio_second=total["predictor"] / seconds / 1e9,
                  joiner_gmac_per_audio_second=total["joiner"] / seconds / 1e9,
                  components_macs=dict(total), observed_site_frame_totals=totals, rows=rows)
    if full:
        report["reference_30s"] = reference_cost(model, mel_frames(30), totals)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-utts", type=int, default=0)
    parser.add_argument("--beam-width", type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    summary = evaluate(args.config, args.checkpoint, args.out, args.max_utts, args.beam_width)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
