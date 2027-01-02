"""Paired, frozen-layer diagnostic for the archived eight-layer WWZip.

Input is the trusted original evaluation archive with the matching environment,
source code, absolute data paths and weights. No training, search or new PER.
All three counterfactuals are discarded after each attention layer.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
import yaml

CKPT = "d78dc404eb4a39ce14b4e81d9381e161a700b455e14b153a8d2e3d2df4a247c6"
PRED = "35a9c66b5aa9c1ee72c6c94b2b7d81a40f6e4b83ceda9e6d9ccf418fb7bfdf2b"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def compare(layer, x, cuts, actual):
    # Work on the unpadded sequence. Project dense states before averaging,
    # independently of the module's prefix-sum pool followed by a projection.
    assert x.ndim == 3 and x.size(0) == 1 and x.dtype == torch.float32
    length, width = x.shape[1:]
    assert int(cuts[0]) == 0 and int(cuts[-1]) == length
    count = len(cuts) - 1
    assert count > 0 and (cuts.diff() > 0).all()
    equal_cuts = torch.arange(count + 1) * length // count
    q, k, v = F.linear(x, layer.in_proj_weight, layer.in_proj_bias).chunk(3, -1)
    queries = layer.heads(q)

    def pool(tensor, starts):
        size = starts.diff()
        ids = torch.repeat_interleave(torch.arange(count), size)
        bank = tensor.new_zeros((1, count, width))
        return bank.index_add_(1, ids, tensor) / size[None, :, None]

    def context(keys, values, bias=None):
        heads = F.scaled_dot_product_attention(
            queries, layer.heads(keys), layer.heads(values), attn_mask=bias, dropout_p=0.0
        )
        return heads.transpose(1, 2).reshape_as(x)

    def log_mass(starts):
        return starts.diff().to(x.dtype).log()[None, None, None, :]

    target = context(k, v)
    pooled_k, pooled_v = pool(k, cuts), pool(v, cuts)
    orig = context(pooled_k, pooled_v, log_mass(cuts))
    plain = context(pooled_k, pooled_v)
    uniform = context(pool(k, equal_cuts), pool(v, equal_cuts), log_mass(equal_cuts))
    rel = (layer.out_proj(orig) - actual).double().norm() / actual.double().norm()
    assert rel < 1e-4, float(rel)
    norm = target.double().norm().item()
    assert norm > 0
    out = dict(queries=length, segments=count, reconstruction_rel=float(rel), dense_norm=norm)
    for name, value in [("extrema", orig), ("no_log", plain), ("uniform", uniform)]:
        out[name + "_diff_norm"] = (target.double() - value.double()).norm().item()
        out[name + "_rel"] = out[name + "_diff_norm"] / norm
    return out


def load_frozen(archive):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert digest(archive / "best.ckpt") == CKPT
    assert digest(archive / "full/utterances.csv") == PRED
    sys.path.insert(0, str(archive / "source"))
    from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
    from conformer_rnnt.compression.segment_attention import SegmentAttention

    manifest = json.loads((archive / "manifest.json").read_text())
    assert digest(archive / "eval_cpu.yaml") == manifest["model"]["config_sha256"]
    config = yaml.safe_load((archive / "eval_cpu.yaml").read_text())
    assert digest(config["paths"]["global_stats_path"]) == manifest["global_stats_sha256"]
    model = LibriSpeechRNNTModule.from_config(config)
    checkpoint = torch.load(archive / "best.ckpt", map_location="cpu", weights_only=False)
    assert checkpoint["global_step"] == 142282
    model.on_load_checkpoint(checkpoint)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    del checkpoint
    model = model.cpu().eval()
    enc = model.model.transcriber
    layers = [p for p in enc.modules() if isinstance(p, SegmentAttention)]
    assert len(layers) == 8
    loader = model.test_dataloader()
    with (archive / "full/utterances.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(loader) == len(rows) == 2620 and loader.batch_size == 1
    ids = [r["uid"] for r in rows]
    assert list(loader.dataset.datasets[0]._walker) == ids == [r["uid"] for r in manifest["audio"]]
    speakers = sorted({uid.split("-")[0] for uid in ids})
    assert len(speakers) == 40
    return config, manifest, model, layers, loader, rows, ids, speakers


def run(archive, output):
    resources = load_frozen(archive)
    config, manifest, model, layers, loader, rows, ids, speakers = resources
    from conformer_rnnt.compression.segment_attention import segment_boundaries

    records, observed = [], []

    def check(layer, args, kwargs, result):
        assert not layer.training and kwargs.get("rotary") is None and layer.reference is None
        x = (args[0] if args else kwargs["query"]).transpose(0, 1)
        cuts, counts = segment_boundaries(x, torch.tensor([x.size(1)]))
        assert counts.item() == layer.last_segment_counts.item()
        assert layers[len(observed)] == layer
        observed.append(compare(layer, x, cuts[0].long(), result[0].transpose(0, 1)))

    handles = [layer.register_forward_hook(check, with_kwargs=True) for layer in layers]
    with torch.inference_mode():
        for pos, spk in enumerate(speakers, 1):
            idx = min((j for j, uid in enumerate(ids) if uid.split("-")[0] == spk),
                      key=lambda j: sha256(ids[j].encode()).hexdigest())
            uid, row = ids[idx], rows[idx]
            path = Path(config["paths"]["dataset_path"]) / "LibriSpeech/test-clean"
            path = path.joinpath(*uid.split("-")[:2], uid + ".flac")
            assert digest(path) == manifest["audio"][idx]["sha256"]
            batch, transcripts = loader.collate_fn([loader.dataset[idx]])
            assert int(batch.feature_lengths.item()) == int(row["input_mel_frames"])
            assert row["ref"] == " ".join(model.tokenizer.tokenize(transcripts[0]))
            observed.clear()
            _, length = model.model.transcribe(batch.features, batch.feature_lengths)
            assert int(length.item()) == int(row["output_steps"])
            assert [z["queries"] for z in observed] == json.loads(row["layer_frames"])
            assert [z["segments"] for z in observed] == json.loads(row["attention_segments"])
            for j, z in enumerate(observed, 1):
                records.append(dict(sample=f"Q{pos:02}", layer=j, **z))
    for h in handles:
        h.remove()
    assert len(records) == 320
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print("Verified 40 sampled utterances, 320 layers. Maximum relative reconstruction error",
          max(r["reconstruction_rel"] for r in records))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable all checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.archive.resolve(), args.output)
