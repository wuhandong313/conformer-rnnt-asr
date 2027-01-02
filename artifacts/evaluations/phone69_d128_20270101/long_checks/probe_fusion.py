"""Frozen seven-frame mixing and selection controls, same sample as probe_attention.

Compare target-sequence negative log likelihood, not beam-search error rates.
Everything downstream of the substituted output runs on the resulting states.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from probe_attention import digest, load_frozen


def exact_loss(logits, labels, blank):
    """Independent FP64 transducer forward recursion, with a final blank."""
    lp = logits.double().log_softmax(-1).numpy()
    length = len(labels)
    emit = lp[:, np.arange(length), labels.numpy()]
    skip = lp[:, :, blank]
    incoming = np.full(length + 1, -np.inf)
    incoming[0] = 0.
    for sym, advance in zip(emit, skip):
        # At this t, an arbitrary number of successive target labels can
        # be emitted from any incoming position before advancing by a blank.
        cs = np.append(0., sym.cumsum())
        incoming = np.logaddexp.accumulate(incoming - cs) + cs + advance
    return -incoming[-1]


def run(archive, output):
    config, manifest, model, layers, loader, rows, ids, speakers = load_frozen(archive)
    from conformer_rnnt.compression.coverage_gate import CoverageGate, coverage_anchors

    gate, = [p for p in model.model.transcriber.modules() if isinstance(p, CoverageGate)]
    model.model.transcriber.compression.record_indices = True
    result, cache = [], {}

    def predict(_m, _args, out):
        cache["logits"] = out[0]

    def substitute(module, args, output):
        x, original = args[0][0], output[0][0]
        candidates, kept = [torch.tensor(module.last_indices[k][0])
                            for k in ("centres", "retained")]
        length, count = len(x), len(kept)
        assert count == int(output[1].item()) == len(original)
        anchors = candidates[coverage_anchors(candidates.tolist(), length)]
        assert set(anchors.tolist()) <= set(kept.tolist())
        cache.update(candidates=len(candidates), anchors=len(anchors), kept=count)
        mode = cache["mode"]
        if mode == "trained":
            cache["centers"] = kept
        else:
            assert torch.equal(cache["centers"], kept)
        optional = candidates[~torch.isin(candidates, anchors)]
        n = count - len(anchors)
        if mode == "spaced" and n:
            indices = (2 * torch.arange(n) + 1) * len(optional) // (2 * n)
            assert len(indices.unique()) == n
            kept = torch.cat([anchors, optional[indices]]).sort().values
        if mode == "spaced":
            cache["changed"] = int((~torch.isin(kept, cache["centers"])).sum())
        pick = torch.searchsorted(candidates, kept)
        assert torch.equal(candidates[pick], kept)
        win = kept[:, None] + torch.arange(-3, 4)
        valid = (win >= 0) & (win < length)
        values = x[win.clamp(0, length - 1)]
        logits = cache["logits"][pick, :7]
        if mode == "mean":
            logits = torch.zeros_like(logits)
        weights = logits.masked_fill(~valid, -torch.inf).softmax(-1)
        z = (values * weights[:, :, None]).sum(1)
        if mode == "trained":
            assert torch.equal(z, original)
            return None
        if mode == "center":
            z = x[kept]
        assert z.shape == original.shape
        return z[None, :, :], output[1]

    handles = [gate.mixer.register_forward_hook(predict), gate.register_forward_hook(substitute)]
    with torch.no_grad():
        for i, spk in enumerate(speakers, 1):
            index = min((j for j, uid in enumerate(ids) if uid.split("-")[0] == spk),
                        key=lambda j: sha256(ids[j].encode()).hexdigest())
            uid, row = ids[index], rows[index]
            root = Path(config["paths"]["dataset_path"]) / "LibriSpeech/test-clean"
            assert digest(root.joinpath(*uid.split("-")[:2], uid + ".flac")) == (
                manifest["audio"][index]["sha256"]
            )
            batch, labels = loader.collate_fn([loader.dataset[index]])
            assert row["ref"] == " ".join(model.tokenizer.tokenize(labels[0]))
            ref = batch.targets.int()
            assert int(batch.target_lengths.item()) == ref.size(1) == int(row["reference_phones"])
            assert model.blank_idx == 69
            y = F.pad(ref, (1, 0), value=model.blank_idx)
            record = dict(sample=f"Q{i:02}", phones=ref.size(1), frames=int(batch.feature_lengths[0]))
            cache.clear()
            for mode in ("trained", "center", "mean", "spaced"):
                cache["mode"] = mode
                logits, t, _, _ = model.model(
                    batch.features, batch.feature_lengths, y, batch.target_lengths + 1
                )
                if mode == "trained":
                    segments = [int(l.last_segment_counts.item()) for l in layers]
                    assert segments == json.loads(row["attention_segments"])
                assert cache["kept"] == t.item() == int(row["output_steps"])
                assert logits.size(1) == t.item() and logits.size(2) == ref.size(1) + 1
                loss = model.loss(logits.float(), ref, t.int(), batch.target_lengths.int()).item()
                check = exact_loss(logits[0], ref[0], model.blank_idx)
                assert np.isfinite(loss) and abs(loss - check) < 0.001, (loss, check)
                record[mode + "_nll"] = float(loss)
                record[mode + "_fp64"] = check
                del logits
            record.update({k: cache[k] for k in ("candidates", "kept", "anchors", "changed")})
            result.append(record)
    for handle in handles:
        handle.remove()
    assert len(result) == 40
    with output.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=result[0], lineterminator="\n")
        w.writeheader()
        w.writerows(result)
    print("Validated 160 reference log likelihoods against an independent FP64 recursion.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable all checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.archive.resolve(), args.output)
