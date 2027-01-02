"""Build or verify anonymized 30 s calibration counts from archived evaluations."""
from collections import defaultdict
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

from cost30 import MODEL, save_or_compare
from edit_parts import DIGEST


def compare_project(model, depth, rows, labels):
    """Cross-check the independent arithmetic with the repository's layer counter."""
    from cost30 import read
    from scripts.evaluation.theoretical_phone69_macs import (
        calibrate, encoder_macs, pooled_attention_totals, projected_trace,
    )

    assert model["num_layers"] == depth
    table = [r for r in read("rate_budget_30s.csv") if r["left"] == f"G{depth:02}"]
    assert len(table) == 14
    prepared = []
    for label in labels:
        source = rows[label["uid"]]
        item = {k: json.loads(source[k]) for k in
                ("layer_frames", "candidate_counts", "attention_segments")}
        item["output_steps"] = int(source["output_steps"])
        prepared.append((int(label["decile"]), item))
    ranges = {"all": range(1, 11), "slow": range(1, 4), "middle": range(4, 8),
              "fast": range(8, 11)}
    ranges.update({f"D{b:02}": [b] for b in range(1, 11)})
    assert set(ranges) == {row["scope"] for row in table}
    for row in table:
        sample = [r for b, r in prepared if b in ranges[row["scope"]]]
        assert len(sample) == int(row["utterances"])
        rates = calibrate(model, [r["layer_frames"][0] for r in sample], sample)
        memory = pooled_attention_totals(model, sample)
        trace = projected_trace(model, 3001, rates, memory)
        assert trace["output_frames"] == int(row["steps"])
        assert trace["attention_segments"] == list(map(int, row["memory"].split()))
        assert trace["stages"][0]["candidates"] == int(row["candidates"])
        assert sum(encoder_macs(model, trace).values()) == int(row["enc_left"])
        dense = {k: v for k, v in model.items() if k != "segment_attention"}
        dense_trace = projected_trace(dense, 3001, rates)
        assert sum(encoder_macs(dense, dense_trace).values()) == int(row["dense_if_same_queries"])
    print(f"Verified G{depth:02} with the repository counter for all 14 scopes.")


def collect(counts, source, write=False, project=False):
    assert sha256(counts.read_bytes()).hexdigest() == DIGEST
    with gzip.open(counts, "rt", encoding="utf-8-sig", newline="") as f:
        archive = list(csv.DictReader(f))
    assert len(archive) == 2620
    assert archive == sorted(archive, key=lambda r: (int(r["phones"])/(int(r["samples"])/16000), r["uid"]))
    assert all(int(r["decile"]) == i // 262 + 1 for i, r in enumerate(archive))
    output = []
    for depth, (control, *_) in MODEL.items():
        tag = f"G{depth:02}"
        path = source / f"gate7_d128_l{depth:02}/full/utterances.csv"
        assert sha256(path.read_bytes()).hexdigest() == {
            6: "152ed214287a3462b09a5b296f9aa0bca2cc0f4975c76d9cf8471b3e8485143c",
            8: "35a9c66b5aa9c1ee72c6c94b2b7d81a40f6e4b83ceda9e6d9ccf418fb7bfdf2b",
        }[depth]
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = {r["uid"]: r for r in csv.DictReader(f)}
        assert len(rows) == 2620
        if project:
            import yaml
            config = yaml.safe_load((path.parent.parent / "eval_cpu.yaml").read_text())
            compare_project(config["model"], depth, rows, archive)
        acc = defaultdict(lambda: [0]*15)
        for r in archive:
            s = rows[r["uid"]]
            assert int(s["reference_phones"]) == int(r["phones"])
            assert int(s["phone_errors"]) == int(r[tag+"_phone_errors"])
            t = int(s["input_mel_frames"])
            u = int(s["output_steps"])
            assert t == int(r[tag+"_raw_frames"]) and u == int(r[tag+"_output_steps"])
            assert json.loads(s["layer_frames"]) == [t]+[u]*(depth-1)
            assert int(r[tag+"_encoder"]) == sum(int(s[k]) for k in (
                "encoder_weights", "attention_products", "projections", "fusion_mlp",
                "detector_dots", "fusion_weighted_sum"))
            seg = json.loads(s["attention_segments"])
            c = json.loads(s["candidate_counts"])["1"]
            assert len(seg) == depth and c >= u and all(0 < b <= a for a, b in zip([t]+[u]*(depth-1), seg))
            item = [1, int(r["phones"]), int(s["phone_errors"]), int(r[f"S{control}_phone_errors"]), t, c, u, *seg]
            v = acc[r["speaker"], int(r["decile"])]
            for j, count in enumerate(item):
                v[j] += count
        for i in range(1, 41):
            for b in range(1, 11):
                p = f"P{i:02}"
                fields = ["utts", "phones", "ww_errors", "s_errors", "input", "candidates", "outputs"]
                fields += [f"M{k+1}" for k in range(8)]
                output.append(dict(model=tag, speaker=p, bin=b, **dict(zip(fields, acc[p, b]))))
    save_or_compare("calibration_speakers.csv", output, write)
    print("Verified 5,240 layer traces against utterance-level scores and encoder counts.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable all checks.")
    parser = argparse.ArgumentParser()
    parser.add_argument("counts", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--project", action="store_true", help="Compare to the repository's MAC counter")
    opt = parser.parse_args()
    collect(opt.counts, opt.source, opt.write, opt.project)
