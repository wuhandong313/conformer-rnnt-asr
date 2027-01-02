"""Recheck this D128 snapshot locally without checkpoints or raw test audio.

Run with Python 3.10+, NumPy, and PyYAML. The old stride-one manifest contains the
2,620 audio lengths. The calibration file stores pooled counts for each
adaptive encoder. Per-speaker errors and integer MAC counts are independent
inputs to the checks below. No GPU or training environment is required.
"""
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "scripts/evaluation/theoretical_phone69_macs.py").is_file())
sys.path.insert(0, str(ROOT))

from scripts.evaluation.theoretical_phone69_macs import (  # noqa: E402
    encoder_macs, layers, mel_frames, projected_trace, sha,
)

E = "stride1_proj128"
LEGACY = ROOT / "artifacts/evaluations/phone69_460h_stride_sweep_local_cpu_20261111" / E
TADA = ROOT / "configs/phone69_460h_tadastride_s4_s42.yaml"
DURATION = 19452.480625
PHONES = 189023
GMAC = "GMAC_30s"
PER = "PER69_percent"


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def index(name):
    rows = read(name)
    result = {r["ID"]: r for r in rows}
    assert len(rows) == len(result), name
    return result


def fixed_duration(record, calibration):
    """Use the archived recipe and pooled lengths, never a 30x rate conversion."""
    name = record["ID"]
    depth = int(record["layers"])
    raw = mel_frames(30)
    assert raw == 3001
    tada = name.startswith("tadastride_")
    path = TADA if tada else ROOT / record["config_source"]
    cfg = yaml.safe_load(path.read_text())["model"]
    if tada:
        rule = cfg.pop("paper_control")
        assert rule["method"] == "tadastride" and rule["stride"] == 4
        cfg["compression"] = {"filter": "none"}
        cfg["num_layers_block2"] = depth - cfg["num_layers_block1"]
    assert layers(cfg) == depth
    assert cfg["time_reduction_input_dim"] * cfg["time_reduction_stride"] == 128
    assert (cfg["ffn_dim"], cfg["num_heads"], cfg["input_dim"]) == (512, 8, 80)
    rates, pairs = [], None
    if name in calibration:
        summary = calibration[name]
        quer, mem = summary["layer_frame_totals"], summary["layer_segment_totals"]
        assert len(quer) == depth and summary["utterances"] == 2620
        assert quer[0] == 1947238 and len(set(quer[1:])) == 1
        if "segment_attention" in cfg:
            assert cfg["segment_attention"]["method"] == "extrema"
            pairs = list(zip(quer, mem, strict=True))
        else:
            assert name == "d_gate7_only" and mem == []
        stages = cfg["compression"]["stages"]
        if stages:
            assert len(stages) == 1 and stages[0]["after_layer"] == 1
            assert 0 < quer[-1] <= summary["centers"] <= quer[0]
            stage = dict(after_layer=1, input_frames=quer[0], output_frames=quer[-1])
            mixer = stages[0]["mixer"]["type"]
            if mixer == "coverage_gate":
                stage["candidates"] = summary["centers"]
            else:
                assert mixer in {"hard", "weighted7"} and summary["centers"] == quer[-1]
            rates.append(stage)
        else:
            assert name == "c_kv_only" and quer[0] == quer[-1] and summary["centers"] == 0
    trace = projected_trace(cfg, (raw + 3) // 4 if tada else raw, rates, pairs)
    parts = encoder_macs(cfg, trace)
    if tada:
        parts.update(stride_scores=raw * 80, dense_alignment=trace["output_frames"] * raw * 80)
    return trace, parts


def full_encoder(name, depth, frames, calibration):
    """Independently reconstruct the total encoder cost at true utterance lengths."""
    if name in calibration:
        summary = calibration[name]
        q, m = summary["layer_frame_totals"], summary["layer_segment_totals"]
        centers, n = summary["centers"], summary["utterances"]
        segmented = bool(m)
        if not segmented:
            m = q
        weights = (4 * 128 * 512 + 5 * 128**2 + 31 * 128) * sum(q) + 2 * 128**2 * sum(m)
        projections = 80 * 128 * q[0] + 128 * 256 * q[-1]
        attention = 2 * 128 * summary["sum_query_times_memory"]
        dots = 128 * (sum(q) - depth * n) if segmented else 0
        fusion = 128 * sum(q) if segmented else 0
        if centers:
            dots += 128 * (q[0] - n)
        if centers and name != "a_kv_hard":
            fusion += centers * ((7 * 128 + 6) * 64 + (64 + 7) * 32) + 7 * 128 * q[-1]
            if name != "b_kv_weight7":
                fusion += centers * (64 + 1) * 16
        return weights + projections + attention + dots + fusion
    output = frames if name == E else [(k + 3) // 4 for k in frames]
    projection = 128 * 256 * sum(output)
    if name.startswith("tadastride_"):
        projection += 80 * (128 * sum(output) + sum(frames) + sum(k * t for k, t in zip(frames, output)))
    else:
        projection += 80 * (128 if name == E else 32) * sum(frames)
    weights = (4 * 128 * 512 + 7 * 128**2 + 31 * 128) * depth * sum(output)
    return projection + weights + 2 * 128 * depth * sum(k * k for k in output)


def verify_intervals(users):
    """Reproduce paired speaker resampling and simultaneous same-depth intervals."""
    assert [u["speaker_id"] for u in users] == sorted(u["speaker_id"] for u in users)
    draws = np.random.default_rng(42).integers(len(users), size=(20_000, len(users)))
    weights = np.array([np.bincount(d, minlength=len(users)) for d in draws])
    phones = weights @ np.array([int(u["reference_phones"]) for u in users])
    paired = read("matched.csv")
    assert len(paired) == 8
    distributions = []
    for pair in paired + read("comparisons.csv") + read("ablation_comparisons.csv"):
        delta = np.array([int(u[pair["left"]]) - int(u[pair["right"]]) for u in users])
        for count, label in ((delta < 0, "fewer"), (delta == 0, "tied"), (delta > 0, "more")):
            assert count.sum() == int(pair["speakers_" + label])
        samples = 100 * (weights @ delta) / phones
        limits = np.quantile(samples, [0.025, 0.975])
        np.testing.assert_allclose(limits, [float(pair[k]) for k in ("ci_low_pp", "ci_high_pp")],
                                   atol=1e-12, rtol=0)
        if "sim_low_pp" in pair:
            distributions.append(samples)
    estimates = np.array([float(pair["delta_PER_pp"]) for pair in paired])
    errors = np.std(distributions, axis=1, ddof=1)
    max_scores = np.max(np.abs((np.array(distributions) - estimates[:, None]) / errors[:, None]), axis=0)
    half_widths = np.quantile(max_scores, 0.95) * errors
    for key, limits in (("sim_low_pp", estimates - half_widths), ("sim_high_pp", estimates + half_widths)):
        np.testing.assert_allclose(limits, [float(pair[key]) for pair in paired], atol=1e-12, rtol=0)


def verify():
    if not __debug__:
        raise RuntimeError("Use an interpreter with assertions enabled")
    models = index("main.csv")
    assert len(models) == 12
    assert {(r["method"], int(r["layers"])) for r in models.values()} == {
        (method, d) for method in ("Stride4", "TadaStride", "Gate7") for d in (6, 8, 10, 12)
    }
    assert all(r["training_commit"].startswith("271b12e") for r in models.values()
               if r["method"] == "TadaStride")
    assert "gate7_d128_l12_ddp" in models and "gate7_d128_l12" not in models
    context = index("context.csv")
    assert list(context) == ["gate7_d128_l12"]
    models.update(context)
    legacy = index("legacy_uncompressed.csv")
    assert list(legacy) == [E] and legacy[E]["layers"] == "10"
    models.update(legacy)
    variants = read("ablation.csv")
    assert [r["code"] for r in variants] == ["Full", "A", "B", "C", "D", "E"]
    assert all(v["status"] == "verified" for v in variants)
    assert variants[0]["ID"] == "gate7_d128_l12_ddp"
    assert all(v["layers"] == "12" and v["scope"] == "12-layer comparison" for v in variants[:-1])
    assert variants[-1]["scope"] == "legacy only" and variants[-1]["ID"] == E
    for v in variants:
        if v["ID"] in models:
            original = models[v["ID"]]
            assert all(v[k] == original[k] for k in v.keys() & original.keys() if k != "scope")
        else:
            assert v["layers"] == "12"
            models[v["ID"]] = v
    assert len({r["checkpoint_sha256_prefix"] for r in models.values()}) == len(models) == 18
    manifest = LEGACY / "manifest.json"
    archive = json.loads((LEGACY / "attempt_01/result.json").read_text())
    assert sha(manifest) == archive["manifest_sha256"]
    assert archive["verified_full_corpus"] and archive["model"]["stride"] == 1
    assert sha(LEGACY / "training_config.yaml") == archive["model"]["training_config_sha256"]
    assert sha(LEGACY / "attempt_01/result.json").startswith(models[E]["evidence_sha256_prefix"])
    assert sha(LEGACY / "attempt_01/utterances.csv") == archive["csv_sha256"]
    assert archive["csv_sha256"].startswith(models[E]["csv_sha256_prefix"])
    assert archive["model"]["checkpoint_sha256"].startswith(models[E]["checkpoint_sha256_prefix"])
    assert int(models[E]["phone_errors"]) == archive["phone_errors"]
    assert int(models[E]["epoch_best"]) == archive["checkpoint_epoch"] + 1
    assert int(models[E]["global_step_best"]) == archive["checkpoint_global_step"]
    assert archive["model"]["training_commit"] == models[E]["training_commit"]
    audio = json.loads(manifest.read_text())["audio"]
    assert len(audio) == 2620 and sum(v["samples"] for v in audio) / 16000 == DURATION
    frames = [v["samples"] // 160 + 1 for v in audio]
    users = read("speaker_errors.csv")
    assert len(users) == len({s["speaker_id"] for s in users}) == 40
    assert sum(int(s["reference_phones"]) for s in users) == PHONES
    historical = {s["speaker_id"]: [0, 0] for s in users}
    with (LEGACY / "attempt_01/utterances.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row, clip, length in zip(csv.DictReader(stream), audio, frames, strict=True):
            assert row["uid"] == clip["uid"] and json.loads(row["layer_frames"]) == [length] * 10
            bucket = historical[row["uid"].split("-")[0]]
            bucket[0] += int(row["reference_phones"])
            bucket[1] += int(row["phone_errors"])
    for speaker in users:
        assert historical[speaker["speaker_id"]] == [int(speaker["reference_phones"]), int(speaker[E])]
    checks = index("checked_encoders.csv")
    traces = json.loads((HERE / "traces_30s.json").read_text())
    calibration = json.loads((HERE / "calibration.json").read_text())
    assert set(calibration) == {k for k in models if k.startswith("gate7_")} | {
        "a_kv_hard", "b_kv_weight7", "c_kv_only", "d_gate7_only"
    }
    fixed, whole = index("macs_30s.csv"), index("component_counts.csv")
    rates = index("corpus_breakdown.csv")
    assert models.keys() == fixed.keys() == whole.keys() == rates.keys() == traces.keys() == checks.keys()
    for name, r in models.items():
        assert re.fullmatch("[0-9a-f]{40}", r["training_commit"])
        for key in ("checkpoint_sha256_prefix", "evidence_sha256_prefix", "csv_sha256_prefix"):
            if key == "csv_sha256_prefix" and name.startswith("tadastride_"):
                continue
            assert re.fullmatch("[0-9a-f]{12}", r[key])
        assert (r["width"], r["utterances"], r["beam"], r["batch"]) == ("128", "2620", "20", "1")
        assert (r["device"], r["precision"]) == ("CPU", "FP32")
        errors = sum(int(s[name]) for s in users)
        assert errors == int(r["phone_errors"]) and int(r["reference_phones"]) == PHONES
        assert math.isclose(errors * 100 / PHONES, float(r[PER]), rel_tol=1e-13)
        trace, parts = fixed_duration(r, calibration)
        assert trace == traces[name] and trace["output_frames"] == int(r["output_frames_30s"])
        assert all(int(fixed[name][key]) == parts.get(key, 0) for key in fixed[name]
                   if key not in {"ID", "scope", "mel_frames", "output_frames", "encoder_compression_MAC_30s", GMAC})
        assert sum(parts.values()) == int(fixed[name]["encoder_compression_MAC_30s"]) == int(checks[name]["MAC_30s"])
        assert sum(parts.values()) / 1e9 == float(r[GMAC]) == float(fixed[name][GMAC])
        enc = full_encoder(name, int(r["layers"]), frames, calibration)
        assert enc == int(whole[name]["encoder_and_compression"]) == int(checks[name]["recomputed_macs"])
        assert enc == int(checks[name]["stored_macs"])
        counts = [enc, int(whole[name]["predictor"]), int(whole[name]["joiner"])]
        assert sum(counts) == int(whole[name]["total"])
        for kind, mac in zip(("encoder_compression", "predictor", "joiner", "total"), counts + [sum(counts)]):
            assert math.isclose(float(rates[name][kind + "_GMAC_per_audio_s"]), mac / DURATION / 1e9, rel_tol=1e-12)
    assert traces[E]["layer_frames"] == [3001] * 10 and "attention_segments" not in traces[E]
    c, d = traces["c_kv_only"], traces["d_gate7_only"]
    assert c["layer_frames"] == [3001] * 12 and len(c["attention_segments"]) == 12 and not c["stages"]
    assert d["layer_frames"] == [3001] + [d["output_frames"]] * 11 and "attention_segments" not in d
    assert d["output_frames"] <= d["stages"][0]["candidates"] <= 3001
    for item in read("budget.csv"):
        options = [r for r in read("main.csv") if r["method"] == item["method"]
                   and float(r[GMAC]) <= float(item["cap_GMAC_30s"])]
        assert min(options, key=lambda r: float(r[PER]))["ID"] == item["ID"]
    for item in read("matched.csv") + read("comparisons.csv") + read("ablation_comparisons.csv"):
        a, b = models[item["left"]], models[item["right"]]
        assert (a[PER], b[PER]) == (item["left_PER"], item["right_PER"])
        assert (a[GMAC], b[GMAC]) == (item["left_GMAC_30s"], item["right_GMAC_30s"])
        assert int(a["phone_errors"]) - int(b["phone_errors"]) == int(item["delta_errors"])
        assert math.isclose(float(a[PER]) - float(b[PER]), float(item["delta_PER_pp"]), abs_tol=1e-12)
        delta = 100 * (float(a[GMAC]) / float(b[GMAC]) - 1)
        assert math.isclose(delta, float(item["change_GMAC_pct"]), abs_tol=1e-12)
    verify_intervals(users)
    print(f"Verified {len(models)} full results, including 12 main results, 4 ablations, 1 historical run and 1 earlier G12. Checked paired intervals.")


if __name__ == "__main__":
    verify()
