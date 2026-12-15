"""Fit fixed two-tail thresholds on dev-clean and evaluate selection on test-clean.

All rates use valid Mel frames including frame zero. A centered, five-frame
window covers up to two input frames on either side of a selected frame.
"""

import argparse
import copy
import hashlib
import json
import platform
import sys
from tempfile import NamedTemporaryFile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchaudio
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'scripts/evaluation'))
from conformer_rnnt.compression.batched_cosine import frame_mask_from_cosine_distances
from conformer_rnnt.compression.detectors import (
    CosineDiffThresholdDetector,
    adjacent_cosine_distances,
    standardized_cosine_diff,
)
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from measure_phone69_460h_compute import observe
from theoretical_phone69_macs import encoder_macs, mel_frames, projected_trace


@dataclass
class Recording:
    uid: str
    scores: torch.Tensor
    extrema: np.ndarray
    samples: int


def scan(cfg, subset, thresholds=None):
    """Use the recognizer's validation feature pipeline. Optionally trace all encoder layers."""
    module = LibriSpeechRNNTModule.from_config(cfg).cpu().eval()
    if thresholds is not None:
        counts, layers, total = Counter(), [], Counter()
        observe(module, counts, layers)
        encoder = module.model.transcriber
        encoder.compression.record_indices = True
    files = sorted((Path(cfg['paths']['dataset_path']) / 'LibriSpeech' / subset).glob('*/*/*.flac'))
    if len(files) != {'dev-clean': 2703, 'test-clean': 2620}[subset]:
        raise ValueError(f'Incomplete {subset}: {len(files)} utterances')
    records = []
    uid_hash = hashlib.sha256()
    for i, path in enumerate(files, 1):
        waveform, rate = torchaudio.load(path)
        if waveform.size(0) != 1 or rate != cfg['data']['sample_rate']:
            raise ValueError(f'Unexpected audio format: {path.name}')
        features, lengths = module._valid_extract_features([(waveform,)])
        diff = adjacent_cosine_distances(features)
        scores = standardized_cosine_diff(diff, lengths)
        extrema = torch.where(frame_mask_from_cosine_distances(diff, lengths)[0])[0].numpy()
        records.append(Recording(path.stem, scores[0], extrema, waveform.size(1)))
        uid_hash.update((path.stem + '\n').encode())
        if thresholds is not None:
            mask = thresholds.mask_from_scores(scores, lengths)
            expected = torch.where(mask[0])[0].tolist()
            counts.clear()
            layers.clear()
            _, out_lengths = encoder(features, lengths)
            selected = encoder.compression.last_indices[0]['centres'][0]
            k = len(expected)
            if (
                selected != expected
                or out_lengths.tolist() != [k]
                or layers != [k] * cfg['model']['num_layers']
            ):
                raise ValueError(f'Model trace and offline selection disagree: {path.stem}')
            # Compare hook-based counts with the independent structural count.
            trace = dict(
                projected_frames=k,
                layer_frames=layers,
                output_frames=k,
                stages=[dict(after_layer=0, input_frames=int(lengths.item()), output_frames=k)],
            )
            structural = encoder_macs(cfg['model'], trace)
            if any(counts[key] != value for key, value in structural.items()):
                raise ValueError(f'Encoder component count mismatch: {path.stem}')
            total.update(structural)
        if i % 500 == 0:
            print(subset, i, '/', len(files), flush=True)
    audit = dict(uid_order_sha256=uid_hash.hexdigest())
    if thresholds is not None:
        audit.update(
            encoder_component_macs=dict(total),
            verified_layers=cfg['model']['num_layers'],
            verified_utterances=len(records),
        )
    return records, audit


def describe(records, model_cfg, detector=None):
    input_frames = selected = covered = low_hits = high_hits = fallback = 0
    rates, longest_gaps = [], []
    for record in records:
        z = record.scores
        n = len(z) + 1
        if detector is None:
            centers = record.extrema
        else:
            mask = detector.mask_from_scores(z[None, :], torch.tensor([n]))[0]
            centers = torch.where(mask)[0].numpy()
            low_hits += int((z < detector.low_z).sum())
            high_hits += int((z > detector.high_z).sum())
            fallback += int(mask[0])
        # Distances between covered windows, including both utterance boundaries.
        interior = np.maximum(np.diff(centers) - 5, 0)
        gaps = np.r_[max(0, centers[0] - 2), interior, max(0, n - 1 - centers[-1] - 2)]
        input_frames += n
        selected += len(centers)
        covered += n - int(gaps.sum())
        rates.append(len(centers) / n)
        longest_gaps.append(int(gaps.max()))
    seconds = sum(entry.samples for entry in records) / 16000
    calibration = [dict(after_layer=0, input_frames=input_frames, output_frames=selected)]
    trace = projected_trace(model_cfg, mel_frames(30), calibration)
    stats = dict(
        utterances=len(records),
        audio_seconds=seconds,
        input_frames=input_frames,
        selected_frames=selected,
        frame_retention=selected / input_frames,
        input_per_output=input_frames / selected,
        selected_frames_per_audio_second=selected / seconds,
        utterance_retention_mean=float(np.mean(rates)),
        utterance_retention_percentiles=dict(
            zip(('p05', 'p50', 'p95'), np.percentile(rates, [5, 50, 95]).tolist())
        ),
        five_frame_coverage=covered / input_frames,
        covered_input_frames=covered,
        p95_longest_uncovered_run_frames=float(np.percentile(longest_gaps, 95)),
        max_uncovered_run_frames=max(longest_gaps),
        standard_30s_output_frames=trace['output_frames'],
        standard_30s_encoder_fusion_gmac=sum(encoder_macs(model_cfg, trace).values()) / 1e9,
    )
    if detector is not None:
        if selected != low_hits + high_hits + fallback:
            raise ValueError('Two-tail accounting mismatch')
        stats.update(
            low_z=detector.low_z,
            high_z=detector.high_z,
            low_hits=low_hits,
            high_hits=high_hits,
            fallback_utterances=fallback,
        )
    return stats


def fit(dev, model_cfg):
    all_edges = np.concatenate([r.scores.numpy() for r in dev])
    # Frame zero has no incoming edge. Adjust only the calibration quantiles
    # for that denominator. Every deployed threshold remains a fixed number.
    target_edge_rate = 0.25 * (len(all_edges) + len(dev)) / len(all_edges)
    candidates = []
    for low_share in (0.2, 0.4, 0.5, 0.6, 0.8):
        q = [target_edge_rate * low_share, 1 - target_edge_rate * (1 - low_share)]
        low, high = np.quantile(all_edges, q).round(6).tolist()
        row = describe(dev, model_cfg, CosineDiffThresholdDetector(low, high))
        row['calibration_low_tail_share'] = low_share
        candidates.append(row)
    eligible = [c for c in candidates if abs(c['frame_retention'] - 0.25) <= 0.0025]
    if not eligible:
        raise ValueError('No fixed threshold pair met the dev retention tolerance')
    chosen = max(
        eligible,
        key=lambda c: (
            c['five_frame_coverage'],
            -c['p95_longest_uncovered_run_frames'],
            -abs(c['calibration_low_tail_share'] - 0.5),
        ),
    )
    return chosen, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config',
        type=Path,
        default=ROOT / 'configs/server_phone69_460h_placement_mel_mixer_layernorm_stride1_s42_e50.yaml',
        help='Original adjacent-cosine Mel-only baseline recipe',
    )
    parser.add_argument('--dataset', type=Path, required=True, help='Parent of LibriSpeech/')
    parser.add_argument('--global-stats', type=Path, required=True)
    parser.add_argument(
        '--mfa-dir', type=Path, help='Optional test-clean MFA directory with sample.csv and textgrids/'
    )
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    stages = cfg['model']['compression']['stages']
    if (
        len(stages) != 1
        or stages[0]['after_layer'] != 0
        or cfg['model']['time_reduction_stride'] != 1
        or stages[0]['detector'] != {'type': 'cosine_diff'}
        or stages[0]['window_size'] != 5
        or cfg['data']['sample_rate'] != 16000
        or cfg['data']['hop_length'] != 160
    ):
        raise ValueError('Expected the adjacent-cosine Mel-only five-frame baseline')
    cfg['paths'].update(
        dataset_path=str(args.dataset.resolve()), global_stats_path=str(args.global_stats.resolve())
    )
    cfg['tokenizer']['vocab_path'] = str(ROOT / cfg['tokenizer']['vocab_path'])
    cfg['data']['num_workers'] = 0
    cfg['trainer'].update(accelerator='cpu', devices=1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(cfg['seed'])
    with torch.inference_mode():
        dev, dev_audit = scan(cfg, 'dev-clean')
        best, candidates = fit(dev, cfg['model'])
        dev_extrema = describe(dev, cfg['model'])
        del dev
        print('Locked on dev-clean:', best['low_z'], best['high_z'], flush=True)
        test_cfg = copy.deepcopy(cfg)
        thresholds = {k: best[k] for k in ('low_z', 'high_z')}
        test_cfg['model']['compression']['stages'][0]['detector'] = dict(
            type='cosine_diff_threshold', params=thresholds
        )
        detector = CosineDiffThresholdDetector(**thresholds)
        test, test_audit = scan(test_cfg, 'test-clean', detector)
        measured = describe(test, test_cfg['model'], detector)
        measured['corpus_encoder_fusion_gmac_per_audio_second'] = (
            sum(test_audit['encoder_component_macs'].values()) / measured['audio_seconds'] / 1e9
        )
        baseline = describe(test, cfg['model'])
    report = dict(
        target_frame_retention=0.25,
        normalization='Within utterance over valid adjacent cosine distances; population z, std<=1e-6 mapped to zero',
        center='Right frame for either tail; frame zero only when no edge passes',
        calibration='Pooled dev edges; five fixed tail splits; max 5-frame window coverage within 0.25 percentage points of target',
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
        mel_stats_sha256=hashlib.sha256(args.global_stats.read_bytes()).hexdigest(),
        runtime=dict(
            system=platform.system(),
            machine=platform.machine(),
            torch=torch.__version__,
            torchaudio=torchaudio.__version__,
        ),
        dev_candidates=candidates,
        dev_selected=best,
        dev_extrema=dev_extrema,
        dev_audit=dev_audit,
        test_selected=measured,
        test_extrema=baseline,
        test_audit=test_audit,
        mac_scope='Encoder and fusion major MACs; excludes feature extraction, normalization, comparisons, activations and decoder.',
    )
    if args.mfa_dir:
        from scripts.diagnostics.mel_selection_alignment import score_alignments

        report['test_mfa'] = score_alignments(
            args.mfa_dir, args.dataset, Path(cfg['tokenizer']['vocab_path']), test, detector
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, indent=2, allow_nan=False) + '\n'
    with NamedTemporaryFile(mode='w', dir=args.out.parent, delete=False) as temp:
        temp.write(serialized)
    Path(temp.name).replace(args.out)
    print(json.dumps(measured), flush=True)


if __name__ == '__main__':
    main()
