#!/usr/bin/env python3
"""Evaluate one completed full-batch G12 ablation with the G12 beam-20 CPU protocol."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(HERE))

from scripts.server.phone69_depth_sweep import finished, read_json
from scripts.server.phone69_g12_ablation import FULL_OUT, VARIANTS, recipe
from eval_phone69_placement_checkpoint import THREAD_ENV, evaluation_layout, now, sha, verified, write_json
from run_phone69_placement_cpu_batch import freeze_sources
from verify_phone69_placement_eval import verify_model

REFERENCE = FULL_OUT.parent / 'phone69_ddp4_b34000_eval_20261229/gate7_d128_l12'
PARAMETERS = dict(zip(VARIANTS, (4984902, 5045005, 4984902, 5046062)))


def cpu_config(training, folder):
    """Keep the trained model intact while removing the distributed input pipeline."""
    config = copy.deepcopy(training)
    config['paths'].update(exp_dir=str(folder), from_checkpoint=None)
    config['tokenizer']['vocab_path'] = str(ROOT / config['tokenizer']['vocab_path'])
    config['data'].pop('phone69_mel_cache', None)
    config['data'].pop('phone69_batching', None)
    config['data']['num_workers'] = 0
    config['trainer'] = dict(accelerator='cpu', devices=1, strategy='auto', precision='32-true')
    return config


def selection(record, checkpoint):
    match = re.fullmatch(r'val-none-epoch=(\d+)-step=(\d+)(?:-v\d+)?\.ckpt',
                         Path(record['best_checkpoint']).name)
    if (not match or tuple(map(int, match.groups())) != (checkpoint['epoch'], checkpoint['global_step'])
            or checkpoint['epoch'] + 1 > record['epoch'] or checkpoint['global_step'] > record['global_step']):
        raise ValueError('Validation checkpoint does not match the selected training step')
    return dict(criterion='minimum dev-clean loss', epoch=checkpoint['epoch'] + 1,
                step=checkpoint['global_step'], validation_loss=record['best_validation_loss'],
                total_steps=record['global_step'], training_state='trained')


def prepare(variant, folder):
    """Reuse only the reference inventory and runtime from the completed G12 evaluation."""
    path, training, run_dir = recipe(variant, 2, full_batch=True)
    if yaml.safe_load(path.read_text()) != training:
        raise ValueError(f'Ablation recipe changed: {path}')
    record = finished(path, training)
    queue = read_json(FULL_OUT / 'queue_state.json')
    if not any(item['variant'] == variant and all(item[k] == v for k, v in record.items())
               for item in queue['completed']):
        raise ValueError(f'Missing completed training record for {variant}')
    commit = record['code_commit']
    if commit != queue['commit'] or run_dir != Path(record['best_checkpoint']).parent.parent:
        raise ValueError('Training provenance mismatch')
    prior = REFERENCE / 'manifest.json'
    previous = read_json(REFERENCE / 'full/result.json')
    verified(prior, previous['manifest_sha256'])
    if not previous['verified_full_corpus'] or previous['reference_phones'] != 189023:
        raise ValueError('Incomplete G12 reference')
    baseline = read_json(prior)
    manifest = {k: baseline[k] for k in ('protocol', 'runtime', 'audio', 'chapter_labels', 'reference_csv',
                                        'reference_csv_sha256', 'global_stats_sha256', 'vocab_sha256')}
    config = cpu_config(training, folder)
    verified(config['paths']['global_stats_path'], manifest['global_stats_sha256'])
    verified(config['tokenizer']['vocab_path'], manifest['vocab_sha256'])
    layout = dict(stride=1) if variant == 'c_kv_only' else dict(positions=[1])
    evaluation_layout(layout, config['model'])

    folder.mkdir(parents=True, exist_ok=False)
    original = folder / 'training_config.yaml'
    original.write_bytes(subprocess.check_output(['git', 'show', f'{commit}:{path}']))
    verified(original, sha(path))
    config_file = folder / 'config.yaml'
    config_file.write_text(yaml.safe_dump(config, sort_keys=False))
    source, fingerprints = freeze_sources({'run': record}, folder)
    tokenizer = 'word_bpe_tokenizer.py'
    (source / tokenizer).write_bytes(subprocess.check_output(['git', 'show', f'{commit}:{tokenizer}']))
    fingerprints[tokenizer] = sha(source / tokenizer)

    import torch
    best = Path(record['best_checkpoint'])
    checkpoint = torch.load(best, map_location='cpu', weights_only=False)
    entry = dict(name=variant, **layout, depth=12, expected_parameters=PARAMETERS[variant],
                 training_commit=commit, training_config=str(original), training_config_sha256=sha(original),
                 config=str(config_file), config_sha256=sha(config_file), checkpoint=str(best),
                 checkpoint_sha256=sha(best), offline_native_definition=checkpoint['offline_native_definition'],
                 selection=selection(record, checkpoint))
    del checkpoint
    helpers = ('theoretical_phone69_macs.py', 'measure_phone69_460h_compute.py', 'run_phone69_460h_cpu_batch.py')
    manifest.update(schema=1, source=str(source), model=entry, code_sha256=fingerprints,
                    evaluator_sha256=sha(HERE / 'eval_phone69_placement_checkpoint.py'),
                    helper_sha256={k: sha(HERE / k) for k in helpers}, prior_protocol_manifest_sha256=sha(prior),
                    launcher_sha256=sha(__file__), evaluation_commit=subprocess.check_output(
                        ['git', 'rev-parse', 'HEAD'], text=True).strip())
    write_json(folder / 'manifest.json', manifest)
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=VARIANTS)
    parser.add_argument('--out', type=Path, required=True, help='New evaluation root, separate from training')
    args = parser.parse_args()
    os.umask(0o077)
    out = args.out.resolve()
    os.chdir(ROOT)
    os.environ.update({key: '4' for key in THREAD_ENV}, CUDA_VISIBLE_DEVICES='', OMP_MAX_ACTIVE_LEVELS='1',
                      PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    folder = out / args.variant
    entry = prepare(args.variant, folder)
    print(now(), 'CPU', args.variant, entry['selection'], entry['checkpoint_sha256'], flush=True)
    attempt = folder / 'attempt_01'
    subprocess.run([sys.executable, '-u', str(HERE / 'eval_phone69_placement_checkpoint.py'),
                    '--manifest', str(folder / 'manifest.json'), '--out', str(attempt)], check=True)
    result = read_json(attempt / 'result.json')
    if (not result['verified_full_corpus'] or result['model'] != entry
            or result['checkpoint_epoch'] + 1 != entry['selection']['epoch']
            or result['checkpoint_global_step'] != entry['selection']['step']):
        raise ValueError('Evaluation and selected model disagree')
    summary = verify_model(out, args.variant)
    summary.update(verified_at_utc=now(), selection=entry['selection'], protocol=result['protocol'],
                   training_commit=entry['training_commit'], training_config_sha256=entry['training_config_sha256'],
                   verifier_sha256=sha(HERE / 'verify_phone69_placement_eval.py'))
    write_json(folder / 'verification.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
