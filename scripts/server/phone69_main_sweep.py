#!/usr/bin/env python3
"""Train the Phone69 Gate7/Stride4 width and depth pairs, one worker at a time."""

import copy
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.server import phone69_depth_sweep as depth
from scripts.server import phone69_gate7_depth_queue as serial
from scripts.server.phone69_placement_supplement import now, save, sha

AUDIT = ROOT / 'output/phone69_460h_main_sweep_20261222'
ARCHIVE = depth.AUDIT / 'queue_state.json'
STOPPING = dict(monitor='Losses/val_loss', patience_epochs=12, min_delta=0.03)
RECIPES = {
    Path(f'configs/server_phone69_460h_depth_{method}_d{width}_l{layers:02d}_s42_e80.yaml'):
        (method, width, layers)
    for width in (128, 256) for layers in (6, 8, 10, 12) for method in ('gate7', 'stride4')
}
# The archived D128 pair was checked against the full validation histories.
# Replaying patience 12 / delta 0.03 leaves the Gate7 winner and end epoch unchanged.
REUSED = {
    depth.GATE6: '1ad4442a5af5a0faadb4189ade2c50c2500ff90349874bb0793e15d30188e26d',
    depth.STRIDE6: '445e5f7e66b462fa59bb04e8ea2d9ed7752a010c9751bf96e1dc32e7da469c95',
}


def load_plan():
    """Use the verified six-layer models and the Stride4 training protocol."""
    baseline = yaml.safe_load(depth.STRIDE6.read_text())
    gate = yaml.safe_load(depth.GATE6.read_text())['model']
    stage, = gate['compression']['stages']
    if (stage['mixer']['candidate_fraction'] != 0.75 or stage['detector'] != {'type': 'cosine_diff'}
            or gate['segment_attention'] != {'method': 'extrema'} or stage['after_layer'] != 1
            or baseline['training']['early_stopping'] != STOPPING
            or (baseline['training']['min_epochs'], baseline['training']['epochs']) != (40, 80)):
        raise ValueError('Unexpected Gate7 selection or stopping rule')
    plan = {}
    for recipe, (method, width, layers) in RECIPES.items():
        expected = copy.deepcopy(baseline)
        expected['paths']['exp_dir'] = str(Path(baseline['paths']['exp_dir']).with_name(
            recipe.stem.replace('server_', 'exp_', 1)))
        if method == 'gate7':
            model = copy.deepcopy(gate)
            model.update(num_layers=layers, time_reduction_input_dim=width)
            if recipe == depth.GATE6:
                expected['training']['early_stopping'] = dict(STOPPING, patience_epochs=15, min_delta=0.01)
            else:
                model['compression']['execution_backend'] = 'batched'
            expected['model'] = model
        else:
            expected['model'].update(time_reduction_input_dim=width // 4, num_layers_block2=layers - 2)
        if recipe not in REUSED:
            expected['trainer']['precision'] = '32-true'
        cfg = yaml.safe_load(recipe.read_text())
        if cfg != expected or cfg['paths'].get('from_checkpoint') or cfg['paths'].get('initial_weights'):
            raise ValueError(f'Unexpected main experiment recipe: {recipe}')
        plan[recipe] = cfg
    return plan


def verified_prefix(plan):
    """Validate only the two completed runs. Never inherit the old queue's pending work."""
    old = depth.read_json(ARCHIVE)
    if old['status'] != 'paused' or old.get('active') or old.get('controller_pid'):
        raise RuntimeError('Expected the retired depth queue')
    results = []
    for recipe, digest in REUSED.items():
        resume = old['resume_plan'] if recipe == depth.STRIDE6 else None
        record = depth.finished(recipe, plan[recipe], resume)
        if sha(record['best_checkpoint']) != digest:
            raise RuntimeError(f'Validation winner changed: {recipe}')
        results.append(record)
    if results != old['completed']:
        raise RuntimeError('Archived results changed')
    return results


def source_hashes(plan):
    files = [*plan, serial.TRAIN, 'train.py', 'common.py', 'phone69_tokenizer.py', 'word_bpe_tokenizer.py',
             'configs/phone69_vocab.json', 'scripts/server/phone69_epoch_checkpoint.py',
             'scripts/server/phone69_placement_supplement.py', 'scripts/server/phone69_stride_sweep.py',
             *(Path(p).resolve().relative_to(ROOT) for p in (__file__, depth.__file__, serial.__file__)),
             *sorted(Path('conformer_rnnt').rglob('*.py'))]
    return {str(path): sha(path) for path in files}


def main():
    os.chdir(ROOT)
    os.umask(0o077)
    plan = load_plan()
    pending = [str(p) for p in plan if p not in REUSED]
    completed = verified_prefix(plan)
    for recipe in pending:
        folder = plan[Path(recipe)]['paths']['exp_dir']
        if os.path.lexists(folder):
            raise FileExistsError(folder)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    hashes = source_hashes(plan)
    AUDIT.mkdir(parents=True, exist_ok=False)
    save(AUDIT / 'deployment.json', dict(commit=commit, source_hashes=hashes, queued=pending,
         archived_queue=str(ARCHIVE), reused_sha256={str(k): v for k, v in REUSED.items()},
         early_stopping=STOPPING))

    def state(status, **fields):
        save(AUDIT / 'queue_state.json', dict(status=status, updated_at=now(), controller_pid=os.getpid(),
             commit=commit, queued=pending, completed=completed, **fields))

    active = None
    try:
        state('waiting_for_lock')
        with serial.LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            while pending:
                serial.wait_gpu(state)
                for path, digest in hashes.items():
                    if sha(path) != digest:
                        raise RuntimeError(f'Queued source or recipe changed: {path}')
                active = pending.pop(0)
                recipe = Path(active)
                state('starting', active=active)
                completed.append(depth.run_one(recipe, plan[recipe], lock, state))
                active = None
                state('between_runs')
        state('complete')
    except Exception as error:
        state('failed', active=active, error=str(error))
        raise


if __name__ == '__main__':
    main()
