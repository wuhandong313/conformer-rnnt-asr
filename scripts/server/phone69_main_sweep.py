#!/usr/bin/env python3
"""Train the Phone69 Gate7/Stride4 width and depth pairs, one worker at a time."""

import argparse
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
from scripts.server import phone69_batch_handoff as handoff
from scripts.server.phone69_placement_supplement import now, save, sha

AUDIT = ROOT / 'output/phone69_460h_main_sweep_20261222'
ARCHIVE = depth.AUDIT / 'queue_state.json'
BEFORE_BATCH = AUDIT.with_name(AUDIT.name + '_before_b8300')
GATE8 = Path('configs/server_phone69_460h_depth_gate7_d128_l08_s42_e80.yaml')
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


def large_plan(original):
    """Increase only training capacity. Keep the same validation batches and order of runs."""
    plan = {}
    for recipe, source in original.items():
        if recipe in REUSED:
            plan[recipe] = source
            continue
        target = recipe.with_name(recipe.name.replace('_s42_', '_b8300_s42_'))
        expected = copy.deepcopy(source)
        if expected['data']['max_token_limit'] != 6500:
            raise ValueError('Expected the original 6500 training budget')
        expected['data'].update(max_token_limit=8300, phone69_batching=dict(validation_token_limit=6500))
        folder = Path(source['paths']['exp_dir'])
        if recipe == GATE8:
            expected['paths']['from_checkpoint'] = str(folder / 'checkpoints/batch-source.ckpt')
        else:
            expected['paths']['exp_dir'] = str(folder.with_name(target.stem.replace('server_', 'exp_', 1)))
        if yaml.safe_load(target.read_text()) != expected:
            raise ValueError(f'Unexpected change in batch switch: {target}')
        plan[target] = expected
    return plan


def check_destinations(plan):
    for recipe, cfg in plan.items():
        if recipe in REUSED:
            continue
        paths = cfg['paths']
        target = paths.get('from_checkpoint') or paths['exp_dir']
        if os.path.lexists(target):
            raise FileExistsError(target)


def pause_main(controller, worker):
    """Use a completed Gate7 L08 boundary and retire just its original controller and worker."""
    original = load_plan()
    plan = large_plan(original)
    check_destinations(plan)
    queue = depth.read_json(AUDIT / 'queue_state.json')
    folder = Path(original[GATE8]['paths']['exp_dir'])
    require = handoff.require
    require(not os.path.lexists(BEFORE_BATCH) and not (folder / 'train.resume.json').exists()
            and queue['completed'] == verified_prefix(original)
            and queue['queued'] == [str(p) for p in original if p not in REUSED and p != GATE8],
            'Unexpected completed pair, pending jobs or existing handoff')

    def verify(run):
        require(controller > 1 and worker > 1 and queue['controller_pid'] == controller
                and queue['pid'] == run['pid'] == worker and queue['status'] == run['status'] == 'training'
                and queue['active'] == run['config'] == str(GATE8) and run['config_sha256'] == sha(GATE8)
                and queue['commit'] == run['code_commit'] and run['max_token_limit'] == 6500
                and run['precision'] == '32-true' and not run['resume_checkpoint'] and not run.get('initial_weights')
                and handoff.process(controller)[1][-1:] == ['scripts/server/phone69_main_sweep.py']
                and handoff.process(worker)[1][-2:] == [serial.TRAIN, str(GATE8)],
                'Unexpected main queue or Gate7 worker')

    start = depth.read_json(folder / 'run.json')
    verify(start)
    meta = start['epoch_boundary_metadata']
    epoch = start['epoch']
    previous = meta['resume_completed_epochs']
    require(0 < previous == epoch - 1 and epoch < start['min_epochs']
            and meta['resume_global_step'] % previous == 0, 'Missing prior whole epoch')
    step = epoch * (meta['resume_global_step'] // previous)
    require(start['global_step'] < step, 'Epoch boundary already reached')
    handoff.retire_at_boundary(controller, worker, epoch, step, BEFORE_BATCH, AUDIT, folder,
                               queue, verify, (folder,), 'paused_gate8.json')


def recovery(plan, completed, commit):
    old = depth.read_json(BEFORE_BATCH / 'queue_state.json')
    paused = depth.read_json(BEFORE_BATCH / 'paused_gate8.json')
    run = paused['run']
    target = next(p for p in plan if p not in REUSED)
    if (old['completed'] != completed or old['active'] != str(GATE8) or old['pid'] != run['pid']
            or old['commit'] != run['code_commit'] or run['config'] != str(GATE8)
            or handoff.process(run['pid'])[0] or handoff.process(old['controller_pid'])[0]):
        raise RuntimeError('Expected the retired Gate7 D128 L08 run')
    resume = dict(config=str(target), source_config=str(GATE8), repo=str(ROOT), commit=commit,
                  source_commit=run['code_commit'], pid=run['pid'], checkpoint=run['epoch_boundary_checkpoint'],
                  metadata=run['epoch_boundary_metadata'], sha256=paused['boundary_sha256'])
    depth.check_resume(target, plan[target], resume)
    return resume


def source_hashes(plan):
    files = [*plan, serial.TRAIN, 'train.py', 'common.py', 'phone69_tokenizer.py', 'word_bpe_tokenizer.py',
             'configs/phone69_vocab.json', 'scripts/server/phone69_epoch_checkpoint.py',
             'scripts/server/phone69_placement_supplement.py', 'scripts/server/phone69_stride_sweep.py',
             *(Path(p).resolve().relative_to(ROOT) for p in (__file__, depth.__file__, serial.__file__, handoff.__file__)),
             *sorted(Path('conformer_rnnt').rglob('*.py'))]
    return {str(path): sha(path) for path in files}


def main(*, batch_after_pause=False):
    os.chdir(ROOT)
    os.umask(0o077)
    plan = load_plan()
    if batch_after_pause:
        plan = large_plan(plan)
    pending = [str(p) for p in plan if p not in REUSED]
    completed = verified_prefix(plan)
    check_destinations(plan)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    resume = recovery(plan, completed, commit) if batch_after_pause else None
    hashes = source_hashes(plan)
    if resume:
        hashes[str(GATE8)] = sha(GATE8)
    AUDIT.mkdir(parents=True, exist_ok=False)
    save(AUDIT / 'deployment.json', dict(commit=commit, source_hashes=hashes, queued=pending,
         archived_queue=str(ARCHIVE), reused_sha256={str(k): v for k, v in REUSED.items()},
         early_stopping=STOPPING, resume_plan=resume))

    def state(status, **fields):
        save(AUDIT / 'queue_state.json', dict(status=status, updated_at=now(), controller_pid=os.getpid(),
             commit=commit, queued=pending, completed=completed, resume_plan=resume, **fields))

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
                if resume and active == resume['config']:
                    completed.append(depth.run_one(recipe, plan[recipe], lock, state, resume=resume))
                else:
                    completed.append(depth.run_one(recipe, plan[recipe], lock, state))
                active = None
                state('between_runs')
        state('complete')
    except Exception as error:
        state('failed', active=active, error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--switch-batch', type=int, nargs=2, metavar=('CONTROLLER', 'WORKER'))
    options.add_argument('--batch-after-pause', action='store_true')
    args = parser.parse_args()
    if args.switch_batch:
        os.chdir(ROOT)
        os.umask(0o077)
        with serial.LOCK.with_name('phone69_460h_batch_switch.lock').open('a') as switch_lock:
            fcntl.flock(switch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            pause_main(*args.switch_batch)
    main(batch_after_pause=bool(args.switch_batch or args.batch_after_pause))
