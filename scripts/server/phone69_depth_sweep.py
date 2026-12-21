#!/usr/bin/env python3
"""Run paired D128 Gate7 and stride-4 depths after the nine-layer job."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.server import phone69_gate7_depth_queue as previous
from scripts.server.phone69_placement_supplement import now, save, sha

AUDIT = ROOT / 'output/phone69_460h_depth_sweep_20261220'
STRIDE = Path('configs/server_phone69_460h_offline_native_stride4_none_s42_e50.yaml')
DEPTHS = (6, 8, 10, 12, 14)
FAMILIES = ('gate7_d128', 'stride4_d128')
RECIPES = {
    Path(f'configs/server_phone69_460h_depth_{family}_l{depth:02d}_s42_e80.yaml'): (family, depth)
    for depth in DEPTHS for family in FAMILIES
}


def read_json(path):
    return json.loads(path.read_text())


def load_plan():
    """Keep the first Gate7 run intact and check the remaining nine against its protocol."""
    gate = yaml.safe_load(previous.FRESH.read_text())
    stride = yaml.safe_load(STRIDE.read_text())['model']
    plan = {}
    for recipe, (family, depth) in RECIPES.items():
        cfg = yaml.safe_load(recipe.read_text())
        folder = Path(gate['paths']['exp_dir']).with_name(recipe.stem.replace('server_', 'exp_', 1))
        if family == 'gate7_d128':
            model = dict(gate['model'], num_layers=depth)
        else:
            model = dict(stride, num_layers_block2=depth - 2, decoder='rnnt', position_encoding='none')
        if (model['time_reduction_input_dim'] * model['time_reduction_stride'] != 128
                or cfg['paths'] != dict(gate['paths'], exp_dir=str(folder), from_checkpoint=None)
                or cfg['paths'].get('initial_weights') or cfg['model'] != model or model['position_encoding'] != 'none'):
            raise ValueError(f'Unexpected architecture, initialization or destination: {recipe}')
        shared = {k: v for k, v in cfg.items() if k not in ('paths', 'model')}
        if not plan:
            # Gate7 L06 was already training when the queue's stopping rule changed.
            # Build the comparison copy without mutating the running recipe.
            stopping = cfg['training']['early_stopping']
            if (stopping['patience_epochs'], stopping['min_delta']) != (15, 0.01):
                raise ValueError(f'Unexpected early stopping for the initial run: {recipe}')
            queued_stop = dict(stopping, patience_epochs=12, min_delta=0.03)
            reference = dict(shared, training=dict(cfg['training'], early_stopping=queued_stop))
        elif shared != reference:
            raise ValueError(f'Inconsistent training protocol: {recipe}')
        plan[recipe] = cfg
    return plan


def finished(recipe, cfg):
    """Check both the best validation marker and the last complete training boundary."""
    folder = Path(cfg['paths']['exp_dir'])
    run = read_json(folder / 'run.json')
    epoch, step = run['epoch'], run['global_step']
    training = cfg['training']
    meta = run.get('epoch_boundary_metadata', {})
    best = Path(run.get('best_checkpoint') or '')
    last = Path(run.get('epoch_boundary_checkpoint') or '')
    if not (run['status'] == 'trained' and run['config'] == str(recipe)
            and run['config_sha256'] == sha(recipe) and not run['resume_checkpoint']
            and not run.get('initial_weights') and math.isfinite(run['best_validation_loss'])
            and training['min_epochs'] <= epoch <= training['epochs']
            and (epoch == training['epochs'] or run['epoch_stopping']['stopped_epoch'] == epoch)
            and meta.get('resume_at_epoch_boundary') and meta.get('resume_completed_epochs') == epoch
            and meta.get('resume_global_step') == step
            and meta.get('previous_max_token_limit') == run['max_token_limit'] == cfg['data']['max_token_limit']
            and last.parent == best.parent == folder / 'checkpoints' and best.is_file() and last.is_file()
            and last.name.startswith(f'epoch-boundary-epoch={epoch:02d}-step={step}-')
            and (folder / 'best_checkpoint.txt').read_text().strip() == str(best)):
        raise RuntimeError(f'Incomplete training or checkpoint mismatch: {recipe}')
    return {k: run[k] for k in ('config', 'epoch', 'global_step', 'best_checkpoint', 'best_validation_loss',
                                 'stopped_early', 'epoch_boundary_checkpoint', 'code_commit')}


def wait_for_nine(state):
    recipe = previous.FRESH
    cfg = yaml.safe_load(recipe.read_text())
    folder = Path(cfg['paths']['exp_dir'])
    path = previous.AUDIT / 'queue_state.json'
    while True:
        queue = read_json(path)
        if queue['status'] == 'complete':
            result = finished(recipe, cfg)
            final = queue['completed'][-1]
            if queue['queued'] or any(final[k] != result[k] for k in ('config', 'epoch', 'global_step', 'best_checkpoint')):
                raise RuntimeError('Nine-layer queue and run disagree')
            return result
        run = read_json(folder / 'run.json')
        proc = Path('/proc') / str(queue['controller_pid']) / 'cmdline'
        try:
            alive = any(Path(os.fsdecode(arg)).name == Path(previous.__file__).name
                        for arg in proc.read_bytes().split(b'\0') if arg)
        except (FileNotFoundError, ProcessLookupError):
            alive = False
        if not (alive and queue['status'] == 'training' and queue['active'] == str(recipe)
                and queue['pid'] == run['pid'] and run['config_sha256'] == sha(recipe)
                and run['status'] in ('training', 'trained')):
            if read_json(path)['status'] == 'complete':
                continue
            raise RuntimeError('Nine-layer predecessor stopped or changed')
        state('waiting_for_l9', source_pid=run['pid'], epoch=run['epoch'], global_step=run['global_step'])
        time.sleep(30)


def run_one(recipe, cfg, lock, state):
    folder = Path(cfg['paths']['exp_dir'])
    folder.mkdir(exist_ok=False)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    cmd = [sys.executable, '-u', previous.TRAIN, str(recipe)]
    env = dict(os.environ, RESUME_LAST='0', CUDA_VISIBLE_DEVICES='0', PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
    (folder / 'train.commit').write_text(commit + '\n')
    (folder / 'train.config.sha256').write_text(f'{sha(recipe)}  {recipe}\n')
    with (folder / 'train.log').open('xb') as log:
        child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 pass_fds=(lock.fileno(),))
    (folder / 'train.pid').write_text(f'{child.pid}\n')
    save(folder / 'train.launch.json', dict(config=str(recipe), command=cmd, commit=commit,
         pid=child.pid, start_utc=now(), sha256=sha(recipe), resume=False, epochs=cfg['training']['epochs'],
         token_budget=cfg['data']['max_token_limit'], mel_cache=cfg['data']['phone69_mel_cache']))
    state('training', active=str(recipe), pid=child.pid)
    if child.wait() != 0:
        raise RuntimeError(f'Training exited with {child.returncode}, see {folder}/train.log')
    return finished(recipe, cfg)


def check_first_run(recipe, cfg, pid):
    """Identify the existing first worker before waiting on its inherited serial lock."""
    folder = Path(cfg['paths']['exp_dir'])
    run = read_json(folder / 'run.json')
    if not (pid > 0 and run['pid'] == pid == int((folder / 'train.pid').read_text())
            and run['status'] in ('training', 'trained') and run['config'] == str(recipe)
            and run['config_sha256'] == sha(recipe) and not run['resume_checkpoint']
            and not run.get('initial_weights')):
        raise RuntimeError('First training run does not match the requested handoff')


def main(*, adopt_first_pid=None):
    os.chdir(ROOT)
    os.umask(0o077)
    AUDIT.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    pending, completed = list(map(str, RECIPES)), []

    def state(status, **kwargs):
        save(AUDIT / 'queue_state.json', dict(status=status, updated_at=now(), controller_pid=os.getpid(),
             commit=commit, queued=pending, completed=completed, **kwargs))

    active = None
    try:
        plan = load_plan()
        first = next(iter(plan))
        for recipe, cfg in plan.items():
            if recipe == first and adopt_first_pid is not None:
                check_first_run(recipe, cfg, adopt_first_pid)
                continue
            if os.path.lexists(cfg['paths']['exp_dir']):
                raise FileExistsError(cfg['paths']['exp_dir'])
        files = [*plan, previous.FRESH, STRIDE, previous.TRAIN, 'train.py', 'common.py', 'phone69_tokenizer.py',
                 'word_bpe_tokenizer.py', 'configs/phone69_vocab.json', 'scripts/server/phone69_epoch_checkpoint.py',
                 'scripts/server/phone69_placement_supplement.py', 'scripts/server/phone69_stride_sweep.py',
                 Path(previous.__file__).relative_to(ROOT), Path(__file__).resolve().relative_to(ROOT)]
        files.extend(sorted(Path('conformer_rnnt').rglob('*.py')))
        hashes = {str(p): sha(p) for p in files}
        save(AUDIT / 'deployment.json', dict(commit=commit, source_hashes=hashes, queued=pending,
                                             adopt_first_pid=adopt_first_pid))
        save(AUDIT / 'predecessor.json', wait_for_nine(state))
        if adopt_first_pid is None:
            state('waiting_for_lock')
        else:
            active = pending.pop(0)
            state('training', active=active, pid=adopt_first_pid, adopted=True)
        with previous.LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if adopt_first_pid is not None:
                # The original worker keeps this lock until exit, even after its
                # controller retires. Require its normal completion before dispatch.
                cfg = plan.pop(first)
                check_first_run(first, cfg, adopt_first_pid)
                completed.append(finished(first, cfg))
                active = None
                state('between_runs')
            for recipe, cfg in plan.items():
                previous.wait_gpu(state)
                for path, digest in hashes.items():
                    if sha(path) != digest:
                        raise RuntimeError(f'Queued source or configuration changed: {path}')
                active = pending.pop(0)
                state('starting', active=active)
                completed.append(run_one(recipe, cfg, lock, state))
                active = None
                state('between_runs')
        state('complete')
    except Exception as error:
        state('failed', active=active, error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adopt-first-pid', type=int, help='Wait for the existing first Gate7 worker instead of starting it again')
    main(**vars(parser.parse_args()))
