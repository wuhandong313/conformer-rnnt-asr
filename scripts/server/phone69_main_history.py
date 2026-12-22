#!/usr/bin/env python3
"""Adopt the running Gate7 job and continue three completed L10 runs last.

The live pending list is queue_state.json's queued array. An operator can
atomically replace it with an ordered subset under the local EDIT_LOCK.
The controller rereads it under the same lock before claiming each job.
"""

import argparse
import copy
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.server import phone69_main_sweep as sweep
from scripts.server.phone69_batch_handoff import process, require, wait_for
from scripts.server.phone69_depth_sweep import finished, read_json, run_one
from scripts.server.phone69_placement_supplement import now, save, sha

AUDIT = sweep.AUDIT
EDIT_LOCK = sweep.serial.LOCK.with_name('phone69_460h_queue_edit.lock')
HISTORY = {'gate7_d128': 65, 'stride4_d128': 50, 'stride4_d256': 50}


def history_plan(original):
    """Replace each matching slot once, preserving the order of the other jobs."""
    plan = original.copy()
    for family, epoch in HISTORY.items():
        fresh = Path(f'configs/server_phone69_460h_depth_{family}_l10_b8300_s42_e80.yaml')
        recipe = fresh.with_name(f'{fresh.stem}_resume_e{epoch}.yaml')
        cfg = yaml.safe_load(recipe.read_text())
        paths = cfg['paths']
        history = paths['history']
        source = Path(history['source_config'])
        prior = yaml.safe_load(source.read_text())
        source_model = prior['model']
        source_model.setdefault('decoder', 'rnnt')
        source_model.setdefault('position_encoding', 'none')
        if family.startswith('gate7'):
            source_model['compression']['execution_backend'] = 'batched'
        expected = copy.deepcopy(plan.pop(fresh))
        folder = Path(expected['paths']['exp_dir']).with_name(recipe.stem.replace('server_', 'exp_', 1))
        expected['paths'].update(exp_dir=str(folder), from_checkpoint=paths['from_checkpoint'], history=history)
        meta = history['metadata']
        require(cfg == expected and source_model == cfg['model'] and prior['tokenizer'] == cfg['tokenizer']
                and prior['seed'] == cfg['seed'] and sha(source) == history['source_sha256']
                and meta['previous_max_token_limit'] == prior['data']['max_token_limit']
                and meta['resume_at_epoch_boundary'] and meta['resume_completed_epochs'] == epoch
                and meta['resume_global_step'] > 0 and math.isfinite(history['best_validation_loss'])
                and Path(paths['from_checkpoint']).parent == Path(prior['paths']['exp_dir']) / 'checkpoints',
                f'Inconsistent historical continuation: {recipe}')
        plan[recipe] = cfg
    return plan


def check_archive(paths):
    boundary = Path(paths['from_checkpoint'])
    folder = boundary.parent.parent
    run = read_json(folder / 'run.json')
    history = paths['history']
    meta = history['metadata']
    require(run['status'] == 'trained' and run['config'] == history['source_config']
            and run['config_sha256'] == history['source_sha256']
            and run['epoch_boundary_checkpoint'] == str(boundary) and run['epoch_boundary_metadata'] == meta
            and run['epoch'] == meta['resume_completed_epochs'] and run['global_step'] == meta['resume_global_step']
            and run['best_checkpoint'] == history['best_checkpoint'] == (folder / 'best_checkpoint.txt').read_text().strip()
            and sha(boundary) == history['sha256'] and sha(history['best_checkpoint']) == history['best_sha256'],
            f'Historical archive changed: {folder}')


def verify_live(old, original, controller, worker):
    active = list(original)[2]
    folder = Path(original[active]['paths']['exp_dir'])
    run = read_json(folder / 'run.json')
    launch = read_json(folder / 'train.resume.json')
    lock = sweep.serial.LOCK
    require(controller > 1 and worker > 1 and controller != worker
            and old == read_json(AUDIT / 'queue_state.json')
            and old['controller_pid'] == controller and old['status'] == run['status'] == 'training'
            and old['pid'] == run['pid'] == launch['pid'] == worker == int((folder / 'train.pid').read_text())
            and old['active'] == run['config'] == str(active) and run['config_sha256'] == sha(active)
            and old['queued'] == list(map(str, list(original)[3:]))
            and old['commit'] == run['code_commit'] == launch['commit']
            and old['resume_plan'] == launch['resume_plan'] and run['resume_checkpoint'] == old['resume_plan']['checkpoint']
            and process(controller)[1][-4:-2] == ['scripts/server/phone69_main_sweep.py', '--switch-batch']
            and process(worker)[1][-2:] == [sweep.serial.TRAIN, str(active)]
            and any(fd.resolve() == lock for fd in Path(f'/proc/{worker}/fd').iterdir())
            and run['epoch'] < run['min_epochs'], 'Running Gate7 worker, lock or queue changed')
    with lock.open('a') as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        raise RuntimeError('Expected a live serial training lock')


class Queue:
    def __init__(self, plan, old, commit):
        self.file = AUDIT / 'queue_state.json'
        self.pending = list(map(str, list(plan)[3:]))
        self.completed = list(old['completed'])
        self.commit = commit
        self.resume = old['resume_plan']

    def update(self, status, *, adopt=False, claim=False, **fields):
        with EDIT_LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not adopt:
                current = read_json(self.file)
                remaining = current['queued']
                require(current['controller_pid'] == os.getpid() and current['commit'] == self.commit
                        and remaining == [p for p in self.pending if p in remaining],
                        'Unexpected queue owner, additions or reordering')
                self.pending = remaining
            if claim:
                if not self.pending:
                    return None
                fields['active'] = self.pending.pop(0)
            save(self.file, dict(status=status, updated_at=now(), controller_pid=os.getpid(),
                                 commit=self.commit, queued=self.pending, completed=self.completed,
                                 edit_lock=str(EDIT_LOCK), resume_plan=self.resume, **fields))
            return fields.get('active')


def dispatch(queue, plan, hashes, active):
    try:
        # The existing worker inherited the lock. No new training starts
        # until that process exits and its final checkpoint is verified.
        with sweep.serial.LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            queue.completed.append(finished(Path(active), plan[Path(active)], queue.resume))
            queue.resume = None
            active = None
            queue.update('between_runs')
            while queue.pending:
                sweep.serial.wait_gpu(queue.update)
                for path, digest in hashes.items():
                    require(sha(path) == digest, f'Changed queued source: {path}')
                active = queue.update('starting', claim=True)
                if not active:
                    break
                recipe = Path(active)
                cfg = plan[recipe]
                if cfg['paths'].get('history'):
                    check_archive(cfg['paths'])
                queue.completed.append(run_one(recipe, cfg, lock, queue.update))
                active = None
                queue.update('between_runs')
            queue.update('complete')
    except Exception as error:
        queue.update('failed', active=active, error=str(error))
        raise


def adopt(controller, worker):
    original = sweep.large_plan(sweep.load_plan())
    plan = history_plan(original)
    old = read_json(AUDIT / 'queue_state.json')
    require(old['completed'] == sweep.verified_prefix(original), 'Completed L06 pair changed')
    for recipe in list(plan)[3:]:
        paths = plan[recipe]['paths']
        require(not os.path.lexists(paths['exp_dir']), f'Existing destination for {recipe}')
        if paths.get('history'):
            check_archive(paths)
    hashes = sweep.source_hashes(plan)
    sources = [Path(__file__).resolve().relative_to(ROOT), sweep.GATE8]
    sources.extend(cfg['paths']['history']['source_config'] for cfg in plan.values() if 'history' in cfg['paths'])
    hashes.update({str(p): sha(p) for p in sources})
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    require(not subprocess.check_output(['git', 'status', '--porcelain', '-uall']), 'Uncommitted server files')
    queue = Queue(plan, old, commit)
    previous = read_json(AUDIT / 'deployment.json')
    require(previous['commit'] == old['commit'] and previous['queued'] == [old['active'], *old['queued']],
            'Unexpected previous deployment')
    verify_live(old, original, controller, worker)
    archive = AUDIT / 'before_history'
    archive.mkdir()
    save(archive / 'deployment.json', previous)
    save(archive / 'queue_state.json', old)
    deployment = dict(previous, commit=commit, source_hashes=hashes, queued=queue.pending,
                      adopted_worker=worker, adopted_commit=old['commit'], edit_lock=str(EDIT_LOCK),
                      history={str(p): cfg['paths'] for p, cfg in plan.items() if 'history' in cfg['paths']})
    verify_live(old, original, controller, worker)
    # Signal only the verified waiting supervisor, never the worker or its group.
    os.kill(controller, signal.SIGTERM)
    wait_for(controller, None, 10)
    save(AUDIT / 'deployment.json', deployment)
    queue.update('training', adopt=True, active=old['active'], pid=worker)
    print(f'{now()} Adopted PID {worker}, {len(queue.pending)} pending jobs', flush=True)
    return queue, plan, hashes, old['active']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adopt', type=int, nargs=2, required=True, metavar=('CONTROLLER', 'WORKER'))
    args = parser.parse_args()
    os.chdir(ROOT)
    os.umask(0o077)
    with sweep.serial.LOCK.with_name('phone69_460h_batch_switch.lock').open('a') as switch_lock:
        fcntl.flock(switch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        adopted = adopt(*args.adopt)
    dispatch(*adopted)
