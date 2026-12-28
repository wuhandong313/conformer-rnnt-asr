#!/usr/bin/env python3
"""Switch the active FP32 queue at a verified, resumable epoch boundary."""

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.server import phone69_depth_sweep as sweep
from scripts.server.phone69_placement_supplement import now, save, sha


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def process(pid):
    directory = Path('/proc') / str(pid)
    try:
        args = (directory / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        state = (directory / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        return state, [os.fsdecode(a) for a in args]
    except (FileNotFoundError, ProcessLookupError):
        return None, []


def wait_for(pid, expected, timeout):
    deadline = time.monotonic() + timeout
    while process(pid)[0] != expected:
        require(time.monotonic() < deadline, f'Unexpected process state for {pid}')
        time.sleep(0.02)


def verify_identity(queue, run, controller, worker, *, c60=False):
    recipe = sweep.UNIFORM6 if c60 else sweep.FROZEN
    control = process(controller)[1]
    expected = (control[-4:-2] == ['scripts/server/phone69_depth_sweep.py', '--adopt-queue']
                and control[-1] == '--uniform-after-stride6' if c60 else
                control[-3:-1] == ['scripts/server/phone69_depth_sweep.py', '--priority-after-pause'])
    require(controller > 1 and worker > 1 and queue['controller_pid'] == controller
            and queue['pid'] == run['pid'] == worker and queue['status'] == run['status'] == 'training'
            and queue['active'] == run['config'] == str(recipe)
            and queue['commit'] == run['code_commit'] and run['config_sha256'] == sha(recipe)
            and run['precision'] == '32-true' and run['max_token_limit'] == 6500
            and not run.get('resume_checkpoint')
            and (not run.get('initial_weights') if c60 else run['initial_weights']['frozen_parameters'] == 394880),
            'Unexpected queue, worker or source configuration')
    require(process(worker)[1][-2:] == [sweep.previous.TRAIN, str(recipe)] and expected,
            'Training or controller command changed')


def verify_boundary(run, folder, epoch, step, *, historical=False, previous_limit=6500):
    """A live run can rotate older validation winners. The handoff itself requires its winner."""
    import torch

    path = Path(run['epoch_boundary_checkpoint'])
    frozen = run['config'] == str(sweep.FROZEN)
    expected = dict(resume_at_epoch_boundary=True, resume_completed_epochs=epoch,
                    resume_global_step=step, previous_max_token_limit=previous_limit)
    require(path.parent == folder / 'checkpoints' and path.name.startswith(
        f'epoch-boundary-epoch={epoch:02d}-step={step}-') and run['epoch_boundary_metadata'] == expected,
        'Missing full FP32 boundary')
    cp = torch.load(path, map_location='cpu', weights_only=False)
    states = cp['optimizer_states'][0]['state']
    best = next(v for v in cp['callbacks'].values() if isinstance(v, dict) and v.get('monitor') == 'Losses/val_loss')
    best_path = Path(best['best_model_path'])
    require(cp['epoch'] == epoch and cp['global_step'] == step and cp['phone69_epoch_boundary'] == expected
            and cp['loops']['fit_loop']['epoch_progress']['current']['completed'] == epoch
            and cp['offline_native_definition'] == run['offline_native_definition']
            and cp['hyper_parameters'].get('freeze_input_and_first_layer', False) is frozen
            and cp['hyper_parameters']['max_token_limit'] == previous_limit
            and states and max(int(s['step']) for s in states.values()) == step
            and cp['lr_schedulers'][0]['last_epoch'] == step and (historical or best_path.is_file())
            and best_path.parent == path.parent, 'Incomplete checkpoint or missing best validation weights')
    return dict(completed_epochs=epoch, global_step=step, boundary_sha256=sha(path),
                optimizer_states=len(states), best=str(best_path), best_loss=float(best['best_model_score']))


def transition(controller, worker, epoch, step, archive, *, c60=False):
    old = sweep.AUDIT
    queue = sweep.read_json(old / 'queue_state.json')
    recipe = sweep.UNIFORM6 if c60 else sweep.FROZEN
    folder = Path(yaml.safe_load(recipe.read_text())['paths']['exp_dir'])
    current = folder / 'run.json'
    start = sweep.read_json(current)
    verify_identity(queue, start, controller, worker, c60=c60)
    require(archive.parent == old.parent and not os.path.lexists(archive)
            and 0 < epoch == start['epoch'] < start['epochs'] and step > start['global_step']
            and start['epoch_boundary_metadata']['resume_completed_epochs'] == epoch - 1
            and (epoch == 1 or step * (epoch - 1) == start['epoch_boundary_metadata']['resume_global_step'] * epoch)
            and queue['queued'] == list(map(str, list(sweep.RECIPES)[2 if c60 else 1:]))
            and queue['resume_plan']['config'] == str(sweep.STRIDE6), 'Unexpected archive, epoch or pending queue')
    stride = yaml.safe_load(sweep.STRIDE6.read_text())
    require(not (folder / 'train.resume.json').exists(), 'Previously resumed run')
    if c60:
        plan = sweep.with_c60(sweep.with_uniform_gate7(sweep.load_plan()))
        require(queue['uniform_after_stride6'] and queue.get('priority_result') and
                queue['completed'] == [sweep.finished(sweep.GATE6, plan[sweep.GATE6]),
                                       sweep.finished(sweep.STRIDE6, stride, queue['resume_plan'])],
                'Completed L06 prefix changed')
        for key in (sweep.C60, *list(sweep.RECIPES)[2:]):
            require(not os.path.lexists(plan[key]['paths']['exp_dir']), 'Destination already exists')
    else:
        sweep.check_resume(sweep.STRIDE6, stride, queue['resume_plan'])
        paths = sweep.continuation_recipe(sweep.FROZEN, sweep.FROZEN_LARGE)['paths']
        require(not os.path.lexists(paths['from_checkpoint']), 'Previously resumed run')

    def verify(run):
        verify_identity(queue, run, controller, worker, c60=c60)

    retire_at_boundary(controller, worker, epoch, step, archive, old, folder, queue, verify,
                       (folder,) if c60 else (folder, Path(stride['paths']['exp_dir'])),
                       'paused_uniform.json' if c60 else 'paused_frozen.json')


def retire_at_boundary(controller, worker, epoch, step, archive, old, folder, queue, verify,
                       backup_folders, pause_file):
    """Retire only the pinned worker and controller after verifying a full epoch checkpoint."""
    current = folder / 'run.json'
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'])
    print(f'{now()} Watching PID {worker} through epoch {epoch}, step {step}', flush=True)
    while True:
        run = sweep.read_json(current)
        require(run['pid'] == worker and run['status'] == 'training' and run['global_step'] <= step
                and run['epoch'] <= epoch + 1, 'Worker changed or requested boundary passed')
        if run['epoch'] == epoch + 1:
            require(run['global_step'] == step, 'Incorrect epoch step')
            break
        if run['global_step'] < step - 100:
            verify(run)
            time.sleep(1)
        else:
            require(process(worker)[0] is not None, 'Worker exited')
            time.sleep(0.01)

    verify(run)
    os.kill(worker, signal.SIGSTOP)
    try:
        wait_for(worker, 'T', 3)
        require(sweep.read_json(current) == run and sweep.read_json(old / 'queue_state.json') == queue
                and subprocess.check_output(['git', 'rev-parse', 'HEAD']) == revision
                and not subprocess.check_output(['git', 'status', '--porcelain', '-uall']),
                'Run, queue or source changed before handoff')
        proof = verify_boundary(run, folder, epoch, step)
        save(old / 'verified_boundary.json', dict(proof, run=run, utc=now()))
        for experiment in backup_folders:
            backup = old / 'pre_batch_best' / experiment.name
            backup.mkdir(parents=True)
            for path in (experiment / 'checkpoints').glob('val-*.ckpt'):
                os.link(path, backup / path.name)
        verify(run)
        os.kill(controller, signal.SIGTERM)
        wait_for(controller, None, 10)
        os.kill(worker, signal.SIGTERM)
    finally:
        if process(worker)[0] is not None:
            os.kill(worker, signal.SIGCONT)
    wait_for(worker, None, 60)
    final = sweep.read_json(current)
    require(final['pid'] == worker and final['status'] == 'interrupted' and final['global_step'] == step
            and final['epoch_boundary_checkpoint'] == run['epoch_boundary_checkpoint'], 'Unexpected retirement state')
    save(old / pause_file, dict(proof, run=final, utc=now()))
    old.rename(archive)
    print(f'{now()} Verified {step} steps. Starting FP32 queue.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('controller', 'worker', 'epoch', 'step'):
        parser.add_argument('--' + key, type=int, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--c60', action='store_true', help='Pause uniform L06 and run extrema L06 at 60%%')
    args = parser.parse_args()
    os.chdir(sweep.ROOT)
    os.umask(0o077)
    # Use the same host-local lock directory as the training queue. The
    # experiment volume can block even nonblocking flock calls on its NFS client.
    with sweep.previous.LOCK.with_name('phone69_460h_batch_switch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        transition(args.controller, args.worker, args.epoch, args.step, args.archive.resolve(), c60=args.c60)
    os.execv(sys.executable, [sys.executable, '-u', 'scripts/server/phone69_depth_sweep.py',
                              '--c60-after-pause' if args.c60 else '--batch-after-pause', str(args.archive)])
