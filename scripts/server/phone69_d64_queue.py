#!/usr/bin/env python3
"""Append one D64 lane behind the existing Phone69 controller, without replacing it."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.server import phone69_main_history as history
from scripts.server import phone69_depth_sweep as depth
from scripts.server import phone69_gate7_depth_queue as serial
from scripts.server.phone69_placement_supplement import now, save, sha

AUDIT = ROOT / 'output/phone69_460h_d64_20261224'
TRANSFER = ROOT / 'output/phone69_transfer_20261222'
# GPU 0 belongs to A100 only. On 4.10 start with the idle card, then round-robin.
GPUS = (0, 0, 5, 4, 6, 7, 5, 4)
RECIPES = tuple(
    Path(f'configs/server_phone69_460h_depth_{method}_d64_l{layers:02d}_b8300_s42_e80.yaml')
    for layers in (6, 8, 10, 12) for method in ('gate7', 'stride4')
)
PREVIOUS = {4: 4, 5: 2, 6: 6, 7: 8}


def plan_for(gpu, paths_from):
    """Read the two dataset paths and two cache paths only. Never import a retry's batch."""
    if (gpu == 0) != (paths_from is None):
        raise ValueError('Only 4.10 takes a path snapshot')
    machine = yaml.safe_load(paths_from.read_text()) if paths_from else None
    plan = {}
    for recipe, assigned in zip(RECIPES, GPUS):
        if assigned != gpu:
            continue
        cfg = yaml.safe_load(recipe.read_text())
        paths = cfg['paths']
        if machine:
            for key in ('dataset_path', 'global_stats_path'):
                paths[key] = machine['paths'][key]
            paths['exp_dir'] = str(AUDIT / Path(paths['exp_dir']).name)
            for key in ('root', 'manifest_dir'):
                cfg['data']['phone69_mel_cache'][key] = machine['data']['phone69_mel_cache'][key]
        if (Path(paths['exp_dir']).parent != (AUDIT if gpu else ROOT)
                or paths.get('from_checkpoint') or paths.get('initial_weights') or paths.get('history')
                or cfg['data']['max_token_limit'] != 8300):
            raise ValueError(f'Unexpected destination, initialization or batch for {recipe}')
        if os.path.lexists(paths['exp_dir']):
            raise FileExistsError(paths['exp_dir'])
        plan[recipe] = cfg
    return plan


def predecessor(gpu):
    if gpu:
        file = TRANSFER / f'gpu{gpu}.state.json'
        q = depth.read_json(file)
        if int(q['gpu']) != gpu or not q['uuid'].startswith('GPU-'):
            raise RuntimeError(f'Wrong GPU in {file}')
        return file, TRANSFER / f'gpu{gpu}.lock', q
    file = history.AUDIT / 'queue_state.json'
    with history.EDIT_LOCK.open('a') as edit:
        fcntl.flock(edit, fcntl.LOCK_EX)
        q = depth.read_json(file)
        if q.get('edit_lock') != str(history.EDIT_LOCK):
            raise RuntimeError('Unrecognized main queue')
        prior = [q.get('active'), *q['queued'], *(r['config'] for r in q['completed'])]
        if set(prior).intersection(map(str, RECIPES)):
            raise RuntimeError('D64 already in main queue')
        return file, serial.LOCK, q


def check_complete(gpu, before, after):
    if after['status'] != 'complete' or after.get('active') or after['queued'] or after.get('failed'):
        raise RuntimeError('Previous queue did not finish successfully')
    if gpu:
        if before['uuid'] != after['uuid'] or PREVIOUS[gpu] not in after['completed']:
            raise RuntimeError('Previous GPU assignment or completion changed')
    else:
        expected = [entry['config'] for entry in before['completed']]
        if before.get('active'):
            expected.append(before['active'])
        expected.extend(before['queued'])
        if expected != [entry['config'] for entry in after['completed']]:
            raise RuntimeError('Previous main queue changed')


def git_head():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()


def wait_card(gpu, uuid, state):
    if not gpu:
        serial.wait_gpu(state)
        return
    while True:
        actual = subprocess.check_output(
            ['nvidia-smi', '-i', str(gpu), '--query-gpu=uuid', '--format=csv,noheader'],
            text=True, timeout=20).strip()
        if uuid != actual:
            raise RuntimeError(f'GPU {gpu} UUID changed')
        pids = subprocess.check_output(
            ['nvidia-smi', '-i', uuid, '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
            text=True, timeout=20).split()
        if not pids:
            return
        state('waiting_for_gpu', gpu_pids=pids)
        time.sleep(15)


def run_transfer(recipe, cfg, snapshot, uuid, lock, state):
    """The existing A100 runner pins CUDA_VISIBLE_DEVICES=0. Use the physical UUID here."""
    folder = Path(cfg['paths']['exp_dir'])
    folder.mkdir(exist_ok=False)
    env = dict(os.environ, RESUME_LAST='0', CUDA_VISIBLE_DEVICES=uuid,
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
    command = [sys.executable, '-u', serial.TRAIN, str(snapshot)]
    launch = dict(config=str(recipe), sha256=sha(recipe), effective=str(snapshot),
                  effective_sha256=sha(snapshot), commit=git_head(), uuid=uuid, command=command,
                  allocator=env['PYTORCH_CUDA_ALLOC_CONF'], start_utc=now(), resume=False,
                  mel_cache=cfg['data']['phone69_mel_cache'], token_budget=cfg['data']['max_token_limit'])
    with (folder / 'train.log').open('xb') as log:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
    (folder / 'train.pid').write_text(f'{child.pid}\n')
    save(folder / 'train.launch.json', dict(launch, pid=child.pid))
    state('training', active=str(recipe), pid=child.pid, effective=str(snapshot))
    returncode = child.wait()
    if returncode:
        run = folder / 'run.json'
        error = depth.read_json(run).get('error') if run.exists() else None
        raise RuntimeError(f'Exit {returncode}: {error}, see {folder}/train.log')
    record = depth.finished(snapshot, cfg)
    return dict(record, config=str(recipe), effective=str(snapshot))


def dispatch(gpu, paths_from=None):
    plan = plan_for(gpu, paths_from)
    file, lock_path, before = predecessor(gpu)
    uuid = before.get('uuid')
    lane = AUDIT / f'gpu{gpu}'
    # A second invocation cannot claim, reset or duplicate a previously registered lane.
    lane.mkdir(parents=True, exist_ok=False)
    pending = list(map(str, plan))
    completed = []
    commit = git_head()
    save(lane / 'predecessor.json', before)
    snapshots = {}
    for recipe, cfg in plan.items():
        if gpu:
            snapshot = lane / recipe.name
            snapshot.write_text(yaml.safe_dump(cfg, sort_keys=False))
            snapshots[recipe] = snapshot
        else:
            snapshots[recipe] = recipe
    hashes = history.sweep.source_hashes(plan)
    hashes.update({str(p): sha(p) for p in (*snapshots.values(), Path(__file__), Path(history.__file__))})
    save(lane / 'deployment.json', dict(commit=commit, gpu=gpu, uuid=uuid, source_hashes=hashes,
         paths_from=str(paths_from) if paths_from else None, predecessor=str(file), lock=str(lock_path),
         jobs=[dict(config=str(p), effective=str(snapshots[p]), exp_dir=c['paths']['exp_dir'],
                    mel_cache=c['data']['phone69_mel_cache']) for p, c in plan.items()]))

    def state(status, **fields):
        data = dict(status=status, updated_at=now(), controller_pid=os.getpid(), commit=commit,
                    gpu=gpu, uuid=uuid, predecessor=str(file), queued=pending, completed=completed, **fields)
        save(lane / 'queue_state.json', data)
        print(data['updated_at'], status, fields, flush=True)

    active = None
    try:
        state('waiting_for_predecessor')
        # The original controller holds this lock for its entire queue, including retries.
        with lock_path.open('r+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            check_complete(gpu, before, predecessor(gpu)[2])
            while pending:
                wait_card(gpu, uuid, state)
                for path, digest in hashes.items():
                    if sha(path) != digest:
                        raise RuntimeError(f'Queued source or recipe changed: {path}')
                active = pending.pop(0)
                recipe = Path(active)
                state('starting', active=active)
                if gpu:
                    result = run_transfer(recipe, plan[recipe], snapshots[recipe], uuid, lock, state)
                else:
                    result = depth.run_one(recipe, plan[recipe], lock, state)
                completed.append(result)
                active = None
                state('between_runs')
            state('complete')
    except Exception as error:
        state('failed', active=active, error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, choices=sorted(set(GPUS)), required=True)
    parser.add_argument('--paths-from', type=Path, help='4.10 path snapshot from the original transfer')
    args = parser.parse_args()
    os.chdir(ROOT)
    os.umask(0o077)
    dispatch(args.gpu, args.paths_from)
