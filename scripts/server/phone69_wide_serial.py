"""Retire the four verified D256 singles at one boundary, then train five jobs in series."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import shutil
import signal
import sys
import time

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.server import phone69_ddp_queue as ddp, phone69_wide_singles as single
from scripts.server.phone69_batch_handoff import process, require, verify_boundary, wait_for
from scripts.server.phone69_ddp_resize import TARGET as WIDE_REFERENCE
from scripts.server.phone69_depth_sweep import read_json
from scripts.server.phone69_placement_supplement import now, save, sha


OUT = ddp.ROOT / 'output/phone69_wide_serial_20261227'
SOURCE_COMMIT = '5cc7d2f4d9c02fd6c9376bbb1ab8a344cd49f760'
SINGLE_STEPS = 2557
DDP_STEPS = 640
# The keys identify old recipes only. Gate7 L10 was never started.
ORDER = (4, None, 7, 6, 5)


def recipe_for(lane):
    original = single.recipe_for(0 if lane is None else lane)
    return original.with_name(original.name.replace('_b6500_s42_e80_single', '_b26000_s42_e80_serial'))


def plan():
    reference = yaml.safe_load(WIDE_REFERENCE.read_text())
    jobs = {}
    for lane in ORDER:
        recipe = recipe_for(lane)
        cfg = yaml.safe_load(recipe.read_text())
        base = yaml.safe_load(single.recipe_for(0 if lane is None else lane).read_text())
        if lane is None:
            folder = OUT / recipe.stem.replace('server_', 'exp_', 1)
            paths = dict(reference['paths'], exp_dir=str(folder), from_checkpoint=None)
            require(not os.path.lexists(folder), 'Gate7 L10 already exists')
        else:
            folder = Path(base['paths']['exp_dir'])
            link = folder / 'checkpoints/ddp4-source.ckpt'
            paths = dict(base['paths'], from_checkpoint=str(link))
            require(folder.parent == single.OUT and not any(os.path.lexists(p) for p in
                    (link, folder / 'train.resume.json', folder / 'train.resume.log')),
                    f'Invalid source directory or previous continuation for {recipe}')
        require(cfg == dict(reference, paths=paths, model=base['model'])
                and cfg['training'] == base['training'] and cfg['trainer']['devices'] == 4
                and cfg['trainer']['accumulate_grad_batches'] == 1 and cfg['trainer']['sync_batchnorm']
                and cfg['data']['max_token_limit'] == 26000
                and cfg['data']['phone69_batching']['per_rank_token_limit'] == 6500,
                f'Unexpected model, schedule or batch configuration: {recipe}')
        jobs[lane] = (recipe, cfg, folder, sha(recipe))
    return jobs


def source_state(gpu):
    return single.OUT / f'gpu{gpu}/state.json'


def identify(gpu, worker, uuid, folder):
    queue = read_json(source_state(gpu))
    run = read_json(folder / 'run.json')
    launch = read_json(folder / 'train.launch.json')
    recipe = str(single.recipe_for(gpu))
    controller = queue['controller_pid']
    require(min(worker, controller) > 1 and queue['status'] == run['status'] == 'training'
            and queue['pid'] == launch['pid'] == run['pid'] == worker
            and queue['commit'] == launch['commit'] == run['code_commit'] == SOURCE_COMMIT
            and queue['gpu'] == gpu and queue['uuid'] == launch['uuid'] == uuid
            and queue['active'] == queue['recipe'] == launch['config'] == run['config'] == recipe
            and run['config_sha256'] == launch['sha256'] == sha(recipe)
            and run['precision'] == '32-true' and not run['resume_checkpoint']
            and run['max_token_limit'] == 6500 and run.get('world_size', 1) == 1
            and process(worker)[1][-2:] == [ddp.TRAIN, recipe], f'Unexpected worker on GPU {gpu}')
    args = process(controller)[1]
    script = 'scripts/server/phone69_wide_singles.py'
    require(script in args and args[args.index(script)+1:] in
            ([SOURCE_COMMIT, '--gpu', str(gpu)], ['--gpu', str(gpu), SOURCE_COMMIT]),
            f'Unexpected controller on GPU {gpu}')
    return queue, run


def verify_source(run, folder, epoch, gpu, *, historical=False):
    step = epoch * SINGLE_STEPS
    last = run['last_epoch_throughput']
    require(last['epoch'] == epoch and last['epoch_utterances'] == 132553, 'Incomplete source epoch')
    if single.JOBS[gpu][0] == 'stride4':
        # The single GPU launcher records v1 Stride4 definitions in the checkpoint only.
        definition = dict(version=1, sequence_mode='offline', tail_alignment='zero_pad_ceil',
                          stride=4, input_projection=64, encoding_dim=256, num_heads=8, ffn_dim=1024,
                          layers=[2, single.JOBS[gpu][1]-2], detector=None, mixer=None,
                          filter='none', window_size=5, weight_predictor_mode='diff5')
        run = dict(run, offline_native_definition=definition)
    return verify_boundary(run, folder, epoch, step, historical=historical)


def common_epoch(runs):
    target = max(max(r['epoch'], r['global_step'] // SINGLE_STEPS + 1) for r in runs)
    require(0 < target < min(r['min_epochs'] for r in runs), 'No common early boundary available')
    return target


def show_status():
    """Read the queue and its five runs without loading models or touching the GPUs."""
    queue = read_json(OUT / 'queue_state.json')
    print(now(), queue['status'], 'controller', queue['controller_pid'], 'boundary', queue['target_epoch'],
          'completed', len(queue['completed']), 'pending', len(queue['queued']))
    if queue.get('error'):
        print(queue['error'])
    for lane in ORDER:
        recipe = recipe_for(lane)
        cfg = yaml.safe_load(recipe.read_text())
        folder = Path(cfg['paths']['exp_dir'])
        name, layers = single.JOBS[lane or 0]
        label = f'{name} L{layers:02d}'
        if not (folder / 'run.json').is_file():
            print(label, 'not started')
            continue
        run = read_json(folder / 'run.json')
        if run['config'] != str(recipe) and (OUT / f'gpu{lane}/exit.json').exists():
            print(label, 'queued from', run['epoch_boundary_metadata']['resume_global_step'])
            continue
        stop = run.get('epoch_stopping') or {}
        print(label, run['status'], 'pid', run['pid'], 'GPUs', run.get('world_size', 1),
              'epoch', run.get('epoch'), 'step', run.get('global_step'),
              'dev', stop.get('last_epoch_best'), 'patience', stop.get('wait_epochs'),
              'latest', run['updated_at'][:19])
        if run['config'] == str(recipe):
            print('  budget', run['max_token_limit'], 'resume/Adam/lr', run.get('resume_global_step'),
                  run.get('restored_adam_step'), run.get('restored_scheduler_step'),
                  'seconds/epoch', run.get('last_epoch_throughput', {}).get('epoch_elapsed_seconds'),
                  'peak MiB', run.get('peak_reserved_mib'))
            if run.get('best_checkpoint'):
                print('  best', run['best_validation_loss'], Path(run['best_checkpoint']).name)


def retire(gpu, worker, uuid, folder, epoch, commit):
    """Only signal a matching worker with a full, immutable and verified boundary."""
    target = epoch * SINGLE_STEPS
    current = folder / 'run.json'
    while True:
        row = read_json(current)
        require(row['status'] == 'training' and row['pid'] == worker and process(worker)[0]
                and row['global_step'] <= target and row['epoch'] <= epoch + 1,
                f'GPU {gpu} missed boundary or exited')
        if row['epoch_boundary_metadata']['resume_completed_epochs'] == epoch:
            break
        time.sleep(0.02 if row['global_step'] >= target - 100 else 1)
    queue, run = identify(gpu, worker, uuid, folder)
    require(run['global_step'] == target, 'Wrong boundary step')
    os.kill(worker, signal.SIGSTOP)
    try:
        wait_for(worker, 'T', 5)
        queue2, run = identify(gpu, worker, uuid, folder)
        require(queue2 == queue and run['global_step'] == target, 'Source advanced before pause')
        proof = verify_source(run, folder, epoch, gpu)
        resume = dict(checkpoint=run['epoch_boundary_checkpoint'], metadata=run['epoch_boundary_metadata'],
                      sha256=proof['boundary_sha256'], commit=commit, source_commit=SOURCE_COMMIT,
                      previous_best=proof['best'], previous_best_loss=proof['best_loss'])
        archive = OUT / f'gpu{gpu}'
        archive.mkdir()
        for path in (folder / 'checkpoints').glob('*.ckpt'):
            if path.name.startswith('last'):
                shutil.copy2(path, archive / path.name)
            else:
                os.link(path, archive / path.name)
        save(archive / 'boundary.json', dict(run=run, queue=queue, proof=proof, resume=resume, utc=now()))
        single.check_checkout(commit)
        require(identify(gpu, worker, uuid, folder) == (queue, run), 'Stopped worker changed')
        os.kill(worker, signal.SIGTERM)
    finally:
        if process(worker)[0] == 'T':
            os.kill(worker, signal.SIGCONT)
    # The original launcher owns one child. It reaps that child and drops its card lock.
    wait_for(worker, None, 90)
    wait_for(queue['controller_pid'], None, 90)
    final = read_json(current)
    require(final['pid'] == worker and final['epoch_boundary_checkpoint'] == resume['checkpoint']
            and final['epoch_boundary_metadata'] == resume['metadata']
            and sha(resume['checkpoint']) == resume['sha256'], 'Retired source checkpoint changed')
    save(archive / 'exit.json', dict(run=final, queue=read_json(source_state(gpu)), utc=now()))
    save(source_state(gpu), dict(queue, status='superseded', controller_pid=None, pid=None, updated=now(),
                                 previous_pid=worker, continued_in=str(OUT), completed_epochs=epoch,
                                 global_step=target, active=None))
    print(now(), 'retired', gpu, worker, epoch, target, flush=True)
    return resume


def run_queue(jobs, resumes, devices, commit, state, pending, completed):
    with ExitStack() as stack:
        state('waiting_for_locks')
        for gpu in ddp.GPUS:
            lock = stack.enter_context((ddp.LOCKS / f'gpu{gpu}.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX)
        for lane, job in jobs.items():
            recipe, cfg, folder, _ = job
            while any(ddp.gpu_query(uuid, 'compute-apps=pid') for uuid in devices):
                state('waiting_for_gpus')
                time.sleep(20)
            single.check_checkout(commit)
            require([ddp.gpu_query(g, 'gpu=uuid') for g in ddp.GPUS] == devices, 'GPU assignment changed')
            resume = resumes.get(lane)
            require((resume is None) == (lane is None), 'Wrong resume mode')
            if resume:
                link = Path(cfg['paths']['from_checkpoint'])
                source = Path(resume['checkpoint'])
                require(link.parent == source.parent == folder / 'checkpoints'
                        and sha(source) == resume['sha256'], 'Unverified DDP source')
                link.symlink_to(source.name)
            active = pending.pop(0)
            require(active == str(recipe), 'Unexpected job order')
            state('launching', active=active)
            result = ddp.launch(*job, devices, commit, state, resume=resume)
            meta = resume['metadata'] if resume else {}
            start = meta.get('resume_global_step', 0)
            epochs = result['epoch'] - meta.get('resume_completed_epochs', 0)
            require(epochs > 0 and result['global_step'] == start + epochs * DDP_STEPS,
                    'Unexpected number of DDP updates')
            if resume:
                run = read_json(folder / 'run.json')
                require(run['restored_adam_step'] == run['restored_scheduler_step'] == start
                        and result['best_validation_loss'] <= resume['previous_best_loss'],
                        'Lost optimizer, scheduler or prior validation winner')
            completed.append(result)
            state('validated', last=active)
    state('complete')


def main(commit, workers):
    os.chdir(ddp.ROOT)
    os.umask(0o077)
    single.check_checkout(commit)
    jobs = plan()
    devices = [ddp.gpu_query(g, 'gpu=uuid') for g in ddp.GPUS]
    require(len(set(workers)) == len(set(devices)) == 4
            and all(d.startswith('GPU-') for d in devices), 'Expected four unique sources')
    lanes = list(zip(ddp.GPUS, workers, devices, strict=True))
    runs = []
    for gpu, worker, uuid in lanes:
        folder = jobs[gpu][2]
        _, run = identify(gpu, worker, uuid, folder)
        require(ddp.gpu_query(uuid, 'compute-apps=pid').split() == [str(worker)],
                f'GPU {gpu} has a different workload')
        runs.append(run)
    # During an epoch the top-k callback can already have replaced the previous
    # epoch's validation winner. Require that file only at the actual handoff.
    for gpu, row in zip(ddp.GPUS, runs):
        verify_source(row, jobs[gpu][2], row['epoch_boundary_metadata']['resume_completed_epochs'], gpu,
                      historical=True)
    epoch = common_epoch([read_json(jobs[g][2] / 'run.json') for g in ddp.GPUS])
    OUT.mkdir(exist_ok=False)
    pending = [str(job[0]) for job in jobs.values()]
    completed = []

    def state(status, **extra):
        save(OUT / 'queue_state.json', dict(status=status, updated=now(), controller_pid=os.getpid(),
             commit=commit, gpus=ddp.GPUS, devices=devices, source_workers=workers, target_epoch=epoch,
             queued=pending, completed=completed, **extra))
        print(now(), status, extra, flush=True)

    try:
        state('waiting_for_boundaries', target_step=epoch * SINGLE_STEPS)
        with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
            futures = {g: pool.submit(retire, g, pid, uuid, jobs[g][2], epoch, commit) for g, pid, uuid in lanes}
            resumes = {g: task.result() for g, task in futures.items()}
        save(OUT / 'verified_boundaries.json', resumes)
        run_queue(jobs, resumes, devices, commit, state, pending, completed)
    except BaseException as exc:
        state('failed', error=repr(exc), failed=str(list(jobs.values())[len(completed)][0])
              if len(completed) < len(jobs) and len(pending) < len(jobs)-len(completed) else None)
        raise


if __name__ == '__main__':
    if sys.argv[1:] == ['--status']:
        os.chdir(ddp.ROOT)
        show_status()
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commit')
    parser.add_argument('--workers', nargs=4, type=int, required=True, help='Pinned single GPU PIDs on GPUs 4-7')
    main(**vars(parser.parse_args()))
