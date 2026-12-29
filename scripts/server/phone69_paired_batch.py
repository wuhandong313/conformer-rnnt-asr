"""Increase the per-GPU Phone69 batch at a verified D128 boundary, then train the three D96 pairs."""
import argparse
from contextlib import ExitStack
from functools import partial
import fcntl
import os
from pathlib import Path
import sys
import time

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.server import phone69_ddp_queue as ddp
from scripts.server.phone69_batch_handoff import process, require, verify_boundary
from scripts.server.phone69_ddp_resize import retire
from scripts.server.phone69_depth_sweep import read_json
from scripts.server.phone69_placement_supplement import now, save, sha
from scripts.server.phone69_wide_singles import check_checkout

SOURCE_COMMIT = 'a3f089377558298f8ffae94a5ea64dceef5469f7'
SOURCE, *PENDING = ddp.PAIRED_RECIPES
OUT = ddp.ROOT / 'output/phone69_ddp4_b26000_20261228'
LIMIT, STEPS, INTERVAL = 26000, 640, 65
OLD_STEPS = 1980


B26000_COMMIT = '93e56de3480252faf3fe75736ca99942d78047a2'
B34000_OUT = ddp.ROOT / 'output/phone69_ddp4_b34000_20261228'
# Seven complete epochs at 1,980 updates precede the 640-update epochs.
B26000_OFFSET = 7 * (OLD_STEPS - STEPS)


def target(recipe, larger=False):
    out, limit = (B34000_OUT, 34000) if larger else (OUT, LIMIT)
    return Path('configs') / out.name / recipe.name.replace('_b8300_', f'_b{limit}_')


def plan(larger=False):
    """Only change train packing, validation cadence and run paths."""
    out, limit, interval = (B34000_OUT, 34000, 52) if larger else (OUT, LIMIT, INTERVAL)
    jobs = []
    for source in (SOURCE, *PENDING):
        path = target(source, larger)
        cfg = yaml.safe_load(source.read_text())
        old_folder = Path(cfg['paths']['exp_dir'])
        require(old_folder == ddp.PAIRED_OUT / source.stem.replace('server_', 'exp_', 1)
                and cfg['data']['max_token_limit'] == 8300 and not cfg['paths']['from_checkpoint'],
                f'Wrong source for {source}')
        if source == SOURCE:
            folder = old_folder
            link = folder / 'checkpoints' / ('batch-source-b26000.ckpt' if larger else 'batch-source.ckpt')
            stem = 'train.resume-b34000' if larger else 'train.resume'
            require(not os.path.lexists(link) and not any((folder / s).exists() for s in
                    (stem + '.json', stem + '.log', 'best_checkpoint.txt')), 'Already resumed or finished')
            cfg['paths']['from_checkpoint'] = str(link)
        else:
            folder = out / path.stem.replace('server_', 'exp_', 1)
            require(not os.path.lexists(old_folder) and not os.path.lexists(folder), 'D96 job already started')
            if larger:
                require(not os.path.lexists(yaml.safe_load(target(source).read_text())['paths']['exp_dir']),
                        'D96 already started with the previous budget')
            cfg['paths']['exp_dir'] = str(folder)
        cfg['data']['max_token_limit'] = limit
        cfg['data']['phone69_batching'].update(per_rank_token_limit=limit // 4,
                                               max_padded_frames=88000, phone_bucket_width=8)
        cfg['trainer']['val_check_interval'] = interval
        cfg['trainer']['checkpoint']['val_checkpoint_interval'] = interval
        require(yaml.safe_load(path.read_text()) == cfg, f'Unexpected changes in {path}')
        jobs.append((path, cfg, folder, sha(path)))
    return jobs


def identify(queue, run, launcher, ranks, *, larger=False):
    controller = queue['controller_pid']
    cmd = process(controller)[1]
    if larger:
        source = target(SOURCE)
        pending = [str(target(p)) for p in PENDING]
        commit, limit = B26000_COMMIT, LIMIT
        require(cmd[-11:-9] == ['scripts/server/phone69_paired_batch.py', commit]
                and cmd[-2:] == ['--epoch', '7'] and queue['target_epoch'] == 7
                and run['resume_checkpoint'] and run['resume_completed_epochs'] == 7
                and run['resume_global_step'] == run['restored_adam_step'] == run['restored_scheduler_step'] == 13860
                and run['train_batches_per_epoch'] == STEPS, 'Unexpected previous batch transition')
    else:
        source, pending = SOURCE, list(map(str, PENDING))
        commit, limit = SOURCE_COMMIT, 8300
        require(cmd[-3:] == ['scripts/server/phone69_ddp_queue.py', commit, '--paired-depths']
                and not run['resume_checkpoint'], 'Unexpected original paired queue')
    require(len(set(ranks)) == len(ranks) == 4 and min(controller, launcher, *ranks) > 1
            and queue['status'] == run['status'] == 'training'
            and queue['pid'] == launcher and run['pid'] == ranks[0] and not queue['completed']
            and queue['active'] == run['config'] == str(source) and queue['queued'] == pending
            and queue['commit'] == run['code_commit'] == commit
            and run['config_sha256'] == sha(source) and run['world_size'] == 4
            and run['precision'] == '32-true' and run['max_token_limit'] == limit
            and run['split_phone69_batches'] and queue['gpus'] == list(ddp.GPUS)
            and run['visible_devices'] == ','.join(queue['devices'])
            and process(launcher)[1][1:] == ['-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                                            '--nproc-per-node=4', '--max-restarts=0', ddp.TRAIN, str(source)]
            and all(process(pid)[1][-2:] == [ddp.TRAIN, str(source)] for pid in ranks),
            'Source configuration, queue, or DDP processes changed')


def check_devices(queue, devices, ranks):
    # Other ranks can also initialize a CUDA context on the first visible card.
    require(devices == queue['devices'] and len(set(devices)) == len(ranks) == 4, 'GPU mapping changed')
    for uuid, pid in zip(devices, ranks):
        active = set(map(int, ddp.gpu_query(uuid, 'compute-apps=pid').split()))
        require(pid in active and active.issubset(ranks), 'Unexpected GPU workload')


def run_queue(jobs, resume, devices, commit, state, pending, completed, *, lock_dir=None):
    # A successor checkout must coordinate on the original four physical GPU locks.
    lock_dir = ddp.LOCKS if lock_dir is None else lock_dir
    with ExitStack() as stack:
        state('waiting_for_locks')
        for gpu in ddp.GPUS:
            lock = stack.enter_context((lock_dir / f'gpu{gpu}.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX)
        for job in jobs:
            recipe, cfg, folder, _ = job
            while any(ddp.gpu_query(uuid, 'compute-apps=pid') for uuid in devices):
                state('waiting_for_gpus')
                time.sleep(20)
            check_checkout(commit)
            require([ddp.gpu_query(g, 'gpu=uuid') for g in ddp.GPUS] == devices, 'Physical GPUs changed')
            larger = cfg['data']['max_token_limit'] == 34000
            steps = 516 if larger else STEPS
            origin = resume if recipe == target(SOURCE, larger) else None
            require(bool(origin) == bool(cfg['paths']['from_checkpoint']) and pending[0] == str(recipe),
                    'Resume mode or order changed')
            if origin:
                link = Path(cfg['paths']['from_checkpoint'])
                src = Path(origin['checkpoint'])
                require(link.parent == src.parent == folder / 'checkpoints' and sha(src) == origin['sha256'],
                        'Unverified boundary')
                link.symlink_to(src.name)
            state('launching', active=pending.pop(0))
            result = ddp.launch(*job, devices, commit, state, resume=origin)
            record = read_json(folder / 'run.json')
            meta = origin['metadata'] if origin else {}
            start = meta.get('resume_global_step', 0)
            epochs = result['epoch'] - meta.get('resume_completed_epochs', 0)
            require(epochs > 0 and result['global_step'] == start + epochs * steps
                    and record['last_epoch_throughput']['epoch_utterances'] == 132553
                    and record['phone69_batching'] == cfg['data']['phone69_batching'],
                    'Unexpected number of DDP updates, utterances or batching limits')
            if origin:
                require(record['restored_adam_step'] == record['restored_scheduler_step'] == start
                        and result['best_validation_loss'] <= origin['previous_best_loss'],
                        'Lost optimizer, scheduler or validation winner')
            completed.append(result)
            state('validated', last=str(recipe))
    state('complete')


def main(commit, launcher, ranks, epoch, larger=False):
    os.chdir(ddp.ROOT)
    os.umask(0o077)
    check_checkout(commit)
    if larger:
        out, source_dir, source_commit = B34000_OUT, OUT, B26000_COMMIT
        limit, steps, interval, old_limit, old_steps, offset = 34000, 516, 52, LIMIT, STEPS, B26000_OFFSET
        resume_log = 'train.resume-b34000.log'
    else:
        out, source_dir, source_commit = OUT, ddp.PAIRED_OUT, SOURCE_COMMIT
        limit, steps, interval, old_limit, old_steps, offset = LIMIT, STEPS, INTERVAL, 8300, OLD_STEPS, 0
        resume_log = 'train.resume.log'
    verify = partial(identify, larger=larger)
    jobs = plan(larger)
    folder = jobs[0][2]
    queue = read_json(source_dir / 'queue_state.json')
    run = read_json(folder / 'run.json')
    verify(queue, run, launcher, ranks)
    devices = [ddp.gpu_query(card, 'gpu=uuid') for card in ddp.GPUS]
    check_devices(queue, devices, ranks)
    prior = run['epoch_boundary_metadata']
    verify_boundary(run, folder, prior['resume_completed_epochs'], prior['resume_global_step'],
                    historical=True, previous_limit=old_limit)
    require(run['epoch'] == epoch and run['global_step'] < offset + epoch * old_steps, 'Missed the requested epoch')
    out.mkdir(exist_ok=False)
    pending = [str(job[0]) for job in jobs]
    completed = []
    records = []
    for path, cfg, dest, digest in jobs:
        continued = bool(cfg['paths']['from_checkpoint'])
        records.append(dict(config=str(path), sha256=digest, exp_dir=str(dest), resume=continued,
                            token_limit=limit, learning_rate=cfg['training']['learning_rate'],
                            log=str(dest / (resume_log if continued else 'train.log')),
                            best_marker=str(dest / 'best_checkpoint.txt')))
    save(out / 'deployment.json', dict(commit=commit, gpus=ddp.GPUS, devices=devices, jobs=records,
         source_commit=source_commit, source_queue=str(source_dir), completed_before_resize=epoch,
         old_steps_per_epoch=old_steps, old_step_offset=offset, steps_per_epoch=steps, validation_interval=interval))

    def state(status, **extra):
        save(out / 'queue_state.json', dict(status=status, updated=now(), controller_pid=os.getpid(),
             commit=commit, gpus=ddp.GPUS, devices=devices, queued=pending, completed=completed,
             source_commit=source_commit, target_epoch=epoch, **extra))
        print(now(), status, extra, flush=True)

    try:
        resume = retire(folder, queue, launcher, ranks, epoch, commit, state, steps_per_epoch=old_steps,
                        previous_limit=old_limit, source_dir=source_dir, target_dir=out, verify=verify,
                        step_offset=offset)
        if larger:
            resume = dict(resume, new_log=True)
        run_queue(jobs, resume, devices, commit, state, pending, completed)
    except BaseException as exc:
        state('failed', error=repr(exc), failed=str(jobs[len(completed)][0]) if len(completed) < len(jobs) else None)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commit')
    parser.add_argument('--launcher', type=int, required=True)
    parser.add_argument('--ranks', type=int, nargs=4, required=True)
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--larger', action='store_true', help='Continue from 6,500 to 8,500 phones per GPU.')
    main(**vars(parser.parse_args()))
