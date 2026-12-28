"""Increase the per-GPU Phone69 batch at a verified D128 boundary, then train the three D96 pairs."""
import argparse
from contextlib import ExitStack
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


def target(recipe):
    return Path('configs') / OUT.name / recipe.name.replace('_b8300_', f'_b{LIMIT}_')


def plan():
    """Only change train packing, validation cadence and run paths."""
    jobs = []
    for source in (SOURCE, *PENDING):
        path = target(source)
        cfg = yaml.safe_load(source.read_text())
        old_folder = Path(cfg['paths']['exp_dir'])
        require(old_folder == ddp.PAIRED_OUT / source.stem.replace('server_', 'exp_', 1)
                and cfg['data']['max_token_limit'] == 8300 and not cfg['paths']['from_checkpoint'],
                f'Wrong source for {source}')
        if source == SOURCE:
            folder = old_folder
            link = folder / 'checkpoints/batch-source.ckpt'
            require(not os.path.lexists(link) and not any((folder / s).exists() for s in
                    ('train.resume.json', 'train.resume.log', 'best_checkpoint.txt')), 'Already resumed or finished')
            cfg['paths']['from_checkpoint'] = str(link)
        else:
            folder = OUT / path.stem.replace('server_', 'exp_', 1)
            require(not os.path.lexists(old_folder) and not os.path.lexists(folder), 'D96 job already started')
            cfg['paths']['exp_dir'] = str(folder)
        cfg['data']['max_token_limit'] = LIMIT
        cfg['data']['phone69_batching'].update(per_rank_token_limit=LIMIT // 4,
                                               max_padded_frames=88000, phone_bucket_width=8)
        cfg['trainer']['val_check_interval'] = INTERVAL
        cfg['trainer']['checkpoint']['val_checkpoint_interval'] = INTERVAL
        require(yaml.safe_load(path.read_text()) == cfg, f'Unexpected changes in {path}')
        jobs.append((path, cfg, folder, sha(path)))
    return jobs


def identify(queue, run, launcher, ranks):
    controller = queue['controller_pid']
    require(len(set(ranks)) == len(ranks) == 4 and min(controller, launcher, *ranks) > 1
            and queue['status'] == run['status'] == 'training'
            and queue['pid'] == launcher and run['pid'] == ranks[0] and not queue['completed']
            and queue['active'] == run['config'] == str(SOURCE)
            and queue['queued'] == list(map(str, PENDING))
            and queue['commit'] == run['code_commit'] == SOURCE_COMMIT
            and run['config_sha256'] == sha(SOURCE) and run['world_size'] == 4
            and run['precision'] == '32-true' and run['max_token_limit'] == 8300
            and run['split_phone69_batches'] and not run['resume_checkpoint']
            and queue['gpus'] == list(ddp.GPUS) and run['visible_devices'] == ','.join(queue['devices'])
            and process(controller)[1][-3:] == ['scripts/server/phone69_ddp_queue.py', SOURCE_COMMIT,
                                                '--paired-depths']
            and process(launcher)[1][1:] == ['-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                                            '--nproc-per-node=4', '--max-restarts=0', ddp.TRAIN, str(SOURCE)]
            and all(process(pid)[1][-2:] == [ddp.TRAIN, str(SOURCE)] for pid in ranks),
            'Source configuration, queue, or DDP processes changed')


def check_devices(queue, devices, ranks):
    # Other ranks can also initialize a CUDA context on the first visible card.
    require(devices == queue['devices'] and len(set(devices)) == len(ranks) == 4, 'GPU mapping changed')
    for uuid, pid in zip(devices, ranks):
        active = set(map(int, ddp.gpu_query(uuid, 'compute-apps=pid').split()))
        require(pid in active and active.issubset(ranks), 'Unexpected GPU workload')


def run_queue(jobs, resume, devices, commit, state, pending, completed):
    with ExitStack() as stack:
        state('waiting_for_locks')
        for gpu in ddp.GPUS:
            lock = stack.enter_context((ddp.LOCKS / f'gpu{gpu}.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX)
        for job in jobs:
            recipe, cfg, folder, _ = job
            while any(ddp.gpu_query(uuid, 'compute-apps=pid') for uuid in devices):
                state('waiting_for_gpus')
                time.sleep(20)
            check_checkout(commit)
            require([ddp.gpu_query(g, 'gpu=uuid') for g in ddp.GPUS] == devices, 'Physical GPUs changed')
            origin = resume if recipe == target(SOURCE) else None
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
            require(epochs > 0 and result['global_step'] == start + epochs * STEPS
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


def main(commit, launcher, ranks, epoch):
    os.chdir(ddp.ROOT)
    os.umask(0o077)
    check_checkout(commit)
    jobs = plan()
    folder = jobs[0][2]
    queue = read_json(ddp.PAIRED_OUT / 'queue_state.json')
    run = read_json(folder / 'run.json')
    identify(queue, run, launcher, ranks)
    devices = [ddp.gpu_query(card, 'gpu=uuid') for card in ddp.GPUS]
    check_devices(queue, devices, ranks)
    prior = run['epoch_boundary_metadata']
    verify_boundary(run, folder, prior['resume_completed_epochs'], prior['resume_global_step'],
                    historical=True, previous_limit=8300)
    require(run['epoch'] == epoch and run['global_step'] < epoch * OLD_STEPS, 'Missed the requested epoch')
    OUT.mkdir(exist_ok=False)
    pending = [str(job[0]) for job in jobs]
    completed = []
    records = []
    for path, cfg, dest, digest in jobs:
        continued = bool(cfg['paths']['from_checkpoint'])
        records.append(dict(config=str(path), sha256=digest, exp_dir=str(dest), resume=continued,
                            token_limit=LIMIT, learning_rate=cfg['training']['learning_rate'],
                            log=str(dest / ('train.resume.log' if continued else 'train.log')),
                            best_marker=str(dest / 'best_checkpoint.txt')))
    save(OUT / 'deployment.json', dict(commit=commit, gpus=ddp.GPUS, devices=devices, jobs=records,
         source_commit=SOURCE_COMMIT, source_queue=str(ddp.PAIRED_OUT), completed_before_resize=epoch,
         old_steps_per_epoch=OLD_STEPS, steps_per_epoch=STEPS, validation_interval=INTERVAL))

    def state(status, **extra):
        save(OUT / 'queue_state.json', dict(status=status, updated=now(), controller_pid=os.getpid(),
             commit=commit, gpus=ddp.GPUS, devices=devices, queued=pending, completed=completed,
             source_commit=SOURCE_COMMIT, target_epoch=epoch, **extra))
        print(now(), status, extra, flush=True)

    try:
        resume = retire(folder, queue, launcher, ranks, epoch, commit, state, steps_per_epoch=OLD_STEPS,
                        previous_limit=8300, source_dir=ddp.PAIRED_OUT, target_dir=OUT, verify=identify)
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
    main(**vars(parser.parse_args()))
