"""Continue the active four-GPU wide Gate7 job at a verified epoch boundary."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.server import phone69_ddp_queue as ddp
from scripts.server.phone69_batch_handoff import process, require, verify_boundary, wait_for
from scripts.server.phone69_depth_sweep import read_json
from scripts.server.phone69_placement_supplement import now, save, sha

SOURCE = ddp.WIDE_GATE
TARGET = SOURCE.with_name(SOURCE.name.replace('b6500', 'b26000'))
OUT = ddp.WIDE_OUT.with_name('phone69_gate7_wide_ddp4_b26000_20261226')


def recipe():
    """Only packing and the number of steps between checks change."""
    cfg = yaml.safe_load(SOURCE.read_text())
    folder = Path(cfg['paths']['exp_dir'])
    cfg['paths']['from_checkpoint'] = str(folder / 'checkpoints/batch-source.ckpt')
    cfg['data']['max_token_limit'] = 26000
    cfg['data']['phone69_batching'].update(per_rank_token_limit=6500, max_padded_frames=88000, phone_bucket_width=8)
    cfg['trainer']['val_check_interval'] = 50
    cfg['trainer']['checkpoint']['val_checkpoint_interval'] = 50
    require(cfg == yaml.safe_load(TARGET.read_text()), 'Unexpected change to the DDP recipe')
    return cfg


def identify(queue, run, launcher, ranks):
    """Require the original, unresumed, single-job queue and every rank."""
    controller = queue['controller_pid']
    require(len(set(ranks)) == len(ranks) == len(ddp.GPUS) and min(launcher, controller, *ranks) > 1
            and queue['pid'] == launcher and run['pid'] == ranks[0]
            and queue['status'] == run['status'] == 'training' and not queue['queued'] and not queue['completed']
            and queue['active'] == run['config'] == str(SOURCE)
            and queue['commit'] == run['code_commit'] and run['config_sha256'] == sha(SOURCE)
            and queue['gpus'] == list(ddp.GPUS) and run['visible_devices'] == ','.join(queue['devices'])
            and run['world_size'] == len(ranks) and run['max_token_limit'] == 6500
            and run['precision'] == '32-true' and not run['resume_checkpoint']
            and process(controller)[1][-3:] == ['scripts/server/phone69_ddp_queue.py', queue['commit'], '--wide-gate']
            and process(launcher)[1][1:] == ['-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                                            '--nproc-per-node=4', '--max-restarts=0', ddp.TRAIN, str(SOURCE)]
            and all(process(pid)[1][-2:] == [ddp.TRAIN, str(SOURCE)] for pid in ranks),
            'Unexpected DDP queue, launcher or workers')


def revision(commit):
    require(ddp.head() == commit and not subprocess.check_output(['git', 'status', '--porcelain', '-uall']),
            'Wrong or dirty deployment revision')


def retire(folder, queue, launcher, ranks, epoch, commit, state, *, steps_per_epoch=2531,
           previous_limit=6500, source_dir=None, target_dir=None, verify=None, step_offset=0):
    """Switch a verified four-GPU launcher only after publishing a complete epoch."""
    verify = verify or identify
    out = target_dir or OUT
    current = folder / 'run.json'
    source_state = (source_dir or ddp.WIDE_OUT) / 'queue_state.json'
    step = step_offset + epoch * steps_per_epoch
    run = read_json(current)
    verify(queue, run, launcher, ranks)
    require(run['epoch'] == epoch < run['min_epochs'] and run['global_step'] < step
            and run['epoch_boundary_metadata']['resume_completed_epochs'] == epoch - 1
            and run['epoch_boundary_metadata']['resume_global_step'] == step - steps_per_epoch,
            'Requested boundary has passed or metadata changed')
    state('waiting_for_boundary', epoch=epoch, step=step, source_launcher=launcher)
    while True:
        run = read_json(current)
        require(run['status'] == 'training' and run['pid'] == ranks[0] and run['global_step'] <= step
                and run['epoch'] <= epoch + 1 and process(launcher)[0] and process(ranks[0])[0],
                'Source stopped or advanced beyond the requested epoch')
        if run['epoch_boundary_metadata']['resume_completed_epochs'] == epoch:
            break
        time.sleep(0.02 if run['global_step'] >= step - 100 else 1)
    verify(queue, run, launcher, ranks)
    os.kill(ranks[0], signal.SIGSTOP)
    try:
        wait_for(ranks[0], 'T', 5)
        run = read_json(current)
        require(read_json(source_state) == queue and run['global_step'] == step
                and run['last_epoch_throughput']['epoch'] == epoch
                and run['last_epoch_throughput']['epoch_utterances'] == 132553, 'Incomplete training epoch')
        revision(commit)
        proof = verify_boundary(run, folder, epoch, step, previous_limit=previous_limit)
        # Preserve both validation winners and mutable last checkpoints before
        # Lightning resumes in the same directory with its original callbacks.
        archive = out / 'before_resize'
        archive.mkdir()
        for path in (folder / 'checkpoints').glob('*.ckpt'):
            if path.name.startswith('last'):
                shutil.copy2(path, archive / path.name)
            else:
                os.link(path, archive / path.name)
        resume = dict(checkpoint=str(Path(run['epoch_boundary_checkpoint']).resolve(strict=True)),
                      sha256=proof['boundary_sha256'],
                      commit=commit, metadata=run['epoch_boundary_metadata'], source_commit=queue['commit'],
                      previous_best=proof['best'], previous_best_loss=proof['best_loss'])
        save(out / 'verified_boundary.json', dict(queue=queue, run=run, proof=proof, resume=resume, utc=now()))
        verify(queue, run, launcher, ranks)
        require(read_json(source_state) == queue and read_json(current) == run, 'Source changed during verification')
        state('retiring_source', step=step, source_launcher=launcher)
        # Only the verified torchrun launcher is signalled. It shuts down its
        # own workers and its controller naturally releases all four locks.
        os.kill(launcher, signal.SIGTERM)
    finally:
        if process(ranks[0])[0] == 'T':
            os.kill(ranks[0], signal.SIGCONT)
    for pid in [launcher, queue['controller_pid'], *ranks]:
        wait_for(pid, None, 90)
    stopped = read_json(current)
    require(stopped['pid'] == ranks[0] and Path(stopped['epoch_boundary_checkpoint']).resolve(strict=True) == Path(resume['checkpoint'])
            and stopped['epoch_boundary_metadata'] == resume['metadata'], 'Source checkpoint changed')
    save(out / 'source_exit.json', dict(run=stopped, queue=read_json(source_state), utc=now()))
    save(source_state, dict(queue, status='superseded', updated=now(), continued_in=str(out), queued=[],
                           active=None, pid=None, controller_pid=None, completed_epochs=epoch, global_step=step))
    return resume


def main(commit, launcher, ranks, epoch):
    os.chdir(ddp.ROOT)
    os.umask(0o077)
    revision(commit)
    cfg = recipe()
    folder = Path(cfg['paths']['exp_dir'])
    link = Path(cfg['paths']['from_checkpoint'])
    require(folder.parent == ddp.WIDE_OUT and not os.path.lexists(link)
            and not any((folder / name).exists() for name in ['train.resume.json', 'train.resume.log']),
            'Unexpected training directory or previous continuation')
    queue = read_json(ddp.WIDE_OUT / 'queue_state.json')
    devices = [ddp.gpu_query(card, 'gpu=uuid') for card in ddp.GPUS]
    require(devices == queue['devices'] and len(set(devices)) == 4, 'GPU assignment changed')
    identify(queue, read_json(folder / 'run.json'), launcher, ranks)
    OUT.mkdir(exist_ok=False)

    def state(status, **extra):
        save(OUT / 'queue_state.json', dict(status=status, updated=now(), controller_pid=os.getpid(),
             commit=commit, gpus=ddp.GPUS, devices=devices, queued=[], **extra))
        print(now(), status, extra, flush=True)

    try:
        resume = retire(folder, queue, launcher, ranks, epoch, commit, state)
        state('waiting_for_locks', resume=resume)
        with ExitStack() as stack:
            for card in ddp.GPUS:
                lock = stack.enter_context((ddp.LOCKS / f'gpu{card}.lock').open('a'))
                fcntl.flock(lock, fcntl.LOCK_EX)
            while any(ddp.gpu_query(device, 'compute-apps=pid') for device in devices):
                state('waiting_for_gpus')
                time.sleep(30)
            revision(commit)
            link.symlink_to(Path(resume['checkpoint']).name)
            result = ddp.launch(TARGET, cfg, folder, sha(TARGET), devices, commit, state, resume=resume)
            require(result['best_validation_loss'] <= resume['previous_best_loss'], 'Lost prior validation winner')
            state('complete', completed=[result])
    except BaseException as exc:
        state('failed', error=repr(exc))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commit')
    parser.add_argument('--launcher', type=int, required=True)
    parser.add_argument('--ranks', type=int, nargs=4, required=True)
    parser.add_argument('--epoch', type=int, required=True)
    main(**vars(parser.parse_args()))
