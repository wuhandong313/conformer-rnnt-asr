"""Queue fresh D96 L12 Stride4 and Gate7 after the seven pinned 4.10 jobs."""
import argparse
import os
from pathlib import Path
import sys
import time

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.server import phone69_ddp_queue as ddp, phone69_paired_batch as batch
from scripts.server.phone69_batch_handoff import process, require
from scripts.server.phone69_depth_sweep import read_json
from scripts.server.phone69_placement_supplement import now, save, sha
from scripts.server.phone69_wide_singles import check_checkout

# The active controller checks its own HEAD before every launch. Use a separate
# main checkout for code but keep all experiment records and locks together.
SOURCE_COMMIT = 'dbef7eb698d303e3eaffafc9adb1c3752aa54fab'
SOURCE_ROOT = Path('/home/researcher/conformer-rnnt-asr-phone69-92cbf68')
SOURCE = SOURCE_ROOT / batch.B34000_OUT.relative_to(ddp.ROOT)
LOCKS = SOURCE_ROOT / ddp.LOCKS.relative_to(ddp.ROOT)
OUT = SOURCE.parent / 'phone69_ddp4_l12_b34000_20261229'
PREVIOUS = tuple(batch.target(p, larger=True) for p in ddp.PAIRED_RECIPES)
RECIPES = tuple(Path('configs') / OUT.name / p.name.replace('_l10_', '_l12_') for p in PREVIOUS[-2:])


def plan():
    jobs = ddp.plan(OUT, RECIPES, 34000)
    for source, (recipe, cfg, folder, _) in zip(PREVIOUS[-2:], jobs):
        expected = yaml.safe_load(source.read_text())
        expected['paths']['exp_dir'] = str(folder)
        if 'num_layers' in expected['model']:
            expected['model']['num_layers'] = 12
        else:
            expected['model']['num_layers_block2'] = 10
        require(cfg == expected, f'Unexpected changes from the matching L10 recipe: {recipe}')
    return jobs


def check_predecessor(queue, devices):
    completed = queue['completed']
    active = [queue['active']] if 'active' in queue else []
    order = [r['config'] for r in completed] + active + queue['queued']
    status = queue['status']
    require(queue['commit'] == SOURCE_COMMIT and queue['gpus'] == list(ddp.GPUS)
            and queue['devices'] == devices and order == list(map(str, PREVIOUS))
            and all(r['code_commit'] == SOURCE_COMMIT for r in completed)
            and status in ('training', 'validated', 'launching', 'waiting_for_gpus', 'complete')
            and bool(active) == (status in ('training', 'launching')),
            f'Predecessor failed or changed: {status}')
    if status == 'complete':
        last = PREVIOUS[-1]
        require(len(completed) == len(PREVIOUS) and not queue['queued']
                and ddp.finished(last, yaml.safe_load(last.read_text())) == completed[-1],
                'Missing validated Gate7 L10 result')
        return True
    return False


def wait_for_previous(devices, state):
    path = SOURCE / 'queue_state.json'
    while True:
        queue = read_json(path)
        if check_predecessor(queue, devices):
            return
        pid = queue['controller_pid']
        _, args = process(pid)
        if SOURCE_COMMIT not in args or 'scripts/server/phone69_paired_batch.py' not in args:
            # The controller may have written its final state and exited between reads.
            if check_predecessor(read_json(path), devices):
                return
            raise RuntimeError('Predecessor controller exited without completing its queue')
        state('waiting_for_predecessor', source_pid=pid, source_completed=len(queue['completed']),
              source_active=queue.get('active'), source_status=queue['status'])
        time.sleep(60)


def main(commit):
    os.chdir(ddp.ROOT)
    os.umask(0o077)
    check_checkout(commit)
    jobs = plan()
    devices = [ddp.gpu_query(g, 'gpu=uuid') for g in ddp.GPUS]
    prior = read_json(SOURCE / 'deployment.json')
    require(prior['commit'] == SOURCE_COMMIT and prior['devices'] == devices
            and len(set(devices)) == 4 and all(d.startswith('GPU-') for d in devices)
            and [(r['config'], r['sha256']) for r in prior['jobs']] == [(str(p), sha(p)) for p in PREVIOUS]
            and all((LOCKS / f'gpu{g}.lock').is_file() for g in ddp.GPUS),
            'Unexpected source manifest, GPU mapping or lock directory')
    pending = [str(job[0]) for job in jobs]
    completed = []
    records = [dict(config=str(p), sha256=digest, exp_dir=str(folder), resume=False,
                    token_limit=cfg['data']['max_token_limit'], learning_rate=cfg['training']['learning_rate'],
                    log=str(folder / 'train.log'), best_marker=str(folder / 'best_checkpoint.txt'))
               for p, cfg, folder, digest in jobs]
    common = dict(commit=commit, checkout=str(ddp.ROOT), gpus=ddp.GPUS, devices=devices,
                  source_commit=SOURCE_COMMIT, source_queue=str(SOURCE), lock_dir=str(LOCKS))
    OUT.mkdir(exist_ok=False)
    save(OUT / 'deployment.json', dict(common, jobs=records, steps_per_epoch=516, validation_interval=52))

    def state(status, **extra):
        save(OUT / 'queue_state.json', dict(common, status=status, updated=now(), controller_pid=os.getpid(),
             queued=pending, completed=completed, **extra))
        print(now(), status, extra, flush=True)

    try:
        wait_for_previous(devices, state)
        batch.run_queue(jobs, None, devices, commit, state, pending, completed, lock_dir=LOCKS)
    except BaseException as exc:
        failed = records[len(completed)]['config'] if len(completed) < len(jobs) else None
        state('failed', error=repr(exc), failed=failed)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commit')
    main(parser.parse_args().commit)
