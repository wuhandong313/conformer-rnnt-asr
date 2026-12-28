"""One four-GPU Phone69 group on 4.10. No automatic retries."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.server.phone69_depth_sweep import finished, read_json
from scripts.server.phone69_placement_supplement import now, save, sha

GPUS = (4, 5, 6, 7)
OUT = ROOT / 'output/phone69_ddp4_20261226'
LOCKS = ROOT / 'output/phone69_transfer_20261222'
RECIPES = tuple(Path(f'configs/server_phone69_460h_depth_{name}_b8300_s42_e80_ddp4.yaml')
                for name in ('stride4_d128_l14', 'gate7_d128_l12'))
PAIRED_OUT = ROOT / 'output/phone69_ddp4_20261228'
PAIRED_RECIPES = tuple(
    Path('configs') / PAIRED_OUT.name / f'server_phone69_460h_depth_{name}_b8300_s42_e80_ddp4.yaml'
    for name in ['gate7_d128_l12'] + [f'{method}_d96_l{depth:02d}'
                                      for depth in (6, 8, 10) for method in ('stride4', 'gate7')]
)
WIDE_OUT = ROOT / 'output/phone69_gate7_wide_ddp4_20261226'
WIDE_GATE = Path('configs/server_phone69_460h_depth_gate7_d256_l08_ffn1024_h128_b6500_s42_e80_ddp4.yaml')
TRAIN = 'scripts/server/train_phone69_460h_one.py'


def head():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()


def gpu_query(card, query):
    return subprocess.check_output(
        ['nvidia-smi', '-i', str(card), '--query-' + query, '--format=csv,noheader,nounits'],
        text=True, timeout=20).strip()


def plan(out, recipes, token_budget):
    jobs = []
    for recipe in recipes:
        cfg = yaml.safe_load(recipe.read_text())
        folder = Path(cfg['paths']['exp_dir'])
        if (folder != out / recipe.stem.replace('server_', 'exp_', 1) or os.path.lexists(folder)
                or any(cfg['paths'].get(k) for k in ('from_checkpoint', 'initial_weights', 'history'))):
            raise ValueError(f'Expected a fresh, isolated run for {recipe}')
        tr = cfg['trainer']
        if not (tr['devices'] == len(GPUS) and tr['strategy'] == 'ddp' and tr['split_phone69_batches']
                and tr['precision'] == '32-true' and tr['sync_batchnorm']
                and cfg['data']['max_token_limit'] == token_budget):
            raise ValueError(f'Distributed configuration mismatch: {recipe}')
        jobs.append((recipe, cfg, folder, sha(recipe)))
    return jobs


def launch(recipe, cfg, folder, digest, devices, commit, state, *, resume=None):
    if head() != commit or sha(recipe) != digest:
        raise RuntimeError('Training revision or configuration changed while queued')
    resume_stem = 'train.resume'
    if resume:
        if resume.get('new_log'):
            resume_stem += f"-b{int(cfg['data']['max_token_limit'])}"
        checkpoint = Path(cfg['paths']['from_checkpoint']).resolve(strict=True)
        if (str(checkpoint) != resume['checkpoint'] or sha(checkpoint) != resume['sha256']
                or resume['commit'] != commit or not resume['metadata']['resume_at_epoch_boundary']
                or (folder / (resume_stem + '.json')).exists()):
            raise RuntimeError('Unexpected DDP resume checkpoint or previous continuation')
    else:
        folder.mkdir(exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(devices), RESUME_LAST='0',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               PYTHONUNBUFFERED='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
               f'--nproc-per-node={len(devices)}', '--max-restarts=0', TRAIN, str(recipe)]
    with (folder / (resume_stem + '.log' if resume else 'train.log')).open('xb') as log:
        worker = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT)
    save(folder / (resume_stem + '.json' if resume else 'train.launch.json'),
         dict(command=command, pid=worker.pid, start_utc=now(),
         config=str(recipe), sha256=digest, commit=commit, devices=devices, resume=bool(resume), resume_plan=resume,
         token_budget=cfg['data']['max_token_limit'], mel_cache=cfg['data']['phone69_mel_cache']))
    state('training', active=str(recipe), pid=worker.pid)
    code = worker.wait()
    if code:
        raise RuntimeError(f'torchrun exited {code}, see {log.name}')
    result = finished(recipe, cfg, resume)
    run = read_json(folder / 'run.json')
    if (result['code_commit'] != commit or run['world_size'] != len(GPUS)
            or run['visible_devices'] != ','.join(devices) or not run['split_phone69_batches']):
        raise RuntimeError(f'Unexpected training provenance in {folder}')
    return result


def main(expected_commit, *, wide_gate=False, paired_depths=False):
    os.chdir(ROOT)
    if head() != expected_commit or subprocess.check_output(['git', 'status', '--porcelain']):
        raise RuntimeError('Expected a clean checkout at the requested revision')
    if paired_depths:
        if wide_gate:
            raise ValueError('Select only one queue')
        out, recipes, budget = PAIRED_OUT, PAIRED_RECIPES, 8300
    else:
        out, recipes, budget = (WIDE_OUT, (WIDE_GATE,), 6500) if wide_gate else (OUT, RECIPES, 8300)
    jobs = plan(out, recipes, budget)
    devices = [gpu_query(g, 'gpu=uuid') for g in GPUS]
    if len(set(devices)) != len(GPUS) or not all(d.startswith('GPU-') for d in devices):
        raise RuntimeError('GPU assignment mismatch')
    pending = [str(j[0]) for j in jobs]
    completed = []
    out.mkdir(exist_ok=False)
    if paired_depths:
        save(out / 'deployment.json', dict(commit=expected_commit, gpus=GPUS, devices=devices,
             jobs=[dict(config=str(recipe), sha256=digest, exp_dir=str(folder),
                        learning_rate=cfg['training']['learning_rate'], token_limit=budget,
                        log=str(folder / 'train.log'), best_marker=str(folder / 'best_checkpoint.txt'))
                   for recipe, cfg, folder, digest in jobs]))

    def state(status, **extra):
        save(out / 'queue_state.json', dict(status=status, updated=now(), controller_pid=os.getpid(),
             commit=expected_commit, gpus=GPUS, devices=devices, queued=pending, completed=completed, **extra))
        print(now(), status, extra, flush=True)

    try:
        state('waiting_for_locks')
        with ExitStack() as stack:
            for card in GPUS:
                lock = stack.enter_context((LOCKS / f'gpu{card}.lock').open('a'))
                fcntl.flock(lock, fcntl.LOCK_EX)
            for job in jobs:
                while any(gpu_query(device, 'compute-apps=pid') for device in devices):
                    state('waiting_for_gpus')
                    time.sleep(30)
                if paired_depths and [gpu_query(g, 'gpu=uuid') for g in GPUS] != devices:
                    raise RuntimeError('Physical GPU mapping changed')
                active = pending.pop(0)
                state('launching', active=active)
                result = launch(*job, devices, expected_commit, state)
                if paired_depths and result['global_step'] != 1980 * result['epoch']:
                    raise RuntimeError(f'Expected 1980 global updates per epoch for {active}')
                completed.append(result)
                state('validated', last=active)
            state('complete')
    except BaseException as exc:
        state('failed', failed=str(jobs[len(completed)][0]) if len(completed) < len(jobs) else None,
              error=repr(exc))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commit')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--wide-gate', action='store_true',
                       help='Run only the D256 L8 Gate7 experiment with FFN 1024 and a 128-wide gate.')
    group.add_argument('--paired-depths', action='store_true',
                       help='Retrain Gate7 D128 L12, then run Stride4/Gate7 pairs at D96 L6, L8 and L10.')
    args = parser.parse_args()
    main(args.commit, wide_gate=args.wide_gate, paired_depths=args.paired_depths)
