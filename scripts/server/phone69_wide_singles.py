"""Run one fresh D256 experiment on its assigned card with the existing Phone69 locks."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.server import phone69_d64_queue as lanes
from scripts.server.phone69_ddp_queue import gpu_query
from scripts.server.phone69_gate7_depth_queue import LOCK
from scripts.server.phone69_placement_supplement import now, save, sha

OUT = ROOT / 'output/phone69_wide_singles_20261227'
JOBS = {0: ('gate7', 10), 4: ('gate7', 6), 5: ('stride4', 10),
        6: ('stride4', 8), 7: ('stride4', 6)}


def recipe_for(gpu):
    method, layers = JOBS[gpu]
    gate = '_h128' if method == 'gate7' else ''
    return Path(f'configs/server_phone69_460h_depth_{method}_d256_l{layers:02d}'
                f'_ffn1024{gate}_b6500_s42_e80_single.yaml')


def check_checkout(commit):
    if (lanes.git_head() != commit
            or subprocess.check_output(['git', 'branch', '--show-current'], text=True).strip() != 'main'
            or subprocess.check_output(['git', 'status', '--porcelain', '-uall'])):
        raise RuntimeError('Expected a clean main checkout at the pinned commit')


def preflight(gpu, recipe, cfg):
    paths, trainer, data = cfg['paths'], cfg['trainer'], cfg['data']
    folder = OUT / recipe.stem.replace('server_', 'exp_', 1)
    if (recipe != recipe_for(gpu) or Path(paths['exp_dir']) != folder
            or any(paths.get(k) for k in ('from_checkpoint', 'initial_weights', 'history'))
            or os.path.lexists(folder)):
        raise ValueError(f'Expected a fresh experiment on the designated host for GPU {gpu}')
    if (trainer['devices'] != 1 or trainer['strategy'] != 'auto' or trainer.get('split_phone69_batches')
            or trainer.get('sync_batchnorm') or trainer['accumulate_grad_batches'] != 1
            or data['max_token_limit'] != 6500 or 'per_rank_token_limit' in data['phone69_batching']):
        raise ValueError('Expected one local batch of up to 6500 phones per optimizer step')
    if not all(Path(p).is_dir() for p in (paths['dataset_path'], *data['phone69_mel_cache'].values())):
        raise FileNotFoundError('Missing Phone69 data, Mel cache or index')
    if (sha(paths['global_stats_path']) != '022a496264bafdba8ecb65f72d71a579c76f6f8c56e41866a600272fc3b1c457'
            or sha(cfg['tokenizer']['vocab_path']) != '381f0fa6dd78e828ccf68c0f4b5d3988aabb3976753d4ae62ffea7f0359876e6'):
        raise ValueError('Unexpected feature statistics or Phone69 vocabulary')
    uuid = gpu_query(gpu, 'gpu=uuid')
    if not uuid.startswith('GPU-') or ('L20' if gpu else 'A100') not in gpu_query(gpu, 'gpu=name'):
        raise RuntimeError(f'Unexpected GPU at index {gpu}')
    return uuid


def dispatch(gpu, commit):
    check_checkout(commit)
    recipe = recipe_for(gpu)
    cfg = yaml.safe_load(recipe.read_text())
    uuid = preflight(gpu, recipe, cfg)
    audit = OUT / f'gpu{gpu}'
    audit.mkdir(parents=True, exist_ok=False)

    def state(status, **extra):
        save(audit / 'state.json', dict(status=status, updated=now(), controller_pid=os.getpid(),
             commit=commit, gpu=gpu, uuid=uuid, recipe=str(recipe), **extra))
        print(now(), gpu, status, extra, flush=True)

    try:
        lock_path = lanes.TRANSFER / f'gpu{gpu}.lock' if gpu else LOCK
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        state('waiting_for_lock')
        with lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            lanes.wait_card(gpu, uuid, state)
            check_checkout(commit)
            if preflight(gpu, recipe, cfg) != uuid or gpu_query(uuid, 'compute-apps=pid'):
                raise RuntimeError('GPU assignment or availability changed before launch')
            state('starting')
            result = lanes.run_transfer(recipe, cfg, recipe, uuid, lock, state)
            if result['code_commit'] != commit:
                raise RuntimeError('Training revision mismatch')
            state('complete', result=result)
    except BaseException as exc:
        state('failed', error=repr(exc))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commit')
    parser.add_argument('--gpu', type=int, choices=sorted(JOBS), required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    os.umask(0o077)
    dispatch(args.gpu, args.commit)
