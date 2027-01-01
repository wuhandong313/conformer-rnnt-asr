"""Wait on the shared 4.10 locks, then train one D128 TadaStride per L20."""

import argparse
import fcntl
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.server import phone69_d64_queue as lanes
from scripts.server.phone69_ddp_queue import gpu_query
from scripts.server.phone69_g12_ablation import ROOT as SHARED
from scripts.server.phone69_placement_supplement import now, save, sha
from scripts.server.phone69_tadastride_a100 import RECIPES
from scripts.server.phone69_wide_singles import check_checkout

# The ablation controller holds these locks across C and D. Use its checkout
# for lock files only. Give each depth its own output and immutable snapshot.
LOCKS = SHARED / 'output/phone69_transfer_20261222'
OUT = SHARED / 'output/phone69_tadastride_singles_20270101'
SITE = Path('artifacts/runs/phone69_transfer_20261222/configs/stride4_d128_l12.yaml.log')
JOBS = {10: (4, RECIPES[0]), 12: (5, RECIPES[1])}


def plan(depth):
    gpu, recipe = JOBS[depth]
    cfg = yaml.safe_load(recipe.read_text())
    site = yaml.safe_load(SITE.read_text())
    paths, data, trainer = cfg['paths'], cfg['data'], cfg['trainer']
    for key in ('dataset_path', 'global_stats_path'):
        paths[key] = site['paths'][key]
    paths['exp_dir'] = str(OUT / f'l{depth}')
    data['phone69_mel_cache'] = site['data']['phone69_mel_cache']
    if (any(paths.get(k) for k in ('from_checkpoint', 'initial_weights', 'history'))
            or trainer['devices'] != 1 or trainer['strategy'] != 'auto'
            or trainer.get('split_phone69_batches') or trainer['accumulate_grad_batches'] != 1
            or data['max_token_limit'] != 6500 or cfg['seed'] != 42):
        raise ValueError('Expected a fresh, single-GPU, 6500-phone TadaStride run')
    return gpu, recipe, cfg


def preflight(gpu, cfg):
    paths = cfg['paths']
    if os.path.lexists(paths['exp_dir']):
        raise FileExistsError(paths['exp_dir'])
    if not all(Path(p).is_dir() for p in (paths['dataset_path'], *cfg['data']['phone69_mel_cache'].values())):
        raise FileNotFoundError('Missing 4.10 corpus, cache or manifest')
    if (sha(paths['global_stats_path']) != '022a496264bafdba8ecb65f72d71a579c76f6f8c56e41866a600272fc3b1c457'
            or sha(cfg['tokenizer']['vocab_path']) != '381f0fa6dd78e828ccf68c0f4b5d3988aabb3976753d4ae62ffea7f0359876e6'):
        raise ValueError('Unexpected feature statistics or vocabulary')
    uuid = gpu_query(gpu, 'gpu=uuid')
    if not uuid.startswith('GPU-') or 'L20' not in gpu_query(gpu, 'gpu=name'):
        raise RuntimeError(f'Unexpected GPU at index {gpu}')
    return uuid


def dispatch(depth, commit):
    check_checkout(commit)
    gpu, recipe, cfg = plan(depth)
    uuid = preflight(gpu, cfg)
    lock_path = LOCKS / f'gpu{gpu}.lock'
    audit = OUT / f'gpu{gpu}'
    with lock_path.open('r+') as lock:
        audit.mkdir(parents=True, exist_ok=False)
        snapshot = audit / recipe.name
        snapshot.write_text(yaml.safe_dump(cfg, sort_keys=False))
        common = dict(commit=commit, checkout=str(ROOT), controller_pid=os.getpid(), lock=str(lock_path),
                      gpu=gpu, uuid=uuid, depth=depth, config=str(recipe), sha256=sha(recipe),
                      exp_dir=cfg['paths']['exp_dir'], effective=str(snapshot), effective_sha256=sha(snapshot))
        save(audit / 'deployment.json', dict(common, submitted=now(), resume=False, token_limit=6500))

        def state(status, **fields):
            save(audit / 'state.json', {**common, 'status': status, 'updated': now(), **fields})
            print(now(), gpu, status, fields, flush=True)

        try:
            state('waiting_for_lock')
            fcntl.flock(lock, fcntl.LOCK_EX)
            lanes.wait_card(gpu, uuid, state)
            check_checkout(commit)
            if (not os.path.samestat(os.fstat(lock.fileno()), lock_path.stat())
                    or sha(recipe) != common['sha256'] or sha(snapshot) != common['effective_sha256']
                    or preflight(gpu, cfg) != uuid or gpu_query(uuid, 'compute-apps=pid')):
                raise RuntimeError('Lock, training inputs, or GPU assignment changed')
            state('starting')
            result = lanes.run_transfer(recipe, cfg, snapshot, uuid, lock, state)
            if result['code_commit'] != commit:
                raise RuntimeError('Training revision mismatch')
            state('complete', result=result)
        except BaseException as exc:
            state('failed', error=repr(exc))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commit')
    parser.add_argument('--depth', type=int, choices=sorted(JOBS), required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    os.umask(0o077)
    dispatch(args.depth, args.commit)
