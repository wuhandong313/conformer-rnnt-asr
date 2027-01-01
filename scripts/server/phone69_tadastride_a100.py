"""Retrain TadaStride D128 L10 then L12 from scratch on the single A100."""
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
from scripts.server.phone69_gate7_depth_queue import LOCK
from scripts.server.phone69_placement_supplement import now, save, sha
from scripts.server.phone69_wide_singles import check_checkout

OUT = ROOT / 'output/phone69_tadastride_a100_20270101'
RECIPES = tuple(Path('configs') / OUT.name / f'tadastride_d128_l{depth}_b6500_s42_e80.yaml'
                for depth in (10, 12))


def preflight():
    """Validate the training inputs before reserving a new run directory."""
    jobs = []
    for depth, recipe in zip((10, 12), RECIPES):
        cfg = yaml.safe_load(recipe.read_text())
        folder = OUT / f'l{depth}'
        if Path(cfg['paths']['exp_dir']) != folder or os.path.lexists(folder):
            raise ValueError(f'Expected a fresh experiment in {folder}')
        if any(cfg['paths'].get(k) for k in ('from_checkpoint', 'initial_weights', 'history')):
            raise ValueError(f'Unexpected initialization in {recipe}')
        paths, cache = cfg['paths'], cfg['data']['phone69_mel_cache']
        manifest = Path(paths['dataset_path']) / cache['manifest_dir']
        if not manifest.is_dir() or not Path(cache['root']).is_dir():
            raise FileNotFoundError('Missing Phone69 manifest or Mel cache')
        if (sha(paths['global_stats_path']) != '022a496264bafdba8ecb65f72d71a579c76f6f8c56e41866a600272fc3b1c457'
                or sha(cfg['tokenizer']['vocab_path']) != '381f0fa6dd78e828ccf68c0f4b5d3988aabb3976753d4ae62ffea7f0359876e6'):
            raise ValueError('Unexpected feature statistics or vocabulary')
        jobs.append((recipe, cfg, sha(recipe)))
    uuid = gpu_query(0, 'gpu=uuid')
    if not uuid.startswith('GPU-') or 'A100' not in gpu_query(0, 'gpu=name'):
        raise RuntimeError('Expected A100 at GPU 0')
    return jobs, uuid


def dispatch(commit):
    check_checkout(commit)
    jobs, uuid = preflight()
    pending = list(map(str, RECIPES))
    completed = []
    OUT.mkdir(parents=True, exist_ok=False)
    common = dict(commit=commit, gpu=0, uuid=uuid, controller_pid=os.getpid())
    save(OUT / 'deployment.json', dict(common, lock=str(LOCK), resume=False, jobs=[
        dict(config=str(p), sha256=h, exp_dir=c['paths']['exp_dir'], token_limit=c['data']['max_token_limit'])
        for p, c, h in jobs]))

    def state(status, **fields):
        save(OUT / 'queue_state.json', dict(common, status=status, updated=now(), queued=pending,
                                             completed=completed, **fields))
        print(now(), status, fields, flush=True)

    active = None
    try:
        state('waiting_for_lock')
        with LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for recipe, cfg, digest in jobs:
                lanes.wait_card(0, uuid, state)
                check_checkout(commit)
                if sha(recipe) != digest or gpu_query(0, 'gpu=uuid') != uuid or gpu_query(uuid, 'compute-apps=pid'):
                    raise RuntimeError('Recipe or GPU assignment changed before launch')
                active = pending.pop(0)
                state('starting', active=active)
                result = lanes.run_transfer(recipe, cfg, recipe, uuid, lock, state)
                if result['code_commit'] != commit:
                    raise RuntimeError('Training revision mismatch')
                completed.append(result)
                active = None
                state('between_runs')
        state('complete')
    except BaseException as exc:
        state('failed', active=active, error=repr(exc))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commit')
    os.chdir(ROOT)
    os.umask(0o077)
    dispatch(parser.parse_args().commit)
