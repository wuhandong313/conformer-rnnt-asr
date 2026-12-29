"""Train fresh TadaStride s4 D128 L10 then L12 with the 4.10 four-GPU batch policy."""
import argparse
import os
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.server import phone69_ddp_queue as ddp, phone69_paired_batch as batch
from scripts.server.phone69_batch_handoff import require
from scripts.server.phone69_placement_supplement import now, save, sha
from scripts.server.phone69_wide_singles import check_checkout

ROOT = Path('/home/researcher/conformer-rnnt-asr-phone69-92cbf68')
OUT = ROOT / 'output/phone69_tadastride_ddp4_b34000_20261229'
DEPTHS = (10, 12)
RECIPES = tuple(Path('configs') / OUT.name /
                f'server_phone69_460h_depth_tadastride_d128_l{depth}_b34000_s42_e80_ddp4.yaml'
                for depth in DEPTHS)
STRIDE = Path('configs/phone69_ddp4_l12_b34000_20261229/server_phone69_460h_depth_stride4_d96_l12_b34000_s42_e80_ddp4.yaml')


def plan():
    jobs = ddp.plan(OUT, RECIPES, 34000)
    for depth, (recipe, cfg, folder, _) in zip(DEPTHS, jobs):
        expected = yaml.safe_load(STRIDE.read_text())
        expected['paths']['exp_dir'] = str(folder)
        expected['model'].update(
            time_reduction_input_dim=128, time_reduction_stride=1, num_heads=8, ffn_dim=512,
            num_layers_block2=depth - 2, compression=dict(filter='none', execution_backend='tadastride_dense'),
            paper_control=dict(method='tadastride', stride=4, sigma_square=5.0))
        require(cfg == expected, f'Unexpected difference from the four-GPU Stride4 reference: {recipe}')
    return jobs


def main(commit):
    os.chdir(ddp.ROOT)
    os.umask(0o077)
    check_checkout(commit)
    require(ddp.ROOT == ROOT, 'Use the 4.10 checkout with the shared GPU locks')
    jobs = plan()
    devices = [ddp.gpu_query(g, 'gpu=uuid') for g in ddp.GPUS]
    require(len(set(devices)) == 4 and all(d.startswith('GPU-') for d in devices)
            and all((ddp.LOCKS / f'gpu{g}.lock').is_file() for g in ddp.GPUS),
            'Missing physical devices or GPU locks')
    paths = jobs[0][1]['paths']
    cache = jobs[0][1]['data']['phone69_mel_cache']
    require(all(Path(p).is_dir() for p in (paths['dataset_path'], *cache.values())),
            'Missing LibriSpeech or Phone69 Mel cache')
    common = dict(commit=commit, checkout=str(ROOT), gpus=ddp.GPUS, devices=devices, lock_dir=str(ddp.LOCKS))
    records = [dict(config=str(p), sha256=digest, exp_dir=str(folder), resume=False,
                    token_limit=cfg['data']['max_token_limit'], learning_rate=cfg['training']['learning_rate'],
                    log=str(folder / 'train.log'), best_marker=str(folder / 'best_checkpoint.txt'))
               for p, cfg, folder, digest in jobs]
    inputs = {k: sha(v) for k, v in dict(global_stats=paths['global_stats_path'],
              vocabulary=jobs[0][1]['tokenizer']['vocab_path'], stride_template=STRIDE).items()}
    pending, completed = list(map(str, RECIPES)), []
    OUT.mkdir(exist_ok=False)
    save(OUT / 'deployment.json', dict(common, jobs=records, steps_per_epoch=516, validation_interval=52,
                                      per_rank_token_limit=8500, input_sha256=inputs))

    def state(status, **extra):
        save(OUT / 'queue_state.json', dict(common, status=status, updated=now(), controller_pid=os.getpid(),
             queued=pending, completed=completed, **extra))
        print(now(), status, extra, flush=True)

    try:
        batch.run_queue(jobs, None, devices, commit, state, pending, completed)
    except BaseException as exc:
        failed = records[len(completed)]['config'] if len(completed) < len(jobs) else None
        state('failed', error=repr(exc), failed=failed)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commit')
    main(parser.parse_args().commit)
