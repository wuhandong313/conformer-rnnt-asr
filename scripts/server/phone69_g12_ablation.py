"""Launch four serial Phone69 ablations on 4.10, each on the four G12 DDP ranks."""

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.server import phone69_ddp_queue as ddp
from scripts.server.phone69_batch_handoff import require, verify_boundary
from scripts.server.phone69_depth_sweep import read_json
from scripts.server.phone69_placement_supplement import now, save, sha
from scripts.server.phone69_wide_singles import check_checkout

ROOT = Path('/home/researcher/conformer-rnnt-asr-phone69-92cbf68')
OUT = ROOT / 'output/phone69_g12_ablation_ddp4_20261231'
CONFIGS = Path('configs') / OUT.name
VARIANTS = ('a_kv_hard', 'b_kv_weight7', 'c_kv_only', 'd_gate7_only')
# Global phone budget, cumulative end epoch, updates per complete epoch, archived G12 recipe.
PHASES = (
    (8300, 7, 1980, '177e15c951e500f1b199d2651ad6d0cf06ab5e92c12f8aadf9c1fb053ee5ff27'),
    (26000, 10, 640, '8afd939a19e2d367ce579b543e0c3ba6c74d7618e4df0540a0b8bfb98b1ea7f3'),
    (34000, 80, 516, 'd7f8a99ce79c17be9bf36a8048b2c52d982872012662a199c67bebdf461845ec'),
)


def reference(limit):
    suffix = '' if limit == 8300 else f'_b{limit}'
    return (Path(f'configs/phone69_ddp4{suffix}_20261228')
            / f'server_phone69_460h_depth_gate7_d128_l12_b{limit}_s42_e80_ddp4.yaml')


def recipe(variant, phase):
    """Build the exact expected differences from the archived G12 recipe."""
    limit, end, _, expected_sha = PHASES[phase]
    template = reference(limit)
    require(variant in VARIANTS and sha(template) == expected_sha, 'Unexpected variant or G12 reference')
    cfg = yaml.safe_load(template.read_text())
    folder = OUT / f'exp_{variant}_d128_l12_s42'
    src = folder / 'checkpoints' / f'source-b{PHASES[phase - 1][0]}.ckpt' if phase else None
    cfg['paths'].update(exp_dir=str(folder), from_checkpoint=str(src) if src else None)
    model = cfg['model']
    stages = model['compression']['stages']
    if variant == 'a_kv_hard':
        stages[0] = dict(after_layer=1, detector=dict(type='cosine_diff'), mixer=dict(type='hard'))
    elif variant == 'b_kv_weight7':
        stages[0]['mixer'] = dict(type='weighted7', hidden_dim=64, weight_head_dim=32)
    elif variant == 'c_kv_only':
        stages.clear()
    else:
        del model['segment_attention']
    # 7 and 10 are handoff boundaries. With patience 12, neither can stop early.
    # The final stage restores the full callback state and applies the 40–80 epoch rule.
    cfg['training'].update(epochs=end, min_epochs=min(40, end), rnnt_loss_chunk='joint',
                           rnnt_group_numel_limit=210000000 if variant == 'c_kv_only' else 350000000,
                           rnnt_group_max_b=2048, checkpoint_encoder_layers=variant == 'c_kv_only')
    cfg['trainer']['ddp_bucket_cap_mb'] = 4
    return CONFIGS / f'{variant}_b{limit}.yaml', cfg, folder


def plan():
    jobs = {}
    for variant in VARIANTS:
        jobs[variant] = []
        for phase in range(len(PHASES)):
            path, cfg, folder = recipe(variant, phase)
            require(yaml.safe_load(path.read_text()) == cfg, f'Unexpected G12 differences: {path}')
            jobs[variant].append((path, cfg, folder, sha(path)))
    return jobs


def manifest(jobs):
    records = []
    for variant, group in jobs.items():
        folder = group[0][2]
        phases = []
        for (limit, end, steps, template_sha), (path, _, _, digest) in zip(PHASES, group):
            log = 'train.log' if limit == 8300 else f'train.resume-b{limit}.log'
            phases.append(dict(config=str(path), sha256=digest, template=str(reference(limit)),
                               template_sha256=template_sha, token_limit=limit, end_epoch=end,
                               steps_per_epoch=steps, log=str(folder / log)))
        records.append(dict(variant=variant, exp_dir=str(folder), phases=phases,
                            run=str(folder / 'run.json'), best_marker=str(folder / 'best_checkpoint.txt')))
    return records


def finish_phase(job, phase, result, origin, commit):
    path, cfg, folder, _ = job
    limit, end, steps, _ = PHASES[phase]
    record = read_json(folder / 'run.json')
    meta = origin['metadata'] if origin else {}
    start = meta.get('resume_global_step', 0)
    epochs = result['epoch'] - meta.get('resume_completed_epochs', 0)
    require(epochs > 0 and result['global_step'] == start + epochs * steps
            and record['last_epoch_throughput']['epoch_utterances'] == 132553
            and record['phone69_batching'] == cfg['data']['phone69_batching']
            and record['early_stopping'] == cfg['training']['early_stopping']
            and record['precision'] == '32-true', f'Unexpected training history: {path}')
    if origin:
        require(record['restored_adam_step'] == record['restored_scheduler_step'] == start
                and result['best_validation_loss'] <= origin['previous_best_loss'],
                'Lost optimizer, scheduler or validation winner')
    save(folder / f'phase_b{limit}.json', record)
    if phase == len(PHASES) - 1:
        return None
    require(result['epoch'] == end, 'Missed G12 batch boundary')
    verified = verify_boundary(record, folder, end, result['global_step'], previous_limit=limit)
    require(verified['best_loss'] == result['best_validation_loss'], 'Checkpoint best score mismatch')
    # Preserve each phase winner even after subsequent top-k rotations.
    os.link(verified['best'], folder / f'best-b{limit}.ckpt')
    return dict(new_log=True, checkpoint=record['epoch_boundary_checkpoint'], commit=commit,
                sha256=verified['boundary_sha256'], metadata=record['epoch_boundary_metadata'],
                previous_best_loss=verified['best_loss'])


def run(jobs, devices, commit, state, pending, completed):
    with ExitStack() as stack:
        state('waiting_for_locks')
        for gpu in ddp.GPUS:
            lock = stack.enter_context((ddp.LOCKS / f'gpu{gpu}.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX)
        for variant, group in jobs.items():
            origin = None
            for phase, job in enumerate(group):
                path, cfg, folder, _ = job
                while any(ddp.gpu_query(uuid, 'compute-apps=pid') for uuid in devices):
                    state('waiting_for_gpus', next_config=str(path))
                    time.sleep(20)
                check_checkout(commit)
                require([ddp.gpu_query(g, 'gpu=uuid') for g in ddp.GPUS] == devices, 'Physical GPUs changed')
                require(bool(origin) == bool(cfg['paths']['from_checkpoint']), 'Inconsistent handoff')
                if origin:
                    link = Path(cfg['paths']['from_checkpoint'])
                    src = Path(origin['checkpoint'])
                    require(link.parent == src.parent == folder / 'checkpoints' and sha(src) == origin['sha256'],
                            'Unverified epoch boundary')
                    link.symlink_to(src.name)
                else:
                    require(pending.pop(0) == variant, 'Changed queue order')
                state('launching', active=str(path))
                result = ddp.launch(*job, devices, commit, state, resume=origin)
                origin = finish_phase(job, phase, result, origin, commit)
                if origin:
                    state('handoff', active=str(path), next_epoch=result['epoch'] + 1)
            completed.append(dict(variant=variant, **result))
            state('validated', last=variant)
    state('complete')


def main(commit):
    os.chdir(ddp.ROOT)
    os.umask(0o077)
    check_checkout(commit)
    require(ddp.ROOT == ROOT and ddp.GPUS == (4, 5, 6, 7), 'Expected the 4.10 training checkout')
    jobs = plan()
    devices = [ddp.gpu_query(g, 'gpu=uuid') for g in ddp.GPUS]
    require(len(set(devices)) == 4 and all(d.startswith('GPU-') for d in devices)
            and all((ddp.LOCKS / f'gpu{g}.lock').is_file() for g in ddp.GPUS),
            'Missing physical devices or GPU locks')
    cfg = jobs[VARIANTS[0]][0][1]
    cache = cfg['data']['phone69_mel_cache']
    require(all(Path(p).is_dir() for p in (cfg['paths']['dataset_path'], *cache.values())),
            'Missing LibriSpeech or Phone69 Mel cache')
    inputs = dict(global_stats=sha(cfg['paths']['global_stats_path']), vocabulary=sha(cfg['tokenizer']['vocab_path']))
    require(inputs == dict(global_stats='022a496264bafdba8ecb65f72d71a579c76f6f8c56e41866a600272fc3b1c457',
                           vocabulary='381f0fa6dd78e828ccf68c0f4b5d3988aabb3976753d4ae62ffea7f0359876e6'),
            'Unexpected Phone69 input files')
    common = dict(commit=commit, checkout=str(ROOT), gpus=ddp.GPUS, devices=devices, lock_dir=str(ddp.LOCKS))
    pending, completed = list(VARIANTS), []
    OUT.mkdir(exist_ok=False)
    save(OUT / 'deployment.json', dict(common, jobs=manifest(jobs), input_sha256=inputs, started=now()))

    def state(status, **extra):
        save(OUT / 'queue_state.json', dict(common, status=status, updated=now(), controller_pid=os.getpid(),
             queued=pending, completed=completed, **extra))
        print(now(), status, extra, flush=True)

    try:
        with (OUT / 'gpu.csv').open('xb') as log:
            monitor = subprocess.Popen([
                'stdbuf', '-oL', 'nvidia-smi', '-i', ','.join(devices),
                '--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw',
                '--format=csv,noheader,nounits', '--loop=5',
            ], stdout=log, stdin=subprocess.DEVNULL)
            try:
                run(jobs, devices, commit, state, pending, completed)
            finally:
                monitor.terminate()
                monitor.wait()
    except BaseException as exc:
        state('failed', error=repr(exc), failed=VARIANTS[len(completed)] if len(completed) < len(VARIANTS) else None)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commit')
    main(parser.parse_args().commit)
