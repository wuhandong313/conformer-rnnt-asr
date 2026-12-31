"""Launch four serial Phone69 ablations on 4.10, each on the four G12 DDP ranks."""

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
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
from scripts.server.phone69_wide_singles import check_checkout

ROOT = Path('/home/researcher/conformer-rnnt-asr-phone69-92cbf68')
OUT = ROOT / 'output/phone69_g12_ablation_ddp4_20261231'
FULL_OUT = ROOT / 'output/phone69_g12_ablation_b34000_20261231'
PILOT_COMMIT = 'e1988a0d9ae8d34a9aa760e8efac8d7d060a68fd'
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


def recipe(variant, phase, *, full_batch=False):
    """Build the exact expected differences from the archived G12 recipe."""
    limit, end, _, expected_sha = PHASES[phase]
    template = reference(limit)
    require(variant in VARIANTS and sha(template) == expected_sha, 'Unexpected variant or G12 reference')
    cfg = yaml.safe_load(template.read_text())
    require(not full_batch or limit == 34000, 'Full-batch ablations start at 8500 per GPU')
    out = FULL_OUT if full_batch else OUT
    folder = out / f'exp_{variant}_d128_l12_s42'
    src = None
    if phase and not full_batch:
        src = folder / 'checkpoints' / f'source-b{PHASES[phase - 1][0]}.ckpt'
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
    return Path('configs') / out.name / f'{variant}_b{limit}.yaml', cfg, folder


def plan(*, full_batch=False):
    jobs = {}
    for variant in VARIANTS:
        jobs[variant] = []
        for phase in range(len(PHASES) - 1 if full_batch else 0, len(PHASES)):
            path, cfg, folder = recipe(variant, phase, full_batch=full_batch)
            require(yaml.safe_load(path.read_text()) == cfg, f'Unexpected G12 differences: {path}')
            jobs[variant].append((path, cfg, folder, sha(path)))
    return jobs


def manifest(jobs):
    records = []
    for variant, group in jobs.items():
        folder = group[0][2]
        phases = []
        for (limit, end, steps, template_sha), (path, cfg, _, digest) in zip(PHASES[-len(group):], group):
            log = f'train.resume-b{limit}.log' if cfg['paths']['from_checkpoint'] else 'train.log'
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
            for phase, job in enumerate(group, start=len(PHASES) - len(group)):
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


def replace_pilot(launcher, ranks, devices, state):
    """Stop only the identified 8300-interval torchrun. All four replacements are fresh."""
    recipe_path, _, folder = recipe(VARIANTS[0], 0)
    source = OUT / 'queue_state.json'
    queue = read_json(source)
    controller = queue['controller_pid']

    def identify():
        record = read_json(folder / 'run.json')
        require(len(set(ranks)) == len(ranks) == 4 and min(controller, launcher, *ranks) > 1
                and read_json(source) == queue and queue['pid'] == launcher and record['pid'] == ranks[0]
                and queue['status'] == record['status'] == 'training'
                and queue['queued'] == list(VARIANTS[1:]) and not queue['completed']
                and queue['active'] == record['config'] == str(recipe_path)
                and queue['commit'] == record['code_commit'] == PILOT_COMMIT
                and record['config_sha256'] == sha(recipe_path) and record['max_token_limit'] == 8300
                and queue['devices'] == devices and record['visible_devices'] == ','.join(devices)
                and queue['gpus'] == list(ddp.GPUS) and record['world_size'] == 4
                and process(controller)[1][-2:] == ['scripts/server/phone69_g12_ablation.py', PILOT_COMMIT]
                and process(launcher)[1][1:] == ['-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                                                '--nproc-per-node=4', '--max-restarts=0', ddp.TRAIN, str(recipe_path)]
                and all(process(pid)[1][-2:] == [ddp.TRAIN, str(recipe_path)] for pid in ranks),
                'Original A queue or process identity changed')
        return record

    record = identify()
    meta = record['epoch_boundary_metadata']
    proof = verify_boundary(record, folder, meta['resume_completed_epochs'], meta['resume_global_step'],
                            previous_limit=8300, historical=True)
    save(FULL_OUT / 'pilot.json', dict(queue=queue, run=record, proof=proof, utc=now()))
    state('retiring_pilot', launcher=launcher)
    identify()
    os.kill(launcher, signal.SIGTERM)
    for pid in (launcher, controller, *ranks):
        wait_for(pid, None, 90)
    stopped = read_json(folder / 'run.json')
    save(FULL_OUT / 'pilot_exit.json', dict(queue=read_json(source), run=stopped, utc=now()))
    save(source, dict(queue, status='superseded', updated=now(), replaced_by=str(FULL_OUT),
                      queued=[], active=None, pid=None, controller_pid=None, restart_from_scratch=True))


def main(commit, *, full_batch=False, replace=None):
    os.chdir(ddp.ROOT)
    os.umask(0o077)
    check_checkout(commit)
    require(ddp.ROOT == ROOT and ddp.GPUS == (4, 5, 6, 7), 'Expected the 4.10 training checkout')
    require(replace is None or full_batch, 'Only the full batch queue can replace the pilot')
    out = FULL_OUT if full_batch else OUT
    jobs = plan(full_batch=full_batch)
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
    out.mkdir(exist_ok=False)
    save(out / 'deployment.json', dict(common, jobs=manifest(jobs), input_sha256=inputs, started=now(),
                                     full_batch_from_start=full_batch))

    def state(status, **extra):
        save(out / 'queue_state.json', dict(common, status=status, updated=now(), controller_pid=os.getpid(),
             queued=pending, completed=completed, **extra))
        print(now(), status, extra, flush=True)

    try:
        if replace:
            replace_pilot(replace[0], replace[1:], devices, state)
        with (out / 'gpu.csv').open('xb') as log:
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
    parser.add_argument('--full-batch', action='store_true', help='Start all four runs at 8500 phones per GPU')
    parser.add_argument('--replace-pilot', type=int, nargs=5, metavar='PID',
                        help='Verified 8300 launcher followed by the four rank PIDs')
    args = parser.parse_args()
    main(args.commit, full_batch=args.full_batch, replace=args.replace_pilot)
