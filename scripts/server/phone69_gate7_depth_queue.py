#!/usr/bin/env python3
"""Finish the 50-epoch L1 run, extend to 80, then train the nine-layer control."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.server.phone69_placement_supplement import live_jobs, now, save, sha

SOURCE = Path('configs/server_phone69_460h_l1_gate7_dual_head_extrema_attention_cached_resume_e02_s42_e50.yaml')
CONTINUE = Path('configs/server_phone69_460h_l1_gate7_dual_head_extrema_attention_cached_l10_resume_e50_s42_e80.yaml')
FRESH = Path('configs/server_phone69_460h_l1_gate7_dual_head_extrema_attention_cached_l9_s42_e80.yaml')
AUDIT = ROOT / 'output/phone69_460h_l1_gate7_dual_head_80_20261220'
LOCK = Path('/tmp/phone69_460h_serial.lock')
TRAIN = 'scripts/server/train_phone69_460h_one.py'


def read(path):
    return path.read_text().strip()


def completed_boundary(run, folder, epochs):
    meta = run.get('epoch_boundary_metadata', {})
    boundary = Path(run.get('epoch_boundary_checkpoint') or '')
    best = Path(run.get('best_checkpoint') or '')
    if not (run.get('status') == 'trained' and run.get('epoch') == epochs
            and meta.get('resume_at_epoch_boundary') and meta.get('resume_completed_epochs') == epochs
            and meta.get('resume_global_step') == run.get('global_step')
            and meta.get('previous_max_token_limit') == run.get('max_token_limit') == 8300
            and boundary.is_file() and boundary.parent == folder / 'checkpoints'
            and boundary.name.startswith(f"epoch-boundary-epoch={epochs:02d}-step={run['global_step']}-")
            and best.is_file() and read(folder / 'best_checkpoint.txt') == str(best)):
        raise RuntimeError(f'Incomplete epoch boundary or missing validation winner in {folder}')
    return boundary


def wait_source(folder, state):
    while True:
        run = json.loads(read(folder / 'run.json'))
        if run['config_sha256'] != sha(SOURCE) or run['config'] != str(SOURCE):
            raise RuntimeError('Unexpected source training recipe')
        if run['status'] == 'trained':
            if run['global_step'] != 99000:
                raise RuntimeError('Expected 50 complete epochs of 1980 steps')
            return completed_boundary(run, folder, 50)
        proc = Path('/proc') / str(run['pid']) / 'cmdline'
        if (run['status'] != 'training' or not proc.is_file()
                or os.fsencode(SOURCE) not in proc.read_bytes().split(b'\0')):
            # A normal exit can race the last atomic update of run.json.
            if json.loads(read(folder / 'run.json'))['status'] == 'trained':
                continue
            raise RuntimeError('Previous run stopped before completing epoch 50')
        state('waiting_for_epoch50', source_pid=run['pid'], epoch=run['epoch'], step=run['global_step'])
        time.sleep(15)


def wait_gpu(state):
    while True:
        workers = [job['pid'] for job in live_jobs() if job['kind'] != 'controller']
        gpu = subprocess.check_output(
            ['nvidia-smi', '-i', '0', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
            text=True, timeout=20).split()
        if not workers and not gpu:
            return
        state('waiting_for_gpu', worker_pids=workers, gpu_pids=gpu)
        time.sleep(15)


def main():
    os.chdir(ROOT)
    os.umask(0o077)
    configs = {p: yaml.safe_load(p.read_text()) for p in (SOURCE, CONTINUE, FRESH)}
    folders = {p: Path(cfg['paths']['exp_dir']) for p, cfg in configs.items()}
    for recipe in (CONTINUE, FRESH):
        if folders[recipe].exists():
            raise FileExistsError(folders[recipe])
    AUDIT.mkdir(parents=True, exist_ok=False)
    files = [*configs, Path(TRAIN), Path(__file__), Path('train.py'), Path('common.py'),
             Path('phone69_tokenizer.py'), Path('word_bpe_tokenizer.py'), Path('configs/phone69_vocab.json'),
             Path('scripts/server/phone69_epoch_checkpoint.py')]
    files.extend(sorted(Path('conformer_rnnt').rglob('*.py')))
    hashes = {str(p): sha(p) for p in files}
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    jobs = [str(CONTINUE), str(FRESH)]
    finished = []
    save(AUDIT / 'deployment.json', dict(commit=commit, source_hashes=hashes, queued=jobs))

    def state(status, **extra):
        record = dict(status=status, updated_at=now(), controller_pid=os.getpid(), queued=jobs,
                      completed=finished, commit=commit, **extra)
        save(AUDIT / 'queue_state.json', record)

    try:
        source = wait_source(folders[SOURCE], state)
        state('waiting_for_lock', source=str(source))
        with LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for recipe in (CONTINUE, FRESH):
                wait_gpu(state)
                if any(sha(p) != digest for p, digest in hashes.items()):
                    raise RuntimeError('Queued source or config changed')
                cfg = configs[recipe]
                exp = folders[recipe]
                exp.mkdir(exist_ok=False)
                resume = recipe == CONTINUE
                if resume:
                    link = Path(cfg['paths']['from_checkpoint'])
                    if link.parent != exp or not source.is_file():
                        raise RuntimeError('Invalid resume path')
                    link.symlink_to(source)
                elif cfg['paths'].get('from_checkpoint') or cfg['paths'].get('initial_weights'):
                    raise RuntimeError('Nine-layer run must start from scratch')
                env = dict(os.environ, RESUME_LAST='0', CUDA_VISIBLE_DEVICES='0', PYTHONUNBUFFERED='1',
                           OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
                cmd = [sys.executable, '-u', TRAIN, str(recipe)]
                head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
                launch = dict(config=str(recipe), command=cmd, sha256=sha(recipe), commit=head,
                              dir=str(exp), start_utc=now(), epochs=cfg['training']['epochs'],
                              token_budget=cfg['data']['max_token_limit'], resume=resume,
                              from_checkpoint=str(source) if resume else None,
                              source_sha256=sha(source) if resume else None,
                              mel_cache=cfg['data']['phone69_mel_cache'])
                (exp / 'train.commit').write_text(head + '\n')
                (exp / 'train.config.sha256').write_text(f"{sha(recipe)}  {recipe}\n")
                with (exp / 'train.log').open('xb') as log:
                    child = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                             stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
                (exp / 'train.pid').write_text(f'{child.pid}\n')
                save(exp / 'train.launch.json', dict(launch, pid=child.pid))
                jobs.pop(0)
                print(f'{now()} training {recipe} PID {child.pid}', flush=True)
                state('training', active=str(recipe), pid=child.pid, source=launch['from_checkpoint'])
                if child.wait() != 0:
                    raise RuntimeError(f'Training exited with {child.returncode}, see {exp}/train.log')
                result = json.loads(read(exp / 'run.json'))
                epoch = result['epoch']
                expected_checkpoint = str(source.resolve()) if resume else None
                if not (result['config_sha256'] == sha(recipe) and result['resume_checkpoint'] == expected_checkpoint
                        and cfg['training']['min_epochs'] <= epoch <= cfg['training']['epochs']
                        and (epoch == cfg['training']['epochs'] or result['epoch_stopping']['stopped_epoch'] == epoch)):
                    raise RuntimeError(f'Unexpected training termination for {recipe}')
                completed_boundary(result, exp, epoch)
                finished.append(dict(config=str(recipe), epoch=epoch, global_step=result['global_step'],
                                     stopped_early=result['stopped_early'], best_checkpoint=result['best_checkpoint']))
        state('complete')
    except Exception as error:
        state('failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
