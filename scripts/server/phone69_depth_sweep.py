#!/usr/bin/env python3
"""Run paired D128 Gate7 and stride-4 depths after the nine-layer job."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.server import phone69_gate7_depth_queue as previous
from scripts.server.phone69_placement_supplement import now, save, sha

AUDIT = ROOT / 'output/phone69_460h_depth_sweep_20261220'
STRIDE = Path('configs/server_phone69_460h_offline_native_stride4_none_s42_e50.yaml')
FROZEN = Path('configs/server_phone69_460h_stride1_freeze_l1_gate7_dual_head_ft_s42_e20.yaml')
STRIDE6 = Path('configs/server_phone69_460h_depth_stride4_d128_l06_s42_e80.yaml')
GATE6 = Path('configs/server_phone69_460h_depth_gate7_d128_l06_s42_e80.yaml')
UNIFORM6 = Path('configs/server_phone69_460h_depth_gate7_uniform40_d128_l06_s42_e80.yaml')
C60 = Path('configs/server_phone69_460h_depth_gate7_c60_d128_l06_s42_e80.yaml')
FROZEN_LARGE = Path('configs/server_phone69_460h_stride1_freeze_l1_gate7_dual_head_ft_b13000_s42_e20.yaml')
DEPTHS = (6, 8, 10, 12, 14)
FAMILIES = ('gate7_d128', 'stride4_d128')
RECIPES = {
    Path(f'configs/server_phone69_460h_depth_{family}_l{depth:02d}_s42_e80.yaml'): (family, depth)
    for depth in DEPTHS for family in FAMILIES
}


def read_json(path):
    return json.loads(path.read_text())


def load_plan():
    """Keep both six-layer source recipes and use their FP32 precision at all depths."""
    gate = yaml.safe_load(previous.FRESH.read_text())
    stride = yaml.safe_load(STRIDE.read_text())['model']
    plan = {}
    for recipe, (family, depth) in RECIPES.items():
        cfg = yaml.safe_load(recipe.read_text())
        folder = Path(gate['paths']['exp_dir']).with_name(recipe.stem.replace('server_', 'exp_', 1))
        if family == 'gate7_d128':
            model = dict(gate['model'], num_layers=depth)
            if depth > 6:
                model['compression'] = dict(model['compression'], execution_backend='batched')
        else:
            model = dict(stride, num_layers_block2=depth - 2, decoder='rnnt', position_encoding='none')
        if (model['time_reduction_input_dim'] * model['time_reduction_stride'] != 128
                or cfg['paths'] != dict(gate['paths'], exp_dir=str(folder), from_checkpoint=None)
                or cfg['paths'].get('initial_weights') or cfg['model'] != model or model['position_encoding'] != 'none'):
            raise ValueError(f'Unexpected architecture, initialization or destination: {recipe}')
        # Only Gate7 L06 started under the previous stopping rule.
        stopping = gate['training']['early_stopping']
        if plan:
            stopping = dict(stopping, patience_epochs=12, min_delta=0.03)
        trainer = gate['trainer'] if depth == 6 else dict(gate['trainer'], precision='32-true')
        expected = dict(gate, paths=cfg['paths'], model=model, trainer=trainer,
                        training=dict(gate['training'], min_epochs=40, early_stopping=stopping),
                        data=dict(gate['data'], max_token_limit=6500))
        if cfg != expected:
            raise ValueError(f'Inconsistent training protocol: {recipe}')
        plan[recipe] = cfg
    return plan


def with_uniform_gate7(plan):
    """Keep the historical L06 protocol and change only its candidate generator."""
    expected = yaml.safe_load(GATE6.read_text())
    folder = Path(expected['paths']['exp_dir']).with_name(UNIFORM6.stem.replace('server_', 'exp_', 1))
    expected['paths']['exp_dir'] = str(folder)
    stage, = expected['model']['compression']['stages']
    stage['detector'] = dict(type='uniform', candidate_rate=0.4)
    if yaml.safe_load(UNIFORM6.read_text()) != expected:
        raise ValueError('Uniform Gate7 must match original L06 except detector and experiment directory')
    if STRIDE6 not in plan or UNIFORM6 in plan:
        raise ValueError('Expected exactly one insertion after Stride4 L06')
    result = {}
    for recipe, cfg in plan.items():
        result[recipe] = cfg
        if recipe == STRIDE6:
            result[UNIFORM6] = expected
    return result


def with_c60(plan):
    """Insert a fresh extrema run before the paused uniform control."""
    expected = yaml.safe_load(GATE6.read_text())
    expected['paths']['exp_dir'] = str(Path(expected['paths']['exp_dir']).with_name(
        C60.stem.replace('server_', 'exp_', 1)))
    stage, = expected['model']['compression']['stages']
    if stage['mixer']['candidate_fraction'] != 0.75:
        raise ValueError('Expected the original 75% L06 recipe')
    stage['mixer']['candidate_fraction'] = 0.60
    if yaml.safe_load(C60.read_text()) != expected or UNIFORM6 not in plan or C60 in plan:
        raise ValueError('C60 must change only the budget and destination of the original L06')
    result = {}
    for recipe, cfg in plan.items():
        if recipe == UNIFORM6:
            result[C60] = expected
        result[recipe] = cfg
    return result


def continuation_recipe(source, target):
    """Only the training batch policy and pinned starting point may change."""
    expected = yaml.safe_load(source.read_text())
    paths = expected['paths']
    paths.pop('initial_weights', None)
    paths['from_checkpoint'] = str(Path(paths['exp_dir']) / 'checkpoints/batch-source.ckpt')
    if source == FROZEN:
        expected['data']['phone69_batching'] = dict(max_padded_frames=144000, phone_bucket_width=8,
                                                     validation_token_limit=expected['data']['max_token_limit'])
        expected['data']['max_token_limit'] = 13000
    if yaml.safe_load(target.read_text()) != expected:
        raise ValueError(f'Unexpected change in batch continuation: {target}')
    return expected


def finished(recipe, cfg, resume=None):
    """Check both the best validation marker and the last complete training boundary."""
    folder = Path(cfg['paths']['exp_dir'])
    run = read_json(folder / 'run.json')
    epoch, step = run['epoch'], run['global_step']
    training = cfg['training']
    meta = run.get('epoch_boundary_metadata', {})
    best = Path(run.get('best_checkpoint') or '')
    last = Path(run.get('epoch_boundary_checkpoint') or '')
    if resume:
        if (run['code_commit'] != resume['commit'] or run['resume_checkpoint'] != resume['checkpoint']
                or any(run.get(k) != v for k, v in resume['metadata'].items())):
            raise RuntimeError(f'{recipe} did not resume from the pinned epoch boundary')
        if cfg['paths'].get('history') and (
                epoch <= resume['metadata']['resume_completed_epochs']
                or run.get('history') != cfg['paths']['history']
                or run.get('early_stopping') != training['early_stopping']
                or run['best_validation_loss'] > resume['best_validation_loss']):
            raise RuntimeError(f'Historical continuation failed validation: {recipe}')
    elif run['resume_checkpoint']:
        raise RuntimeError(f'Unexpected resume: {recipe}')
    if recipe == FROZEN_LARGE:
        if (not resume or run.get('precision') != '32-true' or run.get('joiner_dtype') != 'torch.float32'
                or run.get('rnnt_loss_input_dtype') != 'torch.float32' or run.get('initial_weights')
                or run.get('frozen_frontend_dtype') != 'torch.float32'):
            raise RuntimeError(f'Invalid FP32 continuation: {recipe}')
    if recipe in (FROZEN, FROZEN_LARGE):
        initial = (resume or run).get('initial_weights') or {}
        expected = dict(yaml.safe_load(FROZEN.read_text())['paths']['initial_weights'],
                        source_step=136173, frozen_parameters=394880,
                        trainable_parameters=3881902, new_gate_parameters=61160)
        if any(initial.get(k) != v for k, v in expected.items()) or epoch != 20:
            raise RuntimeError('Incorrect initialization or duration for frozen L1 fine-tuning')
    elif run.get('initial_weights'):
        raise RuntimeError(f'Unexpected initialization: {recipe}')
    if not (run['status'] == 'trained' and run['config'] == str(recipe)
            and run['config_sha256'] == sha(recipe) and math.isfinite(run['best_validation_loss'])
            and training['min_epochs'] <= epoch <= training['epochs']
            and (epoch == training['epochs'] or run['epoch_stopping']['stopped_epoch'] == epoch)
            and meta.get('resume_at_epoch_boundary') and meta.get('resume_completed_epochs') == epoch
            and meta.get('resume_global_step') == step
            and meta.get('previous_max_token_limit') == run['max_token_limit'] == cfg['data']['max_token_limit']
            and last.parent == best.parent == folder / 'checkpoints' and best.is_file() and last.is_file()
            and last.name.startswith(f'epoch-boundary-epoch={epoch:02d}-step={step}-')
            and (folder / 'best_checkpoint.txt').read_text().strip() == str(best)):
        raise RuntimeError(f'Incomplete training or checkpoint mismatch: {recipe}')
    return {k: run[k] for k in ('config', 'epoch', 'global_step', 'best_checkpoint', 'best_validation_loss',
                                 'stopped_early', 'epoch_boundary_checkpoint', 'code_commit')}


def wait_for_nine(state):
    recipe = previous.FRESH
    cfg = yaml.safe_load(recipe.read_text())
    folder = Path(cfg['paths']['exp_dir'])
    path = previous.AUDIT / 'queue_state.json'
    while True:
        queue = read_json(path)
        if queue['status'] == 'complete':
            result = finished(recipe, cfg)
            final = queue['completed'][-1]
            if queue['queued'] or any(final[k] != result[k] for k in ('config', 'epoch', 'global_step', 'best_checkpoint')):
                raise RuntimeError('Nine-layer queue and run disagree')
            return result
        run = read_json(folder / 'run.json')
        proc = Path('/proc') / str(queue['controller_pid']) / 'cmdline'
        try:
            alive = any(Path(os.fsdecode(arg)).name == Path(previous.__file__).name
                        for arg in proc.read_bytes().split(b'\0') if arg)
        except (FileNotFoundError, ProcessLookupError):
            alive = False
        if not (alive and queue['status'] == 'training' and queue['active'] == str(recipe)
                and queue['pid'] == run['pid'] and run['config_sha256'] == sha(recipe)
                and run['status'] in ('training', 'trained')):
            if read_json(path)['status'] == 'complete':
                continue
            raise RuntimeError('Nine-layer predecessor stopped or changed')
        state('waiting_for_l9', source_pid=run['pid'], epoch=run['epoch'], global_step=run['global_step'])
        time.sleep(30)


def check_resume(recipe, cfg, resume):
    """Check the interrupted source and pinned boundary before either kind of resume."""
    repo = Path(resume['repo'])
    folder = Path(cfg['paths']['exp_dir'])
    last = Path(resume['checkpoint'])
    current = read_json(folder / 'run.json')
    metadata = resume['metadata']
    source = Path(resume.get('source_config', recipe))
    old_budget = yaml.safe_load(source.read_text())['data']['max_token_limit']
    if not (current['status'] == 'interrupted' and current['pid'] == resume['pid']
            and current['pid'] == int((folder / 'train.pid').read_text())
            and current['config'] == str(source) and resume['config'] == str(recipe)
            and current['config_sha256'] == sha(source) and sha(recipe) == sha(repo / recipe)
            and current['code_commit'] == resume.get('source_commit', resume['commit'])
            and not current['resume_checkpoint'] and current.get('initial_weights') == resume.get('initial_weights')
            and current['epoch_boundary_checkpoint'] == str(last)
            and current['epoch_boundary_metadata'] == metadata and metadata['resume_at_epoch_boundary']
            and current['global_step'] == metadata['resume_global_step']
            and metadata['previous_max_token_limit'] == old_budget
            and 0 < metadata['resume_completed_epochs'] < cfg['training']['epochs']
            and last.parent == folder / 'checkpoints' and last.name.startswith('epoch-boundary-')
            and sha(last) == resume['sha256'] and not (folder / 'train.resume.json').exists()
            and subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() == resume['commit']
            and not subprocess.check_output(['git', 'status', '--porcelain', '-uall'], cwd=repo)):
        raise RuntimeError(f'Changed worktree, run or recovery point: {recipe}')
    for pattern in ('last*.ckpt', 'epoch-boundary-*.ckpt'):
        for other in last.parent.glob(pattern):
            if other != last and other.stat().st_mtime >= last.stat().st_mtime:
                raise RuntimeError(f'Ambiguous or newer checkpoint: {recipe}')


def run_one(recipe, cfg, lock, state, *, resume=None):
    folder = Path(cfg['paths']['exp_dir'])
    repo = Path(resume['repo']) if resume else ROOT
    if resume:
        check_resume(recipe, cfg, resume)
        if cfg['paths'].get('from_checkpoint'):
            link = Path(cfg['paths']['from_checkpoint'])
            boundary = Path(resume['checkpoint'])
            if link != boundary.parent / 'batch-source.ckpt':
                raise RuntimeError('Unexpected resume link')
            link.symlink_to(boundary.name)
            if link.resolve(strict=True) != boundary:
                raise RuntimeError('Checkpoint link does not resolve to the pinned boundary')
    else:
        folder.mkdir(exist_ok=False)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    cmd = [sys.executable, '-u', previous.TRAIN, str(recipe)]
    use_latest = resume and not cfg['paths'].get('from_checkpoint')
    env = dict(os.environ, RESUME_LAST='1' if use_latest else '0', CUDA_VISIBLE_DEVICES='0', PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
    if not resume:
        (folder / 'train.commit').write_text(commit + '\n')
        (folder / 'train.config.sha256').write_text(f'{sha(recipe)}  {recipe}\n')
    # Completed archives start in separate directories. Only interrupted
    # in-place runs use the previous log and train.resume.json.
    origin = resume
    if not resume and cfg['paths'].get('history'):
        origin = dict(cfg['paths']['history'], config=str(recipe), commit=commit,
                      checkpoint=cfg['paths']['from_checkpoint'])
    with (folder / 'train.log').open('ab' if resume else 'xb') as log:
        child = subprocess.Popen(cmd, cwd=repo, stdin=subprocess.DEVNULL, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 pass_fds=(lock.fileno(),))
    (folder / 'train.pid').write_text(f'{child.pid}\n')
    launch = 'train.resume.json' if resume else 'train.launch.json'
    save(folder / launch, dict(config=str(recipe), command=cmd, commit=commit, resume_plan=origin,
         pid=child.pid, start_utc=now(), sha256=sha(recipe), resume=bool(origin), epochs=cfg['training']['epochs'],
         precision=cfg['trainer'].get('precision', '32-true'),
         token_budget=cfg['data']['max_token_limit'], mel_cache=cfg['data']['phone69_mel_cache']))
    state('training', active=str(recipe), pid=child.pid)
    if child.wait() != 0:
        raise RuntimeError(f'Training exited with {child.returncode}, see {folder}/train.log')
    return finished(recipe, cfg, origin)


def check_first_run(recipe, cfg, pid, resume=None):
    """Identify the worker at the front of the remaining plan before taking its lock."""
    folder = Path(cfg['paths']['exp_dir'])
    run = read_json(folder / 'run.json')
    if not (pid > 0 and run['pid'] == pid == int((folder / 'train.pid').read_text())
            and run['status'] in ('training', 'trained') and run['config'] == str(recipe)
            and run['config_sha256'] == sha(recipe)
            and run['resume_checkpoint'] == (resume or {}).get('checkpoint')
            and not run.get('initial_weights')):
        raise RuntimeError('First training run does not match the requested handoff')
    if resume:
        launch = read_json(folder / 'train.resume.json')
        if (recipe != STRIDE6 or resume['config'] != str(recipe)
                or launch['pid'] != pid or launch['resume_plan'] != resume
                or run['code_commit'] != resume['commit']
                or sha(resume['checkpoint']) != resume['sha256']
                or any(run.get(k) != v for k, v in resume['metadata'].items())):
            raise RuntimeError('Resumed worker differs from its recorded handoff')


def check_archive(plan, old):
    """Validate the original queue order and every completed depth before takeover."""
    recipes = list(plan)
    count = len(old['completed'])
    if (old['status'] != 'training' or count >= len(recipes)
            or old['active'] != str(recipes[count])
            or old['queued'] != list(map(str, recipes[count + 1:]))):
        raise RuntimeError('Archived queue does not match the remaining sweep')
    if Path(f"/proc/{old['controller_pid']}/cmdline").exists():
        raise RuntimeError('Previous controller has not retired')
    for recipe, record in zip(recipes, old['completed']):
        resume = old.get('resume_plan') if recipe == STRIDE6 else None
        if finished(recipe, plan[recipe], resume) != record:
            raise RuntimeError(f'Archived completion changed: {recipe}')
    return recipes[count]


def handoff(plan, snapshot):
    old = read_json(snapshot)
    if old.get('uniform_after_stride6'):
        plan = with_uniform_gate7(plan)
    recipe = check_archive(plan, old)
    resume = old.get('resume_plan')
    priority = old.get('priority_resume')
    result = old.get('priority_result')
    if any((resume, priority, result)):
        # The resumed Stride4 may be active or already part of the verified prefix.
        if not (resume and priority and result and resume['config'] == str(STRIDE6)
                and (recipe == STRIDE6 or any(r['config'] == str(STRIDE6) for r in old['completed']))
                and priority['config'] == str(FROZEN_LARGE)
                and result == finished(FROZEN_LARGE, continuation_recipe(FROZEN, FROZEN_LARGE), priority)):
            raise RuntimeError('Missing or inconsistent priority training result')
    check_first_run(recipe, plan[recipe], old['pid'], resume if recipe == STRIDE6 else None)
    return old


def paused_handoff(plan, directory):
    record = read_json(directory / 'prepause.json')
    old, run = record['queue'], record['run']
    recipe = check_archive(plan, old)
    if (RECIPES[recipe] != ('stride4_d128', 6) or old['pid'] != run['pid']
            or run['status'] != 'training' or run['config'] != str(recipe)
            or Path(f"/proc/{old['pid']}/cmdline").exists()
            or run['global_step'] != run['epoch_boundary_metadata']['resume_global_step']):
        raise RuntimeError('Expected a retired Stride4 L06 worker at an epoch boundary')
    resume = dict(config=str(recipe), repo=str(directory.resolve() / 'stride4_source'),
                  commit=run['code_commit'], pid=run['pid'], checkpoint=run['epoch_boundary_checkpoint'],
                  sha256=record['boundary_sha256'], metadata=run['epoch_boundary_metadata'])
    check_resume(recipe, plan[recipe], resume)
    return old['completed'], resume


def batch_handoff(plan, directory, commit):
    """Retain the completed prefix and two separate optimizer-bearing recovery points."""
    old = read_json(directory / 'queue_state.json')
    paused = read_json(directory / 'paused_frozen.json')
    run = paused['run']
    stride = old['resume_plan']
    if (old['active'] != str(FROZEN) or old['pid'] != run['pid'] or old['commit'] != run['code_commit']
            or run['config'] != str(FROZEN) or run['status'] != 'interrupted' or not run['initial_weights']
            or old['queued'][0] != stride['config'] or stride['config'] != str(STRIDE6)
            or Path(f"/proc/{old['pid']}/cmdline").exists() or Path(f"/proc/{stride['pid']}/cmdline").exists()):
        raise RuntimeError('Unexpected queue state for batch handoff')
    check_archive(plan, dict(old, active=str(STRIDE6), queued=old['queued'][1:]))
    priority = dict(config=str(FROZEN_LARGE), repo=str(ROOT), commit=commit, source_config=str(FROZEN),
                    source_commit=run['code_commit'], pid=run['pid'], checkpoint=run['epoch_boundary_checkpoint'],
                    metadata=run['epoch_boundary_metadata'], sha256=paused['boundary_sha256'],
                    initial_weights=run['initial_weights'])
    if (priority['metadata']['resume_completed_epochs'] != paused['completed_epochs']
            or stride['metadata']['resume_completed_epochs'] != 6):
        raise RuntimeError('Unexpected epoch count at batch switch')
    cfg = continuation_recipe(FROZEN, FROZEN_LARGE)
    check_resume(FROZEN_LARGE, cfg, priority)
    if os.path.lexists(cfg['paths']['from_checkpoint']):
        raise FileExistsError(cfg['paths']['from_checkpoint'])
    check_resume(STRIDE6, plan[STRIDE6], stride)
    return old['completed'], priority, stride


def uniform_handoff(plan, directory, commit):
    old = read_json(directory / 'queue_state.json')
    paused = read_json(directory / 'paused_uniform.json')
    run = paused['run']
    if (check_archive(plan, old) != UNIFORM6 or old['pid'] != run['pid']
            or old['commit'] != run['code_commit'] or run['config'] != str(UNIFORM6)
            or Path(f"/proc/{run['pid']}/cmdline").exists() or not old['uniform_after_stride6']):
        raise RuntimeError('Expected a paused uniform L06 run')
    recovery = dict(config=str(UNIFORM6), repo=str(ROOT), commit=commit,
                    source_commit=run['code_commit'], pid=run['pid'],
                    checkpoint=run['epoch_boundary_checkpoint'], metadata=run['epoch_boundary_metadata'],
                    sha256=paused['boundary_sha256'])
    check_resume(UNIFORM6, plan[UNIFORM6], recovery)
    return old, recovery


def main(*, adopt_first_pid=None, adopt_queue=None, priority_after_pause=None, batch_after_pause=None,
         c60_after_pause=None,
         uniform_after_stride6=False):
    if uniform_after_stride6 and adopt_queue is None:
        raise ValueError('Prioritizing uniform Gate7 requires an archived queue')
    os.chdir(ROOT)
    os.umask(0o077)
    AUDIT.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    pending, completed = list(map(str, RECIPES)), []
    resume = priority_resume = priority_result = uniform_resume = None

    def state(status, **kwargs):
        save(AUDIT / 'queue_state.json', dict(status=status, updated_at=now(), controller_pid=os.getpid(),
             commit=commit, queued=pending, completed=completed, resume_plan=resume,
             uniform_after_stride6=uniform_after_stride6,
             uniform_resume=uniform_resume,
             priority_resume=priority_resume, priority_result=priority_result, **kwargs))

    active = None
    try:
        plan = load_plan()
        if adopt_queue is not None:
            old = handoff(plan, adopt_queue)
            if uniform_after_stride6 and old['active'] != str(STRIDE6):
                raise RuntimeError('Expected Stride4 L06 to still be active')
            uniform_after_stride6 = uniform_after_stride6 or old.get('uniform_after_stride6', False)
            if uniform_after_stride6:
                plan = with_uniform_gate7(plan)
                pending = list(map(str, plan))
            completed, adopt_first_pid = old['completed'], old['pid']
            resume = old.get('resume_plan')
            priority_resume = old.get('priority_resume')
            priority_result = old.get('priority_result')
        elif priority_after_pause is not None:
            completed, resume = paused_handoff(plan, priority_after_pause)
        elif batch_after_pause is not None:
            completed, priority_resume, resume = batch_handoff(plan, batch_after_pause, commit)
        elif c60_after_pause is not None:
            plan = with_uniform_gate7(plan)
            old, uniform_resume = uniform_handoff(plan, c60_after_pause, commit)
            completed = old['completed']
            resume, priority_resume, priority_result = old['resume_plan'], old['priority_resume'], old['priority_result']
            uniform_after_stride6 = True
            plan = with_c60(plan)
            pending = list(map(str, plan))
        for record in completed:
            pending.pop(0)
            plan.pop(Path(record['config']))
        if priority_resume and not priority_result:
            plan = {FROZEN_LARGE: continuation_recipe(FROZEN, FROZEN_LARGE), **plan}
            pending = list(map(str, plan))
        elif resume and not priority_result:
            priority = yaml.safe_load(FROZEN.read_text())
            init = priority['paths']['initial_weights']
            if (not priority['training']['freeze_input_and_first_layer'] or priority['paths']['from_checkpoint']
                    or priority['training']['epochs'] != 20 or priority['training'].get('early_stopping')
                    or sha(init['path']) != init['sha256']):
                raise RuntimeError('Unexpected priority recipe or full-rate checkpoint')
            plan = {FROZEN: priority, **plan}
            pending.insert(0, str(FROZEN))
        first = next(iter(plan))
        for recipe, cfg in plan.items():
            if any(item and str(recipe) == item['config'] for item in (resume, priority_resume, uniform_resume)):
                continue
            if recipe == first and adopt_first_pid is not None:
                check_first_run(recipe, cfg, adopt_first_pid)
                continue
            if os.path.lexists(cfg['paths']['exp_dir']):
                raise FileExistsError(cfg['paths']['exp_dir'])
        files = [*RECIPES, previous.FRESH, STRIDE, previous.TRAIN, 'train.py', 'common.py', 'phone69_tokenizer.py',
                 'word_bpe_tokenizer.py', 'configs/phone69_vocab.json', 'scripts/server/phone69_epoch_checkpoint.py',
                 'scripts/server/phone69_placement_supplement.py', 'scripts/server/phone69_stride_sweep.py',
                 Path(previous.__file__).relative_to(ROOT), Path(__file__).resolve().relative_to(ROOT)]
        files.extend(sorted(Path('conformer_rnnt').rglob('*.py')))
        if uniform_after_stride6:
            files.append(UNIFORM6)
        if uniform_resume:
            files.append(C60)
        if resume:
            files.append(FROZEN)
        if priority_resume:
            files.append(FROZEN_LARGE)
        hashes = {str(p): sha(p) for p in files}
        save(AUDIT / 'deployment.json', dict(commit=commit, source_hashes=hashes, queued=pending,
                                             adopt_first_pid=adopt_first_pid, resume_plan=resume,
                                             priority_resume=priority_resume,
                                             uniform_resume=uniform_resume,
                                             archived_queue=str(adopt_queue or batch_after_pause or c60_after_pause or '') or None))
        save(AUDIT / 'predecessor.json', wait_for_nine(state))
        if adopt_first_pid is None:
            state('waiting_for_lock')
        else:
            active = pending.pop(0)
            state('training', active=active, pid=adopt_first_pid, adopted=True)
        with previous.LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if adopt_first_pid is not None:
                # The original worker keeps this lock until exit, even after its
                # controller retires. Require its normal completion before dispatch.
                cfg = plan.pop(first)
                active_resume = resume if first == STRIDE6 else None
                check_first_run(first, cfg, adopt_first_pid, active_resume)
                completed.append(finished(first, cfg, active_resume))
                active = None
                state('between_runs')
            for recipe, cfg in plan.items():
                previous.wait_gpu(state)
                for path, digest in hashes.items():
                    if sha(path) != digest:
                        raise RuntimeError(f'Queued source or configuration changed: {path}')
                active = pending.pop(0)
                state('starting', active=active)
                if recipe == FROZEN:
                    priority_result = run_one(recipe, cfg, lock, state)
                elif recipe == FROZEN_LARGE:
                    priority_result = run_one(recipe, cfg, lock, state, resume=priority_resume)
                elif resume and active == resume['config']:
                    completed.append(run_one(recipe, cfg, lock, state, resume=resume))
                elif uniform_resume and recipe == UNIFORM6:
                    completed.append(run_one(recipe, cfg, lock, state, resume=uniform_resume))
                else:
                    completed.append(run_one(recipe, cfg, lock, state))
                active = None
                state('between_runs')
        state('complete')
    except Exception as error:
        state('failed', active=active, error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    adoption = parser.add_mutually_exclusive_group()
    adoption.add_argument('--adopt-first-pid', type=int, help='Wait for the existing first Gate7 worker instead of starting it again')
    adoption.add_argument('--adopt-queue', type=Path, help='Take over from a retired controller using its archived queue_state.json')
    parser.add_argument('--uniform-after-stride6', action='store_true',
                        help='Schedule the uniform-candidate L06 control immediately after the active Stride4 L06')
    adoption.add_argument('--priority-after-pause', type=Path, help='Insert frozen L1 before resuming the archived Stride4 run')
    adoption.add_argument('--batch-after-pause', type=Path, help='Resume frozen L1 with larger batches, then continue the original FP32 Stride4 run')
    adoption.add_argument('--c60-after-pause', type=Path, help='Train Gate7 C60 before resuming uniform L06')
    main(**vars(parser.parse_args()))
