"""Run a priority experiment at an epoch boundary, then resume the deferred trainer."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from conformer_rnnt.checkpoint_utils import phone69_resume_metadata, select_phone69_resume_checkpoint

RUNNER = Path("scripts/server/train_phone69_460h_one.py")
PROC = Path("/proc")


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def revision(repo):
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def experiment(repo, config):
    repo = repo.resolve()
    config = (repo / config).resolve()
    recipe = yaml.safe_load(config.read_text())
    return dict(
        repo=str(repo),
        config=str(config.relative_to(repo)),
        exp_dir=recipe["paths"]["exp_dir"],
        config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
        commit=revision(repo),
    )


def trainer_is_alive(pid, job):
    """Match program, working directory and exact config before attaching or signalling."""
    if not isinstance(pid, int) or pid <= 1:
        return False
    proc = PROC / str(pid)
    repo = Path(job["repo"])
    try:
        args = (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
        # A zombie loses its cmdline and cwd at different instants. Containers
        # can keep that PID visible even after the CUDA context is gone.
        if len(args) < 3 or (repo / args[-2]).resolve() != repo / RUNNER:
            return False
        if (repo / args[-1]).resolve() != repo / job["config"]:
            return False
        return (proc / "comm").read_text().strip() != "pt_data_worker" and (proc / "cwd").resolve(
            strict=True
        ) == repo
    except (FileNotFoundError, ProcessLookupError):
        return False
    except PermissionError:
        # Recheck the kernel state: only a confirmed terminal state is safe to treat as exited.
        try:
            proc_state = (proc / "stat").read_text().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            return False
        if proc_state in {"Z", "X", "x"}:
            return False
        raise


def old_boundary(job, checkpoint, expected):
    path = Path(checkpoint).resolve()
    if path.parent != Path(job["exp_dir"]).resolve() / "checkpoints":
        raise RuntimeError("Deferred boundary is outside the intended experiment")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    metadata = phone69_resume_metadata(
        ck, expected["max_token_limit"], expected["offline_native_definition"]
    )
    if not metadata["resume_at_epoch_boundary"] or metadata["resume_completed_epochs"] < 1:
        raise RuntimeError("Deferred checkpoint is not a completed epoch")
    return metadata


def verified_completed(status, directory):
    if status.get("status") != "trained":
        return False
    marker = directory / "best_checkpoint.txt"
    best = status.get("best_checkpoint")
    if not best or not marker.is_file() or marker.read_text().strip() != best or not Path(best).is_file():
        raise RuntimeError("Completed trainer has no matching best checkpoint")
    return True


def verify_priority_inputs(job):
    repo = Path(job["repo"])
    if experiment(repo, job["config"]) != job:
        raise RuntimeError("Priority checkout or config changed")
    recipe = yaml.safe_load((repo / job["config"]).read_text())
    paths = recipe["paths"]
    if (
        not Path(paths["global_stats_path"]).is_file()
        or not (repo / recipe["tokenizer"]["vocab_path"]).is_file()
    ):
        raise RuntimeError("Missing feature statistics or Phone69 vocabulary")
    data = Path(paths["dataset_path"]) / "LibriSpeech"
    for subset in [*recipe["data"]["train_subset"], recipe["data"]["val_subset"]]:
        if not (data / subset).is_dir():
            raise RuntimeError("Missing corpus partition: " + subset)
    source = paths["initial_weights"]
    digest = hashlib.sha256()
    with Path(source["path"]).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != source["sha256"]:
        raise RuntimeError("Priority initialization checkpoint failed its SHA-256 check")


def run_or_attach(job, log_name):
    repo = Path(job["repo"])
    if experiment(repo, job["config"]) != job:
        raise RuntimeError("Training checkout or recipe changed: " + job["config"])
    exp = Path(job["exp_dir"])
    state_path = exp / "run.json"
    status = read(state_path)
    if status and (
        status.get("code_commit") != job["commit"] or status.get("config_sha256") != job["config_sha256"]
    ):
        raise RuntimeError("Existing training state has a different recipe or commit")
    if verified_completed(status, exp):
        return
    launch_record = exp / "queue_trainer_pid.json"
    pids = [status.get("pid"), read(launch_record).get("pid")]
    pid = next((p for p in pids if trainer_is_alive(p, job)), None)
    if pid is not None:
        while trainer_is_alive(pid, job):
            time.sleep(5)
    else:
        exp.mkdir(parents=True, exist_ok=True)
        with (exp / log_name).open("ab", buffering=0) as log:
            child = subprocess.Popen(
                [sys.executable, "-u", str(RUNNER), job["config"]],
                cwd=repo,
                env={**os.environ, "RESUME_LAST": "1"},
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            temporary = launch_record.with_suffix(".tmp")
            temporary.write_text(json.dumps({"pid": child.pid}))
            temporary.replace(launch_record)
            code = child.wait()
            if code:
                raise RuntimeError(f"Trainer {job['config']} exited with code {code}")
    if not verified_completed(read(state_path), exp):
        raise RuntimeError("Trainer ended without a completed run: " + job["config"])


def handoff(priority, deferred):
    directory = Path(priority["exp_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    if directory.resolve() == Path(deferred["exp_dir"]).resolve():
        raise ValueError("Priority and deferred experiments must be different")
    lock = (directory / "priority_queue.lock").open("a")
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = directory / "priority_queue.json"
        state = read(state_path) or dict(priority=priority, deferred=deferred)
        if state["priority"] != priority or state["deferred"] != deferred:
            raise ValueError("Queue state belongs to different jobs")

        def save(phase, **updates):
            state.pop("error", None)
            state.update(phase=phase, updated_at_unix=time.time(), controller_pid=os.getpid(), **updates)
            tmp = state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2) + "\n")
            tmp.replace(state_path)
            print(phase, flush=True)

        if state.get("phase") == "complete":
            return
        old_path = Path(deferred["exp_dir"]) / "run.json"
        try:
            verify_priority_inputs(priority)
            old = read(old_path)
            if not verified_completed(old, old_path.parent) and not state.get("paused"):
                if (
                    old.get("code_commit") != deferred["commit"]
                    or old.get("config_sha256") != deferred["config_sha256"]
                ):
                    raise RuntimeError("Deferred run does not match the selected checkout")
                pid = old["pid"]
                target = state.get("target_epoch")
                if target is None:
                    target = (
                        old["epoch"]
                        if trainer_is_alive(pid, deferred)
                        else old["epoch_boundary_metadata"]["resume_completed_epochs"]
                    )
                save("waiting_for_epoch_boundary", target_epoch=target, deferred_pid=pid)
                while trainer_is_alive(pid, deferred):
                    old = read(old_path)
                    if (
                        old["status"] == "trained"
                        or old.get("epoch_boundary_metadata", {}).get("resume_completed_epochs", 0)
                        >= target
                    ):
                        break
                    time.sleep(1)
                old = read(old_path)
                if not verified_completed(old, old_path.parent):
                    ck = old.get("epoch_boundary_checkpoint")
                    if not ck:
                        raise RuntimeError("No resumable boundary for deferred experiment")
                    meta = old_boundary(deferred, ck, old)
                    if trainer_is_alive(pid, deferred):
                        if meta["resume_completed_epochs"] < target:
                            raise RuntimeError("Requested boundary has not been written")
                        save("pausing_deferred", boundary=ck, boundary_step=meta["resume_global_step"])
                        os.kill(pid, signal.SIGTERM)
                        while trainer_is_alive(pid, deferred):
                            time.sleep(1)
                    save(
                        "deferred_queued",
                        paused=True,
                        boundary=ck,
                        boundary_step=meta["resume_global_step"],
                    )
            save("priority_training")
            run_or_attach(priority, "training.log")
            old = read(old_path)
            if not verified_completed(old, old_path.parent):
                if not state.get("paused"):
                    raise RuntimeError("Deferred job is missing its recovery point")
                folder = Path(deferred["exp_dir"]) / "checkpoints"
                # The original runner will make the same choice with RESUME_LAST=1.
                candidates = [*folder.glob("last*.ckpt"), *folder.glob("epoch-boundary-*.ckpt")]
                cfg = yaml.safe_load((Path(deferred["repo"]) / deferred["config"]).read_text())
                if cfg["paths"].get("from_checkpoint"):
                    candidates.append(cfg["paths"]["from_checkpoint"])
                ck, meta = select_phone69_resume_checkpoint(
                    candidates, old["max_token_limit"], old["offline_native_definition"]
                )
                if ck is None or meta["resume_global_step"] < state["boundary_step"]:
                    raise RuntimeError("Resume would discard a completed epoch")
                save("resuming_deferred", resume_checkpoint=ck, resume_step=meta["resume_global_step"])
                run_or_attach(deferred, "training.log")
            save("complete")
        except Exception as error:
            save("error", error=str(error))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("priority_config")
    parser.add_argument("deferred_repo", type=Path)
    parser.add_argument("deferred_config")
    args = parser.parse_args()
    handoff(
        experiment(ROOT, args.priority_config),
        experiment(args.deferred_repo.resolve(), args.deferred_config),
    )
