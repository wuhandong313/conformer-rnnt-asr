"""Queue one fresh Phone69 training run behind a specific active trainer, without preemption."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.server.prioritize_phone69_training import (
    experiment, read, run_or_attach, trainer_is_alive, verified_completed,
)


def queue_after(job, previous, pid, lock_path=Path("/tmp/phone69_460h_serial.lock")):
    prior_dir = Path(previous["exp_dir"])
    prior_path = prior_dir / "run.json"
    directory = Path(job["exp_dir"])
    if directory.resolve() == prior_dir.resolve():
        raise ValueError("A fresh output directory is required")
    first = read(prior_path)
    if (first.get("pid") != pid or first.get("config_sha256") != previous["config_sha256"]
            or not first.get("code_commit") or not first.get("started_at")):
        raise RuntimeError("Predecessor does not match the selected run")
    if not trainer_is_alive(pid, previous) and not verified_completed(first, prior_dir):
        raise RuntimeError("Predecessor is neither running nor successfully completed")

    # Atomically reserve the experiment. Never reuse a prior run or launch a duplicate.
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "queue_state.json"
    state = dict(
        controller_pid=os.getpid(), job=job, queued_at=datetime.now(timezone.utc).isoformat(),
        predecessor={**previous, "commit": first["code_commit"], "pid": pid,
                     "started_at": first["started_at"]},
    )

    def save(phase, **details):
        state.update(phase=phase, updated_at=datetime.now(timezone.utc).isoformat(), **details)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        tmp.replace(path)
        print(state["updated_at"], phase, flush=True)

    try:
        save("waiting", predecessor_step=first.get("global_step"))
        while trainer_is_alive(pid, previous):
            time.sleep(15)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            final = read(prior_path)
            if any(final.get(k) != first[k] for k in ("pid", "started_at", "code_commit", "config_sha256")):
                raise RuntimeError("Predecessor identity changed")
            if not verified_completed(final, prior_dir):
                raise RuntimeError("Predecessor exited without successful completion")
            if any((directory / name).exists() for name in ("run.json", "checkpoints", "queue_trainer_pid.json")):
                raise RuntimeError("Output directory already contains a trainer or checkpoints")
            save("starting", predecessor_step=final.get("global_step"))
            run_or_attach(job, "training.log")
            save("complete")
    except Exception as error:
        save("error", error=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--after", required=True, help="Config of the preceding trainer")
    parser.add_argument("--after-repo", type=Path, default=ROOT)
    parser.add_argument("--after-pid", type=int, required=True)
    args = parser.parse_args()
    queue_after(experiment(ROOT, args.config), experiment(args.after_repo, args.after), args.after_pid)
