"""Train one D144 control using the two batch budgets of the Mel+L5 run."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "configs"
FIRST = RECIPES / "server_phone69_460h_tadastride_s4_dim144_s42_e16.yaml"
FINAL = RECIPES / "server_phone69_460h_tadastride_s4_dim144_s42_e50.yaml"
TRAIN = ROOT / "scripts/server/train_phone69_460h_one.py"


def fit(recipe, lock, resume_existing):
    env = dict(os.environ, RESUME_LAST="1" if resume_existing else "0")
    subprocess.run([sys.executable, "-u", str(TRAIN), str(recipe)], cwd=ROOT, env=env,
                   pass_fds=(lock.fileno(),), check=True)


def run():
    final = yaml.safe_load(FINAL.read_text())
    exp = Path(final["paths"]["exp_dir"])
    transition = Path(final["paths"]["from_checkpoint"])
    exp.mkdir(parents=True, exist_ok=True)
    with (exp / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = exp / "run.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        first_sha = hashlib.sha256(FIRST.read_bytes()).hexdigest()
        final_sha = hashlib.sha256(FINAL.read_bytes()).hexdigest()
        if state and state.get("config_sha256") not in (first_sha, final_sha):
            raise ValueError(f"Unrecognized training recipe in {state_path}")
        if state.get("config_sha256") == final_sha:
            if state["status"] != "trained":
                fit(FINAL, lock, resume_existing=True)
            return

        if state.get("status") != "trained":
            fit(FIRST, lock, resume_existing=bool(state))
            state = json.loads(state_path.read_text())
        boundary = Path(state["epoch_boundary_checkpoint"])
        meta = state["epoch_boundary_metadata"]
        if not (state["status"] == "trained" and state["config_sha256"] == first_sha
                and meta["resume_at_epoch_boundary"] and meta["resume_completed_epochs"] == 16
                and meta["previous_max_token_limit"] == 6500
                and meta["resume_global_step"] == state["global_step"]
                and boundary.parent == transition.parent and boundary.is_file()):
            raise ValueError("The 6,500-phone phase has no complete epoch-16 checkpoint")
        if not transition.is_symlink():
            transition.symlink_to(boundary.name)
        if transition.resolve(strict=True) != boundary.resolve(strict=True):
            raise ValueError(f"{transition} points to a different training boundary")
        fit(FINAL, lock, resume_existing=False)


if __name__ == "__main__":
    run()
