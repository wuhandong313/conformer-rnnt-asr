"""Read-only, incremental Lightning telemetry. Writes one JSON snapshot per line."""

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml
from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event


PROGRESS = re.compile(r"Epoch\s+(\d+):[^\r\n]*?\|\s*(\d+)/(\d+)\s*\[")
VALIDATION = "Losses/val_loss_epoch"
TRAINING = "Losses/train_loss_step"


def gpu_status():
    fields = "name,utilization.gpu,memory.used,memory.total"
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits", "-i", "0"],
        timeout=4, stderr=subprocess.DEVNULL, text=True,
    )
    name, usage, used, total = output.strip().split(", ")
    return dict(name=name, usage=int(usage), used=int(used), total=int(total))


def progress(path):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        tail = stream.read().decode("utf-8", "replace")
    matches = list(PROGRESS.finditer(tail))
    if not matches:
        return None, tail
    epoch, batch, total = map(int, matches[-1].groups())
    return (epoch + 1, batch, total), tail[matches[-1].start():]


def validation_summary(points, delta):
    best = float("inf")
    wait = 0
    for step, loss in points:
        if loss < best - delta:
            best, wait = loss, 0
        else:
            wait += 1
    return min(points, key=lambda p: p[1], default=None), wait


def recent_speed(samples):
    """Use event wall times, including validation or checkpoint pauses in the window."""
    if len(samples) < 2:
        return None
    step, end, _ = samples[-1]
    start, timestamp, _ = next(row for row in samples if row[1] >= end - 60)
    if end <= timestamp or start >= step:
        return None
    return round((step - start) / (end - timestamp), 3)


def state_for(pid, config, tail, age, has_steps):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        running = any(Path(arg.decode(errors="replace")).name == config.name for arg in args if arg)
    except OSError:
        running = False
    if not running:
        if any(s in tail for s in ("Traceback", "RuntimeError:", "out of memory")):
            return "error"
        if any(s in tail for s in ("Signaling Trainer", "Trainer.fit", "stopping threshold")):
            return "done"
        return "stopped"
    if age > 150:
        return "stalled"
    if "Validation DataLoader" in tail:
        return "validating"
    return "training" if has_steps else "starting"


class Run:
    def __init__(self, name, config):
        self.name = name
        self.config = Path(config)
        cfg = yaml.safe_load(self.config.read_text(encoding="utf-8"))
        self.folder = Path(cfg["paths"]["exp_dir"])
        self.early = cfg["training"].get("early_stopping") or {}
        model = cfg.get("model", {})
        data = cfg.get("data", {})
        self.recipe = dict(
            layers=model.get("num_layers") or (
                model.get("num_layers_block1", 0) + model.get("num_layers_block2", 0)
            ),
            width=model.get("time_reduction_input_dim", 0) * model.get("time_reduction_stride", 1),
            position=model.get("position_encoding"),
            epochs=cfg["training"].get("epochs"),
            train=data.get("train_subset"),
            val=data.get("val_subset"),
        )
        self.readers = {}
        self.train = {}
        self.validation = {}

    def update_events(self):
        for file in sorted(self.folder.glob("lightning_logs/*/events.out*")):
            if file not in self.readers:
                self.readers[file] = RawEventFileLoader(str(file))
            for record in self.readers[file].Load():
                event = Event.FromString(record)
                for value in event.summary.value:
                    if value.tag not in (TRAINING, VALIDATION) or not value.HasField("simple_value"):
                        continue
                    number = float(value.simple_value)
                    if math.isfinite(number):
                        series = self.train if value.tag == TRAINING else self.validation
                        # Lightning records the just-completed update with a zero-based index.
                        series[event.step + 1] = (event.wall_time, number)

    def snapshot(self):
        self.update_events()
        pid = int((self.folder / "train.pid").read_text().strip())
        log = self.folder / "train.log"
        position, tail = progress(log)
        age = max(0, round(time.time() - log.stat().st_mtime))
        state = state_for(pid, self.config, tail, age, bool(self.train))
        epoch, batch, total = position or (None, None, None)
        samples = [(s, *self.train[s]) for s in sorted(self.train)[-120:]]
        step = samples[-1][0] if samples else 0
        if total:
            step = max(step, (epoch - 1) * total + batch)
        active = state in ("training", "validating")
        points = [(s, v[1]) for s, v in sorted(self.validation.items())]
        delta = self.early.get("min_delta", 0.0)
        best, wait = validation_summary(points, delta)
        files = sorted((self.folder / "checkpoints").glob(f"val-*-step={best[0]}.ckpt")) if best else []
        return dict(
            name=self.name, config=self.config.name, recipe=self.recipe, pid=pid, state=state, log_age=age,
            epoch=epoch, batch=batch, total=total, step=step,
            speed=recent_speed(samples) if active else None,
            train=[[s, round(v, 3)] for s, _, v in samples],
            val=[[s, round(v, 5)] for s, v in points],
            best=best, wait=wait, patience=self.early.get("patience"), delta=delta,
            checkpoint=files[0].name if files else None,
        )


def collect(runs):
    try:
        gpu = gpu_status()
    except (OSError, ValueError, subprocess.SubprocessError):
        gpu = None
    result = []
    for run in runs:
        try:
            result.append(run.snapshot())
        except Exception as exc:
            print(run.name, type(exc).__name__, file=sys.stderr, flush=True)
            result.append(dict(name=run.name, state="missing", config=run.config.name, val=[], train=[]))
    return dict(gpu=gpu, runs=result, sampled=time.time())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=2, action="append", required=True, metavar=("NAME", "CONFIG"))
    parser.add_argument("--interval", type=int, default=10)
    args = parser.parse_args()
    runs = [Run(*pair) for pair in args.run]
    while True:
        started = time.monotonic()
        print(json.dumps(collect(runs), allow_nan=False, separators=(",", ":")), flush=True)
        if args.interval <= 0:
            return
        time.sleep(max(1, args.interval - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
