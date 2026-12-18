"""Build restartable normalized Mel shards on local storage from the checked word manifests."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch
import torchaudio
from torchaudio.datasets.utils import _load_waveform
import yaml

from common import GlobalStatsNormalization, piecewise_linear_log
from conformer_rnnt.mel_cache import SHARD_SIZE, cache_path, cache_signature
from scripts.data.download_librispeech import AUDIO_COUNTS
from word_bpe_tokenizer import read_word_index


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def publish(path, metadata):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(metadata, stream, sort_keys=True)
    os.replace(stream.name, path)


@torch.no_grad()
def build_shard(directory, number, rows, archive, stats, signature):
    path = directory / f"{number:05d}.bf16"
    stamp = path.with_suffix(".json")
    mel = signature["mel"]
    frames = sum(samples // mel["hop_length"] + 1 for _, samples in rows)
    size = frames * mel["n_mels"] * 2
    if path.exists() and stamp.exists() and path.stat().st_size == size:
        saved = json.loads(stamp.read_text())
        if saved["frames"] == frames and saved["sha256"] == digest(path):
            return saved
    if shutil.disk_usage(directory).free < size + 2**30:
        raise OSError(f"Insufficient cache space for {path}")
    transform = torchaudio.transforms.MelSpectrogram(**mel)
    norm = GlobalStatsNormalization(stats)
    subset = signature["subset"]
    h = hashlib.sha256()
    with tempfile.NamedTemporaryFile("wb", dir=directory, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            for uid, samples in rows:
                speaker, chapter, _ = uid.split("-")
                rel = f"{subset}/{speaker}/{chapter}/{uid}.flac"
                waveform = _load_waveform(archive, rel, mel["sample_rate"])
                if waveform.shape != (1, samples):
                    raise ValueError(f"Changed audio length or channels for {uid}")
                power = transform(waveform[0]).transpose(0, 1)
                features = norm(piecewise_linear_log(power)).to(torch.bfloat16).contiguous()
                if not features.isfinite().all():
                    raise ValueError(f"Nonfinite Mel values for {uid}")
                data = features.view(torch.int16).numpy().tobytes()
                h.update(data)
                stream.write(data)
            stream.flush()
            if tmp.stat().st_size != size or digest(tmp) != h.hexdigest():
                raise OSError(f"Mel shard verification failed for {path}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    record = dict(frames=frames, sha256=h.hexdigest(), utterances=len(rows))
    publish(stamp, record)
    return record


def prepare(config, cache, subsets, workers):
    data, paths = config["data"], config["paths"]
    root = Path(paths["dataset_path"])
    manifest = root / (data["phone69_mel_cache"]["manifest_dir"] if data.get("phone69_mel_cache")
                       else data["word_manifest_dir"])
    stats = paths["global_stats_path"]
    mel = {key: data[key] for key in ("n_fft", "n_mels", "hop_length", "sample_rate")}
    if mel["sample_rate"] != 16000:
        raise ValueError("Expected 16 kHz LibriSpeech input")
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for subset in subsets:
            signature = cache_signature(manifest, subset, stats, mel)
            directory = cache_path(cache, signature)
            directory.mkdir(parents=True, exist_ok=True)
            index = read_word_index(manifest, subset)
            for suffix in ("json", "jsonl"):
                name = f"{subset}.{suffix}"
                tmp = directory / (name + ".part")
                shutil.copyfile(manifest / name, tmp)
                tmp.replace(directory / name)
            rows = [(uid, index[uid][1]) for uid in sorted(index)]
            jobs = {
                pool.submit(build_shard, directory, i // SHARD_SIZE, rows[i:i + SHARD_SIZE],
                            str(root / "LibriSpeech"), stats, signature): i // SHARD_SIZE
                for i in range(0, len(rows), SHARD_SIZE)
            }
            records = [None] * len(jobs)
            print(f"{subset}: preparing {len(rows)} utterances in {len(jobs)} shards", flush=True)
            for i, job in enumerate(as_completed(jobs), 1):
                records[jobs[job]] = job.result()
                if i % 5 == 0 or i == len(jobs):
                    print(f"{subset}: {i}/{len(jobs)} shards verified", flush=True)
            total = sum(entry["frames"] for entry in records)
            publish(directory / "complete.json", dict(signature=signature, shards=records))
            print(f"{subset}: published {len(rows)} utterances, {total} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--subsets", nargs="+", choices=sorted(AUDIO_COUNTS),
                        default=["dev-clean", "dev-other", "train-clean-100", "train-clean-360",
                                 "train-other-500", "test-clean", "test-other"])
    args = parser.parse_args()
    prepare(yaml.safe_load(args.config.read_text()), args.cache_dir, args.subsets, args.workers)


if __name__ == "__main__":
    main()
