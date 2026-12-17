"""Local shards of normalized BF16 Mel frames for indexed English CTC."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from word_bpe_tokenizer import read_word_index

SHARD_SIZE = 1024


def cache_signature(manifest: Path, subset: str, stats: str, mel: dict) -> dict:
    metadata = json.loads((manifest / f"{subset}.json").read_text(encoding="utf-8"))
    return dict(version=1, subset=subset, index_sha256=metadata["sha256"],
                stats_sha256=hashlib.sha256(Path(stats).read_bytes()).hexdigest(),
                mel=mel, dtype="bfloat16", transform="piecewise_linear_log+global_stats",
                shard_size=SHARD_SIZE)


def cache_path(root, signature):
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    return Path(root) / signature["subset"] / key


def frame_counts(index, hop):
    return [index[uid][1] // hop + 1 for uid in sorted(index)]


class CachedWordMel(torch.utils.data.Dataset):
    """Serve the regular word-index metadata with already normalized [T,F] features."""

    def __init__(self, root, manifest, subset, stats, mel):
        self._url = subset
        signature = cache_signature(Path(manifest), subset, stats, mel)
        self.directory = cache_path(root, signature)
        meta = json.loads((self.directory / "complete.json").read_text(encoding="utf-8"))
        if meta["signature"] != signature:
            raise ValueError("Mel cache signature mismatch")
        self.word_index = read_word_index(self.directory, subset)
        if hashlib.sha256((self.directory / f"{subset}.jsonl").read_bytes()).hexdigest() != signature["index_sha256"]:
            raise ValueError("Cached transcripts differ from source manifest")
        self._walker = sorted(self.word_index)
        self.width = mel["n_mels"]
        self.offsets = []
        self.shards = []
        lengths = frame_counts(self.word_index, mel["hop_length"])
        for start in range(0, len(lengths), SHARD_SIZE):
            shard = start // SHARD_SIZE
            path = self.directory / f"{shard:05d}.bf16"
            offset = 0
            for length in lengths[start:start + SHARD_SIZE]:
                self.offsets.append((offset, length))
                offset += length
            if path.stat().st_size != offset * self.width * 2 or meta["shards"][shard]["frames"] != offset:
                raise ValueError(f"Truncated Mel shard {path}")
            self.shards.append((path, offset))
        if len(self.shards) != len(meta["shards"]):
            raise ValueError("Unexpected number of Mel shards")
        self._maps = {}

    def __len__(self):
        return len(self._walker)

    def __getitem__(self, i):
        shard = i // SHARD_SIZE
        if shard not in self._maps:
            path, length = self.shards[shard]
            self._maps[shard] = torch.from_file(
                str(path), shared=False, size=length * self.width, dtype=torch.bfloat16,
            ).view(length, self.width)
        offset, length = self.offsets[i]
        uid = self._walker[i]
        speaker, chapter, utterance = map(int, uid.split("-"))
        return (self._maps[shard].narrow(0, offset, length), 16000, self.word_index[uid][0],
                speaker, chapter, utterance)
