"""Build one checked English JSONL manifest per official LibriSpeech subset.

Run from the project root with python -m scripts.data.prepare_word.
Original chapter transcripts and FLACs are read-only. The manifest stores
absolute paths, normalized word references and lengths, independent of RNN-T.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile

from scripts.data.download_librispeech import AUDIO_COUNTS, UTTERANCE_ID
from word_bpe_tokenizer import WordBPETokenizer


def read_chapter(chapter: Path, tokenizer: WordBPETokenizer) -> list[dict]:
    import soundfile as sf

    prefix = f"{chapter.parent.name}-{chapter.name}"
    source = chapter / f"{prefix}.trans.txt"
    labels = {}
    for line in source.read_text(encoding="utf-8").splitlines():
        uid, text = line.strip().split(" ", 1)
        if not UTTERANCE_ID.fullmatch(uid) or not uid.startswith(prefix + "-") or uid in labels:
            raise ValueError(f"{source}: invalid or duplicate ID {uid!r}")
        labels[uid] = " ".join(tokenizer.tokenize(text))
    audio = {path.stem: path for path in chapter.glob("*.flac")}
    if not audio or audio.keys() != labels.keys():
        raise ValueError(f"{source}: unmatched audio/transcript IDs {sorted(audio.keys() ^ labels.keys())[:5]}")
    rows = []
    for uid, path in sorted(audio.items()):
        text = labels[uid]
        ids = tokenizer.encode(text)
        if tokenizer.decode(ids) != text:
            raise ValueError(f"{uid}: word BPE does not recover the reference text")
        info = sf.info(str(path))
        if info.format != "FLAC" or info.samplerate != 16000 or info.channels != 1 or info.frames <= 0:
            raise ValueError(f"{path}: expected nonempty 16 kHz mono FLAC")
        rows.append(dict(id=uid, audio_filepath=str(path), duration=info.frames / 16000,
                         num_samples=info.frames, text=text, num_pieces=len(ids)))
    return rows


def prepare_subset(root: Path, subset: str, output: Path, tokenizer: WordBPETokenizer, workers: int) -> dict:
    """Validate the full split before atomically publishing its index."""
    base = root.resolve() / "LibriSpeech" / subset
    chapters = sorted(p for p in base.glob("*/*") if p.is_dir())
    if not chapters:
        raise ValueError(f"Missing chapters in {base}")
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{subset}.jsonl"
    digest = hashlib.sha256()
    utterances = samples = words = pieces = 0
    with tempfile.TemporaryDirectory(dir=output, prefix=f".{subset}-") as tmp:
        pending = Path(tmp) / target.name
        with pending.open("wb") as stream, ThreadPoolExecutor(max_workers=workers) as pool:
            for rows in pool.map(lambda p: read_chapter(p, tokenizer), chapters):
                for row in rows:
                    utterances += 1
                    samples += row["num_samples"]
                    words += len(row["text"].split())
                    pieces += row["num_pieces"]
                    data = (json.dumps(row, separators=(",", ":")) + "\n").encode()
                    digest.update(data)
                    stream.write(data)
        if utterances != AUDIO_COUNTS[subset]:
            raise ValueError(f"{subset}: found {utterances}, expected {AUDIO_COUNTS[subset]} utterances")
        summary = dict(subset=subset, utterances=utterances, hours=samples / 57600000,
                       words=words, pieces=pieces, chapters=len(chapters), sha256=digest.hexdigest(),
                       tokenizer_sha256=tokenizer.fingerprint)
        record = pending.with_suffix(".json")
        record.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        pending.replace(target)
        record.replace(target.with_suffix(".json"))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--subsets", nargs="+", choices=AUDIO_COUNTS, default=list(AUDIO_COUNTS))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    output = args.output or args.dataset_root / "word_960h"
    tokenizer = WordBPETokenizer()
    for subset in args.subsets:
        result = prepare_subset(args.dataset_root, subset, output, tokenizer, args.workers)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
