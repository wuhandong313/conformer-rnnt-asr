"""Prepare train-other-500 with MFA, keeping staged results separate until complete."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from phone69_tokenizer import FixedPhone69Tokenizer, PHONE69
from scripts.data.extract_phone69 import atomic_create, check_existing_output, read_audio_ids, read_labels

SUBSET = "train-other-500"
ALPHABET = set(PHONE69)
FILES = {
    "english_us_arpa.zip": "d35ce271ded357d833d2f4b8d1041dc3748b9538567ba13f2c697f4e4126711b",
    "english_us_arpa.dict": "e8c6c7b036ae2b7c78d2768b8dc6b1f9359175b842956d00b48c53c9c332e6b0",
    "english_us_arpa_g2p.zip": "f079ae88f792458fa7c123b256e5b86cc55c29ac2ffc457c673e6c60c36cd143",
    "openslr11-lexicon.txt": "d722bc29908cd338ae738edd70f61826a6fca29aaa704a9493f0006773f79d71",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def progress(base, **fields):
    data = json.dumps(fields, sort_keys=True)
    tmp = base / "progress.tmp"
    tmp.write_text(data + "\n")
    tmp.replace(base / "progress.json")
    print(data, flush=True)


def load_index(root):
    index = root / "word_960h" / (SUBSET + ".jsonl")
    meta = json.loads(index.with_suffix(".json").read_text())
    if digest(index) != meta["sha256"] or meta["subset"] != SUBSET:
        raise ValueError("Manifest checksum or subset mismatch")
    speakers = defaultdict(dict)
    with index.open() as stream:
        for line in stream:
            row = json.loads(line)
            uid = row["id"]
            speaker, chapter, _ = uid.split("-")
            audio = root / "LibriSpeech" / SUBSET / speaker / chapter / (uid + ".flac")
            if (not re.fullmatch(r"\d+-\d+-\d+", uid) or str(audio) != row["audio_filepath"]
                    or uid in speakers[speaker] or not re.fullmatch(r"[a-z']+( [a-z']+)*", row["text"])):
                raise ValueError(f"Invalid manifest record {uid}")
            speakers[speaker][uid] = row["text"]
    if sum(map(len, speakers.values())) != meta["utterances"] or meta["utterances"] != 148688:
        raise ValueError("Incomplete train-other-500")
    return speakers, meta


def alias(word):
    # Escape apostrophes so MFA cannot split contractions into unrelated clitics.
    return word.replace("'", "zzapostrophez")


def lexicon(words, resources, jobs):
    """Prefer the MFA dictionary, then LibriSpeech, then MFA G2P for missing types."""
    if len({alias(w) for w in words}) != len(words):
        raise ValueError("Word alias collision")
    entries = defaultdict(list)
    counts = {}
    for name in ("english_us_arpa.dict", "openslr11-lexicon.txt", "extra.dict"):
        needed = words - entries.keys()
        path = resources / name
        if name == "extra.dict":
            oov = resources / "oov.txt"
            atomic_create(oov, "".join(w + "\n" for w in sorted(needed)).encode())
            if needed and not path.exists():
                tmp = resources / "g2p-tmp.dict"
                subprocess.run(["mfa", "g2p", str(oov), str(resources / "english_us_arpa_g2p.zip"),
                                str(tmp), "--num_pronunciations", "1", "--num_jobs", str(jobs),
                                "--sorted", "--clean"], check=True)
                # MFA G2P omits these two lengthened interjections. All three
                # dictionary spellings ah, ahh, ahhh have the same AA1 phone.
                tmp.write_text(complete_interjections(tmp.read_text(), needed))
                tmp.replace(path)
            if not needed:
                break
        with path.open() as stream:
            for line in stream:
                key, tail = line.strip().split(maxsplit=1)
                key = key.lower()
                if key not in needed:
                    continue
                phones = tail.split("\t")[-1].split()
                if not phones or not set(phones) <= ALPHABET:
                    continue
                entries[key].append(alias(key) + "\t" + tail + "\n")
        counts[name] = len(needed & entries.keys())
    missing = words - entries.keys()
    if missing:
        raise ValueError(f"Unresolved words ({len(missing)}): {sorted(missing)[:12]}")
    return entries, counts


def complete_interjections(text, needed):
    generated = {line.split()[0]: line for line in text.splitlines() if line.strip()}
    for word in {"ahhhh", "ahhhhh"} & needed:
        generated.setdefault(word, word + "\tAA1")
    return "".join(generated[key] + "\n" for key in sorted(generated))


def parse_alignment(record, text):
    tiers = record["tiers"]
    words = [p for _, _, p in tiers["words"]["entries"] if p and p != "sil"]
    if words != [alias(w) for w in text.split()]:
        raise ValueError("Aligned words disagree with the manifest")
    phones = [p for _, _, p in tiers["phones"]["entries"] if p and p != "sil"]
    if not phones or set(phones) - ALPHABET:
        raise ValueError(f"Empty or non-Phone69 alignment: {sorted(set(phones) - ALPHABET)}")
    return " ".join(phones)


def align_batch(rows, args, lex, tag, retry=False):
    resources = args.base / "resources"
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix=tag + "-") as tmp:
        run = Path(tmp)
        corpus, export = run / "corpus", run / "output"
        words, speakers = set(), set()
        for uid, text in rows.items():
            speaker, chapter, _ = uid.split("-")
            folder = corpus / speaker
            if speaker not in speakers:
                folder.mkdir(parents=True)
                speakers.add(speaker)
            source = args.root / "LibriSpeech" / SUBSET / speaker / chapter / (uid + ".flac")
            (folder / source.name).symlink_to(source)
            words.update(text.split())
            (folder / (uid + ".lab")).write_text(" ".join(map(alias, text.split())) + "\n")
        dictionary = run / "english_us_arpa.dict"
        dictionary.write_text("".join(line for word in sorted(words) for line in lex[word]))
        cmd = ["mfa", "align", str(corpus), str(dictionary), str(resources / "english_us_arpa.zip"),
               str(export), "--clean", "--output_format", "json", "--num_jobs",
               str(min(args.jobs, len(speakers)))]
        if retry:
            cmd.extend(["--beam", "100", "--retry_beam", "400"])
        log = args.base / "logs" / (tag + ".log")
        with log.open("a") as out:
            subprocess.run(cmd, env=dict(os.environ, MFA_ROOT_DIR=str(run / "runtime")),
                           stdout=out, stderr=subprocess.STDOUT, check=True)
        results, errors = {}, {}
        for uid, text in rows.items():
            path = export / uid.split("-")[0] / (uid + ".json")
            try:
                results[uid] = parse_alignment(json.loads(path.read_text()), text)
            except (FileNotFoundError, ValueError, KeyError) as exc:
                errors[uid] = str(exc)
        if errors:
            (args.base / "logs" / (tag + ".rejected.json")).write_text(json.dumps(errors, indent=2))
        return results


def groups(speakers, size):
    batch = {}
    for i, speaker in enumerate(sorted(speakers)):
        batch.update(speakers[speaker])
        if i == 3 or len(batch) >= size:
            yield batch
            batch = {}
    if batch:
        yield batch


def serialize(labels):
    return "".join(f"{uid} {labels[uid]}\n" for uid in sorted(labels)).encode()


def publish(root, base, labels, expected):
    subset = root / "LibriSpeech" / SUBSET
    if labels.keys() != expected or read_audio_ids(subset) != expected:
        raise ValueError("Mismatch between expected, audio and aligned utterance IDs")
    tokenizer = FixedPhone69Tokenizer()
    chapters, frequencies = defaultdict(dict), Counter()
    for uid, text in labels.items():
        tokens = text.split()
        if not tokens or not set(tokens) <= ALPHABET or tokenizer.decode(tokenizer.encode(text)) != text:
            raise ValueError(f"Invalid phone labels for {uid}")
        frequencies.update(tokens)
        speaker, chapter, _ = uid.split("-")
        target = subset / speaker / chapter / f"{speaker}-{chapter}-ph.trans.txt"
        chapters[target][uid] = text
    outputs = {path: serialize(rows) for path, rows in chapters.items()}
    for path, raw in outputs.items():
        check_existing_output(path, raw)
    source = base / "phone69.trans.txt"
    atomic_create(source, serialize(labels))
    for path, raw in outputs.items():
        atomic_create(path, raw)
    for path, raw in outputs.items():
        if path.read_bytes() != raw:
            raise ValueError(f"Readback failed: {path}")
    return dict(utterances=len(labels), chapter_files=len(chapters), tokens=sum(frequencies.values()),
                unique_phones=len(frequencies), frequencies=frequencies, sha256=digest(source))


def prepare(args):
    base, resources = args.base, args.base / "resources"
    for name, expected in FILES.items():
        if digest(resources / name) != expected:
            raise ValueError(f"Resource checksum mismatch: {name}")
    speakers, meta = load_index(args.root)
    words = {w for rows in speakers.values() for t in rows.values() for w in t.split()}
    lex, counts = lexicon(words, resources, args.jobs)
    details = dict(manifest=meta, sources=FILES, pronunciation_types=counts,
                   extra_sha256=digest(resources / "extra.dict"), batch_size=args.batch_size)
    atomic_create(base / "inputs.json", (json.dumps(details, sort_keys=True, indent=2) + "\n").encode())
    expected, labels = set(), {}
    for i, rows in enumerate(groups(speakers, args.batch_size)):
        tag = f"batch-{i:03d}"
        path = base / "batches" / (tag + ".txt")
        expected.update(rows)
        if path.exists():
            aligned, _ = read_labels(path, ALPHABET)
            if aligned.keys() != rows.keys():
                raise ValueError(f"Staged ID mismatch: {tag}")
        else:
            progress(base, status="aligning", batch=i, batch_size=len(rows),
                     completed=len(labels), total=meta["utterances"])
            aligned = align_batch(rows, args, lex, tag)
            missing = {u: rows[u] for u in rows if u not in aligned}
            if missing:
                print(f"{tag}: retrying {len(missing)} missing or rejected utterances", flush=True)
                aligned.update(align_batch(missing, args, lex, tag + "-retry", retry=True))
            if aligned.keys() != rows.keys():
                partial = base / "batches" / (tag + ".partial")
                partial.write_bytes(serialize(aligned))
                print(f"{tag}: incomplete, see rejection log", flush=True)
            else:
                atomic_create(path, serialize(aligned))
        labels.update(aligned)
    progress(base, status="validating", completed=len(labels), total=meta["utterances"])
    summary = publish(args.root, base, labels, expected)
    progress(base, status="ready", completed=len(labels), total=meta["utterances"], **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=10000)
    args = parser.parse_args()
    if min(args.jobs, args.batch_size) < 1:
        parser.error("Positive job and batch sizes required")
    args.root, args.base, args.scratch = args.root.resolve(), args.base.resolve(), args.scratch.resolve()
    for folder in (args.scratch, args.base / "logs", args.base / "batches"):
        folder.mkdir(exist_ok=True, parents=True)
    # Use the host's scratch volume. The corpus is on NFSv3 without a reachable lock service.
    with (args.scratch / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args)


if __name__ == "__main__":
    main()
