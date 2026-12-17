"""Exercise the 960h English label protocol without changing Phone69 files."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.data.prepare_word import AUDIO_COUNTS, prepare_subset
from word_bpe_tokenizer import WordBPETokenizer


@unittest.skipUnless(all(importlib.util.find_spec(pkg) for pkg in
                         ("sentencepiece", "numpy", "soundfile")), "Requires word data dependencies")
class WordDataTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import soundfile as sf

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "word_960h"
        self.subset = "train-other-500"
        self.chapter = self.root / "LibriSpeech" / self.subset / "4/32"
        self.chapter.mkdir(parents=True)
        self.source = self.chapter / "4-32.trans.txt"
        self.source.write_text("4-32-0000 WHERE'S MY BOOK\n")
        (self.chapter / "4-32-ph.trans.txt").write_text("4-32-0000 w ɛ ɹ\n")
        self.audio = self.chapter / "4-32-0000.flac"
        sf.write(str(self.audio), np.zeros(1600), 16000)
        self.tokenizer = WordBPETokenizer()

    def prepare(self):
        with patch.dict(AUDIO_COUNTS, {self.subset: 1}):
            return prepare_subset(self.root, self.subset, self.output, self.tokenizer, workers=2)

    def test_preserves_words_and_validates_english_only(self):
        result = self.prepare()
        target = self.output / f"{self.subset}.jsonl"
        self.assertEqual(result["sha256"], hashlib.sha256(target.read_bytes()).hexdigest())
        self.assertEqual(result["words"], 3)
        row = json.loads(target.read_text())
        self.assertEqual((row["text"], row["duration"]), ("where's my book", 0.1))
        self.assertEqual(self.tokenizer.blank_id, 4000)
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode("WHERE'S")), "where's")
        self.assertEqual(self.prepare(), result)
        self.assertEqual(self.source.read_text(), "4-32-0000 WHERE'S MY BOOK\n")
        self.source.write_text("4-32-0001 MISSING\n")
        with self.assertRaisesRegex(ValueError, "unmatched"):
            self.prepare()
        self.assertEqual(result["sha256"], hashlib.sha256(target.read_bytes()).hexdigest())

    def test_rejects_wrong_ids_or_unreadable_labels(self):
        for text in ["4-32-0000 X\n4-32-0000 Y", "4-31-0000 BAD", "4-32-0000 ɛ"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.source.write_text(text)
                self.prepare()

    def test_rejects_wrong_rate_and_wrong_model(self):
        import soundfile as sf

        sf.write(str(self.audio), [0.0] * 100, 8000)
        with self.assertRaisesRegex(ValueError, "16 kHz"):
            self.prepare()
        with self.assertRaisesRegex(ValueError, "960h"):
            WordBPETokenizer(self.source)


if __name__ == "__main__":
    unittest.main()
