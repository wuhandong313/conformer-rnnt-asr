import tempfile
import unittest
from pathlib import Path

from scripts.data.align_phone69_500h import SUBSET, alias, complete_interjections, lexicon, parse_alignment, publish


class TestMfaPhone69(unittest.TestCase):
    def test_lengthened_interjections_only(self):
        needed = {"ahhhh", "ahhhhh", "other"}
        self.assertEqual(complete_interjections("", needed), "ahhhh\tAA1\nahhhhh\tAA1\n")
        self.assertEqual(complete_interjections("ahhhh\tAA1\n", {"ahhhh"}), "ahhhh\tAA1\n")

    def test_mfa_word_coverage_and_stress(self):
        tiers = {
            "words": {"entries": [[0, 1, alias("can't")]]},
            "phones": {"entries": [[0, .1, ""], [.1, .3, "K"], [.3, .5, "AE1"],
                                   [.5, .7, "N"], [.7, 1, "T"]]},
        }
        record = {"tiers": tiers}
        self.assertEqual(parse_alignment(record, "can't"), "K AE1 N T")
        with self.assertRaises(ValueError):
            parse_alignment(record, "can")
        for bad in ("spn", "AE", "æ"):
            tiers["phones"]["entries"][2][2] = bad
            with self.assertRaises(ValueError):
                parse_alignment(record, "can't")

    def test_lexicon_priority_and_oov(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "english_us_arpa.dict").write_text("a\t0.9\t0.2\t1.1\t1.0\tAH0\na\tEY1\n")
            (root / "openslr11-lexicon.txt").write_text("A  AH1\nBEE  B IY1\n")
            (root / "extra.dict").write_text("see\tS IY1\n")
            lex, counts = lexicon({"a", "bee", "see"}, root, 1)
            self.assertEqual(list(counts.values()), [1, 1, 1])
            self.assertEqual(len(lex["a"]), 2)
            self.assertEqual(lex["bee"], ["bee\tB IY1\n"])
            self.assertEqual((root / "oov.txt").read_text(), "see\n")
            (root / "extra.dict").write_text("see\tspn\n")
            with self.assertRaisesRegex(ValueError, "Unresolved"):
                lexicon({"a", "bee", "see"}, root, 1)

    def test_preflight_no_clobber_and_idempotence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            labels = {"1-2-0001": "AA0 AA1 AA2", "1-3-0001": "TH R IY1"}
            paths = []
            for uid in labels:
                sp, ch, _ = uid.split("-")
                dest = root / "LibriSpeech" / SUBSET / sp / ch
                dest.mkdir(parents=True)
                (dest / (uid + ".flac")).touch()
                paths.append(dest / f"{sp}-{ch}-ph.trans.txt")
            expected = set(labels)
            with self.assertRaises(ValueError):
                publish(root, root, {"1-2-0001": "T"}, expected)
            paths[1].write_text("previous IPA labels")
            with self.assertRaises(ValueError):
                publish(root, root, labels, expected)
            self.assertFalse(paths[0].exists())
            self.assertEqual(paths[1].read_text(), "previous IPA labels")
            paths[1].unlink()
            stats = publish(root, root, labels, expected)
            self.assertEqual(stats["tokens"], 6)
            self.assertEqual(publish(root, root, labels, expected), stats)
            self.assertEqual(paths[0].read_text(), "1-2-0001 AA0 AA1 AA2\n")
