"""English LibriSpeech word transcripts with the project's 960h BPE model."""

from __future__ import annotations

import hashlib
from pathlib import Path

DEFAULT_WORD_MODEL = Path(__file__).resolve().parent / "assets/tokenizers/spm_bpe_4000_word_960h.model"
WORD_MODEL_SHA256 = "99983a0b3d8bb2765be14cbdfdbfc271e211f6033c2ad778a0b6d1ee9f392fe7"


class WordBPETokenizer:
    """Encode lowercased English and decode pieces to space-separated words."""

    is_phone_tokenizer = False

    def __init__(self, model_path: str | Path = DEFAULT_WORD_MODEL):
        import sentencepiece as spm

        data = Path(model_path).read_bytes()
        self.fingerprint = hashlib.sha256(data).hexdigest()
        if self.fingerprint != WORD_MODEL_SHA256:
            raise ValueError("Expected the original 960h word BPE model")
        self.processor = spm.SentencePieceProcessor(model_proto=data)
        self.blank_id = self.processor.get_piece_size()
        self.non_emitting_ids = (
            self.blank_id, self.processor.bos_id(), self.processor.eos_id(), self.processor.pad_id(),
        )

    def get_piece_size(self) -> int:
        return self.blank_id

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Return reference words for WER without normalizing away apostrophes."""
        return text.lower().split()

    def encode(self, text: str) -> list[int]:
        ids = self.processor.encode(text.lower(), out_type=int)
        if not ids or self.processor.unk_id() in ids:
            raise ValueError(f"Empty or unknown word BPE input: {text!r}")
        return ids

    def decode(self, ids) -> str:
        return self.processor.decode([int(i) for i in ids if i not in self.non_emitting_ids])
