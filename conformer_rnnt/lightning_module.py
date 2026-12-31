"""LibriSpeech dataset with phone or word transcripts.

Provides the LIBRISPEECH dataset class (reading chapter .trans.txt files),
a CustomDataset wrapper for token-count-based batching, and the LibriSpeech
LightningModule with data pipelines, training loop, and beam-search decoding.
"""

import os
from functools import partial
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torchaudio
from pytorch_lightning import LightningModule
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset
from torchaudio._internal import download_url_to_file
from torchaudio.datasets.utils import _extract_tar, _load_waveform
from torchaudio.models import RNNTBeamSearch

from common import (
    Batch,
    batch_by_token_count,
    FunctionalModule,
    GlobalStatsNormalization,
    piecewise_linear_log,
    post_process_hypos,
    WarmupLR,
)
from conformer_rnnt.ctc import ctc_loss_per_utterance
from conformer_rnnt.model import conformer_rnnt_model, sequence_options_from_config
from conformer_rnnt.compression.coverage_gate import CoverageGate
from conformer_rnnt.compression.projected_gate import Gate7Selector
from conformer_rnnt.compression.stages import placement_options_from_config
from phone69_tokenizer import DEFAULT_PHONE69_VOCAB, FixedPhone69Tokenizer, encode_transcript


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

URL = "train-clean-100"
FOLDER_IN_ARCHIVE = "LibriSpeech"
SAMPLE_RATE = 16000
_DATA_SUBSETS = [
    "dev-clean",
    "dev-other",
    "test-clean",
    "test-other",
    "train-clean-100",
    "train-clean-360",
    "train-other-500",
]
_CHECKSUMS = {
    "http://www.openslr.org/resources/12/dev-clean.tar.gz": (
        "76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3"
    ),
    "http://www.openslr.org/resources/12/dev-other.tar.gz": (
        "12661c48e8c3fe1de2c1caa4c3e135193bfb1811584f11f569dd12645aa84365"
    ),
    "http://www.openslr.org/resources/12/test-clean.tar.gz": (
        "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23"
    ),
    "http://www.openslr.org/resources/12/test-other.tar.gz": (
        "d09c181bba5cf717b3dee7d4d592af11a3ee3a09e08ae025c5506f6ebe961c29"
    ),
    "http://www.openslr.org/resources/12/train-clean-100.tar.gz": (
        "d4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2"
    ),
    "http://www.openslr.org/resources/12/train-clean-360.tar.gz": (
        "146a56496217e96c14334a160df97fffedd6e0a04e66b9c5af0d40be3c792ecf"
    ),
    "http://www.openslr.org/resources/12/train-other-500.tar.gz": (
        "ddb22f27f96ec163645d53215559df6aa36515f26e01dd70798188350adcb6d2"
    ),
}


# ---------------------------------------------------------------------------
# Helper: download LibriSpeech
# ---------------------------------------------------------------------------


def _download_librispeech(root: str, url: str) -> None:
    base_url = "http://www.openslr.org/resources/12/"
    ext_archive = ".tar.gz"
    filename = url + ext_archive
    archive = os.path.join(root, filename)
    download_url = os.path.join(base_url, filename)
    if not os.path.isfile(archive):
        checksum = _CHECKSUMS.get(download_url, None)
        download_url_to_file(download_url, archive, hash_prefix=checksum)
    _extract_tar(archive)


def _get_librispeech_metadata(
    fileid: str,
    root: str,
    folder: str,
    ext_audio: str,
    ext_txt: str,
    transcript_suffix: str = "-ph",
) -> Tuple[str, int, str, int, int, int]:
    speaker_id, chapter_id, utterance_id = fileid.split("-")
    fileid_audio = f"{speaker_id}-{chapter_id}-{utterance_id}"
    filepath = os.path.join(folder, speaker_id, chapter_id, f"{fileid_audio}{ext_audio}")

    file_text = f"{speaker_id}-{chapter_id}{transcript_suffix}{ext_txt}"
    file_text = os.path.join(root, folder, speaker_id, chapter_id, file_text)
    with open(file_text) as ft:
        for line in ft:
            fileid_text, transcript = line.strip().split(" ", 1)
            if fileid_audio == fileid_text:
                break
        else:
            raise FileNotFoundError(f"Translation not found for {fileid_audio}")

    return (
        filepath,
        SAMPLE_RATE,
        transcript,
        int(speaker_id),
        int(chapter_id),
        int(utterance_id),
    )


# ---------------------------------------------------------------------------
# LibriSpeech dataset (phoneme transcription variant)
# ---------------------------------------------------------------------------


class LIBRISPEECH(Dataset):
    """Read FLAC audio with per-chapter labels or a checked English index.

    Args:
        root: Path to the dataset root directory.
        url: Dataset subset name, e.g. ``"train-clean-100"``.
        folder_in_archive: Top-level directory name inside the archive.
        download: If ``True``, download the dataset when not found locally.
        word_manifest_dir: English index directory, relative to root or absolute.
    """

    _ext_txt = ".trans.txt"
    _ext_audio = ".flac"

    def __init__(
        self,
        root: Union[str, Path],
        url: str = URL,
        folder_in_archive: str = FOLDER_IN_ARCHIVE,
        download: bool = False,
        transcript_suffix: str = "-ph",
        word_manifest_dir: Optional[str] = None,
    ) -> None:
        self._url = url
        self._transcript_suffix = transcript_suffix
        if url not in _DATA_SUBSETS:
            raise ValueError(
                f"Invalid url '{url}'; please provide one of {_DATA_SUBSETS}."
            )

        root = os.fspath(root)
        self._archive = os.path.join(root, folder_in_archive)
        self._path = os.path.join(root, folder_in_archive, url)

        if not os.path.isdir(self._path):
            if download:
                _download_librispeech(root, url)
            else:
                raise RuntimeError(
                    f"Dataset not found at {self._path}. "
                    f"Set `download=True` to download automatically."
                )

        self.word_index = None
        if word_manifest_dir:
            from word_bpe_tokenizer import read_word_index

            if transcript_suffix != "":
                raise ValueError("A word index requires the empty transcript suffix")
            self.word_index = read_word_index(Path(root) / word_manifest_dir, url)
            self._walker = sorted(self.word_index)
        else:
            self._walker = sorted(
                str(p.stem) for p in Path(self._path).glob("*/*/*" + self._ext_audio)
            )

    def get_metadata(self, n: int) -> Tuple[str, int, str, int, int, int]:
        """Get metadata for the n-th sample (filepath instead of waveform)."""
        fileid = self._walker[n]
        if self.word_index is not None:
            speaker, chapter, utterance = fileid.split("-")
            path = os.path.join(self._url, speaker, chapter, fileid + self._ext_audio)
            return path, SAMPLE_RATE, self.word_index[fileid][0], int(speaker), int(chapter), int(utterance)
        return _get_librispeech_metadata(
            fileid, self._archive, self._url, self._ext_audio, self._ext_txt,
            transcript_suffix=self._transcript_suffix,
        )

    def __getitem__(self, n: int) -> Tuple[Tensor, int, str, int, int, int]:
        """Load the n-th sample: (waveform, sample_rate, transcript, speaker, chapter, utterance)."""
        metadata = self.get_metadata(n)
        waveform = _load_waveform(self._archive, metadata[0], metadata[1])
        return (waveform,) + metadata[1:]

    def __len__(self) -> int:
        return len(self._walker)


# ---------------------------------------------------------------------------
# CustomDataset: sort by length, batch by token count
# ---------------------------------------------------------------------------


def _cached_phone_batches(idx_target_lengths, offsets, token_limit, options, vocab, numel_limit):
    """Group similar phone counts by Mel duration, bounding the full uncompressed joint."""
    width = options["phone_bucket_width"]
    frame_limit = options["max_padded_frames"]
    order = sorted(idx_target_lengths, key=lambda pair: (pair[1] // width, offsets[pair[0]][1]), reverse=True)
    batches, batch = [], []
    tokens = time = labels = 0
    for index, phones in order:
        frames = offsets[index][1]
        if (frames <= 0 or frames > frame_limit or phones > token_limit
                or frames * (phones + 1) * vocab >= numel_limit):
            raise ValueError(f"Phone69 utterance {index} exceeds a single-batch limit")
        padded = (len(batch) + 1) * max(time, frames)
        if batch and (tokens + phones > token_limit or padded > frame_limit
                      or padded * max(labels, phones + 1) * vocab >= numel_limit):
            batches.append(batch)
            batch = []
            tokens = time = labels = 0
        batch.append(index)
        tokens += phones
        time = max(time, frames)
        labels = max(labels, phones + 1)
    if batch:
        batches.append(batch)
    return batches


class CustomDataset(torch.utils.data.Dataset):
    """Sort LibriSpeech samples by target length and batch to max token count.

    Optionally applies an RNNT-kernel overflow guard: the torchaudio RNNT
    CUDA kernel indexes the joint output tensor with int32, so any batch
    with ``B × T × (U+1) × V >= 2^31`` elements crashes with an illegal
    memory access. When ``sp_model`` and ``rnnt_vocab`` are given, batches
    are greedily split to stay under ``numel_limit``. An oversized single
    utterance raises for indexed word data. Legacy datasets report drops.

    Args:
        base_dataset: A :class:`LIBRISPEECH` instance.
        max_token_limit: Maximum phones or English text characters per batch.
        sp_model: Fixed Phone69 or word BPE tokenizer.
        rnnt_vocab: RNNT output vocab size V incl. blank (guard needs V > 0).
        strip_spaces: Space-stripping applied before legacy encoding — must
            match the training label extraction exactly.
        frames_per_char: Conservative encoder-output-frames-per-char ratio
            used to bound T (measured average ≈ 1.75 at 25 fps output).
        numel_limit: Batch element budget B×T×(U+1)×V (kernel limit 2^31).
        hop_length: Waveform samples per Mel hop for indexed English data.
        encoder_stride: Offline time reduction factor for indexed English data.
        max_padded_frames: Optional CTC batch cap on padded Mel frame count.
        phone69_batching: Optional Phone69 training limits using exact cached Mel frame counts.
        min_shard_batch: Minimum utterances per global batch to feed every DDP rank.
    """

    def __init__(
        self,
        base_dataset: LIBRISPEECH,
        max_token_limit: int,
        sp_model=None,
        rnnt_vocab: int = 0,
        strip_spaces: bool = True,
        frames_per_char: float = 3.0,
        numel_limit: float = 1.9e9,
        hop_length: int = 160,
        encoder_stride: int = 4,
        max_padded_frames: Optional[int] = None,
        phone69_batching: Optional[dict] = None,
        min_shard_batch: int = 1,
    ):
        super().__init__()
        self.base_dataset = base_dataset
        self.hop_length = hop_length
        self.encoder_stride = encoder_stride
        if max_padded_frames is not None:
            if rnnt_vocab or not base_dataset.word_index:
                raise ValueError("Padded frame batching requires indexed CTC data")
            self.batches = self._indexed_ctc_batches(max_padded_frames, max_token_limit)
            return

        fileid_to_transcript = getattr(base_dataset, "phone_transcripts", None) or {
            uid: entry[0] for uid, entry in (base_dataset.word_index or {}).items()
        }
        idx_target_lengths = [
            (idx, len(encode_transcript(sp_model, self._transcript(fileid, fileid_to_transcript), strip_spaces))
             if getattr(sp_model, "is_phone_tokenizer", False)
             else len(self._transcript(fileid, fileid_to_transcript)))
            for idx, fileid in enumerate(self.base_dataset._walker)
        ]

        assert len(idx_target_lengths) > 0
        if phone69_batching is not None and "max_padded_frames" in phone69_batching:
            if not getattr(sp_model, "is_phone_tokenizer", False) or not rnnt_vocab or not hasattr(base_dataset, "offsets"):
                raise ValueError("Duration batching requires cached Phone69 RNN-T data")
            self.batches = _cached_phone_batches(
                idx_target_lengths, base_dataset.offsets, max_token_limit, phone69_batching, rnnt_vocab, numel_limit,
            )
            print(f"[CustomDataset:{base_dataset._url}] {len(self.batches)} cached Phone69 batches, "
                  f"phones <= {max_token_limit}, padded frames <= {phone69_batching['max_padded_frames']}, "
                  f"full-rate joint < {numel_limit:.3g}", flush=True)
            return

        idx_target_lengths = sorted(
            idx_target_lengths, key=lambda x: x[1], reverse=True
        )

        assert max_token_limit >= idx_target_lengths[0][1]

        self.batches = batch_by_token_count(idx_target_lengths, max_token_limit)

        if sp_model is not None and rnnt_vocab > 0:
            self.batches = self._apply_numel_guard(
                idx_target_lengths, fileid_to_transcript, sp_model,
                rnnt_vocab, strip_spaces, frames_per_char, numel_limit,
                min_shard_batch=min_shard_batch,
            )

    def _indexed_ctc_batches(self, frame_limit: int, token_limit: int):
        """Group similar durations and bound both padded frames and total BPE targets."""
        index = self.base_dataset.word_index
        ids = self.base_dataset._walker
        order = sorted(range(len(ids)), key=lambda i: index[ids[i]][1], reverse=True)
        batches, batch = [], []
        longest = tokens = 0
        for i in order:
            _, samples, pieces = index[ids[i]]
            frames = samples // self.hop_length + 1
            if frames > frame_limit or pieces > token_limit:
                raise ValueError(f"{ids[i]} exceeds the CTC batch budget")
            if batch and ((len(batch) + 1) * longest > frame_limit or tokens + pieces > token_limit):
                batches.append(batch)
                batch, tokens = [], 0
            if not batch:
                longest = frames
            batch.append(i)
            tokens += pieces
        if batch:
            batches.append(batch)
        return batches

    def _transcript(self, fileid: str, fileid_to_transcript: dict) -> str:
        if fileid not in fileid_to_transcript:
            speaker_id, chapter_id, _ = fileid.split("-")
            file_text = (
                speaker_id
                + "-"
                + chapter_id
                + self.base_dataset._transcript_suffix
                + self.base_dataset._ext_txt
            )
            file_text = os.path.join(
                self.base_dataset._path, speaker_id, chapter_id, file_text
            )
            with open(file_text) as ft:
                for line in ft:
                    fileid_text, transcript = line.strip().split(" ", 1)
                    fileid_to_transcript[fileid_text] = transcript
        return fileid_to_transcript[fileid]

    def _apply_numel_guard(
        self, idx_target_lengths, fileid_to_transcript, sp_model,
        rnnt_vocab, strip_spaces, frames_per_char, numel_limit, *, min_shard_batch=1,
    ):
        """Limit joint tensor sizes using indexed lengths or legacy character estimates."""
        frame_lengths = []
        token_lengths = []
        for fileid in self.base_dataset._walker:
            if self.base_dataset.word_index is not None:
                # Centered Mel extraction, then offline stride with tail padding.
                _, samples, pieces = self.base_dataset.word_index[fileid]
                mel_frames = samples // self.hop_length + 1
                frame_lengths.append((mel_frames + self.encoder_stride - 1) // self.encoder_stride)
                token_lengths.append(pieces)
            else:
                text = fileid_to_transcript[fileid]
                frame_lengths.append(len(text) * frames_per_char)
                token_lengths.append(len(encode_transcript(sp_model, text, strip_spaces)))

        kept, dropped = [], []
        estimates = []

        def flush(cur, cur_t, cur_u):
            if not cur:
                return
            if len(cur) == 1 and cur_t * cur_u * rnnt_vocab >= numel_limit:
                fid = self.base_dataset._walker[cur[0]]
                if self.base_dataset.word_index is not None:
                    raise ValueError(f"{fid}: a single word transcript exceeds the RNN-T batch budget")
                dropped.append((fid, int(cur_t), cur_u - 1))
                return
            estimates.append(len(cur) * cur_t * cur_u * rnnt_vocab)
            kept.append(cur)

        for batch in self.batches:
            start = len(kept)
            cur, cur_t, cur_u = [], 0.0, 0
            for i in batch:
                t = frame_lengths[i]
                u = token_lengths[i] + 1  # +1: blank slot on the U axis
                if cur and (
                    (len(cur) + 1) * max(cur_t, t) * max(cur_u, u) * rnnt_vocab
                    >= numel_limit
                ):
                    flush(cur, cur_t, cur_u)
                    cur, cur_t, cur_u = [], 0.0, 0
                cur.append(i)
                cur_t, cur_u = max(cur_t, t), max(cur_u, u)
            # A guarded split can leave fewer utterances than ranks.
            # Borrow from the previous piece of this same token-bounded batch.
            # Never pad or discard examples, or relax the joint tensor limit.
            if len(kept) > start and 0 < len(cur) < min_shard_batch:
                need = min_shard_batch - len(cur)
                if len(kept[-1]) - need >= min_shard_batch:
                    tail = kept[-1][-need:] + cur
                    tail_t = max(frame_lengths[i] for i in tail)
                    tail_u = max(token_lengths[i] + 1 for i in tail)
                    if len(tail) * tail_t * tail_u * rnnt_vocab < numel_limit:
                        del kept[-1][-need:]
                        prefix = kept[-1]
                        estimates[-1] = (len(prefix) * max(frame_lengths[i] for i in prefix)
                                         * max(token_lengths[i] + 1 for i in prefix) * rnnt_vocab)
                        cur, cur_t, cur_u = tail, tail_t, tail_u
            flush(cur, cur_t, cur_u)

        msg = (
            f"[CustomDataset:{self.base_dataset._url}] RNNT numel guard "
            f"(V={rnnt_vocab}, limit={numel_limit:.3g}): "
            f"batches {len(self.batches)} -> {len(kept)}"
        )
        if dropped:
            msg += f", dropped {len(dropped)} oversized sentence(s): {dropped}"
        msg += f", worst batch est. {max(estimates, default=0.0):.3g} elements"
        print(msg)
        return kept

    def __getitem__(self, idx: int):
        return [self.base_dataset[subidx] for subidx in self.batches[idx]]

    def __len__(self) -> int:
        return len(self.batches)


# ---------------------------------------------------------------------------
# PyTorch Lightning module
# ---------------------------------------------------------------------------


def phone69_rank_batches(batches, rank, world_size):
    """Assign one already bounded local batch to each rank per optimizer step."""
    if not 0 <= rank < world_size or not batches or not all(batches):
        raise ValueError("Expected nonempty Phone69 batches and a valid DDP rank")
    batches = list(batches)
    # Complete a partial group by splitting, never by duplicating samples
    # or merging two batches that independently meet the joint size limit.
    while len(batches) % world_size:
        i = max(range(len(batches)), key=lambda j: len(batches[j]))
        batch = batches[i]
        if len(batch) < 2:
            raise ValueError("Too few Phone69 utterances to fill all ranks without padding")
        cut = len(batch) // 2
        batches[i:i + 1] = [batch[:cut], batch[cut:]]
    return batches[rank::world_size]


def split_phone69_batches(dataset, rank, world_size, seed, *, shuffle):
    """Shard utterances inside each prepacked batch, keeping one common batch order."""
    if not 0 <= rank < world_size:
        raise ValueError("Invalid Phone69 data-parallel rank")
    for subset in dataset.datasets:
        if any(len(batch) < world_size for batch in subset.batches):
            raise ValueError("A Phone69 batch is too small for the number of ranks")
        subset.batches = [batch[rank::world_size] for batch in subset.batches]
    # The samples have already been split. All workers must visit the same
    # batch indices, including an unpadded validation tail. Lightning sets epoch.
    return torch.utils.data.DistributedSampler(
        dataset, num_replicas=1, rank=0, shuffle=shuffle, seed=seed,
    )


class LibriSpeechRNNTModule(LightningModule):
    """PyTorch Lightning module for Conformer RNN-T and CTC on LibriSpeech.

    All model, training, and data parameters are configurable.
    Prefer :meth:`from_config` to build from a YAML config dictionary.

    Args:
        librispeech_path: Path to the LibriSpeech dataset root.
        global_stats_path: Path to the global feature statistics JSON.
        phone69_mel_cache: Optional shard root and index directory for Phone69 train/validation.
        decoder: Output head, either rnnt (default) or ctc.
        num_symbols: Tokenizer vocabulary size (blank auto +1).
        input_dim: Mel filterbank dimension.
        encoding_dim: Output encoding dimension.
        right_context_length: Right-context frames.
        time_reduction_input_dim: Dim after input projection.
        time_reduction_stride: Frame merging factor.
        num_heads: Attention heads per Conformer layer.
        ffn_dim: Feed-forward hidden dimension.
        num_layers_block1: Conformer layers before compression.
        num_layers_block2: Conformer layers after compression.
        depthwise_conv_kernel_size: Depthwise conv kernel size.
        dropout: Dropout probability.
        position_encoding: Offline input positions, either none or sinusoidal.
        compression_filter: Dynamic compression mode.
        hanning_window_size: Hanning window size.
        weight_predictor_mode: Weight predictor input mode.
        symbol_embedding_dim: Token embedding dimension.
        num_lstm_layers: Predictor LSTM layers.
        lstm_hidden_dim: LSTM hidden dimension.
        lstm_layer_norm: Whether to use layer-norm LSTM.
        lstm_layer_norm_epsilon: Epsilon for LSTM LayerNorm.
        lstm_dropout: LSTM dropout.
        joiner_activation: Joiner activation (relu|tanh).
        learning_rate: Peak learning rate.
        adam_betas: Adam beta coefficients.
        adam_eps: Adam epsilon.
        warmup_steps: Linear warmup steps.
        rnnt_loss_reduction: RNNT loss reduction mode.
        rnnt_loss_clamp: RNNT loss logit clamp.
        spec_aug_freq_mask_param: Frequency masking parameter.
        spec_aug_time_mask_param: Time masking parameter.
        spec_aug_time_mask_prob: Time masking probability.
        max_token_limit: Max target count (characters in legacy English batches).
        max_padded_frames: Optional Mel frame cap for indexed CTC batches.
        num_workers: DataLoader worker count.
        train_subset: LibriSpeech training subset name, or a list of names for
            merged training (e.g. all three train subsets = 960 hours).
        val_subset: LibriSpeech validation subset name, or a list of names.
        test_subset: LibriSpeech test subset name, or a list of names.
        rnnt_numel_limit: Max B×T×(U+1)×V elements per train/val batch (guard
            against the RNNT CUDA kernel's int32 indexing limit of 2^31).
        rnnt_frames_per_char: Conservative output-frames-per-char estimate
            used by the overflow guard (measured average ≈ 1.75).
    """

    def __init__(
        self,
        *,
        # Paths
        librispeech_path: str,
        global_stats_path: str,
        tokenizer_type: str = "phone69",
        phone69_vocab_path: Optional[str] = None,
        word_model_path: Optional[str] = None,
        word_manifest_dir: Optional[str] = None,
        word_mel_cache_dir: Optional[str] = None,
        phone69_mel_cache: Optional[dict] = None,
        # Model — encoder
        decoder: str = "rnnt",
        num_symbols: Optional[int] = None,
        input_dim: int = 80,
        encoding_dim: int = 512,
        right_context_length: int = 4,
        time_reduction_input_dim: int = 128,
        time_reduction_stride: int = 4,
        compression_right_context_length: Optional[int] = None,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        num_layers_block1: int = 2,
        num_layers_block2: int = 8,
        depthwise_conv_kernel_size: int = 31,
        dropout: float = 0.1,
        # Model — compression
        compression_filter: str = "hanning",
        hanning_window_size: int = 5,
        weight_predictor_mode: str = "diff5",
        compression_detector: Optional[dict] = None,
        compression_mixer: Optional[dict] = None,
        compression_keep_rate: Optional[float] = None,
        sequence_mode: str = "legacy",
        encoder_num_layers: Optional[int] = None,
        compression_stages: Optional[List[dict]] = None,
        segment_attention: Optional[dict] = None,
        position_encoding: str = "none",
        paper_control: Optional[dict] = None,
        atome_auxiliary: Optional[dict] = None,
        compression_execution_backend: str = "reference",
        # Model — predictor
        symbol_embedding_dim: int = 128,
        num_lstm_layers: int = 2,
        lstm_hidden_dim: int = 128,
        lstm_layer_norm: bool = True,
        lstm_layer_norm_epsilon: float = 1e-3,
        lstm_dropout: float = 0.3,
        # Model — joiner
        joiner_activation: str = "relu",
        # Training
        learning_rate: float = 5e-4,
        adam_betas: tuple = (0.9, 0.999),
        adam_eps: float = 1e-8,
        warmup_steps: int = 10000,
        rnnt_loss_reduction: str = "sum",
        rnnt_loss_clamp: float = 1.0,
        # "batch" = one batched rnnt_loss call; "sample" = per-sample calls;
        # "group" = samples packed into sub-batches under a numel cap (see
        # _pack_groups). All three are identical under reduction="sum", but
        # the kernel's DP has a ~35ms sequential wavefront latency per call
        # that batching parallelizes across samples — per-sample is B× that
        # latency. "group" sidesteps the torchaudio 2.6 CUDA kernel
        # illegal-memory-access (which only ever fired on large multi-sample
        # calls) while keeping most of the batched-call speed.
        rnnt_loss_chunk: str = "batch",
        rnnt_group_numel_limit: float = 2.5e8,
        rnnt_group_max_b: int = 8,
        # Data — augmentation
        spec_aug_freq_mask_param: int = 27,
        spec_aug_time_mask_param: int = 100,
        spec_aug_time_mask_prob: float = 0.2,
        # Data — spectrogram
        sample_rate: int = 16000,
        n_fft: int = 400,
        n_mels: int = 80,
        hop_length: int = 80,
        # Data — loading
        max_token_limit: int = 1000,
        max_padded_frames: Optional[int] = None,
        num_workers: int = 32,
        prefetch_factor: int = 2,
        train_subset: Union[str, List[str]] = "train-clean-100",
        val_subset: Union[str, List[str]] = "dev-clean",
        test_subset: Union[str, List[str]] = "test-clean",
        # Data — transcript protocol
        # Use "-ph" for Phone69 or the empty suffix for English.
        transcript_suffix: str = "-ph",
        strip_spaces: bool = False,
        # Data — RNNT kernel overflow guard for the joint output tensor.
        rnnt_numel_limit: float = 1.9e9,
        rnnt_frames_per_char: float = 3.0,
        # Decoding
        beam_width: Optional[int] = None,
        freeze_input_and_first_layer: bool = False,
        phone69_batching: Optional[dict] = None,
        global_batch_seed: Optional[int] = None,
        checkpoint_encoder_layers: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.decoder_type = decoder
        if beam_width is None:
            beam_width = 0 if decoder == "ctc" else 20
        if decoder == "ctc" and beam_width != 0:
            raise ValueError("CTC greedy decoding requires decoding.beam_width: 0")
        if max_padded_frames is not None and (decoder != "ctc" or not word_manifest_dir):
            raise ValueError("max_padded_frames requires indexed CTC data")
        self.max_padded_frames = max_padded_frames
        self.tokenizer_type = tokenizer_type
        if tokenizer_type == "phone69":
            self.tokenizer = FixedPhone69Tokenizer(phone69_vocab_path or DEFAULT_PHONE69_VOCAB)
        elif tokenizer_type == "word_bpe":
            from word_bpe_tokenizer import DEFAULT_WORD_MODEL, WordBPETokenizer

            if transcript_suffix != "":
                raise ValueError('word_bpe requires data.transcript_suffix: "" for English transcripts')
            self.tokenizer = WordBPETokenizer(word_model_path or DEFAULT_WORD_MODEL)
        else:
            raise ValueError("Only the fixed tokenizer phone69 and word_bpe are supported")
        if word_manifest_dir and (tokenizer_type != "word_bpe" or sequence_mode != "offline"):
            raise ValueError("Indexed English data requires offline word_bpe")
        self.word_manifest_dir = word_manifest_dir
        if word_mel_cache_dir and (not word_manifest_dir or decoder != "ctc" or not max_padded_frames):
            raise ValueError("Mel cache requires indexed offline word CTC and a padded frame budget")
        self.word_mel_cache_dir = word_mel_cache_dir
        if phone69_mel_cache is not None:
            if (tokenizer_type != "phone69" or decoder != "rnnt" or sequence_mode != "offline"
                    or transcript_suffix != "-ph" or not isinstance(phone69_mel_cache, dict)
                    or set(phone69_mel_cache) != {"root", "manifest_dir"}
                    or not all(phone69_mel_cache.values())):
                raise ValueError("Phone69 Mel cache requires offline RNN-T, -ph labels, root and manifest_dir")
        self.phone69_mel_cache = phone69_mel_cache
        if phone69_batching is not None:
            duration_limits = {"max_padded_frames", "phone_bucket_width", "validation_token_limit"}
            if (not phone69_mel_cache or not isinstance(phone69_batching, dict)
                    or set(phone69_batching) not in ({"validation_token_limit"}, duration_limits,
                                                      duration_limits | {"per_rank_token_limit"})
                    or any(type(n) is not int or n <= 0 for n in phone69_batching.values())):
                raise ValueError("Expected a positive validation limit and optionally both duration batching limits")
            if "per_rank_token_limit" in phone69_batching and global_batch_seed is None:
                raise ValueError("A per-rank Phone69 budget requires distributed Phone69 batching")
        self.phone69_batching = phone69_batching
        if global_batch_seed is not None and (not phone69_mel_cache or rnnt_loss_reduction != "sum"):
            raise ValueError("Global Phone69 batches require cached Mel and summed RNN-T loss")
        self.global_batch_seed = global_batch_seed
        self._stats_path = global_stats_path
        self.encoder_stride = time_reduction_stride
        self.is_phone_tokenizer = self.tokenizer.is_phone_tokenizer
        if strip_spaces:
            raise ValueError(f"{tokenizer_type} requires data.strip_spaces: false to preserve boundaries")
        self.sp_model = self.tokenizer  # Legacy batch/decoding adapter name.
        self.blank_idx = self.tokenizer.get_piece_size()
        if num_symbols is not None and num_symbols != self.blank_idx:
            raise ValueError(
                f"model.num_symbols={num_symbols} does not match tokenizer size {self.blank_idx} (excluding blank)"
            )
        num_symbols = self.blank_idx
        self.padding_idx = self.blank_idx

        # ---- Build model ----
        self.model = conformer_rnnt_model(
            decoder=decoder,
            input_dim=input_dim,
            encoding_dim=encoding_dim,
            num_symbols=num_symbols + 1,
            right_context_length=right_context_length,
            time_reduction_input_dim=time_reduction_input_dim,
            time_reduction_stride=time_reduction_stride,
            compression_right_context_length=compression_right_context_length,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers_block1=num_layers_block1,
            num_layers_block2=num_layers_block2,
            dropout=dropout,
            depthwise_conv_kernel_size=depthwise_conv_kernel_size,
            compression_filter=compression_filter,
            hanning_window_size=hanning_window_size,
            weight_predictor_mode=weight_predictor_mode,
            compression_detector=compression_detector,
            compression_mixer=compression_mixer,
            compression_keep_rate=compression_keep_rate,
            sequence_mode=sequence_mode,
            encoder_num_layers=encoder_num_layers,
            compression_stages=compression_stages,
            segment_attention=segment_attention,
            position_encoding=position_encoding,
            paper_control=paper_control,
            compression_execution_backend=compression_execution_backend,
            symbol_embedding_dim=symbol_embedding_dim,
            num_lstm_layers=num_lstm_layers,
            lstm_hidden_dim=lstm_hidden_dim,
            lstm_layer_norm=lstm_layer_norm,
            lstm_layer_norm_epsilon=lstm_layer_norm_epsilon,
            lstm_dropout=lstm_dropout,
        )

        # ---- Mel spectrogram params (not a submodule — stays on CPU) ----
        self._mel_kwargs = dict(
            sample_rate=sample_rate, n_fft=n_fft,
            n_mels=n_mels, hop_length=hop_length,
        )
        self._mel_transform = None  # lazy init on CPU

        # ---- Loss ----
        # Collect both frontend and attention center policies without registering
        # their parameters under additional checkpoint keys.
        self._gate_modules = tuple(
            m for m in self.model.transcriber.modules() if isinstance(m, (CoverageGate, Gate7Selector))
        )
        self.has_gate = bool(self._gate_modules)
        if checkpoint_encoder_layers:
            if (compression_stages != [] or segment_attention != {"method": "extrema"}
                    or time_reduction_stride != 1):
                raise ValueError("Layer rematerialization requires the full-rate extrema encoder")
            self.model.transcriber.checkpoint_layers = True
        if rnnt_loss_chunk == "joint" and (
            decoder != "rnnt" or rnnt_loss_reduction != "sum" or paper_control is not None
            or rnnt_group_numel_limit <= 0 or rnnt_group_max_b < 1
        ):
            raise ValueError("Grouped joiner needs summed RNN-T and positive group bounds")
        if decoder == "ctc":
            self.loss = torch.nn.CTCLoss(blank=self.blank_idx, reduction="none", zero_infinity=False)
        else:
            if self.has_gate and (rnnt_loss_reduction != "sum" or rnnt_loss_chunk not in ("batch", "joint")):
                raise ValueError("Coverage gating needs summed batched RNN-T loss")
            self.loss = torchaudio.transforms.RNNTLoss(
                blank=self.blank_idx,
                reduction="none" if self.has_gate else rnnt_loss_reduction,
                clamp=rnnt_loss_clamp,
            )
        self.rnnt_loss_chunk = rnnt_loss_chunk
        self.rnnt_group_numel_limit = rnnt_group_numel_limit
        self.rnnt_group_max_b = rnnt_group_max_b

        self.freeze_input_and_first_layer = freeze_input_and_first_layer
        if freeze_input_and_first_layer:
            encoder = self.model.transcriber
            if (decoder != "rnnt" or tokenizer_type != "phone69" or not self.has_gate
                    or getattr(encoder, "block_sizes", None) != [1, 9]
                    or time_reduction_stride != 1 or segment_attention is not None
                    or position_encoding != "none" or len(compression_stages or []) != 1):
                raise ValueError("Frozen L1 requires a full-attention stride-1 Phone69 encoder with L1 Gate7")
            encoder.input_linear.requires_grad_(False).eval()
            encoder.conformer_blocks[0].requires_grad_(False).eval()
            encoder.frozen_frontend_fp32 = True

        # ---- Optimizer & scheduler ----
        self.control_kind = (paper_control or {}).get("method")
        self.auxiliary = None
        optimizer = torch.optim.Adam
        if self.control_kind and rnnt_loss_reduction != "sum":
            raise ValueError("Paper controls use summed RNN-T and per-utterance auxiliary losses")
        if atome_auxiliary is not None:
            if self.control_kind != "atome":
                raise ValueError("The auxiliary attention/CTC objectives require an A-ToMe recipe")
            from conformer_rnnt.atome_objectives import AuxiliaryPhoneDecoders
            self.auxiliary = AuxiliaryPhoneDecoders(encoding_dim, num_heads, ffn_dim, dropout,
                                                    atome_auxiliary["decoder_layers"], num_symbols + 1)
            optimizer = torch.optim.AdamW
        parameters = self.model.parameters() if self.auxiliary is None else self.parameters()
        self.optimizer = optimizer(
            (p for p in parameters if p.requires_grad) if freeze_input_and_first_layer else parameters,
            lr=learning_rate,
            betas=adam_betas,
            eps=adam_eps,
        )
        self.warmup_lr_scheduler = WarmupLR(self.optimizer, warmup_steps)

        # ---- Data pipelines ----
        self.sequence_mode = sequence_mode
        self.offline_native_definition = None
        if sequence_mode == "offline":
            self.offline_native_definition = {
                "version": 1, "sequence_mode": sequence_mode, "tail_alignment": "zero_pad_ceil",
                "stride": time_reduction_stride, "input_projection": time_reduction_input_dim,
                "encoding_dim": encoding_dim, "num_heads": num_heads, "ffn_dim": ffn_dim,
                "layers": [num_layers_block1, num_layers_block2],
                "detector": compression_detector, "mixer": compression_mixer,
                "filter": compression_filter, "window_size": hanning_window_size,
                "weight_predictor_mode": weight_predictor_mode,
            }
            if compression_stages is not None:
                self.offline_native_definition = {
                    "version": 2, "sequence_mode": sequence_mode,
                    "tail_alignment": "zero_pad_ceil",
                    "stride": time_reduction_stride,
                    "input_dim": input_dim, "input_projection": time_reduction_input_dim,
                    "encoding_dim": encoding_dim, "num_heads": num_heads, "ffn_dim": ffn_dim,
                    "depthwise_conv_kernel_size": depthwise_conv_kernel_size,
                    "dropout": dropout,
                    **self.model.transcriber.placement_definition,
                }
            elif segment_attention is not None:
                # Dense and segmented stride models have identical parameter shapes.
                self.offline_native_definition["segment_attention"] = self.model.transcriber.segment_attention
            if paper_control is not None:
                self.offline_native_definition = {
                    "version": 3, "sequence_mode": sequence_mode, "control": paper_control,
                    "input_dim": input_dim, "width": time_reduction_input_dim, "encoding_dim": encoding_dim,
                    "heads": num_heads, "ffn": ffn_dim, "dropout": dropout,
                    "conformer": [num_layers_block1, num_layers_block2, depthwise_conv_kernel_size]
                    if self.control_kind in {"tadastride", "atome_conformer"} else None,
                    "atome_auxiliary": atome_auxiliary,
                }
            # Preserve exact historical checkpoint definitions when disabled.
            if position_encoding != "none":
                self.offline_native_definition["position_encoding"] = position_encoding
        right_pad = right_context_length  # legacy only; offline pipeline omits this operation
        self.train_data_pipeline = torch.nn.Sequential(
            FunctionalModule(piecewise_linear_log),
            GlobalStatsNormalization(global_stats_path),
            FunctionalModule(partial(torch.transpose, dim0=1, dim1=2)),
            torchaudio.transforms.FrequencyMasking(spec_aug_freq_mask_param),
            torchaudio.transforms.FrequencyMasking(spec_aug_freq_mask_param),
            torchaudio.transforms.TimeMasking(
                spec_aug_time_mask_param, p=spec_aug_time_mask_prob
            ),
            torchaudio.transforms.TimeMasking(
                spec_aug_time_mask_param, p=spec_aug_time_mask_prob
            ),
            *([FunctionalModule(
                partial(torch.nn.functional.pad, pad=(0, right_pad))
            )] if sequence_mode != "offline" else []),
            FunctionalModule(partial(torch.transpose, dim0=1, dim1=2)),
        )
        self.valid_data_pipeline = torch.nn.Sequential(
            FunctionalModule(piecewise_linear_log),
            GlobalStatsNormalization(global_stats_path),
            FunctionalModule(partial(torch.transpose, dim0=1, dim1=2)),
            *([FunctionalModule(
                partial(torch.nn.functional.pad, pad=(0, right_pad))
            )] if sequence_mode != "offline" else []),
            FunctionalModule(partial(torch.transpose, dim0=1, dim1=2)),
        )

        # ---- Data config ----
        self.librispeech_path = librispeech_path
        self.max_token_limit = max_token_limit
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        # train_subset/val_subset/test_subset accept a single subset name or a
        # list of names for merged loading (e.g. all three train subsets = 960h;
        # ["test-clean", "test-other"] = mixed eval). Batches never mix subsets.
        self.train_subsets = self._as_list(train_subset)
        self.val_subsets = self._as_list(val_subset)
        self.test_subsets = self._as_list(test_subset)
        self.transcript_suffix = transcript_suffix
        self.strip_spaces = strip_spaces
        self.rnnt_numel_limit = rnnt_numel_limit
        self.rnnt_frames_per_char = rnnt_frames_per_char

        # ---- Decoding ----
        # A zero beam width selects the corresponding decoder's greedy path.
        self.beam_width = beam_width

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_input_and_first_layer:
            # Lightning re-enters training after validation. Keep dropout and BN frozen too.
            self.model.transcriber.input_linear.eval()
            self.model.transcriber.conformer_blocks[0].eval()
        return self

    @staticmethod
    def _as_list(subset: Union[str, List[str]]) -> List[str]:
        return [subset] if isinstance(subset, str) else list(subset)

    # ------------------------------------------------------------------
    # Factory: build from a config dictionary (e.g. loaded from YAML)
    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, config: dict) -> "LibriSpeechRNNTModule":
        """Build a LibriSpeechRNNTModule from a configuration dictionary.

        The config dict uses paths, tokenizer, model, training and data sections.
        """
        paths = config.get("paths", {})
        model_cfg = config.get("model", {})
        comp_cfg = model_cfg.get("compression", {})
        pred_cfg = model_cfg.get("predictor", {})
        joiner_cfg = model_cfg.get("joiner", {})
        training_cfg = config.get("training", {})
        data_cfg = config.get("data", {})
        if data_cfg.get("word_mel_cache_dir") and config.get("trainer", {}).get("precision") != "bf16-mixed":
            raise ValueError("Normalized BF16 Mel cache requires trainer.precision=bf16-mixed")
        aug_cfg = data_cfg.get("spec_augment", {})
        decoding_cfg = config.get("decoding", {})

        return cls(
            # Paths
            librispeech_path=paths.get("dataset_path", "./librispeech/Librispeech_phoneme_transcription"),
            global_stats_path=paths.get("global_stats_path", "assets/statistics/global_stats.json"),
            # Encoder
            decoder=model_cfg.get("decoder", "rnnt"),
            position_encoding=model_cfg.get("position_encoding", "none"),
            num_symbols=model_cfg.get("num_symbols"),
            tokenizer_type=config.get("tokenizer", {}).get("type", "phone69"),
            phone69_vocab_path=config.get("tokenizer", {}).get("vocab_path"),
            word_model_path=config.get("tokenizer", {}).get("model_path"),
            word_manifest_dir=data_cfg.get("word_manifest_dir"),
            word_mel_cache_dir=data_cfg.get("word_mel_cache_dir"),
            phone69_mel_cache=data_cfg.get("phone69_mel_cache"),
            input_dim=model_cfg.get("input_dim", 80),
            encoding_dim=model_cfg.get("encoding_dim", 512),
            **sequence_options_from_config(model_cfg),
            **placement_options_from_config(model_cfg),
            paper_control=model_cfg.get("paper_control"),
            atome_auxiliary=training_cfg.get("atome_auxiliary"),
            time_reduction_input_dim=model_cfg.get("time_reduction_input_dim", 128),
            time_reduction_stride=model_cfg.get("time_reduction_stride", 4),
            num_heads=model_cfg.get("num_heads", 8),
            ffn_dim=model_cfg.get("ffn_dim", 1024),
            num_layers_block1=model_cfg.get("num_layers_block1", 2),
            num_layers_block2=model_cfg.get("num_layers_block2", 8),
            depthwise_conv_kernel_size=model_cfg.get("depthwise_conv_kernel_size", 31),
            dropout=model_cfg.get("dropout", 0.1),
            # Compression
            compression_filter=comp_cfg.get("filter", "none" if "stages" in comp_cfg else "hanning"),
            hanning_window_size=comp_cfg.get("hanning_window_size", 5),
            weight_predictor_mode=comp_cfg.get("weight_predictor_mode", "five_frames" if "stages" in comp_cfg else "diff5"),
            compression_detector=comp_cfg.get("detector"),
            compression_mixer=comp_cfg.get("mixer"),
            compression_keep_rate=comp_cfg.get("keep_rate"),
            compression_execution_backend=comp_cfg.get("execution_backend", "reference"),
            # Predictor
            symbol_embedding_dim=pred_cfg.get("symbol_embedding_dim", 128),
            num_lstm_layers=pred_cfg.get("num_lstm_layers", 2),
            lstm_hidden_dim=pred_cfg.get("lstm_hidden_dim", 128),
            lstm_layer_norm=pred_cfg.get("lstm_layer_norm", True),
            lstm_layer_norm_epsilon=pred_cfg.get("lstm_layer_norm_epsilon", 1e-3),
            lstm_dropout=pred_cfg.get("lstm_dropout", 0.3),
            # Joiner
            joiner_activation=joiner_cfg.get("activation", "relu"),
            # Training
            learning_rate=training_cfg.get("learning_rate", 5e-4),
            adam_betas=tuple(training_cfg.get("adam_betas", [0.9, 0.999])),
            adam_eps=training_cfg.get("adam_eps", 1e-8),
            warmup_steps=training_cfg.get("warmup_steps", 10000),
            rnnt_loss_reduction=training_cfg.get("rnnt_loss_reduction", "sum"),
            rnnt_loss_clamp=training_cfg.get("rnnt_loss_clamp", 1.0),
            rnnt_loss_chunk=training_cfg.get("rnnt_loss_chunk", "batch"),
            checkpoint_encoder_layers=training_cfg.get("checkpoint_encoder_layers", False),
            rnnt_group_numel_limit=float(
                training_cfg.get("rnnt_group_numel_limit", 2.5e8)
            ),
            rnnt_group_max_b=int(training_cfg.get("rnnt_group_max_b", 8)),
            # Data — augmentation
            spec_aug_freq_mask_param=aug_cfg.get("freq_mask_param", 27),
            spec_aug_time_mask_param=aug_cfg.get("time_mask_param", 100),
            spec_aug_time_mask_prob=aug_cfg.get("time_mask_prob", 0.2),
            # Data — spectrogram
            sample_rate=data_cfg.get("sample_rate", 16000),
            n_fft=data_cfg.get("n_fft", 400),
            n_mels=data_cfg.get("n_mels", 80),
            hop_length=data_cfg.get("hop_length", 80),
            # Data — loading
            max_token_limit=data_cfg.get("max_token_limit", 1000),
            max_padded_frames=data_cfg.get("max_padded_frames"),
            num_workers=data_cfg.get("num_workers", 32),
            prefetch_factor=data_cfg.get("prefetch_factor", 2),
            train_subset=data_cfg.get("train_subset", "train-clean-100"),
            val_subset=data_cfg.get("val_subset", "dev-clean"),
            test_subset=data_cfg.get("test_subset", "test-clean"),
            # Transcript protocol
            transcript_suffix=data_cfg.get("transcript_suffix", "-ph"),
            strip_spaces=data_cfg.get("strip_spaces", False),
            # RNNT kernel overflow guard (float(): PyYAML may hand back a str)
            rnnt_numel_limit=float(data_cfg.get("rnnt_numel_limit", 1.9e9)),
            rnnt_frames_per_char=float(data_cfg.get("rnnt_frames_per_char", 3.0)),
            # Decoding
            beam_width=decoding_cfg.get("beam_width"),
            freeze_input_and_first_layer=training_cfg.get("freeze_input_and_first_layer", False),
            phone69_batching=data_cfg.get("phone69_batching"),
            global_batch_seed=(config.get("seed", 42)
                               if config.get("trainer", {}).get("split_phone69_batches")
                               and data_cfg.get("phone69_mel_cache") else None),
        )

    # ------------------------------------------------------------------
    # Mel spectrogram (lazy init on CPU — not registered as submodule)
    # ------------------------------------------------------------------
    def _get_mel_transform(self):
        if self._mel_transform is None:
            # This DataLoader cache stays on CPU and is rebuilt from the config.
            object.__setattr__(self, "_mel_transform", torchaudio.transforms.MelSpectrogram(**self._mel_kwargs))
        return self._mel_transform

    # ------------------------------------------------------------------
    # Label extraction
    # ------------------------------------------------------------------
    def _extract_labels(self, samples: List):
        targets = [
            encode_transcript(self.tokenizer, sample[2], self.strip_spaces)
            for sample in samples
        ]
        lengths = torch.tensor([len(elem) for elem in targets]).to(dtype=torch.int32)
        targets = (
            torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(elem) for elem in targets],
                batch_first=True,
                padding_value=self.padding_idx,
            )
            .to(dtype=torch.int32)
        )
        return targets, lengths

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------
    def _batch_features(self, samples: List, pipeline, *, test=False):
        cached = self.word_mel_cache_dir or (self.phone69_mel_cache and not test)
        if cached:
            # Cached frames already include the log transform and normalization.
            # Retain FP32 for stochastic masking, then autocast in the encoder.
            features = [sample[0] for sample in samples]
            pipeline = pipeline[2:]
        else:
            mel = self._get_mel_transform()
            features = [mel(sample[0].squeeze()).transpose(1, 0) for sample in samples]
        lengths = torch.tensor([feat.size(0) for feat in features], dtype=torch.int32)
        batch = torch.nn.utils.rnn.pad_sequence(features, batch_first=True)
        batch = pipeline(batch.float() if cached else batch)
        if self.sequence_mode == "offline":
            batch = self._mask_feature_padding(batch, lengths)
        return batch, lengths

    def _train_extract_features(self, samples: List):
        return self._batch_features(samples, self.train_data_pipeline)

    def _valid_extract_features(self, samples: List, *, test=False):
        return self._batch_features(samples, self.valid_data_pipeline, test=test)

    @staticmethod
    def _mask_feature_padding(features, lengths):
        valid = torch.arange(features.size(1), device=features.device)[None, :] < lengths.to(features.device)[:, None]
        return features.masked_fill(~valid[:, :, None], 0.0)

    # ------------------------------------------------------------------
    # Collate functions
    # ------------------------------------------------------------------
    def _train_collate_fn(self, samples: List):
        features, feature_lengths = self._train_extract_features(samples)
        targets, target_lengths = self._extract_labels(samples)
        return Batch(features, feature_lengths, targets, target_lengths)

    def _valid_collate_fn(self, samples: List, *, test=False):
        features, feature_lengths = self._valid_extract_features(samples, test=test)
        targets, target_lengths = self._extract_labels(samples)
        return Batch(features, feature_lengths, targets, target_lengths)

    def _test_collate_fn(self, samples: List):
        return self._valid_collate_fn(samples, test=True), [sample[2] for sample in samples]

    # ------------------------------------------------------------------
    # Training / validation / test step
    # ------------------------------------------------------------------
    def _step(self, batch: Batch, batch_idx: int, step_type: str):
        if batch is None:
            return None
        if self.decoder_type == "ctc":
            logits, lengths = self.model(batch.features, batch.feature_lengths)
            nll = ctc_loss_per_utterance(self.loss, logits, lengths, batch.targets, batch.target_lengths)
            loss = self._gate_loss(nll, batch.target_lengths) if self.has_gate else nll.sum()
            self.log(f"Losses/{step_type}_loss", nll.mean(), on_step=True, on_epoch=True,
                     batch_size=batch.targets.size(0))
            return loss

        prepended_targets = batch.targets.new_empty(
            [batch.targets.size(0), batch.targets.size(1) + 1]
        )
        prepended_targets[:, 1:] = batch.targets
        prepended_targets[:, 0] = self.blank_idx
        prepended_target_lengths = batch.target_lengths + 1

        if self.rnnt_loss_chunk == "joint":
            loss = self._grouped_joint_loss(batch, prepended_targets, prepended_target_lengths)
            auxiliary_losses = {}
        else:
            loss, auxiliary_losses = self._full_joint_loss(batch, prepended_targets, prepended_target_lengths)
        # Weight epoch averages by utterances, including unequal DDP tails.
        bsz = batch.targets.size(0)
        distributed = self.global_batch_seed is not None and self._trainer is not None and self.trainer.world_size > 1
        self.log(
            f"Losses/{step_type}_loss",
            loss / bsz,
            on_step=True,
            on_epoch=True,
            batch_size=bsz,
            sync_dist=distributed,
        )
        # Keep validation checkpoint selection on the same RNN-T criterion as WWZip.
        for name, values in auxiliary_losses.items():
            self.log(f"Losses/{step_type}_{name}", values.mean(), batch_size=bsz)
            loss = loss + values.sum()
        # DDP averages gradients. Restore the summed-loss update of one
        # global batch, without scaling the displayed per-utterance loss.
        return loss * self.trainer.world_size if distributed and step_type == "train" else loss

    def _grouped_joint_loss(self, batch, prepended_targets, prepended_target_lengths):
        """Bound joint lattice memory without splitting the encoder batch, BN or policy baseline."""
        source, src = self.model.transcribe(batch.features, batch.feature_lengths)
        pred, pred_len, _ = self.model.predict(prepended_targets, prepended_target_lengths, None)
        src = src.clamp_max(source.size(1)).int()
        tgt = batch.target_lengths.int()
        # Ordinary batches stay on the original fast path, without a device sync.
        b, t, u = source.size(0), source.size(1), pred.size(1)
        if b <= self.rnnt_group_max_b and b * t * u * (self.blank_idx + 1) <= self.rnnt_group_numel_limit:
            logits, _, _ = self.model.join(source, src, pred, pred_len)
            with torch.autocast(device_type=source.device.type, enabled=False):
                self.last_rnnt_dtypes = (logits.dtype, torch.float32)
                loss = self.loss(logits.float(), batch.targets, src, tgt)
                return self._gate_loss(loss, tgt) if self.has_gate else loss
        times, labels = torch.stack((src, tgt)).tolist()
        groups = self._pack_groups(times, labels, self.blank_idx + 1)

        losses = []
        for lo, hi in groups:
            t, u = max(times[lo:hi]), max(labels[lo:hi])
            args = (source[lo:hi, :t], src[lo:hi], pred[lo:hi, :u + 1], pred_len[lo:hi])
            if torch.is_grad_enabled() and len(groups) > 1:
                logits, _, _ = checkpoint(self.model.join, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                logits, _, _ = self.model.join(*args)
            with torch.autocast(device_type=source.device.type, enabled=False):
                self.last_rnnt_dtypes = (logits.dtype, torch.float32)
                losses.append(self.loss(logits.float(), batch.targets[lo:hi, :u].contiguous(), src[lo:hi], tgt[lo:hi]))
        if self.has_gate:
            return self._gate_loss(torch.cat(losses), tgt)
        return torch.stack(losses).sum()

    def _full_joint_loss(self, batch, prepended_targets, prepended_target_lengths):
        auxiliary_losses = {}
        if self.control_kind == "tadastride" or self.auxiliary is not None:
            if self.control_kind == "tadastride":
                encoded, src_lengths, penalty = self.model.transcriber.forward_with_penalty(
                    batch.features, batch.feature_lengths)
                auxiliary_losses["score"] = penalty
            else:
                encoded, src_lengths = self.model.transcribe(batch.features, batch.feature_lengths)
                aed, ctc = self.auxiliary(encoded, src_lengths, batch.targets, batch.target_lengths)
                auxiliary_losses = {"aed": 0.3 * aed, "ctc": 0.3 * ctc}
            prediction, pred_lengths, _ = self.model.predict(prepended_targets, prepended_target_lengths, None)
            output, src_lengths, _ = self.model.join(encoded, src_lengths, prediction, pred_lengths)
        else:
            output, src_lengths, _, _ = self.model(
                batch.features, batch.feature_lengths, prepended_targets, prepended_target_lengths)

        # Clamp source lengths to output time dimension
        max_time = output.size(1)
        src_lengths = torch.clamp(src_lengths, max=max_time).to(torch.int32)
        target_lengths = batch.target_lengths.to(torch.int32)

        # The torchaudio transducer kernel cannot consume BF16 logits. Keep
        # the dynamic program and the Gate7 policy objective in FP32 even
        # when Lightning autocasts the encoder, predictor and joiner.
        with torch.autocast(device_type=output.device.type, enabled=False):
            joiner_dtype = output.dtype
            output = output.float()
            self.last_rnnt_dtypes = (joiner_dtype, output.dtype)
            loss = self._rnnt_loss(output, batch.targets, src_lengths, target_lengths)
        return loss, auxiliary_losses

    def _gate_loss(self, loss, target_lengths):
        """Keep the selector's policy gradient for either per-utterance loss."""
        from conformer_rnnt.compression.coverage_gate import gate_objective
        policies = []
        for stage in self._gate_modules:
            if stage.policy_log_prob is not None:
                policies.append(stage.policy_log_prob)
                stage.policy_log_prob = None
        if not policies:
            return loss.sum()
        return gate_objective(loss, target_lengths, torch.stack(policies).sum(0),
                              distributed=self.global_batch_seed is not None and torch.distributed.is_initialized())

    def _rnnt_loss(self, output, targets, src_lengths, target_lengths):
        """RNNT loss — batched, per-sample, or grouped calls (``rnnt_loss_chunk``).

        All modes are exactly equivalent under ``reduction="sum"``: the DP
        never enters padded frames, so cropping changes nothing.

        NOTE: the torchaudio rnnt_loss op (v2.6.0, compute.cu) requires
        ``logits.size(1) == max(logit_lengths)``, ``logits.size(2) ==
        max(target_lengths) + 1`` and ``targets.size(1) == max(target_lengths)``
        *strictly*, and requires a contiguous logits tensor (compute.cu:39).
        Every non-batch call therefore crops to the max lengths *within its
        group* — the op handles per-sample lengths internally.

        Perf: crop bounds come from a single ``.tolist()`` — indexing CUDA
        scalars with ``int()`` per sample would drain the GPU queue once per
        sample and serialize the whole step on host<->device syncs.
        """
        mode = self.rnnt_loss_chunk
        if mode == "batch":
            loss = self.loss(output, targets, src_lengths, target_lengths)
            if not self.has_gate:
                return loss
            return self._gate_loss(loss, target_lengths)

        t_list = src_lengths.tolist()
        u_list = target_lengths.tolist()

        if mode == "sample":
            ranges = [(i, i + 1) for i in range(output.size(0))]
        elif mode == "group":
            order = sorted(range(len(t_list)), key=lambda i: (t_list[i], u_list[i]))
            ranges = self._pack_groups([t_list[i] for i in order],
                                       [u_list[i] for i in order],
                                       output.size(3))
            # Reorder so each group is a contiguous slice (index_select copy
            # is order-invariant for a summed loss; autograd scatters back).
            order_t = torch.tensor(order, device=output.device, dtype=torch.long)
            output = output.index_select(0, order_t)
            targets = targets.index_select(0, order_t)
            src_lengths = src_lengths.index_select(0, order_t)
            target_lengths = target_lengths.index_select(0, order_t)
            t_list = src_lengths.tolist()
            u_list = target_lengths.tolist()
        else:
            raise ValueError(f"unknown rnnt_loss_chunk mode: {mode!r}")

        losses = [
            self.loss(
                output[lo:hi, : max(t_list[lo:hi]),
                       : max(u_list[lo:hi]) + 1].contiguous(),
                targets[lo:hi, : max(u_list[lo:hi])].contiguous(),
                src_lengths[lo:hi],
                target_lengths[lo:hi],
            )
            for lo, hi in ranges
        ]
        return torch.stack(losses).sum()

    def _pack_groups(self, t_list, u_list, vocab):
        """Greedy-pack T-sorted samples into contiguous [lo, hi) ranges with
        group_size x max_T x (max_U+1) x V under ``rnnt_group_numel_limit``
        (and at most ``rnnt_group_max_b`` samples per group). The limit keeps
        every multi-sample op call far below the numel regime where the
        torchaudio 2.6 kernel has shown illegal memory access. A sample that
        alone exceeds the limit stays in its own single-sample group."""
        n = len(t_list)
        ranges = []
        start = 0
        for end in range(1, n + 1):
            t_g = max(t_list[start:end])
            u_g = max(u_list[start:end]) + 1
            over = (
                (end - start) * t_g * u_g * vocab > self.rnnt_group_numel_limit
                or (end - start) > self.rnnt_group_max_b
            )
            if over and end - start > 1:
                # sample end-1 pushed the window over — close the group
                # before it and let it start the next one
                ranges.append((start, end - 1))
                start = end - 1
        ranges.append((start, n))
        return ranges

    # ------------------------------------------------------------------
    # Hooks
    # ------------------------------------------------------------------
    def on_save_checkpoint(self, checkpoint):
        checkpoint["decoder_type"] = self.decoder_type
        if self.sequence_mode == "offline":
            checkpoint["offline_native_definition"] = self.offline_native_definition
        if self.tokenizer_type == "phone69":
            checkpoint["phone69_tokenizer"] = {
                "fingerprint": self.tokenizer.fingerprint,
                "tokens": list(self.tokenizer.tokens),
            }
        elif self.tokenizer_type == "word_bpe":
            checkpoint["word_bpe_tokenizer"] = {"fingerprint": self.tokenizer.fingerprint}

    def validate_tokenizer_checkpoint(self, checkpoint):
        # All checkpoints predating the decoder field were RNN-T.
        if checkpoint.get("decoder_type", "rnnt") != self.decoder_type:
            raise ValueError(f"Checkpoint decoder does not match model.decoder={self.decoder_type}")
        if self.tokenizer_type == "word_bpe":
            metadata = checkpoint.get("word_bpe_tokenizer") or {}
            if metadata.get("fingerprint") != self.tokenizer.fingerprint:
                raise ValueError("Checkpoint word BPE vocabulary is missing or differs from the configured model")
        if self.tokenizer_type == "phone69":
            metadata = checkpoint.get("phone69_tokenizer") or {}
            if metadata.get("fingerprint") != self.tokenizer.fingerprint:
                raise ValueError(
                    "Checkpoint phone69 vocabulary is missing or differs from the configured inventory. "
                    "SPM checkpoints cannot be resumed as fixed phone69 checkpoints."
                )

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Older single-process runs serialized these two preprocessing buffers.
        for key in ("_mel_transform.spectrogram.window", "_mel_transform.mel_scale.fb"):
            state_dict.pop(prefix + key, None)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def on_load_checkpoint(self, checkpoint):
        self.validate_tokenizer_checkpoint(checkpoint)
        definition = checkpoint.get("offline_native_definition")
        saved_positions = (definition or {}).get("position_encoding", "none")
        expected_positions = (self.offline_native_definition or {}).get("position_encoding", "none")
        if saved_positions != expected_positions:
            raise ValueError(
                f"Checkpoint offline position_encoding={saved_positions!r} differs from "
                f"model.position_encoding={expected_positions!r}"
            )
        if (self.sequence_mode == "offline" or (definition or {}).get("version") == 3) and definition != self.offline_native_definition:
            if self.control_kind or (definition or {}).get("version") == 3:
                raise ValueError("Checkpoint does not match the paper-control encoder definition")
            raise ValueError("Checkpoint does not match the offline natural-compression definition")

    def configure_optimizers(self):
        return (
            [self.optimizer],
            [{"scheduler": self.warmup_lr_scheduler, "interval": "step"}],
        )

    def forward(self, batch: Batch):
        if self.decoder_type == "ctc":
            paths = self.model.decode(batch.features.to(self.device), batch.feature_lengths.to(self.device))
            return self.tokenizer.decode(paths[0])
        # beam_width=0 → greedy: RNNTBeamSearch with width=1 is the greedy
        # path and serves as the lossless oracle for speculative decoding.
        # beam_width>0 → standard beam search at the given width.
        width = 1 if self.beam_width == 0 else self.beam_width
        decoder = RNNTBeamSearch(self.model, self.blank_idx)
        hypotheses = decoder(
            batch.features.to(self.device),
            batch.feature_lengths.to(self.device),
            width,
        )
        return post_process_hypos(hypotheses, self.sp_model)[0][0]

    def training_step(self, batch: Batch, batch_idx: int):
        return self._step(batch, batch_idx, "train")

    def validation_step(self, batch: Batch, batch_idx: int):
        return self._step(batch, batch_idx, "val")

    def test_step(self, batch_tuple, batch_idx: int):
        return self._step(batch_tuple[0], batch_idx, "test")

    # ------------------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------------------
    def _dataset(self, subset, *, test=False):
        if self.phone69_mel_cache and not test:
            from conformer_rnnt.mel_cache import CachedPhoneMel

            cache = self.phone69_mel_cache
            return CachedPhoneMel(
                cache["root"], Path(self.librispeech_path) / cache["manifest_dir"],
                subset, self._stats_path, self._mel_kwargs, Path(self.librispeech_path) / FOLDER_IN_ARCHIVE,
            )
        if self.word_mel_cache_dir:
            from conformer_rnnt.mel_cache import CachedWordMel

            return CachedWordMel(
                self.word_mel_cache_dir, Path(self.librispeech_path) / self.word_manifest_dir,
                subset, self._stats_path, self._mel_kwargs,
            )
        return LIBRISPEECH(
            self.librispeech_path, url=subset, transcript_suffix=self.transcript_suffix,
            word_manifest_dir=self.word_manifest_dir,
        )

    def _global_batch_sampler(self, dataset, *, shuffle):
        if self.global_batch_seed is None:
            return None
        return split_phone69_batches(dataset, self.trainer.global_rank, self.trainer.world_size,
                                     self.global_batch_seed, shuffle=shuffle)

    def train_dataloader(self):
        # One CustomDataset per subset (batches never mix subsets), then concat
        local_limit = (self.phone69_batching or {}).get("per_rank_token_limit")
        if local_limit and local_limit * self.trainer.world_size != self.max_token_limit:
            raise ValueError("Per-rank Phone69 budget times world size must equal max_token_limit")
        subsets = []
        for subset in self.train_subsets:
            part = CustomDataset(
                self._dataset(subset),
                max_token_limit=local_limit or self.max_token_limit,
                min_shard_batch=(self.trainer.world_size
                                 if self.global_batch_seed is not None and not local_limit else 1),
                phone69_batching=self.phone69_batching,
                sp_model=self.sp_model,
                rnnt_vocab=0 if self.decoder_type == "ctc" else self.blank_idx + 1,
                max_padded_frames=self.max_padded_frames,
                strip_spaces=self.strip_spaces,
                frames_per_char=self.rnnt_frames_per_char,
                numel_limit=self.rnnt_numel_limit,
                hop_length=self._mel_kwargs["hop_length"],
                encoder_stride=self.encoder_stride,
            )
            if local_limit:
                part.batches = phone69_rank_batches(part.batches, self.trainer.global_rank, self.trainer.world_size)
            subsets.append(part)
        # Construct the concatenation after splitting so its cumulative sizes
        # count global steps. All ranks shuffle the same group indices.
        dataset = torch.utils.data.ConcatDataset(subsets)
        if local_limit:
            sampler = torch.utils.data.DistributedSampler(
                dataset, num_replicas=1, rank=0, shuffle=True, seed=self.global_batch_seed,
            )
        else:
            sampler = self._global_batch_sampler(dataset, shuffle=True)
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=None,
            collate_fn=self._train_collate_fn,
            num_workers=self.num_workers,
            sampler=sampler,
            shuffle=self.global_batch_seed is None,
            pin_memory=True,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            persistent_workers=True if self.num_workers > 0 else False,
        )

    def val_dataloader(self):
        # Pin validation independently of the training budget and optional duration bucketing.
        validation_limit = (self.phone69_batching or {}).get("validation_token_limit", self.max_token_limit)
        dataset = torch.utils.data.ConcatDataset(
            [
                CustomDataset(
                    self._dataset(subset),
                    max_token_limit=validation_limit,
                    min_shard_batch=self.trainer.world_size if self.global_batch_seed is not None else 1,
                    sp_model=self.sp_model,
                    rnnt_vocab=0 if self.decoder_type == "ctc" else self.blank_idx + 1,
                    max_padded_frames=self.max_padded_frames,
                    strip_spaces=self.strip_spaces,
                    frames_per_char=self.rnnt_frames_per_char,
                    numel_limit=self.rnnt_numel_limit,
                    hop_length=self._mel_kwargs["hop_length"],
                    encoder_stride=self.encoder_stride,
                )
                for subset in self.val_subsets
            ]
        )
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=None,
            collate_fn=self._valid_collate_fn,
            sampler=self._global_batch_sampler(dataset, shuffle=False),
            num_workers=self.num_workers,
            pin_memory=True,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            persistent_workers=True if self.num_workers > 0 else False,
        )

    def test_dataloader(self):
        # Preserve the paper's FP32 evaluation from the original phone test audio.
        dataset = torch.utils.data.ConcatDataset([self._dataset(subset, test=True) for subset in self.test_subsets])
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            collate_fn=self._test_collate_fn,
        )
