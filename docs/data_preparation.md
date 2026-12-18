# Preparing LibriSpeech and fixed Phone69 labels

Keep the repository and dataset separate. The existing server recipes use these paths:

```text
/test21/conformer-rnnt-asr/                 Git checkout
/test21/librispeech/LibriSpeech/<subset>/   Downloaded audio and chapter labels
/test21/librispeech/global_stats.json      Feature normalization statistics
```

Synchronize source code with Git before running these commands. Download audio on the target machine from [OpenSLR SLR12](https://www.openslr.org/12/); do not copy another machine's audio tree. The archive downloader and Phone69 distributor use the Python standard library. The optional English indexer also needs SoundFile and SentencePiece.

## Download audio

From the repository root, prepare the four subsets used by the current 460-hour experiments:

```bash
python3 scripts/data/download_librispeech.py \
  --dataset-root /test21/librispeech \
  --subsets train-clean-100 train-clean-360 dev-clean test-clean
```

For the full original LibriSpeech audio collection, also include `train-other-500`, `dev-other`, and `test-other`. OpenSLR lists `https://openslr.magicdatatech.com/resources/12/` as a Chinese mirror; it can be selected with `--base-url`. The downloader verifies the original SHA-256 checksums before publishing an extracted subset and supports resuming a partial download.

An HTTP response containing a campus login page is not a successful dataset download. Complete the target machine's network authentication before starting a download job.

## English transcripts for 960h

The [CTC recipe](../configs/server_word_960h_offline_stride4_dim152_ctc.yaml) combines `train-clean-100`, `train-clean-360` and `train-other-500`. It reads official `<speaker>-<chapter>.trans.txt` with an empty transcript suffix, lowercases English and retains word boundaries and apostrophes. Leave the `-ph` files untouched. The [original 960h SentencePiece model](../assets/tokenizers/spm_bpe_4000_word_960h.model) comes from commit `8900724dd3b5d89903e5eeabd9fa3ab5e78c0895`. It has 4,000 pieces. Both CTC and RNN-T use blank ID 4000. This recipe uses the same 16 kHz, 80-bin Mel frontend and normalization statistics as the 460h experiments.

From the repository root, after downloading the seven archives, prepare English manifests with the following command.

```bash
python -m scripts.data.prepare_word --dataset-root /test21/librispeech
```

The command matches chapter IDs one-to-one, checks the expected count for each subset and reads each FLAC header for channel count, sample rate and duration. It requires the normalized reference to round-trip through the vocabulary without unknown pieces. It publishes `word_960h/<subset>.jsonl` with absolute audio paths, lowercase text, sample counts, durations and piece counts. The adjacent JSON contains counts and hashes. Regenerate these indexes if you move the corpus. Both 960h recipes use the same original FLACs and checked indexes.

### Pure CTC

Set `model.decoder` to `ctc` for an offline encoder with a framewise linear classifier. The stride-4 recipe runs 10 Conformer layers at width 152 and retains the encoder's 256-dimensional normalized output. The classifier maps it to 4,001 logits per step. CTC uses the valid lengths after encoding. The training objective sums FP32 CTC negative log likelihoods and logs their per-utterance mean. A target needs one extra frame per adjacent duplicate. Impossible alignments report an error instead of silently losing supervision.

Indexed batches group similar audio lengths. Each batch has at most 48,000 padded Mel frames and 5,000 BPE targets. With `decoding.beam_width` set to 0, greedy CTC merges consecutive repeated IDs, removes blank and decodes the remaining pieces without a language model. Checkpoints from the [RNN-T recipe](../configs/server_word_960h_offline_stride4_dim152.yaml) use a different head and cannot resume CTC. Existing configurations without `model.decoder` continue to use RNN-T.

To start a fresh CTC run once all seven indexes are ready, use the following command from the repository root.

```bash
python train.py configs/server_word_960h_offline_stride4_dim152_ctc.yaml
```

The word recipe validates on both development splits. Evaluation defaults to `test-other`. Use `--subset` to score one of `dev-clean`, `dev-other`, `test-clean` or `test-other` separately. The following command evaluates a matching CTC Word-BPE checkpoint on the harder test split.

```bash
python eval.py configs/server_word_960h_offline_stride4_dim152_ctc.yaml \
  --checkpoint /path/to/ctc.ckpt --subset test-other --metric wer \
  --out /path/to/word_test_other.csv
```

WER counts decoded words across the corpus. Phone69 checkpoints and PER remain separate. Preparing data does not launch training.

### Four-layer CTC with projected Gate7 and extrema attention

The [960h Gate7 recipe](../configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_s42_e50.yaml) starts from scratch with the same 4,000 English pieces and blank ID 4000. It projects each 80-bin Mel frame to width 256. A single seven-frame gate follows this projection with stride 1. The shared 64-unit network has independent 16-unit heads for center scores and pooling weights. The gate budgets 75% of the cosine extrema, rounded to the nearest integer and raised if required by coverage anchors. All frames contribute to weighted pooling around the nearest retained center. Actual output lengths depend on the input.

Each of the four Conformer layers recomputes natural extrema for key and value pooling while keeping one query per incoming frame. CTC uses the lengths returned by the gate. The stride-4 alignment bound does not apply to this recipe. Evaluation uses greedy word-level WER. Use the same YAML for training and decoding.

```bash
python train.py configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_s42_e50.yaml
```

### Sinusoidal positions for the four-layer encoder

The [sinusoidal experiment](../configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_sinusoidal_l4_d256_ctc_bf16_f192k_ssd_batched_s42_earlystop.yaml) starts from scratch in its own directory with the cached BF16 training settings below. It follows the [four-layer LibriSpeech reference implementation](https://github.com/hannabdul/etf4asr/blob/main/models/model/conformer_model.py#L102-L111). Set `model.position_encoding` to `sinusoidal` to add fixed sine and cosine vectors once after Gate7 and before the first Conformer layer. Positions start at zero on the compressed sequence. The encoder applies `model.dropout` to the sum and zeros padded frames. The position vectors add no trainable parameters.

The same option works after fixed-stride reduction in the offline Conformer. Omit the option or set it to `none` for older checkpoints. Training and evaluation check the setting on load. For a matched comparison keep the same position encoding, front end and training settings when switching between full and segmented attention.

### Relative positions in original Mel frames

The [Gate7 RoPE recipe](../configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_rope_mel_l4_d256_ctc_bf16_f192k_ssd_batched_s42_earlystop.yaml) sets `model.position_encoding` to `rope_mel` and starts a separate 960h run from scratch. It keeps the four layers, 256 channels, 8 heads, 75% extrema candidate budget, BF16 batch limits and early stopping settings. The parameter count stays at 7,323,683.

Gate7 passes the original index of each retained center to every attention layer. One index step is a 10 ms Mel hop. Each layer forms its own extrema segments. It rotates each projected query at its center index and each projected key at the arithmetic mean of the center indices in its segment, including fractional positions. The query–key dot product therefore depends on relative time. Values, segment length bias and CTC lengths are unchanged. The encoder applies no additive input positions in this mode.

For Gate7 with Mel-time RoPE, use one projected Gate7 stage and an even head dimension. Omit `model.segment_attention` for full attention. Each retained center then supplies a query, key and value, and its original Mel index determines both query and key rotations. Use the same position and attention settings for evaluation and resume. Checkpoints from the `none` and `sinusoidal` runs are incompatible with this recipe. For evaluation from original FLACs, omit `data.word_mel_cache_dir` while keeping `model.position_encoding: rope_mel`.

The [Gate7 D128](../configs/server_word_960h_projected_gate7_h64_c75_full_attention_rope_mel_l4_d128_ctc_bf16_f192k_t10k_s42_e80.yaml) and [stride-4 D168](../configs/server_word_960h_stride4_full_attention_rope_mel_l4_d168_ctc_bf16_f192k_t10k_s42_e80.yaml) recipes use four full-attention Conformer layers, four heads, FFN width 512 and a 256-channel encoder output. The baseline stacks four 42-channel projections. Its width targets a similar 30-second encoder and compression MAC budget at an assumed Gate7 retention near 30%. Recompute the comparison with the trained gate's observed retention. Both runs start from scratch for 80 epochs with no early stopping. Each batch allows up to 10,000 BPE targets and 192,000 padded Mel frames.

The eight-layer [Gate7 D128](../configs/server_word_460h_projected_gate7_h64_c75_full_attention_rope_mel_l8_d128_ctc_bf16_f192k_t10k_s42_e80.yaml) and [stride-4 D160](../configs/server_word_460h_stride4_full_attention_rope_mel_l8_d160_ctc_bf16_f192k_t10k_s42_e80.yaml) runs train from scratch for 80 epochs on `train-clean-100` and `train-clean-360`. They select checkpoints on `dev-clean` and evaluate on `test-clean`. Both reuse the same 4,000-piece vocabulary and read only the selected clean splits from the shared 960h index and Mel cache.

For the eight-layer comparison, choose the closest stride width using the [30-second encoder and compression budget](phone69_fixed_duration_macs.md). On all 2,703 dev-clean utterances, the first Gate7 validation checkpoint (step 500, SHA-256 `b6c4680089ebeeb15d1cb30edb4d5f6ca4b9b8c39e6fa54960e6b3933a183532`) kept 579,798 of 1,941,719 frames. This projects to 896 frames for 3,001 Mel frames. The batched dual-head gate adds adjacent cosine dots, a shared 896-to-64 projection per frame, two 64-to-16-to-1 heads (3,001 weight inputs and 2,001 padded score slots), and a 128-channel weighted sum over input frames.

The resulting estimate is 4.612 GMAC for Gate7. With four heads and even RoPE head dimensions, widths must be multiples of eight. Stacking four 40-channel projections gives D160 at 4.559 GMAC (−1.14%). The [D168 pilot](../configs/server_word_460h_stride4_full_attention_rope_mel_l8_d168_ctc_bf16_f192k_t10k_s42_e80.yaml) cost 4.844 GMAC (+5.03%) and was stopped. The CTC output projection adds 0.918 GMAC to Gate7 and 0.769 GMAC to either stride model, outside the encoder budget. These estimates fix the training design. Recompute retention and MACs on the final checkpoint before reporting results.

### Fixed stride-4 baseline with full attention

The [960h full-attention baseline](../configs/server_word_960h_stride4_full_attention_rope_mel_l4_d256_ctc_bf16_f192k_ssd_s42_earlystop.yaml) starts from scratch. Each 80-bin Mel frame projects to 64 channels. Stacking four consecutive projections gives 256 channels at ceil(T/4) steps. Zero padding completes the last stack. Its position is the mean index of the real frames in that stack. Each of the four layers uses the same Mel-time RoPE convention for all queries and keys. All valid steps supply keys and values, with no Gate7 or segment pooling. The model has 7,191,457 parameters.

The data, BF16 training, batch limits, seed, early stopping and greedy CTC decoding match the projected Gate7 experiment. Comparing these two runs measures the combined effect of the front end and attention changes. To isolate pooling as in [Wu et al., Interspeech 2026, Tables 1–4](https://www.isca-archive.org/interspeech_2026/wu26k_interspeech.pdf#page=3), keep the same front end and vary only the attention mechanism.

### Larger batches with BF16 mixed precision

The [BF16 training recipe](../configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_bf16_f192k_s42_e50.yaml) starts a separate 50-epoch 960h experiment with the same Gate7 and four-layer CTC architecture. It needs a BF16-capable accelerator. Each batch is bounded by 192,000 padded Mel frames and 20,000 target pieces. The fourfold budget increase is paired with 1,250 warmup updates, validation every 500 steps and training checkpoint selection every 125 steps. These intervals approximately preserve the original amount of audio between events. The peak Adam learning rate remains 0.0005.

Gate7 applies its shared seven-frame linear weights as a temporal convolution in BF16. CTC log probabilities and the loss use FP32. The FP32 and BF16 recipes have separate output directories and compatible model weights. Their batch composition, update counts and numerical trajectories differ. Compare completed epochs or the number of utterances processed when checking training progress.

```bash
python train.py configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_bf16_f192k_s42_e50.yaml
```

### Continue BF16 training until validation loss plateaus

The [early stopping recipe](../configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_bf16_f192k_s42_earlystop.yaml) resumes the BF16 run from its validation `checkpoints/last.ckpt` and writes to a separate directory. The checkpoint restores the model, Adam state, warmup scheduler and step counters. A restart during an epoch can change the shuffled batch order. When restarting this continuation again, set `paths.from_checkpoint` to its own latest checkpoint to restore early stopping progress too.

There is no epoch or optimizer-step cap. Each validation measures mean per-utterance CTC loss on dev-clean and dev-other together. A decrease greater than 0.01 from the best qualifying loss resets patience. Training stops after 18 consecutive checks without such a decrease, or on non-finite validation loss. At 1,815 batches per full epoch, validation runs at batches 500, 1000 and 1500. Early stopping starts with the first validation in this continuation. Use the lowest validation-loss model for decoding and the last checkpoint for recovery.

### Local Mel cache and batched Gate7

The [cached BF16 continuation](../configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_bf16_f192k_ssd_batched_s42_earlystop.yaml) uses the same data, model weights, optimizer, batch budgets and early stopping rule. The cached run now resumes from its own `checkpoints/last.ckpt` so the early stopping counter and top two validation checkpoints carry over. Its `min_delta` is 0.1. A drop greater than 0.1 from the best qualifying validation loss resets the 18-check counter. Checkpoint ranking still uses the raw validation loss. For a first migration to a new cache run, set `paths.from_checkpoint` to the preceding run’s latest checkpoint.

From the repository root, build the cache on the same node that will train the model. Set the directory to the same value in the preparation command and `data.word_mel_cache_dir`.

```bash
recipe=configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_l4_d256_ctc_bf16_f192k_ssd_batched_s42_earlystop.yaml
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.data.cache_word_mel "$recipe" --cache-dir /tmp/whd-librispeech-960h-mel-v1 --workers 8
python train.py "$recipe"
```

The seven splits need about 53 GiB of local scratch space. The builder reads source FLACs once, applies Mel extraction, piecewise log and global normalization, and stores contiguous BF16 frames in shards of up to 1,024 utterances. Each split also has a local copy of its verified word index. An interrupted build can be resumed with the same command. The builder verifies SHA-256 before reusing shards and publishes a completion marker per split. The manifest digest, statistics digest, transform version and Mel parameters identify each cache. The local scratch directory can disappear when the instance is replaced. Rebuild it before resuming. Original audio, indices and training checkpoints remain on persistent storage.

Loaders memory-map these shards. SpecAugment stays random and is applied after padding. The storage precision matches the first autocast projection. For full-precision evaluation on original audio, use the uncached configuration with the new checkpoint. Cached inputs and stochastic training trajectories need not be bitwise identical across different precision or execution settings.

For a single projected Gate7 stage, `model.compression.execution_backend: batched` computes the greedy coverage chain and candidate budget on the tensor device. The encoder reads one scalar to trim the padded Gate7 bank before convolution and normalization. Each attention layer uses a shape-derived upper bound on natural segments and assigns zero probability to empty slots. There is no per-layer host read of the segment count. The reference path remains available for tracing indices and for the Metal gate.

## Prepare Phone69 chapter labels

The official audio archives contain English text, not the Phone69 references used in these experiments. The original `extract_ph.py` in the Emformer project distributed existing flat MFA-derived labels into chapter files; it did not generate new phonemes. Use the original labels, rather than substituting a new G2P or forced-alignment run.

Keep the flat source files outside Git, for example:

```text
/home/handongwu/datasets/phone69_sources/
  train_clean_100/phone69.trans.txt
  train_clean_360/phone69.trans.txt
  dev_clean/phone69.trans.txt
  test_clean/phone69.trans.txt
  dev_other/phone69
  test_other/phone69
```

The audited source hashes and counts are recorded in [phone69_sources.json](../scripts/data/phone69_sources.json). Explicit permission to transfer the original label files does not permit copying the audio corpus or putting labels in Git.

After downloading audio and verifying the source label hashes, run:

```bash
python3 scripts/data/extract_phone69.py \
  --labels-root /home/handongwu/datasets/phone69_sources \
  --dataset-root /test21/librispeech \
  --source-manifest scripts/data/phone69_sources.json \
  --subsets train-clean-100 train-clean-360 dev-clean test-clean
```

The script validates all selected input labels and audio IDs before writing chapter files. Repeated runs do not append duplicate lines. It preserves case, stress, and the original `spn`; the training tokenizer filters `spn` during encoding. `dev-other` and `test-other` can be prepared separately from their original Phone69 files. There is no original Phone69 file for `train-other-500`; never include that subset in Phone69 training.

The expected counts for the current experiment are 28,539 train-clean-100, 104,014 train-clean-360, 2,703 dev-clean, and 2,620 test-clean utterances. See [phone69_tokenizer.md](phone69_tokenizer.md) for the label definition.

## Match feature statistics

The original Emformer statistics and the existing server's archived statistics have the same canonical JSON SHA-256, `97837ec2328a5ffc379c3f4d7b6038a637c6cd6519f7eb1d536f1f646c4f5725`. This is a hash of UTF-8 JSON serialized with sorted keys and compact separators, not of the file's whitespace.

The matching file is already tracked at `artifacts/runs/phone69_460h_native_offline_20261018/normalization_stats_server_20261018.json`. The separate `assets/statistics/global_stats.json` contains different values, so do not substitute it when matching the original server.

For a new dataset root without an existing statistics file, link the tracked reference to the configured path:

```bash
ln -s /test21/conformer-rnnt-asr/artifacts/runs/phone69_460h_native_offline_20261018/normalization_stats_server_20261018.json \
  /test21/librispeech/global_stats.json
```

Do not overwrite an existing statistics file without checking its values. Data preparation does not start training; GPU batch budgets must be chosen for the target device when training is explicitly requested.
