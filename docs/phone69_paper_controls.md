# TadaStride and A-ToMe on LibriSpeech Phone69

These are offline, whole-utterance controls for WWZip. The corpus is train-clean-100 plus train-clean-360, with dev-clean checkpoint selection and full test-clean evaluation. All recipes use 80-bin Mel features, a 25 ms window, a 10 ms hop, seed 42 and beam 20. Phone69 includes lexical stress. Paper WERs are not Phone69 PER measurements.

| Recipe in `configs/` | What changes | Primary comparison |
| --- | --- | --- |
| `phone69_460h_tadastride_s4_s42.yaml` | One dense TadaStride at the Mel input, stride 4, followed by a width-128 ten-layer Conformer | The existing width-128 stride-4 Conformer. Both emit exactly the same number of encoder steps for a given input. WWZip Mel is the adaptive-count comparison. |
| `server_phone69_460h_tadastride_s4_dim208_s42_e50.yaml` | The same control at width 208, trained on one CUDA GPU for 50 epochs | Theoretical encoder and aligner cost is 8.1012 GMAC for 30 seconds, close to WWZip Mel's 8.1148 GMAC. |
| D144 [epochs 1–16](../configs/server_phone69_460h_tadastride_s4_dim144_s42_e16.yaml) and [epochs 17–50](../configs/server_phone69_460h_tadastride_s4_dim144_s42_e50.yaml) | One width-144, stride-4 run with the two batch budgets used to train WWZip Mel+L5 | The 30-second encoder and aligner cost is 5.180 GMAC. WWZip Mel+L5 uses 5.268 GMAC. |
| [Conformer A-ToMe L5, threshold 0.85](../configs/phone69_460h_conformer_atome_l5_threshold085_s42_e50.yaml) | Merge disjoint adjacent frames with key cosine similarity above 0.85 in layer 5 | Primary comparison with WWZip L5. Measure the retained frames and GMAC/audio-s on the same utterances. |
| [Conformer A-ToMe L5, ratio 0.10](../configs/phone69_460h_conformer_atome_l5_ratio010_s42_e50.yaml) | Merge ⌊0.10T⌋ adjacent pairs from each utterance of T frames in layer 5 | Same site and backbone with a prescribed frame count. |
| [Conformer A-ToMe L2+L5+L8, threshold 0.85](../configs/phone69_460h_conformer_atome_l2_l5_l8_threshold085_s42_e50.yaml) | Apply the threshold successively in layers 2, 5 and 8 | Progressive merging every third layer on the same ten-layer encoder. |
| [Conformer A-ToMe L2+L5+L8, ratio 0.10](../configs/phone69_460h_conformer_atome_l2_l5_l8_ratio010_s42_e50.yaml) | Merge ⌊0.10T⌋ pairs at each site using its current length T | Measure the cumulative reduction and compare PER at the measured compute. |
| [Unmerged Conformer](../configs/phone69_460h_conformer_atome_unmerged_s42_e50.yaml) | Pass the projected Mel sequence through all ten native Conformer layers | Reference for the effect of enabling A-ToMe. |

## TadaStride

Launch D144 with `python scripts/server/train_tadastride_dim144.py`. Epochs 1–16 use a maximum of 6,500 reference phones per batch. Epochs 17–50 use 11,050. Both phases use the Mel+L5 batch guard and select checkpoints on dev-clean RNN-T loss. The second phase resumes model, optimizer and learning-rate scheduler state at the end of epoch 16, in the same experiment directory. The D208 control used a cap of 2,800 throughout.

The aligned output and training penalty are ported from the authors’ dense `Aligner(ver_f=False)`, pinned at `99503f8beeb98241d98045a313f709dd97d9a0f5`. A zero-initialized 1×1 convolution produces log scores. The cumulative positive scores are rescaled so the first valid frame has position 0 and the last has position ⌈T/4⌉−1. For each integer output position, a softmax over valid input frames uses −5 times the squared position difference; the alignment times the input gives the output. The loss penalizes adjacent normalized-position increments above one, averaged over valid intervals per utterance. Its coefficient on the per-utterance scale is 1. Single-frame input maps to itself with zero penalty. The grid follows the input length. The score normalization subtracts a common log offset for numerical stability. The authors supply an IEMOCAP emotion-classification example. Our downstream Conformer, transducer loss, insertion at the 80-dimensional Mel input, batch budget and 460-hour phone task are the ASR adaptation. [Original article](https://doi.org/10.1016/j.csl.2024.101678) · [Author implementation](https://github.com/YoonhyungLee94/TadaStride/blob/99503f8beeb98241d98045a313f709dd97d9a0f5/model/aligner.py) · [Loss in the original training code](https://github.com/YoonhyungLee94/TadaStride/blob/99503f8beeb98241d98045a313f709dd97d9a0f5/train.py) · [MIT license](../third_party/tadastride/LICENSE)

## A-ToMe on the WWZip backbone

All five Conformer recipes use the WWZip L5 input projection (80 → 128 with stride 1), ten width-128 Conformer layers, eight attention heads, a 512-wide FFN and convolution kernel size 31. All use the same 256-dimensional encoder output and joiner input, two-layer width-128 predictor, Phone69 RNN-T loss, Adam schedule, 5,000-phone batch cap, and 50 training epochs as the L5 recipe. [WWZip L5 training configuration](../configs/server_phone69_460h_placement_layer5_stride1_s42_e50.yaml)

At a selected layer, the first FFN and multi-head self-attention process the incoming frames. A-ToMe scores adjacent pairs with the projected K already used by this attention, and averages the two post-attention residual vectors of each accepted pair. The convolution and second FFN consume the shorter sequence. This preserves the paper’s post-attention merge on a Conformer. WWZip L5 fuses the completed fifth-layer outputs. The comparison therefore matches encoder depth and training conditions. Each system has its own measured compute and retention. The Mel input has no attention keys. [Li et al., Fig. 1 and §2.2](https://arxiv.org/pdf/2306.16009)

The L5 experiment measures a single application of each method. One A-ToMe site can remove at most half the incoming frames. The L2+L5+L8 recipes adapt Li et al.'s every-third-layer schedule to our ten-layer encoder. All four merging recipes share the unmerged reference, train from scratch in separate directories and report their own measured compute. [Original experiments, §3.1 and Table 1](https://arxiv.org/pdf/2306.16009)

The adjacent-pair selector is our implementation of the published description. The authors' publication page links the paper. Head aggregation, overlapping pairs, and integer rounding follow the explicit conventions below. [Authors’ publication page](https://www.microsoft.com/en-us/research/publication/accelerating-transducers-through-adjacent-token-merging/)

## Earlier Transformer reproduction

The historical `phone69_460h_atome_{threshold085,ratio010,unmerged}_s42.yaml` recipes reproduce the paper-style encoder and training objectives for a separate within-Transformer comparison.

The utterance-based system follows §§2.2 and 3.1 and Table 1. Four VGG-like convolutions give fourfold input subsampling. The encoder has 18 Transformer layers with width 512, 8 heads and FFN width 2048. Layers 2, 5, 8, 11, 14 and 17 reuse the projected **keys of that layer’s actual self-attention**. The selected pair averages the two post-attention residual vectors before the FFN. Unpaired tokens retain their order. Previously merged vectors can merge again at later sites. The two-layer predictor has 1024 hidden units and the joiner width is 512. Training uses AdamW for 400,000 updates with RNN-T + 0.3 AED + 0.3 CTC and SpecAugment. The same training setup is used for the unmerged control. [Camera-ready paper, Fig. 1 and Table 1](https://www.isca-archive.org/interspeech_2023/li23i_interspeech.pdf) · [Authors’ publication page](https://www.microsoft.com/en-us/research/publication/accelerating-transducers-through-adjacent-token-merging/)

The authors’ publication pages do not link an implementation. Section 2.2 describes neighboring tokens; Fig. 1(a) illustrates disjoint pairs and Fig. 1(b) includes a merge of positions 2 and 3. The text does not determine what happens when both neighbors of the same token qualify. The following choices make that ambiguity reproducible.

- Both shipped selection recipes score all neighboring edges using cosine over the concatenated projected key heads. For overlapping edges, higher similarity takes precedence, with ties going to the earlier edge. The threshold is strict. Fixed-ratio selection takes ⌊rT⌋ disjoint pairs *per utterance*; internal batch padding never participates. An unmatched endpoint passes through. The two sites of a pair have equal weight even after earlier merges.
- Setting `paper_control.selection.candidates: fixed_pairs` in a separate recipe restricts eligibility to (1,2), (3,4), … as drawn in Fig. 1(a). The published ratio values are 0.10, 0.15 and 0.20 and thresholds are 0.80, 0.85 and 0.90. At ratios beyond the published range, ties or strong interior edges can leave too few disjoint greedy matches. In that case the implementation fills the exact quota by ranking the fixed pairs. Head aggregation, overlapping-edge resolution and integer rounding are implementation choices.
- The four convolutions use channels 64, 64, 128, 128 and two ceil-mode max pools. The Transformer uses pre-normalization and sinusoidal positions. The auxiliary training-only decoder has six masked cross-attention decoder layers; it reuses the spare blank ID for its start/end symbols. The paper does not specify these details. The Phone69 comparison uses 460 clean hours and 69 phone targets, while the published system uses 960 hours and 5,000 wordpieces. Beam 20 is shared with WWZip; the paper reports WER at beam 16. Cross-backbone differences do not isolate the effect of merging. For the primary comparison, select the checkpoint by dev RNN-T loss throughout.

## Training and evaluation

The TadaStride recipe selects `model.compression.execution_backend: tadastride_dense` together with `model.paper_control.method: tadastride`. This makes an older checkout that lacks the aligner reject the recipe before training. Historical TadaStride configurations and version-3 checkpoints still load on this branch. Always use this branch's training or evaluation entry point for an older configuration. A checkout that ignores `paper_control` can read the old YAML as an ordinary stride-1 Conformer.

To train the compute-matched D208 configuration on an Apple GPU, run the launcher from this checkout using the project Python environment:

```bash
python scripts/train_tadastride_mps.py --data-root "$HOME/Datasets/phone69-460h"
```

The launcher reads the prepared 100-hour and 360-hour clean subsets and dev-clean, uses the archived feature statistics and writes the resolved YAML into a fresh run directory under `output/local_mps/tadastride_d208/runs/`. The printed config path can be passed directly to the study evaluator from any working directory. Supply `--max-steps 2` for a short validation run. As with other local MPS runs, unsupported PyTorch operators can execute on CPU.

Run from the repo root with the project’s dataset and stats available at the paths in the chosen YAML. Each recipe has its own experiment directory. The following commands illustrate the threshold run. Use the selected dev checkpoint in both evaluations.

```bash
recipe=configs/phone69_460h_conformer_atome_l5_threshold085_s42_e50.yaml
python train.py "$recipe"
python eval.py "$recipe" --checkpoint "$CHECKPOINT" --cpu --out "$RESULTS/per.csv"
python scripts/evaluation/eval_phone69_paper_control.py "$recipe" \
  --checkpoint "$CHECKPOINT" --out "$RESULTS/full.json"
```

The study evaluator verifies the actual Mel transform (16 kHz, 400-sample FFT, 160-sample hop, 80 bins) and both normalization vectors against the frozen archive before opening the checkpoint. The configured statistics may use different JSON formatting if both vectors match exactly. The report records the frontend settings and hashes for both files.

The evaluator checks the 2,620 test-clean IDs, FLAC hashes and phone references against the archived evaluation, traces actual encoder lengths, and counts predictor and joiner matrix work from the real beam search. It reports corpus PER, encoder/reduction, predictor and joiner GMAC per audio-second using waveform sample counts. An optional `--beam-width 16` reports a separate decoding condition. An optional `--max-utts N` marks a subset as a pilot. A 30-second encoder estimate is emitted only after full-corpus evaluation. No repeat timing or device speedup is used.

Thirty seconds gives 3,001 centered Mel frames. TadaStride counts both its scoring convolution and dense alignment. The Conformer A-ToMe model charges the input projection for all incoming Mel frames. Each site charges FFN1, the QKV and output projections and both attention products at the incoming length. Its key dots contribute (T−1)D and its pair means contribute two weighted terms per merged feature. The convolution and FFN2 use the retained length. The older Transformer recipes charge their own VGG frontend and a single FFN after attention. The evaluator uses each utterance's observed site lengths. For the 30-second estimate it uses per-site integer quotas for fixed ratios and full-corpus retained/input frame totals for thresholds.

The common major-MAC scope excludes bias, normalization, softmax, sorting, masking and memory movement. The beam-dependent predictor and joiner costs are measured on the original utterances and reported separately from the 30-second encoder estimate.
