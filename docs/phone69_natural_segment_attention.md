# Natural extrema segments for Conformer self-attention

Both conditions fine-tune from the L1 Gate7 validation checkpoint at step 72,680. They share its 128-dimensional, ten-layer encoder and the trained Gate7 after layer one (candidate fraction 0.75). The gate acts on the frame sequence. The new module changes which keys and values each attention layer reads.

At each layer, compute adjacent-frame cosine distances on the input to self-attention. Each peak at distance index t starts a segment at frame t+1. Each valley starts a segment at t. Deduplicate coincident boundaries, add the start and end of the utterance and average the frames within each span. A flat curve yields one span. Each frame supplies a query. A span supplies one key and one value, and its attention logit includes the log of its valid frame count. This recovers the attention mass of repeated identical frames within a span. Natural segment counts follow the utterance with no count or rate parameter.

The fixed control uses equal-time spans at each layer. Its per-layer span rates come from the natural model on dev-clean. Both configurations use the same data, seed, initialization, fresh Adam optimizer, warmup and 20 fine-tuning epochs. Recalibrate on the trained natural checkpoint before training the comparison if its rates change. Keep test-clean reserved for reporting.

## Compute comparison

The archived [initial calibration](../artifacts/research/phone69_natural_segment_attention/initial_dev_calibration.json) covers all 2,703 dev-clean utterances. For 30 seconds at a 10 ms hop, use 3,001 centered Mel frames. Project each layer's query and segment counts from pooled counts on the calibration corpus. For T queries, M spans and width D, the attention projection term is (2T + 2M)D² and the two attention products cost 2TMD. The encoder/compression total also includes the convolutions, feed-forward layers, input/output projections, gate, natural detector dot products and span pooling. Comparison and normalization operations are outside the major-MAC convention. Report the measured cost of both models. After training, compare their full-utterance corpus PER at comparable 30-second cost and report the paired uncertainty. Actual beam-20 predictor/joiner counts are recorded separately by the placement evaluator.

At the shared starting checkpoint, natural spans cost 6.03497 GMAC/30 s and yielded 5.3454% dev-clean PER. Equal-time spans cost 6.03351 GMAC/30 s and yielded 5.3734% PER. Across 2,703 paired utterances, natural spans saved 54 phone errors. The natural-minus-fixed difference was −0.0280 percentage points (95% paired speaker-bootstrap interval −0.0812 to +0.0220). The [comparison](../artifacts/research/phone69_natural_segment_attention/initial_dev_comparison.json) and [per-utterance counts](../artifacts/research/phone69_natural_segment_attention/initial_dev_pairs.csv.gz) describe the weights before fine-tuning.

Run the calibration from the repository root. The script accepts local data and statistics path overrides.

```sh
python scripts/evaluation/calibrate_segment_attention.py \
  configs/server_phone69_460h_l1_gate7_extrema_attention_ft_s42_e20.yaml \
  /path/to/validation-best.ckpt --out calibration.json --fixed-config fixed-calibrated.yaml
```
