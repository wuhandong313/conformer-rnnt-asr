# Training progress

The dashboard compares the fixed stride-4 baseline and projected Gate7 on LibriSpeech. Training and validation splits, encoder dimensions and epoch limits come from each run’s YAML configuration. It reads existing Lightning events, training logs, checkpoint filenames and GPU counters. The collector runs on the training host with TensorBoard and PyYAML installed. It never imports the training model or reads checkpoint weights.

Run the web viewer on a development machine. For a machine with an authenticated SSH alias, the following command uses its standard SSH settings. Run it from a checkout of the same commit on both hosts. Adjust the training directory and interpreter for your installation.

```sh
python3 scripts/monitor/serve.py --port 8786 -- ssh -T internal \
  'cd /test21/conformer-rnnt-asr && exec env CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /root/anaconda3/envs/whd/bin/python -u scripts/monitor/collect.py --run "Stride4 · 全量注意力" configs/server_word_960h_stride4_full_attention_rope_mel_l4_d256_ctc_bf16_f192k_ssd_s42_earlystop.yaml --run "Gate7 · 峰谷分段" configs/server_word_960h_projected_gate7_h64_c75_extrema_attention_rope_mel_l4_d256_ctc_bf16_f192k_ssd_batched_s42_earlystop.yaml --interval 10'
```

Open http://127.0.0.1:8786/ on the viewer. The collector starts on demand and disconnects after about 100 seconds without a request. A bridge connection winds down after 45 seconds without a local viewer. The viewer reuses the encrypted connection and requests compressed snapshots. The last good snapshot remains available through network outages. The page flags samples older than 30 seconds.

When using a bridge, run the same viewer command on the bridge with `--publish PRIVATE_IP --peer CLIENT_IP --identity DIR --port 48876` before the command separator. The bridge exposes only the status endpoint and requires a client certificate. On the development machine run `python3 scripts/monitor/serve.py --identity DIR --upstream PRIVATE_IP --upstream-port 48876`. Each private directory contains that machine's `identity.key`, its `identity.crt` and the other machine's public certificate as `peer.crt`. Use certificates for the appropriate TLS roles with the bridge IP in its subject alternative names. Keep keys outside Git. Replace both certificates before expiry.

Each speed estimate uses the most recent 60 seconds of logged training steps. The epoch bar uses the progress line, including in-progress steps between log events. The loss comparison uses the latest step present in both validation histories. Early stopping counts checks without an improvement greater than the configured minimum. The best loss is the raw minimum. These can change at different times.
