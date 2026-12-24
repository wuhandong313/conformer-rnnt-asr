# Phone69 460h 主实验交接记录

2026 年 12 月 22 日，主机将 8 个尚未启动的任务移交给 4.10。交接时主机的待训项从 13 个减到 5 个，现有 Gate7 D128 L8 继续运行，剩余顺序未变。8 组均从头训练。此页记录交接当时的状态，实时状态请看下方的服务器文件。

[查看训练进度](./PROGRESS.md) · [TadaStride 评测](./TADA_PER.md) · [查看 8 组完整路径](./INDEX.tsv) · [查看配置和校验记录](./handoff.json)

## 归档范围

12 月 24 日 11:10 核对时，01、02、03、05、07 已完成，04、06、08 正在从头重训。可从[已完成模型](./BEST.tsv)查到每组的最佳权重和最低验证损失，从[进度记录](./PROGRESS.md)查到首轮异常和重试结果。模型和训练数据保留在服务器。此处收录交接时的队列快照，不能用来覆盖实时队列。

- 主服务器的[原始交接记录](./primary/handoff.json)列出了移交的完整路径。[编辑前队列](./primary/queue.before.json)与[编辑后队列](./primary/queue.after.json)可用于核对删除范围和剩余顺序。
- [运行配置清单](./handoff.json)记录训练提交、配置内容、GPU 分配和数据摘要。配置快照中的路径适用于 4.10。训练时传递内存中的配置，仓库内的原始配方保持不变。
- [独立的 TadaStride 评测](./TADA_PER.md)使用另一个训练提交，不计入本次 8 组实验。

## GPU 初始执行顺序与 02 重试

| GPU | tmux 会话 | 第一个任务 | 第二个任务 | 第三个任务 |
| --- | --- | --- | --- | --- |
| 4 | `ph69_xfer_g4` | 01 Stride4 D128 L8 | 04 Gate7 D256 L6 | 07 Stride4 D256 L8 |
| 5 | `ph69_xfer_g5`、`ph69_xfer_g5_retry02` | 02 Gate7 D128 L12 首次显存不足 | 05 Stride4 D256 L6 | 02 同配置重试 |
| 6 | `ph69_xfer_g6` | TadaStride 8 层已结束，接着训练 10 层 | 06 Gate7 D256 L8 | — |
| 7 | `ph69_xfer_g7` | 03 Stride4 D128 L12 | 08 Gate7 D256 L10 | — |

## 生效配置快照

按交接清单重建的 8 份本地 YAML 快照，均与新机登记的文件哈希一致。点击表中的配置名即可查看。表中统计逐项展开的字段数，其中列表按下标展开。全部实验只替换了数据集、全局统计、输出目录、梅尔缓存和索引这 5 个路径。[完整 SHA-256 清单](./configs/SHA256SUMS) 可用于复核。

| 编号 | 运行配置 | GPU | 字段数 | 与主机一致的字段数 | 运行配置哈希前 12 位 |
| --- | --- | ---: | ---: | ---: | --- |
| 01 | [Stride4 D128 L8](./configs/stride4_d128_l08.yaml.log) | 4 | 83 | 78 | `4d735ac1fe42` |
| 02 | [Gate7 D128 L12](./configs/gate7_d128_l12.yaml.log) | 5 | 92 | 87 | `d3395638cd37` |
| 03 | [Stride4 D128 L12](./configs/stride4_d128_l12.yaml.log) | 7 | 83 | 78 | `61a8939d547f` |
| 04 | [Gate7 D256 L6](./configs/gate7_d256_l06.yaml.log) | 4 | 92 | 87 | `78918fd6e6cd` |
| 05 | [Stride4 D256 L6](./configs/stride4_d256_l06.yaml.log) | 5 | 83 | 78 | `53419968f1bc` |
| 06 | [Gate7 D256 L8](./configs/gate7_d256_l08.yaml.log) | 6 | 92 | 87 | `ddf03a20ae31` |
| 07 | [Stride4 D256 L8](./configs/stride4_d256_l08.yaml.log) | 4 | 83 | 78 | `8363071f37b2` |
| 08 | [Gate7 D256 L10](./configs/gate7_d256_l10.yaml.log) | 7 | 92 | 87 | `b3e347ef514b` |

[实验索引](./INDEX.tsv) 中的 order 指初次排队顺序。02 的第二次启动沿用相同的配置和模型输出目录，首次失败的记录在单独的归档内。

## 在 4.10 上查找模型

实验总目录为 `/home/researcher/conformer-rnnt-asr-phone69-92cbf68/output/phone69_transfer_20261222`。进入目录后，`INDEX.tsv` 按清单编号排列，`manifest.json` 记录原路径、运行路径、配置内容和哈希。训练通过内存文件描述符传递路径调整后的配置，`run.json` 中的 `/proc/self/fd/…` 仅在运行进程内可用。复核时可读取 `INDEX.tsv` 中的 `runtime_snapshot`，内容为 YAML。重训时指定全新的输出目录，避免覆盖训练记录。若触发降批，以重试状态文件中的实际目录及其 `effective.yaml.log` 为准。

下面的命令以 01 为例。把 `n` 改为 1 至 8 即可定位其他实验。

```bash
cd /home/researcher/conformer-rnnt-asr-phone69-92cbf68/output/phone69_transfer_20261222
n=1
awk -F '\t' -v n="$n" '$1==n{print $5, $6}' INDEX.tsv
exp=$(awk -F '\t' -v n="$n" '$1==n{print $7}' INDEX.tsv)
if [ -n "$exp" ] && [ -f "$exp/run.json" ]; then
  cat "$exp/run.json"
  ls -lh "$exp/checkpoints"
  if [ -f "$exp/best_checkpoint.txt" ]; then cat "$exp/best_checkpoint.txt"; fi
fi
```

| 文件 | 内容 |
| --- | --- |
| `gpu{4,5,6,7}.state.json`、`gpu{4,5,6,7}.log` | 实时执行队列及状态变更记录 |
| `configs/*.yaml.log` | 8 份生效的 YAML 配置快照 |
| `monitor/` | 各次进度核对和评测记录的存档 |
| `launch.json`、`train.log`、`run.json` | 单组启动命令、运行输出和训练进度 |
| `lightning_logs/version_*/metrics.csv` | 以 `Losses/val_loss_epoch` 查看完整验证损失，CSV 的 step 加 1 对应模型文件步数 |
| `checkpoints/val-*.ckpt` | 训练期间保留的验证候选权重 |
| `best_checkpoint.txt`、`result.json` | 训练成功结束后优先查看的最佳权重路径及结果 |

## 交接检查

- 主机留档在 `/test21/conformer-rnnt-asr/output/phone69_460h_main_sweep_20261222/transfer_4_10_20261222/`，包含 `queue.before.json`、`queue.after.json` 和 `handoff.json`。
- Git 提交为 `92cbf68153dd0b27f717eb5c8c4c68d77e5f3c94`。主机部署清单的 62 个文件与新机一致。只在启动时覆盖数据集、全局统计、实验输出、特征缓存及索引路径。新机沿用 PyTorch 2.6.0 和 Lightning 2.6.6，主机为 2.3.1 和 2.5.5。
- 固定 Phone69 使用 `configs/phone69_vocab.json`，重音保留，过滤 `spn`，blank ID 为 69。两机训练、验证及测试的音素标签一致。训练和验证的 133 个 BF16 梅尔特征分片、按音频 ID 对齐的采样数和全局统计一致。索引原文包含各机的本地路径，训练标签来自 `*-ph.trans.txt`。
- 训练为 train-clean-100 加 train-clean-360，共 132,553 条。验证为 dev-clean 的 2,703 条。test-clean 的 2,620 条不参与训练。单卡 FP32，seed 42，训练上限 8,300 个音素，验证上限 6,500 个音素，最少 40 轮，累计最多 80 轮。早停按整轮的最低验证损失判断，耐心 12 轮，最小改善 0.03。
- 首批 3 组均已写出第 200 步验证检查点。01、02、03 首次 dev-clean 损失分别为 325.35144、304.27161、302.95700。首次损失仅用于核实训练和验证生效。

## 运行变更

### 2026 年 12 月 22 日 21:30（北京时间）

- 02 首次运行于 20:02 在第 1 轮约第 1,045 步反向传播时显存不足。已完整归档到新机总目录的 `attempts/02_20261222_200208_oom/`。子目录内保留第 1,000 步验证权重、`last.ckpt`、第 0 轮恢复点、损失记录及失败现场。此次未完成任何整轮，未产生最终模型。
- GPU 5 实际执行顺序改为 02 首次运行 → 05 → 02 重试。重试会话为 `ph69_xfer_g5_retry02`，状态文件为 `retry02.state.json`。排队时由原队列持有 `gpu5.lock`，重试等待该锁，并在启动前再次检查显存和 GPU 进程。原始 `gpu5.state.json` 中的 `failed=[2]` 指第一次运行。
- 重试从 seed 42 的新训起点开始，输出仍使用索引中的 02 路径，单独增加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。保持原始 8,300 上限、FP32、1,900,000,000 个 RNN-T 元素上限和原始训练配置。此轮重试已完成 46 轮，最佳权重见 [BEST.tsv](./BEST.tsv)。

### 2026 年 12 月 24 日 10:58:57（北京时间）

GPU 5 上的 02 重试已成功完成。04、06、08 第一次运行都在第 1 轮显存不足，均未完成整轮。本次使用与 02 相同的 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，其余训练配置沿用原快照。设置 `RESUME_LAST=0` 从 seed 42 重新开始。各卡通过原 UUID 绑定，持有各自的 `gpuN.lock`，GPU 5 留空。

| 编号 | GPU | tmux 会话 | 最新状态文件 | 首次运行的归档目录 |
| --- | ---: | --- | --- | --- |
| 04 | 4 | `ph69_xfer_g4_retry04` | `retry04.state.json` | `attempts/04_20261224_105857_oom/` |
| 06 | 6 | `ph69_xfer_g6_retry06` | `retry06.state.json` | `attempts/06_20261224_105857_oom/` |
| 08 | 7 | `ph69_xfer_g7_retry08` | `retry08.state.json` | `attempts/08_20261224_105857_oom/` |

以上路径相对于 4.10 的实验总目录。首次运行的日志、轮内检查点、配置记录和当时的队列状态均已保留。第二次运行沿用 [INDEX.tsv](./INDEX.tsv) 中的原目录。仅当第二次运行在第 1 轮再次因 CUDA 显存不足退出时，该组才会自动从头再试一次，训练音素上限降为 6,500，验证仍为 6,500，另存于带 `_b6500_` 的目录。此时须按实际批量上限标注实验，原 `_b8300_` 目录保留。其他错误及第 2 轮起出现的中断不会触发自动重训。

查找重训产物时优先读取对应的 `retryNN.state.json`。其中 `attempt` 是尝试次数，`exp_dir` 指向实际输出目录，`max_token_limit` 记录训练批量上限。每次启动均在实际输出目录保留 `effective.yaml.log`、`launch.json`、`train.log`、`run.json`。各自的 `retryNN.dispatch.log` 记录启动和退出情况。

```bash
cd /home/researcher/conformer-rnnt-asr-phone69-92cbf68/output/phone69_transfer_20261222
for n in 04 06 08; do
  exp=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["exp_dir"])' "retry$n.state.json") || continue
  printf '%s %s\n' "$n" "$exp"
  grep -E '^  "(status|epoch|global_step|max_token_limit|best_checkpoint|best_validation_loss|error)"' "$exp/run.json"
done
```
