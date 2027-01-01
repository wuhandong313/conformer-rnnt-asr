# Phone69 460h 主干宽度和深度对照

## 论文结果（2027-01-01）

[主实验与消融](../artifacts/evaluations/phone69_d128_20270101/results.md) 固定主干宽度 128，比较 6、8、10、12 层的 Stride4、首批 TadaStride 和 Gate7。Gate7 十二层采用四卡重训结果，原始版本单列备查。主表使用全量 test-clean 的 PER 和按 30 秒输入核算的编码器与压缩 GMAC。另表按实际音频秒数报告编码器、预测器及联合网络的计算量，解码为 CPU FP32、batch 1、beam 20。

[消融表](../artifacts/evaluations/phone69_d128_20270101/ablation.tex) 分开列出十二层实验和 E 组。E 复用旧的十层无压缩权重，步长为 1，全程保留原始帧，所有层使用完整自注意力。十二层 C 组仍压缩注意力的键和值，不能代替 E。待完成的 C、D 组只在[进度表](../artifacts/evaluations/phone69_d128_20270101/ablation.csv)中记录状态。

在仓库根目录使用 Python 3.10 或更高版本、NumPy 和 PyYAML 复核结果。重绘主图还需 Matplotlib。

```sh
python artifacts/evaluations/phone69_d128_20270101/verify_snapshot.py
python artifacts/evaluations/phone69_d128_20270101/tex_d128.py
python artifacts/evaluations/phone69_d128_20270101/plot_d128.py
```

## 主实验训练队列

[主实验队列](../scripts/server/phone69_main_sweep.py) 共 16 组。先做 D128 再做 D256，每种宽度按 6、8、10、12 层配对，每对先 Gate7 后 Stride4。每次只训练一组，使用单卡 FP32、BF16 Mel 缓存和种子 42。训练 40 至 80 轮，每 200 步验证，早停按每轮最低 dev-clean loss 计算，等待 12 轮，最小改善量为 0.03。

两种宽度统一使用 8 个注意力头和 512 维 FFN。Gate7 在第一层后筛选 75% 的峰谷候选，保留覆盖保护和七帧加权融合，所有层使用峰谷分段注意力。Stride4 在进入主干前拼接四帧，所有层使用完整自注意力。

D128 六层两组沿用已完成的权重。Gate7 原始早停为 15 轮和 0.01，按新规则回放 80 轮验证记录，最长等待 11 轮，最佳权重仍为第 77 轮第 194756 步。Stride4 按新规则在第 48 轮停止，最佳权重在第 36 轮第 90585 步。队列校验两份权重及其训练记录，再从 D128 八层 Gate7 开始余下 14 组。原队列保持暂停。

D128 六层两组训练批量上限保留 6,500。D128 八层 Gate7 在整轮结束时从 6,500 切换至 [8,300](../configs/server_phone69_460h_depth_gate7_d128_l08_b8300_s42_e80.yaml)，后续 13 组从头使用 8,300。训练仍按音素数分批，保留 19 亿元素的 RNN-T 限制。验证分批上限固定在 6,500。预热仍是 10,000 步，验证仍为每 200 步一次，改变训练批量后每轮更新数和验证次数会变化。

`--switch-batch CONTROLLER WORKER` 校验队列和两个进程的身份，等当前轮完成后检查恢复点，保留验证权重、Adam 状态、学习率调度器和早停进度。切换前的队列存入同级 `_before_b8300` 目录。`--batch-after-pause` 只用于已完成归档且尚未恢复的切换。进度保存在 `output/phone69_460h_main_sweep_20261222/queue_state.json`，部署清单保存在同目录的 `deployment.json`。已有目录不会被覆盖。

## 历史 D128 队列

[串行队列](../scripts/server/phone69_depth_sweep.py) 按 6、8、10、12、14 层顺序运行，每个深度先跑 Gate7，再跑 Stride4。各组均从头训练，主干 128 维，采用 RNN-T，无位置编码。

| 训练组 | 训练精度 | 早停等待轮数 | 最小改善量 |
| --- | --- | ---: | ---: |
| Gate7 6 层（峰谷候选、等间隔候选） | FP32 | 15 | 0.01 |
| Stride4 6 层 | FP32 | 12 | 0.03 |
| 两种模型各 8、10、12、14 层 | FP32 | 12 | 0.03 |

每批上限 6,500 个音素，学习率 0.0005，预热 10,000 步，种子 42。两组共用本地 BF16 Mel 缓存。每 200 步在 dev-clean 上验证，按整轮中最低的验证损失计算早停，最少 40 轮，最多 80 轮。最佳权重按原始验证损失挑选。全部沿用[原 10 层 Gate7 峰谷分段注意力实验](../configs/server_phone69_460h_l1_gate7_dual_head_extrema_attention_cached_resume_e02_s42_e50.yaml)的训练精度，Lightning 为 `32-true`，`matmul_precision` 为 `high`。

## 6 层 Gate7 等间隔候选消融

[等间隔配置](../configs/server_phone69_460h_depth_gate7_uniform40_d128_l06_s42_e80.yaml) 与[原 6 层 Gate7](../configs/server_phone69_460h_depth_gate7_d128_l06_s42_e80.yaml) 只在第一层后的候选生成方式和输出目录上不同。对有效长度为 T 的非空序列，取 K = max(1, floor(0.4T + 0.5)) 个等宽区间。第 i 个区间的候选帧为 floor((i + 0.5)T/K)，i 从 0 到 K−1。空序列不产生候选，填充长度不影响选点。

候选生成只读取有效长度。双头网络仍读取七帧特征和六个相邻余弦距离，保留原有覆盖保护、打分筛选和融合。0.75 作用于候选数，最终保留约 30% 的输入帧。筛选后的间隔可以不同。六层注意力都继续使用峰谷分段。

接管正在运行的 6 层 Stride4 队列时，在 `--adopt-queue` 后提供归档状态文件并加 `--uniform-after-stride6`。队列先等该训练正常结束并核对检查点，再从头训练等间隔组，随后按原顺序运行 8 至 14 层的八组实验。接管后再次读取同一队列会保留这项消融。

## 冻结第一层的独立微调

[前 2 轮](../configs/server_phone69_460h_stride1_freeze_l1_gate7_dual_head_ft_s42_e20.yaml) 从无压缩模型的最佳权重初始化，采用 FP32，每批最多 6,500 个音素。[第 3 至 20 轮](../configs/server_phone69_460h_stride1_freeze_l1_gate7_dual_head_ft_b13000_s42_e20.yaml) 继续使用相同的 FP32 精度，输入投影和第一层仍冻结，关闭其 dropout 和归一化统计更新。全局注意力和第一层后的 Gate7 保持不变。

续训时每 8 个音素长度分一组，组内按缓存 Mel 帧数排序，训练批次仍随机打乱。每批最多 13,000 个音素和 144,000 个填充后帧，按未压缩帧长计算的 RNN-T 输出元素数须低于 19 亿。验证沿用原始 6,500 音素的分批方式。批量变化会改变每轮更新次数和验证次数。该实验单独报告，不并入从头训练的深度对照。

[批量切换脚本](../scripts/server/phone69_batch_handoff.py) 只接管命令行指定的调度进程和微调进程。它在指定轮次完整结束时核对模型、优化器、学习率调度器和最佳权重，保留两组已有的验证检查点及旧队列记录，随后交给原深度队列继续执行。若等待期间进程或配置变化，应先核对原训练与检查点状态。

## 缓存与训练精度

- [Gate7](../configs/server_phone69_460h_depth_gate7_d128_l08_s42_e80.yaml) 在第一层后用七帧双头网络压缩。候选比例为 0.75，实际帧保留率由峰谷和覆盖约束决定。批量实现将候选定位和覆盖保护放在设备端，仅按批次传回计数。分段注意力用掩码排除空段。
- [Stride4](../configs/server_phone69_460h_depth_stride4_d128_l08_s42_e80.yaml) 先把每帧映射到 32 维，再拼接四帧，两段编码器复用同一张填充掩码。
- BF16 只用于存储 Mel 缓存，数据增强前转回 FP32。Joiner、RNN-T 损失均用 FP32。模型参数、优化器状态及保存的浮点权重保持 FP32。完整评测仍用 CPU FP32、beam 20。

## 核对运行状态

每个实验目录的 `train.commit` 和 `train.config.sha256` 记录首次启动版本，`train.resume.json` 记录续训版本和恢复点。`--batch-after-pause` 从归档队列恢复微调和 6 层 Stride4，微调用 `batch-source.ckpt` 指向第 2 轮末检查点，Stride4 复用原训练版本及第 6 轮末检查点，保留优化器和调度器。新版 `run.json` 每 100 步记录 `precision`、`joiner_dtype`、`rnnt_loss_input_dtype`、本轮累计速度和进程的峰值显存。微调分批切换后可查 `epoch_mel_frames_per_second` 获取每秒有效帧数。累计速度包括此前已完成的验证及存盘，用于训练运维。论文计算量仍按实际解码的主要 MAC 和输入音频秒数报告。

后续 8 组都记录本轮累计的 `epoch_utterances_per_second` 和最近一轮最后一个训练批次的 `last_epoch_throughput`。耗时含轮内已结束的验证，不含最后一批之后的存盘。Gate7 复用选帧时传回的原始长度来统计有效 Mel 帧。Stride4 仅统计样本数，Mel 帧数留空，避免为统计额外等待 GPU。

队列只在上一项成功结束、最佳权重和完整轮次检查点通过核对后启动下一项。旧调度进程退出且其队列目录归档后，可用 `--adopt-queue` 指向归档的 `queue_state.json`。新调度进程先复核已完成的前缀、当前进程的 PID、配置和剩余顺序，再等待当前训练进程释放串行锁。若接管已恢复的 6 层 Stride4，还会校验原续训检查点的哈希、续训记录和已完成的冻结微调结果。微调不会重复启动。运行中途更新源码或配置会触发指纹保护。
