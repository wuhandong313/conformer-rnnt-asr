# Phone69 460h D64 主实验

8 份配置源自同方法 D128 L12 的 B8300、S42、E80 新训配置。主干宽度 64，4 个头，FFN 宽度 256。Predictor 的 LSTM 层归一化 epsilon 保持 0.001。编码输出和 Joiner 宽度均为 256。所有任务从头训练，验证每 200 步一次，按每轮最低 dev-clean loss 更新早停计数。40 至 80 轮，耐心 12 轮，最小改善量 0.03。

## 分配及本机核对

| 编号 | 服务器 | GPU | 配置 | 参数量 |
| --- | --- | --- | --- | ---: |
| 01 | A100 | 0 | [Gate7 L06](../configs/server_phone69_460h_depth_gate7_d64_l06_b8300_s42_e80.yaml) | 968,878 |
| 02 | A100 | 0 | [Stride4 L06](../configs/server_phone69_460h_depth_stride4_d64_l06_b8300_s42_e80.yaml) | 932,550 |
| 03 | 4.10 | 5 | [Gate7 L08](../configs/server_phone69_460h_depth_gate7_d64_l08_b8300_s42_e80.yaml) | 1,165,102 |
| 04 | 4.10 | 4 | [Stride4 L08](../configs/server_phone69_460h_depth_stride4_d64_l08_b8300_s42_e80.yaml) | 1,128,774 |
| 05 | 4.10 | 6 | [Gate7 L10](../configs/server_phone69_460h_depth_gate7_d64_l10_b8300_s42_e80.yaml) | 1,361,326 |
| 06 | 4.10 | 7 | [Stride4 L10](../configs/server_phone69_460h_depth_stride4_d64_l10_b8300_s42_e80.yaml) | 1,324,998 |
| 07 | 4.10 | 5 | [Gate7 L12](../configs/server_phone69_460h_depth_gate7_d64_l12_b8300_s42_e80.yaml) | 1,557,550 |
| 08 | 4.10 | 4 | [Stride4 L12](../configs/server_phone69_460h_depth_stride4_d64_l12_b8300_s42_e80.yaml) | 1,521,222 |

本机通过 Lightning 的模型工厂实例化、统计参数并核对前向输出。测试见 [test_phone69_d64_queue.py](../tests/test_phone69_d64_queue.py)。训练沿用原有 [Phone69 入口](../scripts/server/train_phone69_460h_one.py)。训练批量上限 8300，验证 6500，单卡 FP32。训练和验证读取现有 BF16 Mel 缓存。YAML 中 `save_weights_only` 和 `save_last` 都为真。主实验的 `train.py` 为支持恢复，在保存 last 时让验证回调包含优化器状态，训练步回调只保存权重。

## 旧队列及接续方式

[接续脚本](../scripts/server/phone69_d64_queue.py) 每张卡运行一个控制器。下表按登记时的剩余顺序排列。各卡在前序任务全部完成且原锁释放后独立执行，同一 GPU 串行。旧任务间互不移动。D64 不继承旧任务的权重、耐心和降批策略。

| 机器及卡号 | 登记时的旧任务，按先后顺序 | 接续的 D64 编号 |
| --- | --- | --- |
| A100 GPU 0 | Stride4 D256 L12 → Gate7 D128 L10 从第 65 轮续训 → Stride4 D128 L10 从第 50 轮续训 → Stride4 D256 L10 从第 50 轮续训 | 01 → 02 |
| 4.10 GPU 4 | Gate7 D256 L6，B8300 | 04 → 08 |
| 4.10 GPU 5 | 已完成 | 03 → 07 |
| 4.10 GPU 6 | Gate7 D256 L8，B6500 | 05 |
| 4.10 GPU 7 | Gate7 D256 L10，B6500 | 06 |

A100 原控制器只接受删除待执行项后的有序子集。D64 通过 `/tmp/phone69_460h_queue_edit.lock` 读取 `output/phone69_460h_main_sweep_20261222/queue_state.json`，保留原状态文件，等待同一把 `/tmp/phone69_460h_serial.lock`。原任务全部正常完成且顺序匹配后，通过原单卡执行函数启动。

4.10 按 `output/phone69_transfer_20261222/gpuN.state.json` 中的 UUID 绑定，持有对应的 `gpuN.lock`。通过命令行 `--paths-from` 从[已核对的路径快照](../artifacts/runs/phone69_transfer_20261222/configs/gate7_d256_l06.yaml.log) 读取数据集、统计文件、缓存和索引目录，另设独立输出目录。使用 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。若遇显存不足，停止该卡后续调度，保留错误和待执行项，不降批或自动重试。

## 实时状态及归档

两台机器均以各自仓库为基准。N 为物理卡号。

- `output/phone69_460h_d64_20261224/gpuN/queue_state.json` 记录接续状态、当前任务、PID、待执行和已完成任务。等待期间，旧任务进度以其中的 `predecessor` 指向的原状态文件为准。
- 同目录的 `predecessor.json` 保存入队时的原队列快照。`deployment.json` 登记 Git 版本、配置和源码摘要、缓存及每组输出目录。4.10 的生效 YAML 也在此目录。
- A100 的实验目录位于仓库根目录，4.10 的实验目录在 `output/phone69_460h_d64_20261224/` 下，均以 `exp_phone69_460h_depth_` 开头。
- 每个实验目录保存 `train.launch.json`、`train.log`、`run.json`、`lightning_logs/` 和 `checkpoints/`。完成后由 `best_checkpoint.txt` 指向最低验证损失的权重。以 `run.json` 的 `code_commit` 为训练启动版本。
