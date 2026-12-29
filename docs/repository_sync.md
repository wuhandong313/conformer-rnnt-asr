# 原仓库分支与三端同步

## 2026-12-29 · 4.10 的 D96 十二层接续训练

原七组实验在 `/home/researcher/conformer-rnnt-asr-phone69-92cbf68` 下按提交 `dbef7eb698d303e3eaffafc9adb1c3752aa54fab` 逐组核对版本。原队列运行期间保留该工作目录。十二层的[配置](../configs/phone69_ddp4_l12_b34000_20261229/)和[调度脚本](../scripts/server/phone69_d96_l12.py)使用独立的 `main` 工作目录 `/home/researcher/conformer-rnnt-asr-phone69-d96-l12-20261229`。完整部署提交见下表中的 `deployment.json`。

| 用途 | 位置 |
| --- | --- |
| 原七组队列 | 原工作目录下的 `output/phone69_ddp4_b34000_20261228/queue_state.json` |
| 第八、九组 | 原工作目录下的 `output/phone69_ddp4_l12_b34000_20261229/`，含 `deployment.json`、`queue_state.json` 和两个实验目录 |
| 十二层调度日志 | 原工作目录下的 `output/ph69_d96_l12_b34000_1229.log`，对应同名 tmux 会话 |
| 模型与训练记录 | 每个实验目录内的 `best_checkpoint.txt`、`checkpoints/`、`run.json`、`train.launch.json`、`train.log` 和 `lightning_logs/` |

接续队列等待前七组全部通过校验，再使用原工作目录下 `output/phone69_transfer_20261222/` 的 GPU 4–7 锁。先从头训练 Stride4，再从头训练 Gate7。两者相对各自十层配方只改层数和输出位置。若原队列失败、顺序或设备变动，检查调度日志及两份状态文件，避免手工重复启动。

## 2026-12-24 · Phone69 460h 实验同步

主服务器和 4.10 的 Phone69 交接实验使用 `main`。见[8 组实验的配置、队列及权重索引](../artifacts/runs/phone69_transfer_20261222/README.md)。记录提交只增加归档和说明，训练版本以各次启动时的完整提交 ID 为准。

| 用途 | 分支或版本 | 位置 |
| --- | --- | --- |
| 代码和实验记录 | `main` | 本地开发工作树、Gitee、GitHub 镜像和家中电脑 |
| 主服务器队列 | `main` | `/test21/conformer-rnnt-asr` |
| 4.10 交接实验 | `main`，训练版本 `92cbf68153dd0b27f717eb5c8c4c68d77e5f3c94` | `/home/researcher/conformer-rnnt-asr-phone69-92cbf68` |
| 4.10 独立 TadaStride 实验 | 训练版本 `271b12ee2dbaca7e95d3444cef78aa1ff446d83f` | [算量、PER 和历史训练目录](../artifacts/runs/phone69_transfer_20261222/TADA_PER.md) |

开发时先检查 `git worktree list`，在已有的 `main` 工作树提交。实验分支保留各自的历史，已合入的配置见下表。同步同名分支时只做快进。服务器无法直接访问远端时，使用按已知基线生成的增量 Git bundle，先核对摘要并执行 `git bundle verify`，再通过 `git fetch` 和 `git merge --ff-only` 更新。同步后核对分支、完整提交 ID、文件树和工作区状态。保留训练使用的原始日志、模型和实时队列，避免把动态输出作为部署输入。

## 2026-12-15 · Phone69 主线

在 `main` 上选择 [configs](../configs/) 中对应的 YAML 即可复用以下实验。原实验分支保留训练时的实现，复现特定历史结果时以该次运行记录中的提交和配置为准。

| 实验 | 合入的分支版本 | 关键配置 |
| --- | --- | --- |
| 三帧上下文峰谷与仅波峰 | `mel-context3-extrema` 和 `mel-context3-peaks` | 检测器分别为 `cosine_context3_extrema` 和 `cosine_context3_peaks`。仅波峰的三头路由还会计算相邻帧距离。 |
| 双阈值与七帧门控 | `mel-diff-threshold`、`l1-gate7-coverage`、`mel-l5-gate7-coverage` | 由 `model.compression.stages` 决定检测器、融合方式和层位置。 |
| [峰谷分段和固定分段注意力](phone69_natural_segment_attention.md) | `gate7-extrema-segment-attention` | `model.segment_attention.method` 为 `extrema` 或 `fixed`。固定分段使用开发集校准的逐层计数。 |
| [TadaStride 和 A-ToMe](phone69_paper_controls.md) | `tadastride-validation-fixes`、`atome-conformer-control` | `model.paper_control.method` 选择对比模型。D144 的 16 轮和 50 轮配置是同一次训练的两个阶段。 |

表中实验分支均带 `codex/` 前缀。分层压缩和固定步长使用 [placement 评估脚本](../scripts/evaluation/eval_phone69_placement_checkpoint.py)。TadaStride 和 A-ToMe 使用[对比模型评估脚本](../scripts/evaluation/eval_phone69_paper_control.py)，以计入对齐或合并操作。中文词表实验与早期历史分支保持独立。

## 2026-10-15 · 历史迁移记录

当前本地文件布局以 [FILE_LAYOUT.md](FILE_LAYOUT.md) 为准。以下分支与迁移清单记录 2026-10-15 历史状态；当前主线已清理九帧、100h、IPA、Word-BPE 和作废实验；历史实验分支保留原样。

2026-10-15 按用户要求收拢工作树，各实验保留为独立分支。默认工作分支为 `main`。

## 仓库位置

- 本地：`/Users/wuhandong/Desktop/Projects/conformer-rnnt-asr`
- 服务器：`/test21/conformer-rnnt-asr`
- Gitee：`wu3134/conformer-rnnt-asr`
- GitHub：`wuhandong313/conformer-rnnt-asr`，同步镜像。

三端同步以同名分支的完整提交 ID 和 Git 文件树一致为准。不同实验分支继续保留不同代码，切换实验时在原仓库选择对应分支。

当前同步包含本地开发 checkout、Gitee origin、GitHub 镜像和服务器。完成的源码、配置、文档与小型实验记录先在本地提交，推送两个远端，再由服务器 fetch 并快进到同一提交；不通过直接复制部署源码。同步后核对完整提交 ID、Git 文件树及工作区状态。

除正在编辑或由进行中任务生成的文件外，不保留非忽略的未追踪文件。提交前识别其他 chat 的进行中工作并明确排除，完成的论文材料、评估结果和文档引用的小型研究记录纳入 Git。凭据、数据集、checkpoint、大文件和运行缓存继续遵守忽略与文件大小规则。

九个分支均已整理文件布局，具体迁移表见各分支的 [FILE_LAYOUT.md](FILE_LAYOUT.md)。根目录保留运行入口和共享模块；小日志、评估结果、曲线、图表、checkpoint 路径记录归入 `artifacts/`，词表模型和特征统计归入 `assets/`，论文归入 `papers/`，辅助脚本归入 `scripts/diagnostics/` 与 `scripts/server/`，研究计划和报告归入 `docs/`。代码、配置与文档中的相关路径同时更新。

## 分支用途

| 分支 | 保留的内容 |
| --- | --- |
| main | 当前代码、严格 69 音素固定 tokenizer、IPA 支持、word-BPE，以及原服务器 main 的小日志、调试脚本、评估记录、词表文件 |
| ipa | 独立完整 Epitran IPA 方案及旧真实音频 smoke 记录；研究方向仍暂停 |
| attn-predictor | 注意力/压缩研究代码与实验记录，含服务器未提交的小日志、配置、清单和评估脚本 |
| attn-multihead | 原有注意力多头实验分支 |
| multihead | 原有多头实验分支 |
| streaming | 原有流式实验分支 |
| llm-compression | 服务器旧远程引用中保留的压缩实验提交 |
| master | 初始历史分支 |
| codex/server-original | 服务器原仓库曾经 detached HEAD 的历史实验状态，加上此前未入库的小日志、结果、配置和排队脚本 |

原服务器 main 的 WER 改进已包含于当前 main。合并时保留当前 phone69/IPA 的 PER、固定词表和 checkpoint 检查，避免用旧服务器评估代码覆盖这些功能。所有服务器原始提交均保留在分支历史中，没有重写历史。

## 文件范围

本次从四个服务器目录保存了 398 个此前未追踪的小文件，另保留已追踪文件的修改。日志、脚本、CSV、实验清单、配置、报告和小型词表文件均进入对应分支。

按单文件 **10 MiB（10,485,760 字节）** 为大文件界限，超过界限的 135 个文件留在服务器；清单见 [server_large_files.tsv](server_large_files.tsv)。登录凭据、虚拟环境、依赖下载缓存和 Python 运行缓存不入库。旧分支当前版本中的登录文档已取消追踪，本机登录文件继续保留。原先已追踪的大型论文 PDF 和 LLM tokenizer JSON 也已取消当前版本的追踪，副本保存在本地及服务器；历史提交不改写。

本地 `output/repository_sync/2026-10-15/` 中保存本次整理用的临时审计和传输材料，不属于项目源码。

## 服务器目录兼容与大文件

服务器仅保留原仓库作为 Git 工作目录。原 `-main`、`-ipa`、`-attn` 路径改为指向原仓库的兼容链接，保留旧脚本中的绝对路径可用性；它们不再代表不同的活动分支。运行实验前，必须在原仓库切换到相应分支。

从附加工作树移出的未入库文件保存在：

```text
/test21/conformer-rnnt-asr-worktree-archive-20261015/
  main/
  ipa/
  attn/
```

大日志按同样布局放在 `artifacts/logs/` 或原有实验结果目录，并以链接保留旧路径；不会将大文件推到远端。本来就在原仓库实验目录中的 checkpoint 和数据继续留在原位置。数据集 `/test21/librispeech` 是独立目录，本次不改动。

## 后续使用

在原仓库切换到目标分支后拉取该分支，再运行相应配置。日志即使命中旧的忽略规则，本次已经追踪的文件仍会正常同步；新小日志需要明确加入版本控制。超过 10 MiB 的文件保留在服务器，并记录路径。

切换分支前先保存当前修改。三端都以原仓库的分支管理实验，不再创建这些独立工作树。
