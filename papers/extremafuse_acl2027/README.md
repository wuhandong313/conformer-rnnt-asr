# WWZip · ACL 2027 长文初稿

[当前英文稿 LaTeX 源文件](main.tex) · [9 组结果主图](figures/quality_budget_30s.pdf) · [整稿 PDF](main.pdf) · [可编辑 Word 稿](WWZip.docx)

本文研究离线语音识别中，按相邻帧的声学变化选点并融合，能否以更少的计算达到固定步长堆叠的识别表现，或在其计算预算内降低识别误差。融合次数和所在层可按预算配置。实验使用 460 小时 LibriSpeech 训练数据，在 2,620 条完整 test-clean 录音上报告区分元音重音的语料级 PER。

## 近期 ACL 论文如何影响本稿

- Xiang 等在大型语音语言模型中按相邻表示的相似性进行池化。引言引用这项工作，引出声学编码器能否从 Mel 输入开始选点，并保留识别单个音素所需的信息。两项研究使用的任务和指标不同。[Xiang 等，Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.742/)
- Ji 等研究视觉 token 在不同层的裁剪配置，按预算与实测前沿核对结果。本文对每个已训练的放置方案逐层计数。主图用橙色实线依次连接四个 stride 4 宽度的空心标记，用青色实线按算量连接五个融合工作点。从 D152、D264、D432 向下的参考线标出各自算量，向左的参考线标出各自 PER。同一个 Mel+L5 在算量上接近 D152，在 PER 上接近 D264，相比后者少用 51.4% 的 MAC。[Ji 等，ACL 2026](https://aclanthology.org/2026.acl-long.420/)
- Liao 等发现简单图像降采样在多项基准上能超过复杂压缩。对应到本文，主图纳入 128、152、264 和 432 维 stride 4，并保留逐句输出长度完全一致的均匀池化对照。前者检验完整识别器，后者检验训练好的模型对汇聚规则有多敏感。[Liao 等，ACL 2026](https://aclanthology.org/2026.acl-long.195/)

## 摘要和引言之后的叙述方向

1. **方法先讲两个决定。** 相邻帧余弦距离的峰谷决定在哪里输出，五帧窗口的学习权重决定每个输出保留哪些邻帧的信息。用一张图沿 Mel 输入和编码器隐层走一遍，让读者看到重叠窗口以及各层实际接收的序列。[方法图](figures/extremafuse_network.pdf)
2. **实验先约定怎样比较。** 对同一批 test-clean 录音整句解码，报告语料级 PER。比较放置深度时，以同一个 30 秒参考输入逐层估算编码器和融合的主要 MAC。比较完整系统时，以实际音频时长归一化 beam-20 解码的编码器与融合、预测器、联合网络计数。区分参考输入的估算与全语料计数。[固定时长表](generated/operating_points.tex) · [解码分项](generated/actual_decode.tex)
3. **主结果从 512 维 stride 4 出发。** 以其观测 PER 为上限，Mel 单次融合所需的估算 MAC 最少。以其算量为上限，L5 单次融合的观测 PER 最低。接着比较 Mel、Mel+L5 和 Mel+L3，量化第二次融合的效果，并解释为何 Mel+L3 能进入同宽 128 维堆叠的预算。[主图](figures/quality_budget_30s.pdf) · [预算比较](generated/matched_points.tex) · [配对区间](generated/paired_per.tex)
4. **分析先看语速，再解释选点。** 用同一批自然录音比较慢、中、快三组，并分解最快一档的删除、替换和插入。再用两处融合的权重和逐句等长的冻结池化对照解释邻帧怎样参与输出。MFA 对齐结果单列为早期选点器的音素覆盖实验。[自然语速十档分析](../../artifacts/research/phone69_retained_rate_groups_20261122/DECILE_ANALYSIS.md) · [窗口与权重记录](../../artifacts/research/phone69_460h_summary_20261107/mel_layer5_interpretability_20261107.json)

## 支撑主张的对照

| 问题 | 实测结果 | 解释 |
| --- | --- | --- |
| 只替换前端能否工作？ | Mel 对 256 维 stride 4 为 5.578% 对 5.599% PER，8.115 对 10.394 GMAC。 | Mel 处理 1,179 步，stride 4 处理 751 步。两个完整模型的观测 PER 接近，Mel 的算量低 21.9%。 |
| 达到参照的实测 PER 需要多少算量？ | 128 维 stride 4 对应的最低算量融合点是 Mel+L3，低 3.7%。256 和 512 维 stride 4 对应的最低算量融合点均为 Mel。 | 低预算对照的主干同为 128 维。其余两组使用各参照的观测 PER 上限，主干宽度也有差异。[配对表](generated/matched_points.tex) |
| 再做一次融合能省多少算量？ | Mel → Mel+L5 的 30 秒编码器与融合算量减少 35.1%，观测 PER 增加 0.110 个百分点。第二处由 L5 移至 L3，算量再降 20.8%，PER 增加 0.332 个百分点。 | 三个独立训练的 128 维系统分别给出一个可选预算。换用整集 beam-20 计数，每音频秒的总 GMAC 依次为 0.3821、0.2325 和 0.2087。[固定时长表](generated/operating_points.tex) · [解码分项](generated/actual_decode.tex) |

配对表的固定组采用 stride 4／128、256、512 维，512 维对应第 31 轮。融合组包括单阶段 Mel、L1、L5，以及双阶段 Mel+L3、Mel+L5。[256 维全量评测](../../artifacts/evaluations/phone69_remaining_local_cpu_20261121/REPORT.md) · [512 维检查点对照](../../artifacts/evaluations/phone69_stride4_dim512_train_best_local_cpu_20261121/REPORT.md) · [60 秒成本表](compute_quality_curve_plan.md)

## 读数与复现

- **早期 MFA 选点实验。** 归档保留原项目 `emformer_rnnt_copy/coverage_results` 的逐句与汇总 CSV。正文使用 `NoFilter / Hanning` 组。第一层 512 维表示的相邻帧 ℓ₁ 距离决定峰谷中心，每个中心从其时间戳起计 20 毫秒，在所属音素末尾截断。每句统计覆盖时长达到阈值的带标签音素区间比例，再对 100 句取等权平均。当前余弦选点与逐句等数量的均匀选点，仍需在同一组音素区间上比较。[逐句记录](../../artifacts/research/phone_coverage_mfa_pilot_20260520/coverage_per_sample.csv) · [原始汇总](../../artifacts/research/phone_coverage_mfa_pilot_20260520/coverage_aggregate.csv)
- **同输入长度核验。** 从 L1 的全量逐句归档读取原始 Mel 帧数（`input_mel_frames`），按 UID 对齐宽 stride 4 和 Mel-only 的首层输入步数。逐句核对宽 stride 4 的步数等于原始帧数除以 4 向上取整。示例选择出现次数最多的输入帧数，记录中保留了该组全部 11 个输出步数。[复核数据及统计](generated/analysis.json)
- **自然语速两端的选点密度。** 用固定语速档的 UID 对齐 Mel 的逐句记录。将档内 `output_steps` 总数除以同档录音总秒数，D1 和 D10 分别得到每秒 39.57 和 39.08 个中心。[语速分档](../../speech_rate_analysis/deciles) · [Mel 输出步数](../../artifacts/research/phone69_460h_compute_20261108/full/E05.json) · [档内音频总秒数](../../artifacts/research/phone69_retained_rate_groups_20261122/groups.csv)
- **数据入口。** 当前生成器以 11 月 17 日清单为起点，补入窄 stride 4（E01）和 256 维配置，并采用 512 维第 31 轮的全量评测。主表和附录分析这 8 个配置。图 1 展示五个融合配置、128 维同宽基线，以及 152、264 和 432 维的三组近算量对照。三组对照均使用 dev-clean 验证损失最低的权重。生成器校验归档哈希、逐句参考转写、检查点标识和错误总数。[D152 配对核验](../../artifacts/evaluations/phone69_stride4_dim152_local_cpu_20261202/stride4_dim152/matched_mel_l5.json) · [11 月 29 日三项全量评估](../../artifacts/evaluations/phone69_final_test_clean_20261129.md) · [当前分析和入稿 ID](generated/analysis.json) · [11 月 17 日历史清单](../../artifacts/research/phone69_paper_results_table_20261117/data.json) · [完整归档](../../artifacts/research/phone69_all_results_20261117/REPORT.md)
- **固定输入：** 按[计数协议](../../docs/phone69_fixed_duration_macs.md)，对每个 checkpoint 的每个压缩位置，以全部 2,620 句的输出帧数之和除以该位置输入帧数之和；依网络顺序传播 3,001 帧，逐层计算算子。附录绝对值表的 GMAC/s 列将 30 秒成本除以 30。30 秒见 [Fast Conformer](https://arxiv.org/html/2305.05084v4) 和 [Zipformer](https://arxiv.org/html/2310.11230v4)；各论文的 MAC/FLOP 范围不相同。
- **真实解码：** 用整句 FP32、batch 1、beam 20 的实际计数，分别给 encoder＋fusion、predictor、joiner、总量。说明是每个真实音频秒的主要 MAC，不把它当固定输入理论值、设备耗时或速度倍数。
- **配对与分组：** [生成脚本](build_current_results.py)校验预测文件哈希、全部 UID、参考转写和错误数；按说话人配对重采样 10,000 次（种子 42）。同一脚本复用冻结语速十等分的成员，校验三组重新合并后复现整集错误数与实际 MAC。[配对区间及三组完整计数](generated/analysis.json)可独立核查。窗口与冻结替换数值来自[100 句 / 37 人机制诊断](../../artifacts/research/phone69_460h_summary_20261107/mel_layer5_interpretability_20261107.json)。
- 从项目根运行 `python papers/extremafuse_acl2027/build_current_results.py`（NumPy、Matplotlib），生成结果图、方法网络图的矢量 PDF 和高清 PNG，以及五份 LaTeX 表行。结果图按未舍入数值选点，方法图读取 Mel+L5 的 30 秒逐层帧数。编译入口为 `main.tex`。用 Tectonic 在本目录编译即能更新整稿 PDF。表 1 的 PNG 取自当前编译稿。[当前配对表预览](figures/matched_operating_points.png) · [11 月 12 日历史八点图](fixed_duration_curve_20261112/REPORT.md)

## 投稿前优先补的证据

1. 在同一 128 维主干、同一输入位置和相近的帧数与训练预算下，分别训练固定周期池化和内容自适应融合，对比整句 PER。这个控制可以分辨多少收益来自时间步规则。现有 100 句等长度对照测量冻结模型的参考序列似然。
2. 在独立的 Phone69 测试集上确认效果。先在开发集冻结配置、保留率和预算，再用多个随机种子估计不同检查点之间的变化。

稿件使用匿名 ACL 双栏格式，正文之后单列 Limitations，参考文献之后放附录。[ACL 2027 主会征稿](https://2027.aclweb.org/calls/main/)和 [ARR 征稿要求](https://aclrollingreview.org/cfp)给出长文正文上限及必需章节；8 页是上限，不是写满的目标。
