# Phone69 长文统计复核归档

当前论文的 12 个主实验和 4 个消融见 [16 组正式清单](../manuscript_16/README.md)。以下保留此前完成的验证，包含一组历史参照、独立的局部干预及较宽的长度比较族。图 1、图 4 和主预算结果没有变化。

本目录对应主图、正文表格及附录 C、E–H。LibriSpeech 的两个干净训练子集合计 460 小时。test-clean 有 2,620 句、40 位说话人、189,023 个参考音素。解码束宽 20。PER 按全部编辑次数除以全部参考音素数计算。表中的错误率之差用百分点表示。

主实验的 G、S、T 分别表示 WWZip、Stride 4 和首轮 TadaStride，数字表示编码层数。三个系统的主干均为 128 维。G12 是四卡训练结果。A–D 是十二层消融，E 仅作历史十层无压缩参照。另行复查的两组 TadaStride 单卡补训没有替换主表。

## 论文中的两组比较

| 模型对 | 30 秒编码器 GMAC，WWZip / Stride 4 | 30 秒输出步数 | PER，WWZip / Stride 4 | 总错误数差 | PER 差与 95% 同时区间 | 快组删除数差 |
|---|---:|---:|---:|---:|---:|---:|
| G06 − S10 | 4.232 / 4.336 | 900 / 751 | 5.811% / 6.210% | −754 | −0.399 [−0.654, −0.143] | −734 |
| G08 − S12 | 5.076 / 5.197 | 906 / 751 | 5.524% / 5.850% | −617 | −0.326 [−0.556, −0.097] | −572 |

按照图 1，在 4.34 和 5.20 GMAC 两个上限内，分别取每种方法已测模型中 PER 最低的一项。这两个上限根据观察到的 Stride 4 十层和十二层开销选择，比较的是系统在预算内的表现。层数相同时，四组 WWZip 的 PER 也更低，但省算量的结论只适用于表中两组跨深度比较。

## 图 1 与图 4 的 30 秒口径

固定 30 秒输入，16 kHz 采样、10 ms 帧移、有中心填充，共 3,001 个 Mel 帧。对 WWZip，在相应样本范围内汇总每个压缩点的输入、候选、输出和逐层非空片段数，用总数之比推算固定长度下的步数，四舍五入，恰好半帧时向上取整。第一层保留全长查询。Stride 4 为 751 步。

每层令查询数为 q，非空键值段数为 m，宽度为 d，前馈维度为 f，卷积核宽为 k。主要乘加数为 q(4df + 5d² + dk) + 2md² + 2qmd。另计输入输出投影、相邻距离所用点积、候选选择头与七帧权重头、加权融合和分段池化。逐元素运算、排序与访存不计。图 1 使用非空段，附录 C 单列固定 30 秒下按分配槽位计算的敏感性检查。束宽只用于说明准确率的解码条件。

- [calibration_speakers.csv](calibration_speakers.csv) 含两种 WWZip 各 40 位说话人、每人十档的充分统计量。没有录音的组合记零。
- [rate_budget_30s.csv](rate_budget_30s.csv) 按全体、慢中快和十档逐组重新标定。每档 262 句，按包含停顿的每秒参考音素数排序，同速时按录音 ID 排序。慢组为第 1–3 档，中组为第 4–7 档，快组为第 8–10 档。两组模型在每一档的 30 秒估算均低于各自的 Stride 4 参照。dense_if_same_queries 单位是 MAC，指查询数不变、换成稠密注意力后的算术估算。
- [budget_stability.csv](budget_stability.csv) 给出逐一拿掉说话人和按说话人有放回重抽的结果。每组 20,000 次重抽。G06 和 G08 的中央 95% 范围分别是 4.213–4.250 和 5.050–5.099 GMAC。它反映标定人群变化，不涵盖重训差异。

## 误差与机制

- [stress_scores.csv](stress_scores.csv) 和 [stress_by_speaker.csv](stress_by_speaker.csv) 保留 17 个系统的两种计分。逐句复核 44,540 个 Phone69 结果，再去掉参考和预测中的重音数字，按 39 个基本音素重新对齐。去重音后 G06 − S10、G08 − S12 的 PER 差分别为 −0.397、−0.359 个百分点。此操作与下面的按音素归类不同。
- [depth_intervals.csv](depth_intervals.csv) 涵盖四个 WWZip 深度与两种参照各四个深度的 32 个比较，另按两种标签和四个样本范围展开。主文表 2 取 Phone69、all 的 PER 同时区间。paired 表示单项百分位区间。P01 至 P40 在各系统间对应相同说话人。
- [length_by_speaker.csv](length_by_speaker.csv) 和 [length_contrasts.csv](length_contrasts.csv) 用每句的参考长度 N 和预测长度 H 分解编辑距离。先逐句计算 |H−N| 和 S + 2 min(D,I)，再分别求和。总错误数之差可拆成 −1,215 + 461 和 −1,190 + 573。不能把语料总长度之差的绝对值代入。
- [by_phone.csv](by_phone.csv) 将 Phone69 对齐后的参考位置归入 39 个基本音素。插入没有对应参考位置。[phone_standardization.csv](phone_standardization.csv) 用同一组参考音素频率重加权，快组相对慢组额外减少的删除率由 0.987、0.526 变为 0.982、0.516 个百分点。这里的额外减少取正号。
- [phone_classes_fast.csv](phone_classes_fast.csv) 与 [phone_ranges.csv](phone_ranges.csv) 给出六类音素的删除及替换加删除。在快组的 13,600 个塞音上，删除分别减少 225 和 182 次。两组最优路径的删除差范围均小于零。路径范围反映并列最优对齐的歧义，不能作为置信区间使用。
- [attention_local.csv](attention_local.csv)、[fusion_local.csv](fusion_local.csv) 与 [diagnostic_contrasts.csv](diagnostic_contrasts.csv) 使用冻结的 G08。从每位说话人中选录音 ID 的 SHA-256 字典序最小者，共 40 句。先在句内平均八层的投影前相对误差，再跨句平均。原模型、去掉段长对数和同段数均匀分段分别为 0.174、0.257、0.191。固定输出长度后，替换权重或可选位置的三项参考音素负对数似然差值区间均含零。这项局部检查不能给出单一组件的独立因果贡献。

## 复算方法

在本目录使用 Python 3.10 或更高版本及 NumPy 1.22 或更高版本。下面各项读取已有计数，无需音频、权重或训练设备。不要启用 Python 的 -O 优化。

```sh
python verify.py
python cost30.py
python edit_parts.py
python phone_contrasts.py
python verify_probes.py
```

有原始档案时，从项目根目录设置 PYTHONPATH=.，运行 [source30.py](source30.py) 并传入逐句计数压缩文件、评测根目录和 --project。它验证 5,240 条逐层记录的来源，再用项目中的 MAC 计算器核对全部 28 组长度、主算量及稠密反事实。--project 另需 PyYAML。[edit_parts.py](edit_parts.py) 可追加 --counts 和同一逐句计数文件。[score_phones.py](score_phones.py) 和 [score_reference.py](score_reference.py) 接收含 uid、ref、hyp 的 UTF-8 CSV，序列以空格分隔。前者复算两种计分，后者复算按参考音素归类的最优对齐范围。

[probe_attention.py](probe_attention.py) 和 [probe_fusion.py](probe_fusion.py) 记录原始局部实验。重放需匹配的模型代码、音频、配置和权重，完整录音和逐句转写不随本目录分发。

## 区间如何解读

按说话人配对重抽 20,000 次，NumPy default_rng 的种子为 42。各模型使用同一批抽样索引，先合计编辑数和参考数，再求差。每一族中各项重抽差值先减去原估计，再除以对应的重抽标准差。每次取族内标准化差值绝对值的最大值，取其第 95 百分位作为临界值。

| 分析 | 同时控制的比较数 | 临界值 |
|---|---:|---:|
| 全体 Phone69 PER | 32 | 2.97578110 |
| 长度差与其余编辑 | 16 | 2.88322190 |
| 快组参考音素类别 | 24 | 3.05610635 |
| 冻结模型的局部检查 | 5 | 2.60569362 |

每族单独校正。区间反映给定这批系统的说话人差异，不能据此推断不同随机种子、硬件或数据集的训练方差。
