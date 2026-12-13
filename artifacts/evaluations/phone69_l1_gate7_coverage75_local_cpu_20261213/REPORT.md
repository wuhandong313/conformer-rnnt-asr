# Phone69 L1 七帧门控本地全量评测

模型为第 1 层后七帧覆盖保护门控，主干 128 维、1+9 层、stride 1、seed 42。训练完成 50 轮，在 dev-clean 验证损失最低的 checkpoint 上评测。

最佳 checkpoint 为 `val-none-epoch=36-step=72680.ckpt`，训练总步数 99,000，checkpoint SHA-256 为 `a2a8c40e026141901ee7e6ffc105664d12a53fbb0e11fe93e3b9fa2fce53fd3f`。

使用冻结 test-clean 全部 2,620 句和 189,023 个参考音素，CPU、FP32、batch 1、beam 20、4 线程、interop 1、worker 0、预热 10 句。

| 指标 | 结果 |
| --- | ---: |
| Corpus PER | 5.406220% |
| 音素错误数 | 10,219 |
| 编码器与压缩 GMAC／固定 30 秒 | 8.734650944 |
| 编码器与压缩 GMAC／音频秒 | 0.200509405 |
| Predictor GMAC／音频秒 | 0.145631140 |
| Joiner GMAC／音频秒 | 0.019931364 |
| 实际 beam 20 主要 GMAC／音频秒 | 0.366071908 |

全语料压缩层共输入 1,947,238 帧，候选 805,057 帧，输出 604,119 帧。输入到输出的汇总保留率为 31.0244%。

固定 30 秒值采用 3,001 个 Mel 帧，以全语料的候选和输出条件保留率校准，逐层计算编码器与压缩主要 MAC。实际 beam 20 分项按全语料各分项的 MAC 总数除以原始音频总时长。

主要 MAC 包括输入输出投影、线性、卷积、注意力矩阵乘积、相邻点积、候选帧门控网络与融合，以及实际搜索的 predictor 和 joiner。特征提取、归一化、softmax、激活、排序比较和访存未计入。

逐句重算编辑距离并核验全语料覆盖、层长、候选帧与输出帧、MAC 汇总、checkpoint 和配置哈希。

[逐句记录](layer1_gate7_coverage75/attempt_01/utterances.csv) · [评测结果](layer1_gate7_coverage75/attempt_01/result.json) · [固定时长算量](layer1_gate7_coverage75/fixed_duration_30s.json) · [独立核验](verification.json)
