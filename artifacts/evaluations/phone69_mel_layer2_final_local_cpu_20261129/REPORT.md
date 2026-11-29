# Mel+L2 的验证最佳模型评估

家中 Mac 使用 CPU FP32、batch 1、beam 20 解码完整 LibriSpeech test-clean。使用 4 个计算线程、1 个 interop 线程，数据加载 worker 为 0。每个模型均以训练完成后 dev-clean RNN-T 损失最低的权重评估。

训练完成 50 轮，验证最佳 checkpoint 为 `val-none-epoch=49-step=89625.ckpt`。训练日志的 epoch 从 0 起算，全局步数为 89,625，对应验证损失 12.504002。

| 指标 | 结果 |
| --- | ---: |
| 参考音素 | 189,023 |
| 音素错误 | 12,190 |
| Corpus PER | 6.448951% |
| 编码器及压缩 GMAC／30 秒 | 3.628389712 |
| 实际编码器及压缩 GMAC／音频秒 | 0.095805555 |
| 实际 predictor GMAC／音频秒 | 0.088244065 |
| 实际 joiner GMAC／音频秒 | 0.011120521 |
| 实际合计 GMAC／音频秒 | 0.195170141 |

固定 30 秒 GMAC 只含编码器和压缩模块。帧数从相同长度的 Mel 输入按模型结构逐层计算，动态融合使用全测试集校准的逐阶段帧保留率。每音频秒的指标按全语料实际句长与解码路径计算，另列 predictor 和 joiner。计数覆盖线性层、卷积、投影、注意力矩阵乘法及融合运算，特征提取、归一化、激活、softmax、比较、排序及访存均排除。

Mel+L2 在第 55,150 步的中途快照为 7.1991% PER。本次验证最佳权重在第 89,625 步，PER 相差 -0.7502 个百分点。

[逐句预测及算量](mel_layer2/attempt_01/utterances.csv) · [完整结果](mel_layer2/attempt_01/result.json) · [30 秒计算量](mel_layer2/fixed_duration_30s.json) · [独立核验](verification.json)
