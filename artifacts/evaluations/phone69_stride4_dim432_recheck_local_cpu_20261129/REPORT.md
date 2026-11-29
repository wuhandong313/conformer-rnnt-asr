# Stride 4 · D432 的验证最佳模型评估

家中 Mac 使用 CPU FP32、batch 1、beam 20 解码完整 LibriSpeech test-clean。使用 4 个计算线程、1 个 interop 线程，数据加载 worker 为 0。每个模型均以训练完成后 dev-clean RNN-T 损失最低的权重评估。

训练完成 50 轮，验证最佳 checkpoint 为 `val-none-epoch=14-step=34900.ckpt`。训练日志的 epoch 从 0 起算，全局步数为 34,900，对应验证损失 10.572707。

| 指标 | 结果 |
| --- | ---: |
| 参考音素 | 189,023 |
| 音素错误 | 10,256 |
| Corpus PER | 5.425795% |
| 编码器及压缩 GMAC／30 秒 | 21.537716832 |
| 实际编码器及压缩 GMAC／音频秒 | 0.616080849 |
| 实际 predictor GMAC／音频秒 | 0.111993491 |
| 实际 joiner GMAC／音频秒 | 0.015743953 |
| 实际合计 GMAC／音频秒 | 0.743818293 |

固定 30 秒 GMAC 只含编码器和压缩模块。帧数从相同长度的 Mel 输入按模型结构逐层计算，动态融合使用全测试集校准的逐阶段帧保留率。每音频秒的指标按全语料实际句长与解码路径计算，另列 predictor 和 joiner。计数覆盖线性层、卷积、投影、注意力矩阵乘法及融合运算，特征提取、归一化、激活、softmax、比较、排序及访存均排除。

D432 本次复测与 11 月 22 日同一权重的归档逐句 CSV 的 SHA-256 一致，2,620 条解码结果与算量分项完全复现。

[逐句预测及算量](stride4_dim432/attempt_01/utterances.csv) · [完整结果](stride4_dim432/attempt_01/result.json) · [30 秒计算量](stride4_dim432/fixed_duration_30s.json) · [独立核验](verification.json)
