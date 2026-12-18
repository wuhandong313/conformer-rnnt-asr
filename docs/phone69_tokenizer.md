# 固定 phone69 tokenizer

## 词表和编码

`phone69_tokenizer.py` 和 `configs/phone69_vocab.json` 定义固定 ID，无需训练 tokenizer，也不加载 SentencePiece。

- 24 个辅音：`B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH`。
- 15 个元音：`AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW`，各保留重音 `0/1/2`，共 45 个。`0` 为无重音，`1` 为主重音，`2` 为次重音。
- 普通音素按字典序分配 ID 0–68，严格共有 69 个标签 token；编码时仅过滤原始噪声标记 `spn`。
- RNN-T blank 为 69，模型输出 70 类；blank 也用于有效长度之外的 padding。没有 UNK、BOS、EOS，也不把 ID 0 当作特殊符号。

例如 `CH AE1 P T ER0` 产生 5 个 token；`AH0`、`AH1`、`AH2` 是三个不同 token。只按空白分割完整音素，不转小写、不去重音、不进行 IPA 转换。未知音素和粘连字符串直接报错。

按用户确认，严格使用 69 个普通音素。clean-100 原始标签中有一次 `spn`，在训练编码和评估参考序列中显式过滤，不分配 ID、不参与监督或 PER 分母，也不转换成 blank。源标签文件保持原样。其他未知标记（包括 `SIL`、`SPN`）仍报错。

## 配置与读取

当前 `configs/server_phone69_460h_offline_native_*.yaml` 和 `configs/server_phone69_460h_placement_*.yaml` 使用：

```yaml
tokenizer:
  type: phone69
  vocab_path: configs/phone69_vocab.json
model:
  num_symbols: 69  # excludes blank; spn is filtered
data:
  transcript_suffix: "-ph"
  strip_spaces: false
  max_token_limit: 4000
```

词表路径相对于运行目录，训练和评估应在仓库根目录执行。`max_token_limit` 现在按真实音素数计数；各配方的具体预算由对应 YAML 指定。精确批次和显存需求会变化，应在正式训练时核对。

音频和标签仍在仓库外，当前读取方式是：

```text
<paths.dataset_path>/LibriSpeech/<subset>/<speaker>/<chapter>/
  <utterance_id>.flac
  <speaker>-<chapter>-ph.trans.txt
```

每行格式是 `<utterance_id> <whitespace-delimited ARPABET phones>`。读取时不修改、复制或生成数据。独立的原始 `phone69.trans.txt` / `phone69` 平面文件仅用于词表核验，当前训练读取服务器已经分发好的 chapter 标签。

新机器的官方音频下载、原始标签校验及 chapter 文件分发步骤见 [数据准备](data_preparation.md)。数据准备工具不会重新生成音素，也不启动训练。

2026-10-15 对服务器 `/test21/librispeech/LibriSpeech` 只读核验：

| 子集 | 语句数 | 编码后音素 token 总数 | 固定词表之外的标签 |
| --- | ---: | ---: | --- |
| train-clean-100 | 28539 | 3515503 | 原始有 1 次 spn，编码时过滤 |
| train-clean-360 | 104014 | 12757024 | 无 |
| dev-clean | 2703 | 193062 | 无 |
| test-clean | 2620 | 189023 | 无 |

本地独立原始标签的上述四个子集也全部通过，dev-other 的 2864 句及 test-other 的 2939 句也符合词表。但服务器 dev-other/test-other 当前缺少 chapter `-ph` 标签，不能直接用于当前读取方式。

2026-10-15 核验时，train-other-500 的旧 `-ph.trans.txt` 使用 simple IPA。该子集没有原版 Phone69 文件。旧 IPA 标签不可加入固定 Phone69 训练。当前 460h 实验使用 clean-100 + clean-360。

### Mel 映射后 Gate7 与逐层 RoPE

[460h RNN-T 配置](../configs/server_phone69_460h_projected_gate7_h64_c75_full_attention_rope_mel_l10_d128_rnnt_cached_t6500_s42_e50.yaml)沿用论文 Mel 实验的 10 层 D128 主干、每批 6,500 个音素预算和 50 轮训练计划。输入映射把 80 维 Mel 转成 128 维特征。双头 Gate7 的候选比例为 0.75，覆盖锚点优先保留。每层全量注意力的 Q、K 都按归并中心的原始 Mel 时间坐标做旋转。

训练和验证通过 `data.phone69_mel_cache` 复用本地磁盘上的归一化 BF16 特征。程序用共享索引定位帧，按语句 ID 从章节的 `*-ph.trans.txt` 取得音素，按实际音素数分批。缓存读回后转为 FP32，训练时仍在线执行 SpecAugment。BF16 存储会带来舍入误差。test-clean 继续从 FLAC 提取 FP32 特征，逐句用 beam 20 计算 PER。

若需重建本配方使用的三个子集，可在仓库根目录执行下列命令。

```sh
python -m scripts.data.cache_word_mel configs/server_phone69_460h_projected_gate7_h64_c75_full_attention_rope_mel_l10_d128_rnnt_cached_t6500_s42_e50.yaml \
  --cache-dir /tmp/whd-librispeech-960h-mel-v1 --subsets train-clean-100 train-clean-360 dev-clean
```

### train-other-500 的 MFA 强制对齐

在独立的 MFA 3.3.10 环境中使用已校验的 `word_960h/train-other-500.jsonl`。工作目录的 `resources/` 需包含下列文件，哈希见脚本。

- [美式英语 ARPA 声学模型](https://github.com/MontrealCorpusTools/mfa-models/releases/tag/acoustic-english_us_arpa-v3.0.0) 与[发音词典](https://github.com/MontrealCorpusTools/mfa-models/releases/tag/dictionary-english_us_arpa-v3.0.0)，分别为 `english_us_arpa.zip` 和 `english_us_arpa.dict`。
- [LibriSpeech 词典](https://www.openslr.org/resources/11/librispeech-lexicon.txt) 保存为 `openslr11-lexicon.txt`，只补充前一份词典未覆盖的词。
- [MFA ARPA G2P 模型](https://github.com/MontrealCorpusTools/mfa-models/releases/tag/g2p-english_us_arpa-v2.0.0) 保存为 `english_us_arpa_g2p.zip`，只给剩余词生成发音。英文中的撇号在对齐文本与词典中做相同转义，保持单词边界。

```sh
python scripts/data/align_phone69_500h.py --root /test21/librispeech \
  --base /test21/librispeech/.mfa-phone69-500 --scratch /tmp/whd-mfa-phone69-500 --jobs 6
```

每个说话人的音频放在同一批次。脚本检查对齐后的英文和音素，对缺失或未通过检查的句子加宽搜索范围重试。重复运行会复用完整批次。发布前检查全部音频 ID 和固定词表，不覆盖已有不同内容的文件。仅在工作目录的 `progress.json` 显示 `ready` 后使用新标注。论文需区分本次生成的 MFA 转写和原始 460h 标注。

## 训练、评估和迁移

固定 phone69 自动报告 corpus PER：全语料音素编辑错误数除以参考音素数。一个 `AH0 → AH1` 替换计一个音素错误。独立的 [960h 英文配置](data_preparation.md#english-transcripts-for-960h) 使用官方英文转写和 Word-BPE，按词统计 WER。两个入口的标签和 checkpoint 不能混用。

Checkpoint 保存词表指纹与 token 顺序；训练恢复和评估均检查指纹。旧 74 类音素 SPM checkpoint 不能直接恢复为固定 phone69，需重新训练。新实验输出目录与旧实验分开，不覆盖旧结果。

## 当前入口

当前配置、模型与验证结果见 [文件布局](FILE_LAYOUT.md) 和 [460h 实验结果](phone69_460h_results.md)。E01–E10 的论文指标取自 [权威 CPU 评测归档](../papers/phone69_460h_cpu_authoritative_20261108/README.md)。

测试使用本地训练运行环境执行 `python -m unittest discover -s tests`。代码和配置的服务器同步方式见 [repository_sync.md](repository_sync.md)。
