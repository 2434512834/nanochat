# 评测指标可靠性

BPB 以有效 UTF-8 bytes 为分母，验证套件覆盖实际 slot 跨 rank 归约、zero-byte 与非有限值路径。Base CLI 重新解析 step 3 与 best（step 2）并重新评测，训练过程 val BPB 为 3.6815319147911456，best 独立 CLI 的 train BPB 2.944354、val BPB 3.681531。SFT 独立 val 切片的 BPB 记录为 5.7450 → 5.7345。小样本指标仅表明链路可运行。

量化报告给出两个模型各 32 个独立 test token 位置的直接 logits 对照，样本数作为解释边界。当前未覆盖多随机种子、生产规模语料和模型能力发布置信区间。

## 独立 test 切片对照

每行开头添加 BOS，按对应模型训练上下文截断。对同一批 token 分别由 BF16 和 INT8 用 evaluate_bpb 计算。三组均成功评分 24/24，失败 0。统一数据文件 SHA256 为 8e01dc213dd527bb13b59e1bd0406d2283be48cb31ca34cf99eac1c624067e2f。

| 权重 | token 数 | UTF-8 bytes | BF16 BPB | INT8 BPB |
| --- | ---: | ---: | ---: | ---: |
| Dense Base step 3 | 700 | 2660 | 3.596310817 | 3.596331209 |
| GQA Base step 3 | 700 | 2660 | 3.596362988 | 3.596371992 |
| GQA SFT step 2 | 948 | 3592 | 3.606122197 | 3.606128473 |

Base 和 SFT 的截断预算不同，表内每一行用于同一权重的精度对照。source checkpoint SHA256 如下。

- Dense Base 为 cb60c417ccb0bd92dc1cf7d11fd1ab7a03b6f367637e5472af831edd1c516f34。
- GQA Base 为 b7c0f6c21cd8bee139ba1bd0adbeb5d139dfbf26ee82c9657e496233f502b4c4。
- GQA SFT 为 d401fb20846cf3e67862b1f32ee768961c80fc4e5a2b7441f7ba37d08524623f。
