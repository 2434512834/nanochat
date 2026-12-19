# 架构搜索与上下文验收

在 WSL 项目根目录运行。以下示例中的 `REF/tokenizer` 需要包含训练时使用的分词器快照。实际搜索还需要 Base Parquet 目录和 SFT 多轮数据，默认从 `REF/multiturn` 读取后者。

## 先检查候选和预算

```bash
.venv/bin/python -m scripts.lccc_architecture_sweep "$DATASET" "$REF" "$PLAN" \
  --layout 96 6 6 --layout 96 6 12 \
  --ffn-hidden-dim 256 --ffn-hidden-dim 384 \
  --activation relu2 --activation swiglu --seed 7 --seed 12 \
  --flops 1e13 2e13 --plan-only
```

每个 layout 依次表示宽度、层数和每头维度。脚本与 GQA 2、4、FFN 宽度和激活函数做笛卡尔积。省略 FFN 参数时保持宽度的四倍和 ReLU²。相同布局不能重复。每次运行使用一个新输出目录，计划写入 `report.json`。去掉 `--plan-only` 并指定新目录才会启动 CUDA 训练。

- 默认按固定输入槽位比较。每步 4096 个输入槽位，Base 400 步、SFT 200 步。可用 `--base-steps` 和 `--sft-steps` 修改。实际监督 Token 数会随掩码变化。
- `--flops BASE SFT` 分别给出两阶段的估算 FLOPs 上限，按整步向下取整。与固定步数互斥。计算采用模型原有的每 Token FLOPs 估计，不含评估、优化器和数据加载开销。
- 可叠加 `--target-params 1000000 --param-tolerance 0.05` 限制总参数量在目标的 ±5% 内。统计包括补齐后的词表。显存门槛在各阶段结束后按 CUDA 峰值检查，无法预防训练中途 OOM。
- 只对所有种子均完成的候选按 SFT 最终验证 BPB 均值升序排名。报告包含标准差和各次运行的显存、吞吐。Base 吞吐按输入 Token 计算，SFT 按监督 Token 计算。可用 `--confirm 800 400` 在第一个种子上独立复验获胜架构。复验有独立的步数预算。

## 长上下文验证

仅对物理容量足够的检查点执行。假设训练长度为 2048，长注意力窗口和 RoPE 等均允许测试 4096。以下命令预留 24 个输出 Token。

```bash
.venv/bin/python -m scripts.context_eval --source base --model-tag "$TAG" --step "$STEP" \
  --candidate-max-len 4096 --target-lengths 2024,3048,4072 --max-new-tokens 24 \
  --repeats 2 --output "$REPORT"
```

评测不会修改模型或原检查点。物理容量检查失败时不能用更大的 RoPE 缓冲区替代注意力窗口。所有指定长度、位置和任务必须完整，均需正常 EOS，头中尾各位置至少 8 例且准确率至少 80%。更严的命令行门槛同样生效。通过后，报告的 `validation_record.validated_context_len` 取最长档最短的实测输入长度，保守地作为允许的总长度。未通过时记录为 null。命令成功写出报告并不表示通过验收。

只对相同检查点、分词器、精度和后端显式使用可信本地报告。在 `scripts.chat_cli` 或 `scripts.infer_bench` 的原命令中增加 `--context-validation-report "$REPORT"`。不传时保持原上限。摘要用于检查内容一致性，不提供第三方认证。检索测试只反映所测任务，不能推断所有长文任务的能力。

## 历史精度

历史 B 配置从检查点解析时保留原配置指纹和 FP32 AdamW 动量。新训练仍然选择 A 或 C。不要通过改写旧检查点中的精度标识迁移模型。
