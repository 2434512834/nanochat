# RTX 4060 Ti 整段训练对照

测试目标是验证 2048 token 下其他注意力能否达到 GQA-2 整段 FA2 的速度。所有模式保留完整上下文，关闭外层查询和递归调用分段，保留算子内部的分块算法。没有将样本拆成互不相关的小序列。

## 结果

速度单位为 token/s。第三、四列分别为常规执行和固定输入 CUDA Graphs 重放。显存为常规执行期间 PyTorch 已分配显存峰值，单位 MiB。最后两列比较同一模型切换递归后端前后的常规训练速度。混合模型中 FLA 仅加速递归层和因果卷积，稀疏层仍使用项目实现。

| 注意力 | 后端 | 常规 | 图重放 | 图模式相对 GQA-2 | 显存 | PyTorch 递归基准 | 加速 |
|---|---|---:|---:|---:|---:|---:|---:|
| gqa-2 | fa2 | 121157 | 128240 | 100% | 923 | — | — |
| mha | fa2 | 118813 | 119574 | 93.2% | 974 | — | — |
| gqa-4 | fa2 | 115370 | 119657 | 93.3% | 940 | — | — |
| mla | fa2 | 100300 | 125478 | 97.8% | 959 | — | — |
| gdn+qsa | fla | 85343 | 96396 | 75.2% | 1177 | 18155 | 4.70× |
| kda+dsa | fla | 75653 | 79554 | 62.0% | 1390 | 9908 | 7.64× |
| gdp | fla | 71453 | 73870 | 57.6% | 1341 | 4256 | 16.79× |
| kda+gated-mla | fla | 99675 | 102595 | 80.0% | 1189 | 9547 | 10.44× |
| gdp+sparse-mqa | fla | 46512 | 48269 | 37.6% | 1896 | 5396 | 8.62× |
| dsa | torch | 48982 | 49790 | 38.8% | 1723 | — | — |
| gated-dsa+indexcache | torch | 60750 | 62325 | 48.6% | 1463 | — | — |
| csa2 | torch | 54890 | 56614 | 44.1% | 1633 | — | — |

GQA-2 是每轮开始和结束两次中位数的平均值，常规分别 124114 和 118200，图重放分别 129090 和 127389。常规 MHA、图模式 MLA 在各自基线附近。GDN+QSA、KDA+DSA 和 GDP 有明显提升，仍存在吞吐差距。图重放只用于静态训练计算的性能测量，未接管正式训练循环。

## 测试范围

- WSL Linux，RTX 4060 Ti 16GB，PyTorch 2.9.1+cu128，FlashAttention 2.8.3，fla-core 0.6.2，BF16。批量 2，4 层，宽度 512，8 个查询头，头维 64，词表 8192，稀疏预算 64。固定深度宽度，参数量不同。
- 合成连续输入，随机初始化，全模型前向、交叉熵、反向传播。不计数据读取、优化器更新、首次编译或捕获。常规 9 次、图重放 15 次，每组去掉预热后取中位数。未测试长程收敛和真实数据吞吐。
- 常规测试比较同一组权重的 FLA 和 PyTorch 整段实现。GDN+QSA、KDA+DSA、GDP 的注意力参数梯度向量余弦相似度分别约 0.99947、0.99955、0.99989，相对 L2 差异约 3.25%、2.99%、1.51%。单独的 BF16 递归算子对照中输出相对 L2 差异约 0.7%。不能据此推断训练收敛一致。
- QSA 和 DSA 使用整段掩码，显存随上下文长度平方增长。实验只覆盖 2048 长度的吞吐。现有缓存解码仍使用原路径。
- [常规原始样本](full_sequence_4060ti.json) 和 [CUDA Graphs 原始样本](full_sequence_graph_4060ti.json)。图重放不报告捕获前已分配的内存池。图模式梯度校验基于同一后端的常规执行。

## 使用

现有 WSL 环境通过独立目录加载可选算子，原虚拟环境的 PyTorch 和 Triton 均保留。新环境需另装兼容的 PyTorch、Triton、FlashAttention 2 和 fla-core==0.6.2。

```bash
export PYTHONPATH="$HOME/.venvs/nanochat-fla-0.6.2:${PYTHONPATH:-}"
PY="$HOME/.venvs/nanochat-fa2-cu128/bin/python"
"$PY" -m scripts.bench_full_sequence --out full_sequence.json
"$PY" -m scripts.bench_full_sequence --graphs --repeats 15 --out full_sequence_graph.json
```

在现有 Base 训练命令中追加 `--attention gdn+qsa --full-sequence-backend fla`，也可选择 `kda+dsa`、`gdp`、`kda+gated-mla` 或 `gdp+sparse-mqa`。指定 `--full-sequence-backend torch` 使用项目整段参考路径。省略该参数时保留原训练策略。GQA-2 继续用默认的 FA2 full。整段稀疏路径不建议直接用于未经显存测试的长序列。

## 参考

- [Hugging Face Transformers 的 Qwen3.5](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) 提供 FLA 和 PyTorch 递归实现。
- [Moonshot Kimi Linear](https://github.com/MoonshotAI/Kimi-Linear) 给出 KDA 内核来源。
- [FLA](https://github.com/fla-org/flash-linear-attention) 提供 [GDN](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk.py)、[KDA](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/chunk.py) 和 [GDP](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_product/chunk.py) 的分块并行实现。
