# 稀疏 Attention 后端

QSA 与 DSA 使用独立参数选择后端。未指定时，新 QSA 训练选用 Compact，
新 DSA 训练选用 Compact。`--attention-backend` 仍负责普通稠密 Attention，
`--full-sequence-backend` 负责整序列执行策略，不表示 QSA/DSA 算子类型。

| 路线 | 参数 | 后端 | 用途 |
| --- | --- | --- | --- |
| QSA | `--qsa-attention-backend=reference` | Reference | 正确性参考 |
| QSA | `--qsa-attention-backend=compact` | Compact | 通用后备实现，新的默认值 |
| QSA | `--qsa-attention-backend=triton` | Triton | CUDA 训练实现，要求安装 Triton |
| DSA | `--dsa-backend=compact` | Compact | 通用选中键 gather，新的默认值 |
| DSA | `--dsa-backend=indexed` | Indexed | 受硬件、形状和执行模式限制的 CUDA BF16 候选实现 |
| QSA 推理 | `--qsa-attention-backend=flashinfer` | FlashInfer | 显式启用的推理后端，不支持训练 |

训练 CLI 不接受 QSA FlashInfer；Chat CLI 可以在加载 QSA checkpoint 时将它作为
推理覆盖项。缺少相应扩展或不满足硬件条件时，显式后端报错，不会静默切换。

QSA checkpoint 必须显式保存 `qsa_attention_backend`。缺少该字段或使用废弃名称时，
加载会报错。DSA BASE 续训从 `training_policy.dsa_backend` 读取后端，只认可
`compact` 和 `indexed`。整序列策略单独保存在 `full_sequence_backend`。

## A100/A800 待执行的性能验收

仓库目前连接的是 RTX 3090（SM86），因此不能据此选定 SM80 最优布局，
也不能删除尚未完成 SM80 验收的 Triton 块布局或 DSA Indexed 计算路径。
在 A100/A800 上用相同环境执行：

```bash
PYTHONPATH=. python -m scripts.accept_sparse_backends_sm80 \
  --shape 512:4 --shape 2048:2 --shape 8192:1 \
  --warmup 2 --steps 3 --repeats 3 \
  --output outputs/sparse-sm80-single.json

PYTHONPATH=. torchrun --standalone --nproc-per-node=2 \
  -m scripts.accept_sparse_backends_sm80 \
  --shape 512:4 --shape 2048:2 --shape 8192:1 \
  --warmup 2 --steps 3 --repeats 3 \
  --output outputs/sparse-sm80-ddp.json
```

脚本固定模型、输入、BF16、优化器和随机种子，分别记录前向与梯度相对 L2
误差、Loss、每次重复的 step 时间和 tokens/s，以及 GPU 峰值显存；
结果包含三次预热后重复的中位数。8,192 token 形状检查长序列训练稳定性。
单卡与 DDP 需分别验收。脚本要求 A100/A800 SM80；开发机可用
`--allow-non-sm80-smoke` 做非资格性运行。
现有 BASE 策略禁止 DSA Indexed 与 DDP 组合，脚本在该组合下记录
`blocked_by_base_train_ddp_policy`，不将实验 Kernel 的可能运行视为生产兼容。

## 本次重构结论

- QSA 根据显式配置执行 Reference、Compact、Triton 或 FlashInfer。
  Legacy 的自动分派与历史后端别名已删除。
- Triton 的逐 token 和块索引布局共用 `qsa_triton._qsa_indexed` 前向及反向 Kernel。
  验收脚本在内存中指定块布局，用于 SM80 对照实验。
- DSA Compact 通过选中键 gather 与 SDPA 实现通用训练和推理。
  Indexed 使用专门的 Triton 选键与注意力反向，受 SM80/SM89、形状、
  非确定性 BF16 和单卡 BASE 策略限制。两者覆盖范围尚不等价，未删除 Indexed。
- `scripts/bench_qsa.py` 运行块布局实验，SM80 验收脚本同时量测两种 Triton 布局。

此前版本在 RTX 3090 上以 512 token、batch 1、一次预热及三次重复
完成了脚本冒烟测试。相对 Reference 的 QSA 前向/梯度相对 L2：Compact
约 `8.0e-5 / 4.6e-5`，Triton 与块布局约 `9.5e-5 / 4.4e-5`。
单步中位数分别约 144.94、121.51、122.34、121.47 ms；这些数值包含
完整小模型更新，不可用于选择 A100/A800 后端。DSA Compact 为 18.73 ms；
Indexed 在 SM86 上明确标记 `unsupported_hardware`。原始三次重复记录在
`outputs/final-acceptance/run4-3090/sparse-smoke-final.json`。
3090 定向回归为 72 passed、13 skipped；历史配置、缓存和训练模式回归为
53 passed、3 skipped，日志分别保存在同目录的
`sparse-refactor-final-tests.log` 和 `sparse-compat-tests.log`。
