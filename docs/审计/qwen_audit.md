# Qwen3-0.6B 本地回归与故障复现

WSL Linux，RTX 4060 Ti 16GB，PyTorch 2.11.0+cu126，Hugging Face 本地权重。项目专项 pytest 使用另一个 nanochat 测试环境。本文记录测试时的代码，未改动训练、推理或恢复逻辑。

## 风险与复现

| 优先级 | 现象与证据 | 建议和验收条件 |
|---|---|---|
| P0 | scripts/qwen_grpo.py:55 和 nanochat/qwen_runtime.py:104 未绑定适配器与训练状态。临时复制 step-1，将 training.pt 替换成 step-2 的文件，仍能成功跑到第 3 步。采样题号变为 14，正常对照为 17，适配器内容不同。正常恢复时日志和最终文件与连续运行逐字节相同。 | 保存时为模型、适配器、分词器和训练状态生成同一份校验清单。加载前核对目录步数、配置、权重与状态，交换任一文件应在更新前报错。普通训练也应覆盖同样的故障注入。 |
| P1 | nanochat/qwen_runtime.py:108 仅凭 nanochat_qwen.json 就选中缺失权重的 step-2，实际加载抛出 Unrecognized model，完整 step-1 未被选中。 | 自动选择时按编号降序验证完整性并报告跳过原因；显式指定损坏步数时直接报错。 |
| P1 | scripts/qwen_quant_check.py:72 对每批平均损失等权求均值。实际 LCCC 前 5 段按 4+1 切分，两批平均损失为 6.31243、7.18291。原函数给出 852.07，按有效预测 token 数加权为 656.24，偏高 29.84%。 | 累加有效 token 的总负对数似然及计数，最后求指数。用 1、4、5、7、64 段对照。常用的等长 64 段不受此问题影响。 |
| P1 | scripts/qwen_quant_check.py:13 使用 lstrip 跳过任意数量的逗号，漏逗号、多逗号都能通过。128 个空对话产生只含 EOS 的窗口。读够样本后也不验证文件尾部。 | 流式检查已消费的分隔符，拒绝空对话并报告记录号。完整文件校验可放入独立预检，保留按需读取。 |
| P1 | scripts/chat_cli.py:48 在 --qwen 路径仅检查模型最大长度。显式传 --inference-context-len 1 -m 12 仍能生成“中国的首都是北京。”，退出码 0。 | 使用用户指定上限与模型限制的较小值，或显式拒绝尚未支持的参数。 |
| P2 | scripts/qwen_quant_check.py:120 在空工作目录直接运行 fp8，完成耗时推理并写下部分指标后因缺少 hidden.pt 失败。训练还依赖 grad.pt。 | 运行前自检或按需生成 BF16 基线。记录模型版本、数据指纹和配置，防止旧结果混用。 |

以上故障在临时目录或隔离输出目录中复现。没有修改原始检查点。GRPO 改变采样组大小时会正常拒绝恢复。

## 真实模型与数值观察

取 LCCC 验证集开头 64 个 128-token 窗口。原始 PPL 使用逐 token FP32 交叉熵，窗口内 PPL 去掉 EOS 和紧随其后的位置，剩余 7489 个目标。Top-1 一致率在全部 8128 个预测位置上与 BF16 比较。批量变化次数统计同一窗口单独和 8 条一批预测末位时首选 token 的变化。偏差不等同于程序错误。

| 模式 | 原始 PPL | 窗口内 PPL | Top-1 一致率 | 批量变化 /64 | 解码 token/s |
|---|---:|---:|---:|---:|---:|
| BF16 | 763.91 | 341.63 | 100% | 3 | 56.34 |
| FP8 | 771.68 | 344.12 | 86.88% | 10 | 13.88 |
| Triton FP8 | 771.68 | 344.12 | 86.88% | 10 | 14.29 |
| bitsandbytes INT8 | 768.68 | 346.72 | 90.12% | 4 | 6.03 |
| bitsandbytes NF4 | 773.77 | 367.25 | 67.03% | 3 | 20.81 |
| bitsandbytes FP4 | 821.23 | 437.17 | 55.43% | 1 | 20.84 |

- 解码使用单条 128-token 前缀，排除预填充，每组连续 24 步，预热后 3 组取中位数。部分时段与 pytest、GGUF CPU 测试重叠。用于排查性能瓶颈，不作为严格的硬件跑分。
- 1、15、16、17、31、127、128、511、1024、4096 token 前向输出均有限。其余 9 个非单 token 长度分别对照缓存与全序列前向，INT8 在 17、1024 和 FP4 在 127 出现首选 token 不一致。建议增加 Top-2 分差、跨样本统计和更长上下文测试。
- 6 个中文请求分别单条与左填充批量生成。FP4 将 17+26 输出为 33。12-token 输出预算会截断部分回答，无法据此推定整体准确率。GGUF Q4_K_M 和 Q8_0 在 CPU 各自的 5 个短问题中都包含目标答案。GGUF 与 bitsandbytes FP4 采用不同量化格式。
- 独立冻结权重实验，FP8 解码从 14.07 到 18.67 token/s，Triton 从 15.22 到 19.18。额外显存约 414–417 MiB。该次 24 步输出与参考最大差为 0。只在模型冻结期间缓存，训练、重新加载、移动设备或更换适配器后需失效。未部署此优化。
- 362 项项目专项测试通过。单独重跑五种精度保存恢复、BF16/FP8 的 SFT、DPO、IPO、SimPO、蒸馏反向传播，以及随机小型 Qwen3 双进程 CPU/Gloo 恢复。没有实测双卡 NCCL、长周期 RL 或超过 4096 token 的上下文。

## 复测

从仓库根目录执行以下命令。使用与本机对应的 Qwen 环境。首次运行前确保本地缓存中已有 Qwen/Qwen3-0.6B。

```bash
source ~/.local/share/qwen3-fixed/qvenv/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
python -m scripts.qwen_audit --data /mnt/d/LLM数据集/LCCC-base-split --output outputs/qwen_plus/audit-repeat
python -m scripts.qwen_ddp_check
```

详细记录在 [audit.json](../../outputs/qwen_plus/audit/audit.json)、[故障注入](../../outputs/qwen_plus/audit/negative.json)、[五段 PPL](../../outputs/qwen_plus/audit/ppl5.json)、[缓存对比](../../outputs/qwen_plus/audit/cache_ab.json)、[GGUF](../../outputs/qwen_plus/audit/gguf.json) 和 [pytest](../../outputs/qwen_plus/audit/tests.xml)。这些是本地输出。主脚本记录观察值，故障探针返回的异常行为需要按上表判读，进程退出码不代表全部通过。
