# Shell 训练入口审计

本轮重新检查了工作树原有的七个 Shell 文件，追踪 Python 入口、训练配置、验证、断点和终端输出。审计基线由 `b7ceb4792cbb065b1d8690565f175d7ac3ee65b4` 和上一轮工作树变更组成。新增的 RL 脚本使入口及公用脚本合计八个。

| 脚本 | Python 路径和审计结论 |
| --- | --- |
| `4060.sh` | 通过 `scripts.campaign` 串联分词、Base、独立 Base 评估、SFT、固定评估和推理。单卡 BF16 预设使用独立的验证和测试数据。默认短训练用来验证流程。 |
| `acceptance.sh` | CPU 入口补齐 `data/data_auditor/tests`，并配置该包的导入路径。显式传入 pytest 参数时直接使用该组参数。GPU 入口走 `4060.sh`，质量入口使用显式封存评测输入。 |
| `miniseries.sh` | 8 个深度的 MHA 实验通过 `scripts.base_train` 和 `scripts.training_result` 运行并汇总。Base BPB 仅在终点执行，验证预算上限保留为 41,943,040 tokens。打开无缓冲输出。 |
| `scaling_laws.sh` | 4 档 FLOPs × 6 个深度的 MHA 实验同样只在终点评估 Base BPB，保留 52,428,800 tokens 上限。打开无缓冲输出。 |
| `speedrun.sh` | d24、8 卡、FP8 Base 流程将在终点执行 Base BPB，预算上限为 41,943,040 tokens。之后仍执行独立 Base 评估、SFT 和 Chat 评估。 |
| `runcpu.sh` | CPU/MPS 示例通过 `scripts.base_train`、`scripts.base_eval` 和 `scripts.chat_sft` 训练与评估，Base 和 SFT 分别使用其周期性验证配置。 |
| `training_helpers.sh` | 提供 Parquet 和 Python 环境检查、独立运行目录、扫描点调用及结果登记，由扫描和示例脚本引用。 |
| `rl.sh` | 独立调用 `scripts.chat_rl`，要求已有运行目录、显式模型 tag，以及一个 SFT 起始步或 RL 续训步。支持单进程和 `NPROC_PER_NODE` 指定的本机多卡。 |

`--eval-final-only` 只调度 Base 验证 BPB，CORE 和采样由各自开关控制。`--eval-every=-1` 会关闭 Base BPB。验证 token 数是上限，未达到上限的有限数据集只评估一遍。续训读取 checkpoint 中的原验证策略，旧 checkpoint 沿用周期性策略。

Base 和 SFT 终端输出使用优化器组顺序显示初始 LR 和抽样更新的实际 LR、调度倍率。每个成功更新的实际 LR 和调度倍率也记入结构化事件。以下命令只读取现有 checkpoint 和关联评估文件，向标准输出写 JSON。

```bash
python -m scripts.inspect_checkpoint --run-dir /path/to/run --stage base --model-tag TAG --step 20
python -m scripts.inspect_checkpoint --run-dir /path/to/run --stage sft --model-tag TAG --step 8
```

`saved_lr` 取断点中 rank 0 优化器最后保存的值，`initial_lr` 是该组调度基准。旧格式或仅含权重的断点可能缺少这些字段。SFT 历史验证指标标明实际评估步，最终报告需通过 checkpoint ID 校验。按数据阶段提供训练集指纹，Base 同时显示已记录的训练集签名及可用的 campaign 数据 SHA-256。

```bash
NANOCHAT_BASE_DIR=/path/to/run bash runs/rl.sh --model-tag=TAG --model-step=8
NANOCHAT_BASE_DIR=/path/to/run bash runs/rl.sh --model-tag=TAG --resume-from-step=60
```

RL 训练继续依赖原入口对 GSM8K、SFT 划分来源和 tokenizer 绑定的要求。

## 云端验证

云端验证目录为 `/hy-tmp/nanochat-validation-audit-20261215`。RTX 5060 Ti 上用 LCCC-Base 样本完成 BF16 Base/SFT 训练，并读取实际保存的模型与优化器元数据。Base 使用相同配置和数据跑 3 步，旧策略分别在第 0、1、2、3 步评估，新策略只在第 3 步评估。两者终点 BPB 均为 `3.786211765621142`。关闭 BPB 的运行没有触发评估。三个预设的启动参数已通过 Shell 回归覆盖。

| 验证 | 结果 | 默认目录下的证据 |
| --- | --- | --- |
| 默认 CPU 验收 | 1,015 通过，88 跳过。包含项目、数据和数据审计三个测试目录。 | `fixed2-cpu/acceptance/cpu-olQDg5sJ/result.json` |
| `4060.sh` CUDA 验收 | 3 步 Base、2 步 SFT、评估和推理全部完成。 | `fixed1-preset/acceptance/gpu-J38mtOBO/result.json` |
| BPB 调度对照和断点检查 | CUDA 对照、断点 JSON 和实际组学习率均通过检查。 | `fixed1-gpu.log`、`fixed1-gpu/base-inspect.json`、`fixed1-gpu/sft-inspect.json` |

交付版本位于 `fixed2`。第二次 CPU 验收修正了测试预置数据对初始最佳标签的旧假设。两次工作树的训练入口和断点检查代码经云端逐文件比较一致。所有回归都在云服务器执行。

RL 启动参数和 checkpoint 分支通过测试。实际 SFT checkpoint 的离线 RL 启动触发 GSM8K 缓存预检。本轮没有进行真实 GSM8K RL 训练，也没有在单卡机器上运行 8 卡 FP8 全量预设或完整扫描。
