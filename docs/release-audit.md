# 开源发布验收

基线为 `1e7d485`，全量验收版本为 `e3c488c`。下文单列其后的 BF16 修复与定向复测，其他并行修改不在本次验收范围内。中间的整理快照包含同期的 MiniMind 入口和文档调整。验收版本还包含原生混合选项、RoPE 方向和 RMSNorm 精度变更。历史模型的数值兼容性需要单独验收。

## 本地追加验收

在 `e3c488c` 之后的工作区，WSL Linux 使用 Python 3.10 和 3.12、PyTorch 2.9.1、RTX 4060 Ti 16 GB。按 `python -m pytest --collect-only -q` 收集的完整用例 ID 合并 CPU、CUDA 和可选依赖环境的分批 JUnit 报告。失败项以修复后的复测结果为准，其他环境的跳过不会覆盖已运行的结果。

| 收集 | 通过 | 失败 | 跳过 |
| ---: | ---: | ---: | ---: |
| 7,333 | 7,329 | 0 | 4 |

- 四项需要两张可见 GPU，分别验证跨设备参数更新监控、跨设备 Adam 梯度裁剪、ZeRO-2 分片恢复和 MoE 多进程重启。后两项还需要 NCCL。
- 评估安装 `--extra hf --extra eval`。LM Evaluation Harness 0.4.13 在锁定的 Transformers 4.57.6 上验证微型 Qwen3，在隔离的 Transformers 5.26.0 上额外验证 Qwen3.5。对比随机初始化模型的逐词元对数概率与直接前向结果，未评估预训练权重的能力。
- 使用 [LongBench](https://huggingface.co/datasets/zai-org/LongBench) 的 `gov_report.jsonl` 验证长文本位置编码。取不同文档构造训练和验证分片，以固定的字节级测试分词器执行 2,048 到 12,288 的长度预热，验证 FA2 确定性反向传播下的连续训练与断点恢复。
- 原先的 BF16 梯度用例把 Math 和外部 FA2 直接比较，18 项超限。调整为 PyTorch Flash SDPA 与外部 FA2 比较后，标准 wheel 仍有一项梯度和一项首步更新超限。按[严格构建说明](../CONTRIBUTING.md#fa2-梯度验收)关闭快速数学，保留梯度相对 L2 小于 `1e-3` 和首步更新相对误差小于 1% 的断言，28 项通过。独立的 Math 参考测试仍使用 FP32/FP64 校验。
- 本机严格构建只编译了用例所需的 BF16 头维度 32 和 64，维度 32 未编译 dropout、ALiBi 和 softcap 变体。常规 CUDA 回归使用标准包。结果不涵盖所有源代码构建组合，也不证明不同注意力后端逐位一致。

## 代码和依赖

| 指标 | 基线 | 整理快照 | 验收版本 |
| --- | ---: | ---: | ---: |
| 源码树文件 | 2,019 | 2,025 | 2,025 |
| Python 文件 | 1,529 | 1,535 | 1,535 |
| Python 有效行 | 217,697 | 217,832 | 217,942 |
| 跨文件重复组 / 多余定义 | 8 / 9 | 0 / 0 | 0 / 0 |
| Shell 脚本 | 3 | 3 | 3 |
| Markdown 文件 / docs 目录文件 | 28 / 24 | 28 / 24 | 28 / 24 |
| 核心依赖 / 锁定包 | 16 / 121 | 16 / 121 | 16 / 121 |
| CPU 通过 / 失败 / 跳过 | 6,638 / 27 / 649 | 6,673 / 0 / 649 | 6,678 / 1 / 649 |

两个 Git 版本按跟踪文件统计。中间快照还包括当时未跟踪的六个新文件。从基线到验收版本共新增六个文件、修改 144 个文件。新增内容为四个训练模块、入口回归测试和共享测试辅助代码。

Python 有效行按 `tokenize` 中语法令牌的起始行去重，排除空行、注释、缩进和文档字符串。扫描包括测试、研究和实验。重复检测比较跨度至少五行的函数、异步函数和类，忽略定义名与位置，按跨文件的相同 AST 分组，每组只计超出首份的定义。该方法不能识别所有语义重复。九份重复定义涉及摘要计算、正整数校验、性能采样、模拟中断、测试分词器和 FP32 测试环境。

未删除跟踪文件或把回调认定为死代码。清理了一个空的本地重定向文件。保留 Hugging Face 分词器钩子、按字符串注册的入口、硬件后端和研究记录。部分预测结果内容相同，但实验清单分别引用它们。Ruff 对未使用导入、未使用局部变量和重定义的诊断从 43 条降至 0 条。核心、开发、研究与可选依赖均有调用场景，锁文件未变。

## 训练和兼容性

- BASE、SFT 和 RL 由 `main()` 驱动。导入模块不会启动训练。设备、注意力后端和训练引擎的选择见[训练命令行](../scripts/training_cli.py)。BASE 和 SFT 的 Muon 动量调度分别保留。
- [训练运行时](../nanochat/training/) 负责精度、随机状态、预算与恢复校验。检查点代码可独立于训练命令导入。旧的 `chat_sft_core`、`chat_rl_state`、`sft_admission` 和 `optimization_profile` 仍导出相应接口。
- [阶段采样](../nanochat/training_routes/sampling.py) 负责读取样例与生成采样计划。文件摘要统一调用 `nanochat.task_cache_integrity.file_sha256`。公开训练、推理与三个硬件入口见[训练入口](training_launchers.md)。
- 基线的 27 项失败包括注意力回退 1 项、sink 探针 4 项、缓存基准 6 项、训练预算 14 项、CPT 与持续训练各 1 项。修复了探针的投影状态继承，补齐测试输入中的精度、计算量和执行版本信息，兼容旧 CPT 的显式原生 RoPE 和旧记录中整数零表示的禁用回放分块。新配置仍拒绝已退役的分块参数。

## 本地复核

```bash
uv sync --locked --extra cpu --extra hf --group dev
source .venv/bin/activate
uv lock --check
uv pip check
ruff check nanochat scripts data eval advanced_llm tests experiments tasks rsi
ruff format --check nanochat/__main__.py nanochat/data_profile.py scripts/run_training.py
for launcher in runs/*.sh; do bash -n "$launcher" || exit 1; done
python -m nanochat --help
python -m scripts.base_train --help
python -m scripts.chat_sft --help
python -m scripts.chat_rl --help
python -m scripts.chat_serve --help
python -m nanochat smoke --device-type cpu --mode smoke
python -m pytest --collect-only -q
python -m pytest -q
```

- Python 3.10.20 和 PyTorch 2.9.1 CPU 的完整计数按收集文件分成 20 组，使用 `python -m pytest -q --tb=short -p no:cacheprovider` 后接各组文件，隔离缓存并关闭联网下载。整理快照共 531 个测试文件、7,322 个用例。共享测试辅助代码调整后另测 214 项通过、2 项跳过，模型实验和入口复测 122 项通过，未重复计入全量。
- 在 Python 3.12 中执行 [CI](../.github/workflows/ci.yml) 的 CPU 选测及编译嵌入测试，1,175 项通过、11 项跳过。单独按 [README](../README.md) 仅启用 CPU 依赖安装，最小示例通过。
- CPU 合成数据验收包括分词器、BASE 和 SFT 各八步、故意中断与恢复、生成。整理快照与基线的结果 JSON 逐字段相同，两阶段均通过逐位恢复。
- 编译检查覆盖全部 Python 文件。导入检查覆盖运行时、训练脚本、数据、评估和研究等 820 个模块。测试通过 pytest 执行，项目样例中的独立仓库和导入时会运行实验的模块未作批量导入。Notebook 只检查文件结构。另检查 JSON、JSONL、YAML、TOML、CFF、命令参数文件及 Markdown 相对路径。对照注册表核实了 10 个入口目标。

## 数值兼容性

新建原生模型时，`smear`、`backout` 和 `residual_lambda` 默认关闭。测试中需要完整历史梯度或特定缓存状态的场景改为显式开启相应选项，A 系列实验配方固定使用历史设置。开关变更后的中间版本出现了 25 项失败，修正后按原编号逐项重跑，与新增的 BASE 恢复测试共 26 项通过。最终回归重新收集了 7,328 项，保留基线的全部测试编号，并新增 14 项。

在相同合成输入、模型种子 123、洗牌种子 321、CPU 严格 FP32 和 SDPA 下，加入原生混合选项后、变更 RoPE 和 RMSNorm 前的快照通过显式添加 `--smear --backout --residual-lambda` 复现了基线验收 JSON。在 `e3c488c` 上重复相同检查，BASE 验证 BPB 在基线为 4.74070623，显式开启三个选项后为 4.74069616，使用新默认值为 4.74115171。SFT 结果也有差异。这些数值仅用于检测同一合成样例的变化，不能推断模型质量。因此，使用同一版本进行逐位恢复的结果不能证明跨版本训练轨迹一致。旧实验需保留对应 Git 修订、模型配置和数据快照。

### CPU BF16 文档隔离

`e3c488c` 全量回归的唯一失败是 `tests/test_vendor_attention.py::test_vendor_attention[bfloat16-rg-lru+swa]`。文档拼接前后的 Q、K、V 相同。最后一层 SDPA 的 FP32 累加受额外掩码位置影响，一个值落在 BF16 舍入边界的另一侧，最终有 3 个输出超出原容差。

[CPU 参考路径](../nanochat/flash_attention.py) 在关闭梯度、未启用编译且无 dropout 的 BF16 拼接推理中按文档计算，保留窗口掩码、FP32 累加和最终 BF16 舍入。启用梯度时仍使用整段计算。CUDA、原生 BF16 路径和 KV 缓存未改。短文档较多时会增加 CPU 调用次数，尚无吞吐基准。

- 在 300 个种子、全窗口、左窗口 4 和左窗口 0 下，逐文档比较输出，不一致的文档片段由 14 个降为 0 个。新增 [3 项零容差回归](../tests/test_attention_fallback.py)。
- 修复后候选版本保留 2,025 个文件、1,535 个 Python 文件，有效代码行 217,978。按相同口径复扫，跨文件重复组仍为 0。收集 7,331 项，原测试编号全部保留。
- Python 3.10 CPU 定向回归覆盖 17 个文件，288 项通过、102 项跳过，包括原失败用例。Python 3.12 执行 `python -m pytest -q tests/test_attention_fallback.py tests/test_vendor_attention.py`，124 项通过、34 项跳过。未对这次修复后的全部 7,331 项重新跑一遍。下列 CUDA 定向回归也已复跑。

## CUDA 验收

在单独的 CUDA 环境执行以下命令。

```bash
uv sync --locked --extra gpu --group dev
source .venv/bin/activate
python -m nanochat train gpu auto check
python -m pytest -q tests/test_gpu_integration_regressions.py tests/test_kv_cache_gpt.py \
  tests/test_bf16_gqa_inference.py tests/test_plain_profile.py tests/test_rotary_modules.py \
  tests/test_attention_sink_probe.py
python -m nanochat smoke --device-type cuda --mode smoke
```

RTX 4060 Ti 16 GB、PyTorch 2.9.1+cu128 的定向回归 104 项通过、1 项跳过。严格 FP32 的 BASE、SFT、逐位恢复和生成通过。

## 发布前仍需复核

- 对准备发布的最终修订重新执行完整回归。复查历史模型在 RoPE 方向、RMSNorm epsilon 和原生混合默认值变更下的加载、评估及继续训练表现。

- 源码树的常见凭据和本地路径扫描未发现可确认的真实密钥、模型权重或训练检查点。测试中有模拟凭据和地址，教师数据含示例邮箱。该检查不覆盖完整 Git 历史。推送前核对拟发布的文件清单、历史对象与外部资产授权，参见[第三方声明](third-party.md)。
- 本地复测不覆盖 GitHub 托管工作流实跑、A100/A800/H100、完整多卡 CUDA 组合、全部可选内核及长时间训练。部分研究记录绑定源码摘要，复现原始结果时应使用记录指定的修订版。
