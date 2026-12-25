# 模型、数值、推理和注意力专项

本轮只编写验证代码。各项均为 **NOT VERIFIED**，未执行 Python、静态检查、pytest、预检或性能实验。以下命令供后续在 WSL 的项目虚拟环境中手动运行。

## 入口

在 `/mnt/d/nanochat` 下运行。每次使用全新的微型随机权重，模型默认两层、宽度 64、4 个查询头、64 个上下文位置。工程正确性与正式模型能力单独报告。

```bash
python -m pytest -q tests/test_validation_model.py -m 'not slow'
python -m scripts.validation --module architecture,numerics,inference,attention --profile cpu --dtype fp32 --backends auto,math --lengths 64,128 --warmup 2 --steps 4 --repeats 2 --seeds 42 --timeout 900 --continue-on-error
python -m scripts.validation --module architecture --profile cpu --dtype fp32 --formal --seeds 42 --timeout 1200
python -m scripts.validation --module attention --profile 4060ti --dtype bf16 --backends auto,math,flash,efficient,cudnn,fa2,fa2-torch --lengths 64,128,256 --warmup 5 --steps 20 --repeats 3 --seeds 42 --timeout 1800 --continue-on-error
```

可按设备改为 `--profile 3090` 或 `--profile a800`，按精度单独运行 `--dtype fp16` 或 `--dtype bf16`。CPU 结果无法证明 CUDA、NCCL、跨流或图捕获路径正确。独立测试 `tests/test_fp8_numerics.py`、`tests/test_optimizer_gradient_policy.py` 和 `tests/test_optimizer_numeric_audit.py` 覆盖其他精度与优化器专项，需结合现有全量回归执行。当前验证入口没有启用正式训练。

## 范围和拒绝矩阵

| 入口 | 实际链路和判据 | 限制 |
| --- | --- | --- |
| `architecture` | GPTConfig、GPT.init_weights、前向、反向和两次 AdamW 更新。核对参数计数、初始化、形状、有限性、关键参数更新、因果性、单位置、批间隔离、文档重置和左右填充 | 按项目接口以 -1 文档号隔离填充。无通用 attention_mask 参数 |
| `numerics` | 项目 CE、RMSNorm、SwiGLU、GQA、BASE 调度和 MuonAdamW 的 AdamW 分组。用 FP64 参考比较损失、梯度、裁剪、矩与权重更新 | 微批按 1、23、0 个有效标签累积。全空批应有连接计算图的零损失和零梯度，真实训练跳步须另跑生命周期回归 |
| `inference` | GPT.generate、Engine、KVCache、ContinuousBatch。整段、逐 token、7 token 分块、批量复制、异长请求并发、取消、溢出、缓存重置、EOS 与长度停止、四档控制 | 用本地特殊 token ID 夹具隔离 Tokenizer 与工具。推理上下文超限必须拒绝，禁止静默截断。重复惩罚接口缺失时单列 PENDING INTEGRATION |
| `attention` | 真实 flash_attn_func、flash_attn_with_kvcache 和 PyTorch Profiler。独立 FP64 因果参考、MHA/GQA 头映射、前向、反向、KV 写入及读出 | 微基准计时含掩码 CE 与反向，不含优化器。仅代表此固定形状的算子与损失 |

| 选择 | 配置或约束 |
| --- | --- |
| 默认正例 | Dense MHA、GQA、MLA、GDN、DSA、长短窗口混合、MoE、SwiGLU、额外残差、High Base RoPE、Partial RoPE、HP-RoPE、Attention Gate、MTP、条件嵌入 |
| 额外正例 `--formal` | GDN+QSA、KDA+DSA、KDA+Gated MLA、GDP+Sparse MQA、Gated DSA+IndexCache、CSA2、GDP。遵守 QSA 等至少 4 层和 CSA2 至少 3 层的约束 |
| 必须拒绝 | 分组头数不能整除、MLA/GDN/DSA 与不兼容的 GQA 布局、MLA 与 DSA 或 QSA 冲突、2 层 QSA、Gate 与 MoE、非法路由预算、MTP 与自定义旋转几何、奇数旋转维度 |

模型原生初始化将部分输出矩阵置零。探针先检查该初始化，再对微型内存模型使用非零输出矩阵与 Smear 系数，避免残差绕开被测分支。初始控制表为零时要与关闭控制完全一致。开启后检查学习信号、不同控制档位的输出变化及同一 KV 请求内禁止切换档位。

## 结果解释

- `scripts/validation/model.py` 保存绝对误差最大值、相对误差最大值和相对 L2，两项相对量以 FP64 机器精度保护零分母。异常 NaN/Inf、空张量、错误形状直接失败。固定梯度 [3, 4, 0] 单独验证裁剪与解耦权重衰减，第三个分量只受衰减影响。另注入非有限梯度和平方范数溢出样本，要求优化器拒绝且状态不变。
- `scripts/validation/model_inference.py` 对同一前缀保留首次分歧前的 logits。记录容差内 argmax 不一致的位置、实际和预期 token，另存生成序列及停止原因。发生 token 分歧即失败。GPT.generate 无 Top-P 参数时使用无缓存前向配合项目采样器作为参考。
- `scripts/validation/model_attention.py` 中 `auto` 表示 SDPA 自动调度，`math,flash,efficient,cudnn` 强制对应 SDPA 内核。`fa2,fa3` 分别请求外部内核，`fa2-torch` 对应项目 PyTorch Flash 封装，`native-auto` 使用项目自动选择。每项按训练、预填充、单步解码分开记录实际算子及设备内核。强制后端回退、无实际调用证据均不能通过。GPU 专属路径在 CPU 上记 BLOCKED。依赖缺失或设备不兼容时查看具体原因，不重试替代内核。
- Attention 固定 batch 1，查询头 4、KV 头 4 或 2、头维度 32。合成目标每 4 个屏蔽 1 个，以实际非忽略标签数报告有效吞吐。短模式长度可设 2 至 256，正式微基准最多 2048，以限制 FP64 参考的二次内存开销。长上下文能力另走专门入口。
- 每次重复启动独立 Python 子进程，原始记录写入 `attention-序号.json`。预热、参考计算和 profiler 均不计入计时。CPU 使用单调高分辨率计时，GPU 使用 CUDA Event。报告单步和独立进程均值两组统计，标准差按总体计算，CV 为标准差除以均值，P95 使用最近秩。显存为计时段 PyTorch 峰值已分配字节。缺失、重复、失败或跨进程发生后端变化的组不得作为完整性能样本。

## 风险与交接

基线为 `main@ce3656f` 及并行窗口尚未提交的模型和控制代码。仅新增验证代码与测试。未改模型架构、权重、训练配置或历史断点。若模型开发分支尚未提供控制参数，相关集成需等待合入。单独执行这些检查无法给出多 Rank、多 Stream、训练恢复、数据完整性或正式能力结论。当前没有来自执行记录的生产缺陷、性能数字或通过项。
