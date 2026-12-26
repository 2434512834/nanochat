# A17 原生上下文探针

## 修改前计划

基准为 main 下的 969605f505095606950f5ed4fa35be52d92606be。调用入口 scripts.probe_native_context 与 tests/test_probe_native_context.py 未有工作区改动。关联的 scripts/validation/context.py、nanochat/gpt.py、nanochat/flash_attention.py、nanochat/engine.py、nanochat/optim.py 含已有修改，本次只读并复用。仓库审计政策、依赖与整体工作树基线见同轮 [静态审计记录](a25_a29_static.md)。

已有 scripts.validation.context.native → probe 和独立 CLI → probe → GPT.forward → AdamW 路径只报告合成单步的总梯度及头部增量，未查优化器状态，耗时为主机墙钟。原始四档单卡输出位于 WSL 的 /tmp/nc_full_01a2afb7/native{,1m}.jsonl，不覆盖。新增可选诊断，不改原来三参数调用、模型结构、优化器和训练行为。使用 scripts.validation.context.physical 已有全长、旋转位置和 KVCache 校验，保持原有 1e-5 绝对与相对容差及贪心 token 一致要求。

风险对应 4.1–4.6 及 4.9，特别是异步 CUDA 计时、BF16 非有限值、首步状态缺失、空更新、缓存写入边界、1M 峰值与错误性能解读。计划覆盖 CPU 原有/可选路径、极短输入、损坏矩状态、CLI 和单卡四档串行复测。只写独立结果文件。未修改 checkpoint、数据、分词器或分布式契约，4.7 与 4.8 不涉及。未改变训练实现，不作性能加速或真实长文本能力推断。

### 追加修复前记录

原 fa2-torch 在 1M 验收失败后，先做相同输入的独立诊断。重复末 Q 仍调用分片归约。单独替换解码内核也不能保证跨库逐元素相同。外部 flash_attn 2.8.3 同时负责全量与缓存、显式 num_splits=1 的临时四档试验通过原有检查。拟沿用现有 fa2 后端，在 GPT.configure_attention_backend → AttentionBackend → flash_attn_with_kvcache 增加仅显式请求时启用的单分片选项，在探针记录其选择。预检沿用同一配置。禁用时不传额外内核参数，不改变环境变量、默认后端和容差。

改前 flash_attention.py 和 gpt.py SHA256 前缀为 95b9a0f35685 和 e3b560d7bc9f。二者均含并行编辑，限于局部补丁。新增风险为后端错配、只读缓存写入、预检配置不一致与单分片吞吐下降。验证错误组合、默认参数、读写边界、缓存对照、四档单卡入口和旧注意力回归。探针数据仅限同一实验，不能据此保证其他形状、种子、内核或环境逐位等价。

## 复现与解读

```bash
export PATH="$HOME/.venvs/nanochat-fa2-cu128/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0 TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
python -m scripts.probe_native_context --device cuda --verify-update \
  --lengths 12288 32768 131072 1048576 --output "$out/native_diagnostic.jsonl"
```

省略 `--verify-update` 时保留原调用与字段。开启后核对全部可训练参数的 AdamW 步号、梯度、两个矩和偏差校正后的首步更新，再在同长度的另一条固定随机序列上执行全量推理、前缀写入与最后一个 token 解码。CUDA Event 覆盖前向至优化器完成，后置推理和 Profiler 不计入更新耗时。报告还包括最后查询的分块 FP64 注意力参考和实际内核名。启用诊断会额外持有全量 K/V，增加显存占用。每个长度重新建模，记录独立，输出必须使用新文件，验证失败会先写入 FAIL 行再以非零状态退出。

### 实测

WSL Linux，Python 3.12.3，PyTorch 2.9.1+cu128，RTX 4060 Ti，单层、单头、64 维、128 词表，BF16 fa2-torch，FP32 主参数，seed 42，所有位置有监督。以下为独立单步观测，含首次启动及共享设备负载影响，不据此作性能对比。

|长度|Loss|裁剪前梯度范数|输出头增量范数|Event 毫秒|有效 token/s|含诊断峰值字节|末位 logits 最大绝对差|
|---:|---:|---:|---:|---:|---:|---:|---:|
|12,288|4.852127|0.072189|1.254138|673.35|18,249|68,214,784|0|
|32,768|4.852026|0.044403|1.254136|46.38|706,582|176,513,024|0|
|131,072|4.852079|0.022233|1.254059|467.45|280,397|644,571,136|0|
|1,048,576|4.852062|0.007820|1.254128|22,828.32|45,933|5,028,011,520|0.00097641349|

四档模型配置 SHA、Loss、梯度范数和输出头增量与原探针一致。每档 12 个参数张量均完成一步更新检查，首步参数与 FP32 参考的最大绝对差为 0。初版推导利用代数约分，引入了近零点的舍入差，改为显式使用 FP32 矩、偏差校正及末次乘加后通过，原容差未变。

**P1，1M 末位预测一致性 FAIL。** 全量和缓存结果贪心 token 相同，索引 83 的 logit 差 0.00097641349，超过 `rtol=atol=1e-5` 的既有要求。三次复测均重现。全量与缓存的末 Q 及全部 K/V 经逐元素对比一致。全量与前缀走因果 `flash_fwd_kernel`，单 token 查询读取全部 1,048,576 个已写位置，关闭因果遮挡，走 `flash_fwd_splitkv_kernel` 和 `flash_fwd_splitkv_combine_kernel`。末位 attention 输出最大绝对差 0.0009765625，两条路径相对 FP64 参考的最大绝对误差分别为 0.000838645、0.000463793。证据指向不同内核的数值归约差异，未观察到 KV 输入或末位对齐错误。追加小张量对照，检查重复末 Q 后非因果查询的内核选择与数值变化，只运行诊断，不更改生产路径。

独立小张量对照使用 12,288 与 32,768 长度、种子 42 与 43、单头 BF16、头宽 64。使用同一组 K/V，将最后一个 Q 分别重复至 2、64、128 行，使用非因果全窗口，另测双行右下对齐因果路径。全部仍选择 split-KV 和 combine。四组非因果双行输出末位均与单行逐元素相等，对全量末位的最大绝对差均为 0.0001220703125。该方案未消除误差，未引入生产路径。单次诊断 PyTorch 分配峰值 33,688,064 字节。

CPU 执行 `python -m pytest -q tests/test_probe_native_context.py` 得 16 通过。另在单卡执行 `python -m pytest -q tests/test_optim.py::test_adamw_matches_torch_reference` 得 1 通过。后者在先前隐藏 GPU 的 CPU 运行中曾跳过，已用真实 CUDA 单独执行。变动文件 py_compile、Ruff 与 git diff --check 通过。四档原生单步训练验证通过，1M 缓存严格一致性未通过。真实长文理解、检索质量、持续训练、恢复、完整模型显存与吞吐均未验证。

## 显式单分片路径的正式复测

在同一 WSL 环境、同一 GPU 和 seed 42 上运行。此命令要求已安装外部 flash_attn，本机为 2.8.3。原命令不变，默认探针仍使用 fa2-torch。

```bash
out=$(mktemp -d)
python -m scripts.probe_native_context --device cuda --verify-update --fa2-single-split \
  --lengths 12288 32768 131072 1048576 --output "$out/single.jsonl"
```

应用程序可显式调用 `model.configure_attention_backend(device, "fa2", fa2_single_split=True)`。开关只作用于该模型绑定的外部 FA2 缓存预填充和解码，传入 num_splits=1。原有 preflight 一并使用该后端。未请求时不传该关键字。指定其他后端或非法类型时提前报错。未改自动选择规则，也不在失败后偷偷重试其他后端。

|序列长度|Event 毫秒|有效 token/s|含核验峰值字节|末位最大绝对差|AdamW 最大更新误差|
|---:|---:|---:|---:|---:|---:|
|12,288|463.63|26,504|68,214,272|0|0|
|32,768|66.81|490,431|176,512,512|0|0|
|131,072|571.39|229,393|644,570,624|0|0|
|1,048,576|27,400.99|38,268|5,028,011,008|0|0|

四档的模型配置摘要、损失、梯度范数和头部更新量逐项等于同一配置的原探针。复用 physical 的全量与 KV 严格检查，贪心 token 相同，原容差通过。Profiler 可见外部全量 flash_fwd_kernel、缓存 flash_fwd_splitkv_kernel，没有跨分片 combine。外部实现直接调用扩展，ATen SDPA 观测器的 calls 为空，因此不能用这份记录作逐元素 Q/K/V 对照。外部试验与默认试验设备负载、预热和执行时段不同，未作横向性能结论。

默认路径 **FAIL** 仍保留。显式单分片在这个模型、四个长度及此种子下 **PASS WITH LIMITATIONS**。另测 12K、32K 的 8 组相同 Q/K/V，跨库比较 PyTorch 全量与外部只读单查询仅 5 组逐位相同，最大差 0.00006103515625。禁用跨分片合并不能保证任意输入或不同实现的逐位等价。详见 [默认记录](../../outputs/full_development_01a2afb7/native_diagnostic.jsonl)、[单分片记录](../../outputs/full_development_01a2afb7/fa2_single.jsonl) 和 [跨库对照](../../outputs/full_development_01a2afb7/native_external.json)。
