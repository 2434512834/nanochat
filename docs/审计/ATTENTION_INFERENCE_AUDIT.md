# 注意力、实际 GPU 内核与推理审计

**PASS WITH LIMITATIONS。** 本地 4060 Ti 的连续 GQA、独立文档 GQA 和 MHA 共 16 种计划，15 种完成前向、反向、参数写回与内核取证。另 1 种强制 Efficient GQA 被明确拒绝。已修复空预检报告导致的假失败。未在本机验证 FLA、FlashInfer、分页 KV 或非本机设备。

基线指向 [全仓报告的本地 SHA-256 清单](FULL_REPOSITORY_AUDIT.md)。遵照用户要求未检查版本库，未请求远程资源。WSL Linux、Python 3.12，NVIDIA GeForce RTX 4060 Ti，SM 8.9，Torch 2.9.1+cu128，CUDA 12.8，flash-attn 2.8.3，Triton 3.5.1。本节先核实调用链和预检，随后在同一配置下对照梯度、写回及缓存。预定风险包含配置名与内核不符、分段掩码退化、KV 越界或脏状态、随机采样与停止条件、异步计时失真。修复限于报告收集，不更改调度、数值、缓存或权重格式。

## 1. 选择路径与误报

- `nanochat/attention/fa2_train.py:7–35` 在 BASE 未显式指定时优先考虑 CUDA 半精度标准注意力的外部 FA2。显式 auto 进入 `nanochat/flash_attention.py:113–165`，本机 BF16 且头宽 64 候选为 FA3。`nanochat/gpt.py:224–242` 对某些变体限制为 auto / sdpa。选定 Flash 内核加载、前后向或缓存预检失败会抛错。额外的分段 FA2 要求连续、全窗等条件。
- `nanochat/attention_common.py:33–66` 和 `nanochat/attention/fa2_train.py:38–52` 负责实际派发。独立文档 FA2 计算段偏移并走 varlen。其他独立文档可能改走显式掩码 SDPA，直接性证据见 `nanochat/flash_attention.py:446–464` 的掩码提前返回。`nanochat/attention_report.py:18–51` 区分 requested、selected、training_backend，但单靠这些字段区分不了 SDPA 下的数学、Flash 或 cuDNN。直接 API 调用方特别要区分选定的后端和分段后的执行路径。这里未把普通 SDPA 的合法动态派发当作显式强制内核成功。
- `nanochat/attention/fla_train.py:5–38` 是 GDN 等全序列算子，`scripts/base_train.py:751–806` 单独判断是否安装、设备与配置。当前 WSL 环境 find_spec 检查没有 fla 和 flashinfer。未找到本地主路径接入 FlashInfer，也未将普通 Torch 算子通过算作 FLA 数值通过。
- **P2 已修复。** `nanochat/flash_attention.py:168–228` 的 preflight_attention_backend 在成功完成 KV 单步后调用了不存在的 report["checks"]。给 GPT.configure_attention_backend 传空字典及 preflight_batch_size=2，原 FA2、fa2-torch、FA3 和 auto 均在成功后报告 KeyError（外层 RuntimeError）。标准 BASE 预先放入空列表，未见这一调用方式阻塞 BASE。现在用 setdefault 创建列表并保留调用方已有项。新增 `tests/test_attention_fallback.py` 的 test_preflight_populates_empty_report_without_changing_rng 验证不同窗口各记录一次、清除临时字段、保持 RNG。原反向失败测试仍要求真实错误传播。修复后同一 GPU 探针各 Flash 路径均完成，记录了 B=1 的 8 个预填充位置和 1 个解码位置。该记录修复不在训练热路径。

## 2. 实验设计

[独立探针](../../scripts/audit_attention_math.py) 与 [逐组原始记录](../../outputs/attention_math_4060ti_audit.json) 随报告交付。运行内容在 WSL 经标准输入执行，探针保存为可重复运行模块。代码只在本地缓存加载 FA3，环境变量禁止 Hub 取数。可按下列命令在同一环境复测。

```bash
OMP_NUM_THREADS=1 NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 python -m scripts.audit_attention_math
NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 python -m pytest -q -rs --tb=short -p no:cacheprovider tests/test_attention_fallback.py tests/test_attention_kernels.py tests/test_attention_dropout.py tests/test_vendor_attention.py tests/test_kv_cache_gpt.py tests/test_engine.py tests/test_continuous_batch.py tests/test_inference_weights.py
```

真实 GPT 原生 d256、2 层、4 个 Q 头、D=64、V=1024、SwiGLU、BF16 激活、C 档 FP32 嵌入。每进程 2 行，每行 256 位置，固定 seed=20261224。为让 Q/K/V 首步有非零梯度，将两处输出投影初始化为标准差 1/64 的正态分布，关闭 TF32。相同批次每 64 个位置忽略末标签，共 504 个有效预测。G 为连续 K=2，P 为每行 4 个独立文档、重置 RoPE 的 K=2，M 为连续 K=4。不同掩码和 KV 头数均使用各自的强制 SDPA MATH 结果作基准。

对照使用相同的 PyTorch SGD，步长 .125，仅为放大到可观测的参数变化，无动量或权重衰减。测前向 logits、训练损失、全参数梯度、首步实际参数差及 4 步累计差。另在固定批次上做三轮各 10 次真实更新，计时前后同步 CUDA。报告三轮中位数，按实际输入位置计吞吐量。峰值为计时段内本进程 PyTorch CUDA 已分配张量峰值，含存活模型与梯度，不含缓存池保留量和外部驱动占用。第 35 次更新单独采集 torch.profiler 的 ATen 名称和 CUDA 事件，排除在计时段之外。表中 CE 末是第 34 次更新前的损失。此设计不代表训练脚本的 Muon、Graph、分布式通信、I/O、长上下文或正式预算。

## 3. 数值与实际写回

logits 列为最大绝对差。rel 为差值 L2 除以各组同形状参考 L2。梯度和更新均按全部可训参数展平，更新从写回后权重减写回前权重得到。CE 后缀表示启用了强制的 Triton 原生 softcap + CE。

| 配置 | 初始 CE | logits max | 梯度范数 | 梯度 rel | 首步更新范数 | 首步 rel | 4 步 rel | CE 末 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G-Math | 6.9309344 | 0 | 0.714862 | 0 | 0.089358 | 0 | 0 | 4.871486 |
| G-SDPA | 6.9309359 | 4.88e-4 | 0.714872 | 2.02e-3 | 0.089359 | 2.02e-3 | 1.04e-3 | 4.871636 |
| G-FA2 | 6.9309359 | 4.88e-4 | 0.714872 | 2.02e-3 | 0.089359 | 2.02e-3 | 1.04e-3 | 4.871620 |
| G-Flash | 6.9309359 | 4.88e-4 | 0.714872 | 2.02e-3 | 0.089359 | 2.02e-3 | 1.04e-3 | 4.871636 |
| G-Efficient | 拒绝 | — | — | — | — | — | — | — |
| G-cuDNN | 6.9309368 | 4.88e-4 | 0.714871 | 1.96e-3 | 0.089359 | 1.96e-3 | 1.03e-3 | 4.871650 |
| G-fa2-torch | 6.9309359 | 4.88e-4 | 0.714872 | 2.02e-3 | 0.089359 | 2.02e-3 | 1.04e-3 | 4.871636 |
| G-FA3 | 6.9309373 | 4.88e-4 | 0.714867 | 2.00e-3 | 0.089358 | 2.00e-3 | 1.02e-3 | 4.871636 |
| G-auto | 6.9309373 | 4.88e-4 | 0.714867 | 2.00e-3 | 0.089358 | 2.00e-3 | 1.02e-3 | 4.871636 |
| G-SDPA+CE | 6.9309359 | 4.88e-4 | 0.714872 | 2.02e-3 | 0.089359 | 2.02e-3 | 1.03e-3 | 4.871635 |
| P-Math | 6.9308586 | 0 | 0.714827 | 0 | 0.089353 | 0 | 0 | 4.870360 |
| P-SDPA | 6.9308586 | 0 | 0.714827 | 0 | 0.089353 | 0 | 0 | 4.870360 |
| P-FA2 | 6.9308605 | 4.88e-4 | 0.714827 | 2.32e-3 | 0.089353 | 2.32e-3 | 1.19e-3 | 4.870375 |
| P-SDPA+CE | 6.9308586 | 0 | 0.714827 | 8.59e-6 | 0.089353 | 1.14e-5 | 6.10e-4 | 4.870373 |
| M-Math | 6.9308858 | 0 | 0.714962 | 0 | 0.089370 | 0 | 0 | 4.870931 |
| M-Efficient | 6.9308877 | 4.88e-4 | 0.714966 | 2.03e-3 | 0.089371 | 2.03e-3 | 1.03e-3 | 4.870736 |

在这批可执行样本里，首步更新非零，最大梯度相对差 2.32e-3，最大 4 步累计更新相对差 1.19e-3。没有观察到损失正常却完全未写回的个案。BF16 存在舍入和归约顺序差异。短程数据只描述所测误差，不能推出任意形状均可安全互换，也不能据此选择统一容差。FP32 对独立 FP64 公式及固定断言见 [模型审计](MODEL_MATH_AUDIT.md)。

## 4. 实际内核、时间和内存

| 配置 | 第 35 步实际实现 | 全步 CUDA 事件数 | ms/步 | 位置/s | 相对本组 Math | 峰值 MiB |
|---|---|---:|---:|---:|---:|---:|
| G-Math | math | 418 | 5.614 | 91197 | 0.0% | 58.20 |
| G-SDPA | torch Flash | 346 | 5.303 | 96541 | 5.9% | 52.22 |
| G-FA2 | 外部 FA2 | 346 | 5.704 | 89759 | -1.6% | 52.22 |
| G-Flash | torch Flash | 346 | 5.319 | 96262 | 5.6% | 52.22 |
| G-Efficient | 无可用实现 | — | — | — | — | — |
| G-cuDNN | cuDNN | 348 | 6.110 | 83801 | -8.1% | 52.22 |
| G-fa2-torch | torch Flash | 346 | 5.420 | 94465 | 3.6% | 52.22 |
| G-FA3 | FA3 | 352 | 5.946 | 86109 | -5.6% | 52.22 |
| G-auto | FA3 | 352 | 5.790 | 88435 | -3.0% | 52.22 |
| G-SDPA+CE | torch Flash + Triton | 341 | 5.519 | 92764 | 1.7% | 47.23 |
| P-Math | math | 432 | 6.764 | 75697 | 0.0% | 58.33 |
| P-SDPA | math | 432 | 7.441 | 68804 | -9.1% | 58.33 |
| P-FA2 | FA2 varlen | 366 | 7.682 | 66652 | -11.9% | 52.34 |
| P-SDPA+CE | math + Triton | 427 | 8.131 | 62966 | -16.8% | 53.70 |
| M-Math | math | 414 | 6.113 | 83757 | 0.0% | 59.21 |
| M-Efficient | CUTLASS Efficient | 340 | 6.020 | 85052 | 1.5% | 53.72 |

- G-SDPA 自动选中 `aten::_scaled_dot_product_flash_attention` 及对应反向，CUDA 事件含 `pytorch_flash::flash_fwd_kernel`、`flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel`。G-Flash 在 sdpa_kernel 作用域强制该内核，G-fa2-torch 是项目包装。P-SDPA 则出现 `aten::_scaled_dot_product_attention_math` 及 softmax_warp 前反向。不能用连续序列的性能估算默认独立文档训练。
- 外部 FA2 出现 `flash::flash_fwd_kernel` 和 `flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel`。FA3 与 auto 从本地导入 `flash_attn3_3f88cb503dc39ced.flash_attn_interface`，出现 `flash::enable_sm80_to_sm89` 包裹的 FlashAttnFwdSm80、FlashAttnBwdSm80。此前仅检查顶层 flash_attn_interface 是否可导入无法判定 FA3 是否可用。
- G-cuDNN 同时出现 ATen cuDNN 前反向和 cudnn_generated_fort_native_sdpa 事件。M-Efficient 出现 `fmha_cutlassF`、`fmha_cutlassB`。G-Efficient 在强制组上明确报 No available kernel，未用其他内核代测。Triton 组同时观测 `_loss` 与 `_scale_cast`，实现见 `nanochat/training_routes/softcap_ce.py:8–60`。这里的 Triton 是 CE 优化。另有注意力选择、索引和反向专项测试，未对所有 Triton 注意力实现单独作吞吐排名。
- 各组顺序运行、未随机化、仅三次短窗口。同一实际内核计时也有差异，不应以这些数字宣布硬件或优化优胜者。原始 JSON 保留三次时间、内核名称片段和各类误差。温度、频率及其他系统负载未锁定。

## 5. 缓存、采样、服务及边界

实际 GPU 在第 35 步后转 eval + inference_mode，整段 37 token 与 [13,5,18,1] 四段缓存对照。各连续组缓存位置均为 37。GQA 的单个 K 或 V 缓存形状 [2,2,64,2,64]，头维取 K，不展开成 4 个 Q 头。所有完成缓存的 11 组共 814 个位置的贪心 token 均一致，logits 最大绝对差 1.53e-2。外部 FA2、FA3 和 fa2-torch 本次差为 0。显式 sdpa_kernel 的限制只包围训练计时和采集，退出后各 SDPA 模型以正常自动分派解码，不能由本实验推断强制 cuDNN 缓存等价。每组对最后位置以温度 .7、top_k=32、生成器 seed=88 保存并还原 RNG，均复现抽样结果。

| 功能 | 路径和边界 | 验证范围 |
|---|---|---|
| KV 写入、复用 | `nanochat/engine.py:27–159` 预分配连续张量，校验布局、容量、统一位置及源缓存。GPT.forward 在整块成功后再推进游标。Torch 在 `nanochat/flash_attention.py:383–428,492–512` 写有效切片，外部实现走各自 KV 接口 | `tests/test_kv_cache_gpt.py` 与 `tests/test_attention_fallback.py` 覆盖混合位置、越界、重置、只读、预填充、末槽与窗口拒绝。游标提交与未提交尾部物理内容需区分 |
| 滑窗和分块预填充 | 单步只读有效前缀，多 token 需要右下对齐因果约束。fa2-torch 对某些滑窗形状拒绝，需在写缓存前校验。Engine.generate_steps 支持 prefill_chunk_size | 现有测试比较完整、单 token、分块和错误分支。独立文档训练不能使用推理 KV，也不能将 targets 与 KV 同传 |
| 分页与连续批 | `nanochat/continuous_batch.py:33–147` 按 prefill/decode 和位置分组，每请求分配连续缓存，批内交换用 gather/scatter，保留前嵌入、token 和混合状态 | 未见页表、块池或 PagedAttention 接入。测试普通、Qwen4 和 KDA+DSA 请求，包含取消、槽位复用、晚到请求及本机流式 HTTP。当前连续批使用贪心，不代表支持任意异构温度 |
| 采样 | `nanochat/engine.py:162–194` 以 FP32 计算，温度 0 取最大值且不消耗随机数，top_k 截断保留边界并列项。拒绝 NaN、正无穷及全屏蔽行 | `tests/test_engine.py:707–878` 覆盖并列、极端温度、非法输入和种子。未验证多设备逐位一致 |
| EOS、长度与流 | `nanochat/engine.py:362–404,533–624` 按候选分别记录 assistant_end、BOS、长度，保留原 token 元数据并在 batch 文本排除终止标记。工具强制输出计入预算，固定步数模式另有语义 | 测首步全终止、早结束候选冻结、最后一步无额外解码、工具截断和流式观察。前缀缓存与批调度未作长时间压力验收 |

**定向结果。** 上述 8 个测试文件共 269 通过、1 跳过。唯一跳过为 FA3 的 FP16 组合，项目仅允许 BF16，见 `tests/test_attention_fallback.py:132`。没有为通过而放宽数值容差。全仓等级、未验证范围和其他修复的影响见 [总报告](FULL_REPOSITORY_AUDIT.md)。

## 6. 评测边界增补

在上述检查后补做两次本地故障注入。修复目标是保护候选基数和已存在的训练文件。沿用同一内容基线，复用既有分布式报错路径，保持有效输入的计分规则、CORE 输出格式和文件名。

- **候选数，已修复。** 注入自定义生成器，请求 2 个只返回 1 个正确候选。原 Chat 评测返回 1.0，GSM8K 产出仅有一条 outcome 的记录，后续按前 k 个切片不会自动发现短缺。现由 `eval/chat_eval.py:160–165` 和 `eval/gsm8k.py:141–164` 在打分前核对实际数量，Chat 同时校验元数据行数。GSM8K 在生成前也显式检查样本数位于 1 到设备批量之间。正常返回不变，少返、多返不再计分。测试在请求 2 个时分别返回 0、1 和 3 个。另在 4 行容量下请求 3 个、得到 3 个候选，结果为错、对、对。
- **CORE 写入，已修复。** 默认评测目录独立。将临时目录内的 `base_eval/base_model_000002.csv` 链接至模拟训练文件，原 `eval/base_eval.py::main` 以写入模式打开该路径，模拟训练内容被 CSV 覆盖。现由同目录下唯一临时目录完成格式化，再以 `os.replace` 替换 CSV 目录项。符号链接或硬链接本身被替换，源文件保留。测试重复发布 0.5 和 0.75 两次，再注入缺失字段，原 0.75 报告保持完整，正常异常退出均清理暂存目录。相同步号的并发评测仍以后发布者为准，未测进程强杀、目录级重定向或分布式文件系统。

WSL CPU 离线回归执行 `CUDA_VISIBLE_DEVICES=-1 NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 python -m pytest -q -rs --tb=short -p no:cacheprovider tests/test_chat_eval_report.py tests/test_gsm8k_reward.py tests/test_chat_rl_entry_smoke.py tests/test_core_eval_validity.py`，36 项通过，含 `tests/test_chat_eval_report.py` 的 5 项新增用例。该批与前述其他报告的定向测试有重叠，不做简单加总。

## 7. 追加 FLA 0.6.2 实机对照

主解释器的默认路径不含 FLA，追加本机已有的 `$HOME/.venvs/nanochat-fla-0.6.2` 到 PYTHONPATH 后补跑。tests/test_full_sequence.py 中 8 组 FLA CUDA 反向全部通过。覆盖 GDN、KDA、三次写入、变长拼接及保存中间结果。额外用 [可运行探针](../../outputs/deep_text_audit/fla_probe.py) 以相同初始化逐次重置权重，B=2、T=256、8 头、头宽 64，BF16 输入，单次写入。FP32 合成平方损失按 token 除，学习率 .01 对卷积 taps 做一次真实 SGD。预热 2 次，7 次 CUDA event 中位数。相对误差用参考范数作分母，按已有梯度测试阈值 .025 评估。

|布局|PyTorch / FLA 输入 tok/s|增量峰值字节|损失|输出误差|taps 梯度误差|实际更新误差|
|---|---:|---:|---:|---:|---:|---:|
|连续|58,568 / 243,813|37,873,664 / 6,853,632|均 512.654175|.006972|.007759|.007862|
|分段|47,437 / 64,645|43,176,960 / 7,380,992|均 512.656372|.007016|.007701|.007813|

[记录包含实际 CUDA 内核名](../../outputs/deep_text_audit/fla.json)。两种损失相等，梯度和更新仍有差异。采集时另有回归进程，速度仅作当前设备的诊断参考。未做长期训练或所有门控组合的更新对照，也未安装 FlashInfer。

## 8. Top-p 与默认兼容性

上文采样初审使用 08f4f15e 快照。交付版 nanochat/engine.py:161–211、Engine.generate_steps 和 scripts/chat_cli.py::main 新增可选 `top_p`、`--top-p`。先按 top_k 和温度形成分布，按概率降序稳定排列，以词表顺序决定并列次序。FP64 累加，保留达到阈值的最短前缀，再按 token ID 复原概率并重归一。p=1 走原采样分支。温度 0 贪心不消费 RNG，p≤0、p>1、布尔或非有限输入在前向前拒绝。全策略 logp 记录器不允许截断。外部 Qwen CLI 传给其原生 generate，新增参数的实测限原生 Engine。生成配置文件 v1 和固定评测默认语义保持不变。未扩展连续批处理及训练 rollout 的参数协议。

WSL CUDA 4×32768、t=.8、k=50，相同种子，预热 6 次，7 组 100 次单步 CUDA event 中位数。数据见 [修改前](../../outputs/deep_text_audit/finish-sampling.json)和[修改后](../../outputs/deep_text_audit/delivered-sampling.json)。

|路径|100 次 ms|样本 token/s|已分配峰值字节|
|---|---:|---:|---:|
|原默认|32.996|12,123|2,101,248|
|新默认|31.721|12,610|2,101,248|
|选择 p=.9|54.541|7,334|7,395,328|

新默认首批 ID 与原版一致，耗时约 −3.9%、吞吐约 +4.0%，小幅波动不作加速承诺。核采样排序耗时约比新默认高 72%，只在显式启用时发生。test_nucleus_sampling 覆盖 p=.5、.50001、极小阈值、并列、−inf 掩码、top_k、RNG、CLI 传递、审计防护。未用不同分布的吞吐比较宣称数值等价。
