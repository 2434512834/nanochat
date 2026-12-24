# SwiGLU 正式训练基线审查

## 修改前记录

本地和 origin/main 均为 73e9bbf6645ab70969523a20d973db7053b9ba91，已包含 31e2930 之后的隔离与单组件消融。保留既有未跟踪实验、历史检查点、四项原生混合与独立 plain。已核对 regression-audit-policy、ampere_quality、native_ablation。原云端 isolate 的 17 文件清单校验通过。仅在用户指定的 A100 Linux 短测，系统 Python 3.11.10 不变。

1. 四卡入口、4060 YAML、正式和缩放 JSON → launch_text / training_cli → base_train、model_scale、audit_text_lr → GPTConfig、MLP、SparseExperts、model_stats、优化器与检查点。当前 CLI 默认 4 倍，配方使用 2.667，隐空间专家另有 4 倍。目标为新 SwiGLU 使用精确 8/3，统一精确宽度、比例、对齐和冲突校验。
2. 风险包括历史隐式 4 倍与绑定摘要错配，D12 参考宽度改变学习率，跨入口维度不同、分组 GEMM 及 Muon 正交化边界变化。校验旧元数据往返、训练和中断续训、拒绝非法配置，数值与分组实测。
3. 核对 Gate、Up、Down、稠密和专家路径，三种精度、梯度与更新、重算、缓存、架构隔离和多卡计划。相同数据、种子与步数比较旧默认、旧近似、新默认和固定宽度，单独测投影及激活前反向优化。未经验证不改默认内核。
4. 审查现有推理任务、过程监督与策略优化，仅设计后续方案。按九类历史风险记录适用范围，单卡不代替多卡，合成任务不代替能力评测。

## 发现与修改

| 编号 | 级别 | 问题和根因 | 修复和回归 |
|---|---|---|---|
| SW1 | P2 | 新建 SwiGLU 继承两矩阵 FFN 的 4d，导致 FFN 参数比同宽 ReLU² 多 50% | `nanochat/ffn.py` 统一按实际宽度、激活、比例和对齐计算。测试 384、512、768、1536、2048 五种宽度及参数差、计算量差 |
| SW2 | P2 | 把 8/3 写成 2.667，恰好对齐的 2048 会变成 2048.256，向上取到 2176 | `runs/{formal_cycle,formal_scaling,pilot_scaling}.json` 移除近似值。用有理数一次向上对齐，保留显式小数的原意 |
| SW3 | P2 | 潜空间路由专家另有 4 倍回退，估算、配置和运行可能不一致 | `nanochat/model_config.py` 新建时解析默认值，`scripts/model_scale.py` 将潜空间维度单独代入。测试共享、路由和旧 null、激活矩阵统计 |
| SW4 | P2 | 硬件入口缺少统一覆盖选项，YAML 和预估工具各自处理宽度 | `scripts/{training_cli,launch_text,base_train,reasoning_run,audit_text_lr,lccc_architecture_sweep,optimization_experiments}.py`、`runs/{4060.sh,4060.yaml,ampere_base.sh}`，实跑四卡计划、校验非法输入和互斥参数 |
| SW5 | P3 | `nanochat/gpt.py` 初始化注释遗漏 Gate，Up 标准差写错 | 仅修正文档字符串，保留初始化和计算图，增加三矩阵梯度与更新断言 |

这些属于预算、配置和说明问题。没有发现标准 SwiGLU 公式、Gate 与 Up 排列或默认 Muon 分组实现错误。保留 native 的 Smear、Backout、Residual Lambda、X0 Lambda，以及独立 plain。未改研究架构、已隔离实验、推理缓存和后训练目标。没有增加模型参数类型。

### 配置和兼容边界

- 四卡的 `4060_full.sh`、`3090.sh`、`A100.sh`、`A800.sh` → `launch_text` → BASE 解析器 → `model_scale` → `GPTConfig` → `Block` 调用 `build_ffn` 创建 `MLP` 或 `SparseExperts` → 模型统计、优化器和检查点。4060 独立入口另读 YAML，`ampere_base.sh` 支持 FFN_ACTIVATION、FFN_EXPANSION、FFN_HIDDEN_DIM、FFN_ALIGN。后续阶段继承已保存的模型维度。
- A100/A800 保留 DSA + SwiGLU，3090、4060 和直接 BASE 保留原有 ReLU² 默认。可选 `--ffn-activation=swiglu`，省略宽度即为 8/3。也可选 `--ffn-expansion=5/2 --ffn-align=64` 或 `--ffn-hidden-dim=2048`，两种宽度来源互斥。4060 YAML 键用下划线，推理对照 YAML 只用 SwiGLU、固定对齐 128，归一为整数后计算实验身份。显式专家宽度优先。
- 对齐单位 a 默认 128。新 SwiGLU 的 h = a × ceil(8d / (3a))。其他激活沿用原比例。显式 2.667 仍是 2667/1000，可复现旧配方。d=768 时 h 为 2048，d=2048 时 8/3 与旧配方的 2.667 都取到 5504。正式 D32 配方并不会因此少 128 通道。D12 学习率参考仍可能改变。
- `GPTConfig` 仅构造时把省略的宽度视为 auto，序列化只写解析后的整数或历史 null。旧 null 的含义仍是 4d，旧 latent null 仍是 4 倍潜空间宽度。显式维度、历史配置 SHA256、模型 schema、参数名和张量布局保留，拒绝写在存档中的 auto。新 BASE 的 user_config 标记 ffn_width_version=2，旧续训保留缺失状态及 D12 浮点取整，新版拒绝未知版本。旧周期继续使用原计划和身份，勿用已变更的 JSON 覆盖原计划；新建计划使用独立运行目录。

## 数学与验证方法

按行排列 token。G = X Wgᵀ，U = X Wuᵀ，Z = SiLU(G) ⊙ U，Y = Z Wdᵀ。Wg、Wu 为 h×d，Wd 为 d×h。设 E 为输出梯度，T = E Wd，则 dG = T ⊙ U ⊙ σ(G) ⊙ (1 + G ⊙ (1 − σ(G)))，dU = T ⊙ SiLU(G)。三矩阵梯度依次为 dGᵀ X、dUᵀ X、Eᵀ Z，输入梯度为 dG Wg + dU Wu。

每层 3dh 对应 ReLU² 的 8d²，向上对齐可能略超预算。按 `nanochat/model_stats.py` 口径，每 token 训练估算为 6 × 激活矩阵参数量加逐层注意力项。MoE 扣除未选中的路由专家，保留路由器、共享专家和潜空间投影。估算不含逐元素激活、优化器、实际 padding 和重算开销。

`tests/test_swiglu_budget.py` 用独立 CPU FP64 显式 sigmoid 公式求导，对比 CPU 和 CUDA 的输出、输入梯度及三组权重梯度。相对 L2 上限分别为 FP32 0.000003、BF16 0.02、FP16 0.003。另用 FP32 Dense、两路由专家加共享专家，分别跑 Muon 和 AdamW 三步，要求每个矩阵只注册一次，梯度有限且第三步均有更新。Native 和 Plain 的 Gate、Up 独立均匀初始化，边界 ±0.4√(3/d)，Down 为零，因此第一步 Gate、Up 梯度应为零。Qwen4 保留单独初始化。

## A100 等 token 预算对照

旧代码位于云端 isolate，新代码位于 sw-src。固定 Native、6 层、d=768、GQA 12 个查询头和 4 个 KV 头、全窗口、SDPA、BF16、嵌入策略 C、词表 265 补齐到 320、相同分词器和合成中文数据、种子 42、上下文 512、微批 4、累积 2、32 步。共 131,072 输入和 125,020 有效目标。验证集为相似模板的 16 篇短文，共 7,750 字节。变宽实验固定主干与 token，参数量与 FLOPs 随 h 变化。每组一次，排除前 4 步计算吞吐。

| 指标 | 修改前默认 4d | 旧配方 2.667 | 新默认 8/3 | 相对旧默认 | 新代码固定 4d |
|---|---:|---:|---:|---:|---:|
| FFN 宽度 | 3072 | 2176 | 2048 | −33.33% | 3072 |
| 总参数 | 52,396,070 | 40,009,766 | 38,240,294 | −27.02% | 52,396,070 |
| 估算 FLOPs/token | 341,213,328 | 266,895,504 | 256,278,672 | −24.89% | 341,213,328 |
| 32 步估算 TFLOPs | 44.724 | 34.983 | 33.591 | −24.89% | 44.724 |
| 输入 token/s | 40,966 | 38,361 | 46,228 | +12.84% | 42,482 |
| 有效监督 token/s | 39,073 | 36,589 | 44,092 | +12.84% | 40,520 |
| 峰值分配 MiB | 1634.28 | 1408.03 | 1380.21 | −15.55% | 1634.28 |
| 峰值保留 MiB | 2718 | 1930 | 1856 | −31.71% | 2718 |
| GPU 平均利用率 | 21.56% | 23.69% | 26.60% | +5.04 个百分点 | 22.14% |
| 训练末步原始 CE | 0.297654 | 0.298167 | 0.294351 | −0.003303 | 0.297654 |
| 验证 BPB | 0.485791 | 0.488397 | 0.483230 | −0.002562 | 0.485791 |
| 进程墙钟秒 | 28.048 | 25.240 | 24.167 | −13.84% | 28.506 |
| CPU 用户态 + 内核态秒 | 24.758 + 3.739 | 22.797 + 3.436 | 21.894 + 2.755 | 合计 −13.50% | 25.164 + 4.209 |
| 第 16 步恢复到 32 | 旧→新逐位一致 | 旧→新逐位一致 | 新→新逐位一致 | 无差异 | 与旧 4d 连训逐位一致 |

GPU 利用率按更新事件 UTC 时间窗筛选 100 ms 轮询的 nvidia-smi 样本，各 64、54、48、64 点。该指标受设备计数器刷新与评估、保存间隙影响，不能当作 MFU。CE 取末次更新的 loss_nats_sum / valid_targets。核对种子、分词器、验证指纹、数据加载器、精度和验证协议。四组比较分别核验发布身份后比对模型、优化器、随机状态、数据进度、模型配置摘要和 BPB 等 7,239 个叶项。跨运行的发布 ID、计时和日志不要求相同。

新默认相对旧近似配方少 4.42% 参数、3.98% 估算计算，输入吞吐高 20.51%。固定 4d 的两版训练结果一致，吞吐也有波动。短测不足以证明持续加速、通用中文能力或正式 D32 质量提升。

### 融合实验

单独运行 `python -m scripts.bench_swiglu --width=768 --tokens=2048 --steps=30`，关闭编译禁用开关。A100 BF16，h=2048，固定输入、上游梯度与 FP32 主权重。预热 5 次，正逆序各 3 轮，每轮 30 次，CUDA Event 计时含前向和输入、所有矩阵反向，不含优化器和首次编译。显存为全进程分配峰值，包含参数、临时张量和中间激活。

| 方案 | 中位 ms | 时间变化 | 峰值 MiB | 相对 eager 最大相对 L2 |
|---|---:|---:|---:|---:|
| 原始分离投影 | 1.628 | 基准 | 106 | 0 |
| 每次临时拼接 Gate 和 Up 做一次投影 | 1.629 | +0.09% | 104.125 | 0.002863 |
| Inductor 编译 SiLU 乘法及其反向 | 3.109 | +91.01% | 97 | 0.004162 |
| Inductor 编译完整 MLP | 2.665 | +63.74% | 89 | 0.004175 |

缓存中核对了 Triton 生成的 mul_silu 和含 sigmoid 的反向融合算子。编译整层节省 17 MiB，但用时上升。临时拼接含打包和类型转换代价，始终保留两个叶矩阵和各自 Muon 正交化边界。没有将这些实验设为训练默认，也未验证手写独立 Triton 内核。

## 回归和复现

Linux A100-SXM4-40GB 单卡，Python 3.11.10，PyTorch 2.9.1+cu128，驱动 535.216.03。项目运行与测试均在该云端，复用原解释器和虚拟环境。本地只做文件编辑、版本检查、传输与摘要核对。19 个变更源码、配方和测试文件的有序 sha256sum 清单摘要在本地和云端均为 `15f761ee60e5b3a2e63b8f6af0d98a7798e5b123b8f43c754b183866da189a16`。云端 `/hy-tmp/nanochat-check.98DGH8EX/sw-runs` 保存清单、训练日志、设备采样、metrics.log、kernel.log、norm.log 和测试日志。原始报告留在实例，未复制历史权重。

以下为分批执行的去重集合。Bash 环境用 OMP_NUM_THREADS=1、MKL_NUM_THREADS=1、NANOCHAT_OFFLINE=1、TORCH_COMPILE_DISABLE=1，测试不强制 NANOCHAT_DTYPE。模型基准单设 NANOCHAT_DTYPE=bfloat16，编译微基准另行开启编译。

```bash
python -m pytest -q -rsf \
  tests/test_{ffn_registry,model_config,model_optimization_config,plain_profile,native_ablation,moe_grouped}.py \
  tests/test_{matrix_optimizer,expert_upgrade,optimization_experiments,architecture_budget,ampere_quality,launch_text}.py \
  tests/test_{formal_plan,kv_cache_gpt,attention_fallback,gqa_fp64_reference,gate_ablation,research_modules}.py \
  tests/test_{text_runtime_guards,swiglu_budget,reasoning_run,reasoning_protocol,reasoning_search,advanced_reasoning}.py \
  tests/test_{reasoning_weighted_distributed,optimizer_gradient_policy,optimizer_numeric_audit,attention_dropout,dsa,gdn_qsa}.py \
  tests/test_{attention_upgrades,continuous_batch,offline_preflight,base_preflight_launch,attention_kernels,qwen4_attention_formula}.py \
  tests/test_base_four_step_resume.py

for card in 4060_full 3090 A100 A800; do
  bash "runs/$card.sh" --plan --no-teacher --ffn-activation=swiglu --ffn-expansion=8/3
done

# 每组在对应源码目录下运行一次，DATA 指向同一批合成 train/val 数据。
# old4 和 new8 省略 flags，old267 使用 --ffn-expansion=2.667，new4 使用 --ffn-expansion=4。
python -m scripts.base_train --device-type=cuda --gpu-model=auto --compute-dtype=bfloat16 --embedding-precision=C \
  --attention=gqa-4 --attention-backend=sdpa --text-profile=native --model-type=dense --ffn-activation=swiglu $flags \
  --window-pattern=L --max-seq-len=512 --depth=6 --aspect-ratio=128 --head-dim=64 \
  --device-batch-size=4 --total-batch-size=4096 \
  --dataset-path="$DATA" --model-tag=$tag --num-iterations=32 --timing-warmup-steps=4 \
  --eval-every=32 --eval-tokens=8192 --core-metric-every=-1 --sample-every=-1 \
  --warmup-steps=2 --save-every=16 --packing-buffer-size=64 \
  --independent-documents --no-mtp --fused-ce=off --cuda-graph=off \
  --compile-projection=off --compile-rmsnorm=off --run=dummy --model-seed=42
```

四个硬件入口均生成计划，独立 4060 YAML 解析和两个修改过的 Bash 脚本语法通过。实际训练入口为 scripts.base_train。续训复制第 16 步检查点到隔离的恢复目录，沿用同一总步数。云端首轮缺 test_sft_trajectory 及 research/advanced_llm/reasoning 测试归档，补齐后失败项复测通过。最终两批重叠复测分别为 110 通过、65 通过及 2 跳过。第一次建立 CUDA 上下文时有 cuBLAS 提示，未出现数值失败。不同批次有重合，不将复测重复计入总数。

### 梯度与更新实测

独立短测使用 CUDA FP32、d=64、两层 Dense，种子 21，三步随机输入。首层矩阵顺序为 Gate、Up、Down。两种优化器首步梯度范数均为 (0, 0, 0.0006511)。第三步实测如下。

| 优化器 | CE | 梯度 L2 范数 | 参数增量 L2 范数 |
|---|---:|---|---|
| Muon | 4.851301 | 0.000323、0.000308、0.008701 | 0.3200、0.3200、0.1600 |
| AdamW | 4.853646 | 0.006299、0.006002、0.010146 | 1.5496、1.5473、1.5368 |

### 九类历史风险

| 范围 | 已验证 | 限制 |
|---|---|---|
| CUDA 和异步生命周期 | A100 BF16、SDPA 图重放、分组专家与 eager 前反向 | 本轮未做长时流压力测试 |
| 数值稳定性 | 三精度与 FP64 对照，拒绝 NaN、Inf、非法比例与冲突配置，非有限梯度更新前阻断 | FP16 未长训 |
| 训练正确性 | BASE 真实更新，Dense 和 MoE 三矩阵更新，区域加权及优化器测试 | 未串行完成全阶段训练，未做全部零监督任务复验 |
| 生成边界 | 连续批处理与缓存越界回归 | 未做服务长时间压力测试 |
| 注意力与 KV | GQA、FP64 参考、滑窗、预填充、增量解码、SDPA 和 fa2-torch | 外部后端见下 |
| 检查点和恢复 | 旧版真实生成的 4d、2.667 与新默认恢复，旧 null 摘要往返和篡改拒绝 | 未覆盖所有历史版本、跨设备拓扑迁移 |
| 数据与分词 | 同指纹、种子、加载进度、有效监督数和验证协议 | 合成数据，未验收正式语料 |
| 分布式与优化器 | Muon、AdamW、分布式归一化及梯度策略测试 | 无多 GPU NCCL 或专家并行实测 |
| 性能和代码质量 | 固定宽度和变宽两类对照、融合基准、四入口计划、清单核对 | 只测一个短训练形状，未验证 A800、3090、4060 Ti 实卡 |

### 后端与最终状态

37 个测试文件共收集 586 项，分批执行并按测试 ID 去重，计入补测后 **567 通过、0 失败、19 跳过**。其中新增宽度和梯度测试 36 项全部通过。初次缺少外部 FA3 缓存，独立缓存就绪后离线重跑 attention_fallback 和 kv_cache_gpt，共 100 通过、17 跳过，追回 15 项。另有 2 项跳过来自 moe_grouped。

- A100 的 SDPA、内置 fa2-torch 和社区版 FA3 BF16 通过对应回归。社区内核为 `kernels-community/flash-attn3` 版本 1，修订 `7cb368cf8278b583132eb72cbf312d54586df2e2`，动态库 SHA256 为 `e7c51038223450b4841a978f88a0d2bd41f4dabc2218d395ecdaa1ee3c736a68`。云端设置 HF_HOME 为 sw-runs/hf、HF_HUB_CACHE 为其 hub 子目录，HF_HUB_OFFLINE=1。额外执行 `python -m scripts.verify_flash --backend fa3 --output "$SW/verified-fa3.json"`，确认实际选择 FA3。与 FP32 数学 SDPA 比较，全窗 MHA 与滑窗 GQA 两组最大输出绝对误差 0.009662，最大梯度绝对误差 0.014560。
- 跳过 18 项外部 FA2。原环境缺少 flash_attn，所试匹配轮子 URL 返回 404，没有替换 Python、Torch 或安装未经核实的二进制。另 1 项 FA3 FP16 按仓库 BF16 策略跳过。此前 A800 的外部 FA2 记录见 [历史实测](flash_validation.md)，本次不能据此比较两款外部内核的 A100 速度。
- **PASS WITH LIMITATIONS** 适用于本轮 SwiGLU 代码与 A100 小规模基线。允许以本次已测配置做下一轮短测。当前默认正式入口仍为 DSA，不能把 Native GQA 的短测当成该入口的全程验证。
- **BLOCKED** 适用于直接放行正式长训。需在目标 D32 配置上用正式数据样本、目标上下文和微批完成数值、显存余量及恢复预演，并验证跨域回退门槛。若选用外部 FA2，还要在匹配环境中补齐对应测试。未推送、未启动正式训练。

## 后续能力训练设计

只审查和验证既有组件。本轮未训练新推理能力，以下按顺序独立立项。固定父检查点、训练与生成预算，按题型、模板、实体和数据来源分组隔离，开发集选择配方，封存测试集只作最终验收。

1. **显式步骤与答案**。沿用 `nanochat/reasoning/protocol.py` 的 chat、direct、steps。训练样本提供可核验的【拆解】【推导】【校验】【答案】，同类题另配直接作答。用相同问题比较答案正确率、格式正确率、过程正确率和生成长度。中文写作另行盲评，避免强制每类回答展示推导。
2. **区域加权**。复用 `scripts/chat_sft.py` 和 `nanochat/supervised_loss.py`。从 uniform 和 `--loss-mode token_weighted --answer-loss-weight 1.5` 的配对试验开始。按全局累积窗口计算 Σ(wᵢ CEᵢ)/Σwᵢ，忽略区为零，空监督窗口跳过更新。记录各区有效 token、未加权 CE 和梯度范数。第二轮才独立改变 verification 权重。
3. **中间过程监督**。沿用 `nanochat/reasoning/verifier.py` 的依赖检查、process_status 和 first_error_step。正确答案与有效步骤分别评分。错误前缀只作修订输入，正确修订作目标，不把不可验证步骤当正确标签。参照[过程监督研究](https://arxiv.org/abs/2305.20050)，先验证过滤和纠错收益，不加预测头。
4. **STaR**。以 `scripts/self_improve.py` 的 mine 为起点，补充[迭代自训练](https://arxiv.org/abs/2203.14465)的版本化回放。每题小批采样，只入库独立验真的解答。失败时允许在训练集用答案提示生成修复，再去提示重验，排除答案泄漏、重复题和评测污染。记录轮次、父模型、验证器和训练样本摘要。对照同预算普通 SFT。
5. **GRPO / RLVR**。沿用 `nanochat/training_routes/{policy,advantages}.py` 和 `scripts/stage_train.py`。在确定性可验证任务上先做小组采样，检查组内方差、全同分组占比、有效更新数、KL、裁剪比例和答题长度。按 [DeepSeekMath 的 GRPO 思路](https://arxiv.org/abs/2402.03300)比较组内归一化与现有基线，防止纯格式奖励或冗长输出刷分。
6. **晋级与回退**。每轮比较相同解码预算下的首答、纠错净增益、正确改错率、未见模板泛化、中文理解与写作、长文配对证据和逐域遗忘。对比多种子配对差异及置信区间，任何既有领域越过回退门槛则保留父版本。额外采样和验证成本计入总预算。
