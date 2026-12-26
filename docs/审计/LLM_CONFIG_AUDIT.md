# 文字 LLM 配置审计 · [修复进度与复测状态](LLM_FULL_AUDIT.md)

> **历史归档提示**　下文保留当时的启动命令和结果。当前单卡计划请在仓库根目录使用 `bash runs/ampere.sh a100 --plan` 或 `bash runs/ampere.sh a800 --plan`。旧实验子命令请按对应版本复现。

**修复前基线为 FAIL。** 第 1–8 节保留审计开始时的代码、默认值、行号、原始失败条件和处置建议。修复后是否仍适用，按总报告及第 9 节增补结果判断。原基线发现短程 BASE 参数更新异常、训练周期 SFT 恢复命令互斥、特定配置必然在启动时被拒绝，以及 SFT 接受的缩写学习率被覆盖。标准 d20 计划没有复现短程衰减问题。验收应读取实际解析结果、优化器组、数据指纹和步数记录。

## 1. 口径与审计基线

按委托仅检查本地文件，未读取 Git 状态、历史或远端项目。审计前已读 `docs/regression-audit-policy.md` 及既有审计摘录。初审仅形成报告。用户后续授权的修复及验证与基线分开记录。新增启动器单列于第 9 节。为区分后续改动，以下对 `runs/4060.sh` 的行号、数值与结论特指**审计开始时**的脚本。SHA-256 前 16 位如下。

| 文件 | 摘要前缀 | 文件 | 摘要前缀 |
|---|---|---|---|
| scripts/base_train.py | de878c76ef1a8a4a | scripts/training_cli.py | 73a0da96bbf9808f |
| scripts/chat_sft.py | 4a89952045a22a70 | nanochat/gpt.py | a7cee82ef7116192 |
| scripts/chat_rl.py | 2e5271b9c55461b1 | scripts/training_cycle.py | 623c131dc4f5f3ac |
| runs/4060.sh | 3297d7b388d29b6f | runs/4060.yaml | a782cfc38e99f832 |

预先关注的风险是配置合并改变目标、优化器分组与断点不一致、图捕获和后端要求冲突、监督量与名义 token 混淆、评测门槛不可达。验收方法为对照 YAML / JSON → Shell 或 Python 启动器 → 解析器 → 形状、调度和训练函数 → 优化器及发布逻辑。运行 WSL Linux CPU 探针，对照完整与缩写参数、合法与冲突配置、零梯度及四步真实反向、模拟中断参数和完美评测输入。主要问题证据见第 2 节。全仓测试、GPU 与九类回归覆盖见 [总报告](LLM_FULL_AUDIT.md)。本报告单独的配置探针没有做多卡、性能或真实训练质量验收。

“当前值”指无环境覆盖的新训练入口，或特别标注的配方。未指定具体生产作业，不将默认值当成正在运行的参数。WSL 实际调用 `base_parser().parse_args([])` 和 `sft_parser().parse_args([])` 得到 145 和 75 个目标字段，包括公共项。下表按同一消费路径合并列举。用字段名比对本文，两组参数名均已列入。字段用 argparse 的下划线形式，通常对应 `--` 加连字符名称。如 `matrix_lr` 对应 `--matrix-lr`。空表示未指定，后续可能继承或派生。范围、报警条件是工程建议，未做超参寻优。实验脚本、下载工具与测量器的一次性文件名参数不属于训练超参。

### 证据路径简写

| 编号 | 相对路径 | 编号 | 相对路径 |
|---|---|---|---|
| C | scripts/training_cli.py | B | scripts/base_train.py |
| M | nanochat/model_config.py | G | nanochat/gpt.py |
| A | nanochat/training_routes/architecture.py | T | nanochat/training_config.py |
| S | scripts/chat_sft.py | R | scripts/chat_rl.py |
| P | scripts/stage_train.py | O | nanochat/training_routes/stage_options.py |
| V | nanochat/training_routes/policy.py | U | nanochat/optim.py |
| H | nanochat/gpu_profiles/ 下相应 .py 文件 | E | nanochat/generation_config.py |

## 2. 可复现问题及发布条件

### C01 · P0 · 20 步配方的 Muon 衰减反向放大权重

`runs/4060.yaml:5–16` 和原 `runs/4060.sh:39–40,379–387` 指定深度 2、宽度系数 128、头宽 64、GQA-2、长度及全局位置数均为 512、20 更新、预热 2。未指定的比例和权重衰减取 12 和 0.28。B:559–600 的 d12 MHA 参考也使用系数 128，因此在 V=32768 时参考计数 390,070,272，实际模型用于缩放的计数 9,830,400。B:924–949 用本次计划的 10,240 个位置作分母。

- 批次倍率 `s = √(512/524288) = 1/32`。矩阵组基础学习率 `0.02s = 0.000625`。
- `λ₀ = 0.28s × 12 × 390070272 / 10240 = 3999.744`。B:1128–1152、1738–1745 再应用预热与余弦衰减。U:345–346,711–713 对 [1024,256] 矩阵的学习率再乘 2。
- U:207–211 更新 `w ← w − ηg − ηλw·1[g·w≥0]`。掩码在梯度为零时也为真。前两次 `ηλ` 是 2.49984、4.968903。首步零梯度时乘 −1.49984。U:373–382 仅限制非负和可表示范围。常规 d20 推导出的对应最大值 0.006443。此异常由短程计划的缩放产生，不能外推为所有 Muon 作业均异常。

**实测。** WSL 中使用 `~/.venvs/nanochat-fa2-cu128/bin/python`，Python 3.12.3、Torch 2.9.1+cu128，`CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`。仅在内存中调用 B:551–619、924–950、1128–1152、1738–1745 的原函数和语句块，保留 20 步计划，从新初始化跑前 4 步。直接建 BF16 计算配置，CPU 执行张量运算。正式 CPU CLI 由 `nanochat/common.py:120–124` 限定 FP32。本实验未执行完整 Shell、CUDA Graph、真实数据流或保存恢复。未测引擎性能。

| 参考 WD | 更新序号 | CE（更新前） | 首个 [1024,256] 矩阵梯度范数 | 更新量范数 | 更新后权重范数 | 符号翻转 |
|---|---:|---:|---:|---:|---:|---:|
| 0.28 | 1 | 10.397235 | 0 | 31.99210 | 19.19444 | 100% |
| 0.28 | 2 | 10.349159 | 1.7982e−6 | 72.10011 | 58.94913 | 54.83% |
| 0.28 | 3 | 10.252059 | 2.4985e−5 | 148.24487 | 128.22369 | 35.00% |
| 0.28 | 4 | 10.145826 | 1.5786e−4 | 259.57864 | 235.19687 | 26.96% |
| 0 | 1 | 10.397235 | 0 | 0 | 12.79766 | 0% |
| 0 | 2 | 10.349155 | 3.6112e−6 | 0.02000 | 12.80915 | 0.030% |
| 0 | 3 | 10.252698 | 1.3043e−5 | 0.02000 | 12.82120 | 0.029% |
| 0 | 4 | 10.154913 | 2.7517e−5 | 0.02000 | 12.83409 | 0.026% |

复现要点为 `scripts.model_scale.build_model_meta` → `to_empty(device="cpu")` → `torch.manual_seed(42)` → `model.init_weights()` → B:940–950。每组初始化后取一次 `tokens=torch.randint(0,32768,(1,513))`，复用同批，每步清梯度，应用调度，`model(tokens[:,:-1], targets=tokens[:,1:], document_ids=torch.zeros(1,512,dtype=torch.int32), reset_document_positions=True)`，执行 backward 和 step，比较参数差。初始范数 12.79766。另在 FP32 重跑这项 A/B，复核前两步最大 ηλ≈4.96890。单独全零梯度隔离测试首元素从 0.03709027 变成 −0.05562946。

**处置。** 短程连通性检查可显式传 `--weight-decay 0` 以关闭 Muon 衰减，AdamW 自身组的衰减仍存在。正式训练应在分配权重前按实际形状、计划和 LR 曲线预检最大乘积，要求衰减单独作用时 `0 ≤ ηλ < 1`，越界报错。另记录单步更新比和权重范数。保留历史检查点原调度，出现危险值时阻止无提示续跑。4 步 Loss 都在下降，单看 Loss 会漏掉问题。

### C02–C10 · 条件冲突、参数覆盖和配置失效

| 编号及级别 | 触发与证据 | 本次验证 | 建议与最小验收 |
|---|---|---|---|
| C02 P0 | `scripts/training_cycle.py:100–119,370–373` 对未完成 SFT 同时拼接 resume_step 和 model_step，S:135–136 明确互斥 | 模拟 glob 与 find_last_step 返回中断步 2，截获 train_direct 生成的 argv，交给真实 `python -m scripts.chat_sft --save-every=2 --num-iterations 8 --model-tag stage1 --resume-step 2 --init-source base --model-step 20 --load-optimizer 0`，退出码 2 | 分开新训和续训分支。8 步任务在 2、4 步各中断一次，验证恢复后数据游标、LR、优化器和权重一致 |
| C03 P0 | `runs/H100_speedrun.sh:20,43,55` 的多卡和 FP8 都与自动强开的 CUDA Graph 冲突。H/gpu_h100:3–8、H/policy:8–29、H/runtime:7–24、H/graph:22–36、H/execution:4–15 | CPU 调用 detect.resolve、policy.resolve、execution.configure，模拟设备属性，无 GPU 计算。H100 多卡 FP8 被拒，单关 graph 后仍因 compile_projection 为 on 被拒。4060 GDN+QSA 独立文档同样被拒 | 自动项需按最终执行条件整体求解，明确请求才硬失败。临时同时关闭 cuda_graph、compile_projection、compile_rmsnorm。单卡、分布式、FP8、稀疏、剩余微步不足 4 均需启动验收 |
| C04 P0 | A100 等已识别配置自动开启 fused_ce。多卡未显式设微批时 B:589–591 不选档，32×2048×32768 恰为 2³¹，H/loss:4–13 要求严格小于。原 `runs/miniseries.sh:16–29` 和 `runs/scaling_laws.sh:19–26` 也显式使用 32 | 模拟 A100，调用 loss.configure，32 失败，16 通过此项预检。多卡仍另受 C03 限制 | 在固定 B 下缩小微批、分块或关 fused_ce。测 2³¹ 边界前后及真实内核，不能只测解析器 |
| C05 P0 | A:27、G:179,436–437 创建独立 MTP 层。只开 mtp_attention 时 `nanochat/training_routes/mtp.py:42–48` 返回深度 0，B:868 与 G:785–792 不执行辅助目标。S:2044–2059 也未传 MTP。U:384–387 要求所有入组参数有梯度 | CPU FP32，d2/64、T16、V128、MHA、seed42。仅 mtp_attention 的 sum loss=77.60458，5 个参数无梯度，step 报错。另加 mtp 时 BASE loss=84.89030 且 step 通过，下一步改 SFT 式普通 CE 又失败。只开 mtp 不用独立层时两步通过 | BASE 无辅助目标时拒绝独立层。SFT、chat_rl 需明确冻结排组或继续辅助目标，验证热启动组映射。未跑完整 SFT 与 RL 入口 |
| C06 P0 | qwen4 文本配置 G:162–164,514–521 禁用 softcap，BASE 的 H/loss:5–6 重写 fused_softcap_ce。G:809–819 CUDA 训练调用 `nanochat/training_routes/softcap_ce.py:15–22,35–47`，固定执行 `15*tanh(x/15)` | CPU 建 qwen4 配置，模拟 A100 且启用融合，configure 前后 False→True。数值分歧为静态条件风险，未跑 CUDA。还可能先被 C03 拦截 | qwen4 禁用该融合实现或另做无 softcap 内核，固定 logits 测普通/融合、训练/评估 Loss 与梯度。新训必须记录损失语义 |
| C07 P1 | C:205 允许 argparse 缩写，C:49–51 仅识别完整参数，S:478–508 将缩写视为未显式指定 | CPU 两次解析并执行 S:479–508，合成 Base 峰值 0.000625。传 `--matrix-l=0.123` 和 `--matrix-lr=0.123` 都解析为 0.123，应用 init_lr_frac 前实际分别为 0.000625 与 0.123 | 暂用完整名称。关闭缩写或按解析器记录显式字段。恢复时每个覆盖项都应生效或拒绝 |
| C08 P2 | B:565–575 每次构造固定 12 层参考。`scripts/model_scale.py:15–23` 未清除依赖层数的扩展项 | WSL 直接调用 preview_model 再构造 d12。d20 加 experts=4、first_dense_layers=12 或 residual_span=13 时目标模型通过，参考模型分别因需保留专家层、跨度超过层数失败 | 参考模型采用独立、可复现的基础配置，记录缩放公式版本。校验目标层数 12、13、20 与恢复兼容性 |
| C09 P2 | `eval/context_eval.py:62–66,125–128`，`eval/context_probes.py:20–21,154–189`。join 仅一类，每位置默认重复 2 次，阈值却为 8 | WSL 合成全对样本调用 summarize_probes，2048 单长度 3 个位置。retrieval 默认 24 题通过，join 6 题仍无合格长度，join 每位置 8 次共 24 题通过 | join 设置 repeats≥8 或启动前报告样本不足。保留独立候选验收门槛 |
| C10 P0 | `runs/training_cycle.example.json:102–126` 长上下文后 SFT 缺少显式批次。P:570–579 产物不带完整 Base.user_config，S:304–307,399–415,433–437 回退 32、524288，T=131072 时微批已有 4194304 个位置 | T:79–90 必拒。实际短模型检查点及入口验证见 [生命周期](LLM_TRAINING_LIFECYCLE.md) | 交接时显式传 T、每设备行数和全局 B。单进程若 T=131072、B=524288，行数 1、2、4 数学可行，还须独立验证资源与上下文质量 |

C06 是特定 CUDA 路径的发布阻断建议，当前证据到配置状态与调用分支。C03、C04 的设备检查用 `torch.device("cuda")` 描述符和显式属性调用纯决策函数，不代表真实 GPU 或 NCCL 验收。C05 中 SFT 使用与 S:2054–2059 相同的无辅助目标调用方式。未经验证的部署能力不能据此判通过。

## 3. 配置合并、入口与实际配方

1. `GPTConfig()` 是独立构造默认值。BASE 从 C:71–201 读 CLI，B:103–181 校验，B:692–731 填充空值，`scripts/model_scale.py:13–50` 构造实际模型。没有全局训练 YAML 自动合并。旧检查点使用 M:212–252 兼容路径，未知模型字段被拒，已绑定摘要会重算。
2. `runs/4060.sh:91–163` 单独解析 YAML 选定字段，`BASE_STEPS` 和 `SFT_STEPS` 来自环境或 Shell 默认。未被读取的额外 YAML 键会被忽略。该脚本明确导出 BF16，YAML 中另填学习率或 dtype 不会改变上述训练命令。建议拒绝未知键、重复键并打印每项来源。
3. `scripts/training_cycle.py:49–56,100–119,168–177,198–201,300–372` 负责 v2 配方的步数、模型标签、父检查点和 continual_config 注入。MID 插入 indexer 之后。原生后训练经 `scripts/stage_pipeline.py:20–22,62–82` 在 formal 模式默认追加 `--data-guard=reject`。不可将此保护推断到直接 CLI 或所有数据阶段。
4. 续训优先取检查点。B:318–370 冻结步数、批次、优化与评测计划，B:420–540 核对数据策略，B:621–690 恢复模型，B:799–804 核对后端，B:954–965 加载优化器和 FP16 scaler。S:303–390,778–839 只自动继承部分字段，`num_iterations`、本地 LCCC 路径、隔离和评测频率等仍应重放。R:258–328 恢复 RL 策略。O:83–120 排除少数保存与预算参数，再比较训练契约。

| 入口/参数集 | 当前值、覆盖源 | 实际作用 | 合理性与风险 | 建议 |
|---|---|---|---|---|
| BASE 直接、单进程、V=32768 | C:129–167，B:565–619。d20 / 1280 / 10Q:2KV / FFN5120 / T2048 | 实测元模型缩放计数 382730240。B=1048576、4380 步、预算位置 4592762880 | 维度和整除正确。微批随配置档变化。总预算按名义位置向下取整 | 冻结权重版本、有效监督数、批次和峰值组 LR 后对比 |
| 原 4060 smoke | `runs/4060.yaml:1–25`、`runs/4060.sh:15–42,63–65,333–345,379–434`。数据根 /hy-tmp/datasets/LCCC-Base 下 source 与 parquet。V32768、200 万字符、d2 / 256 / 4Q:2KV / T512、relu2 | BASE 20×512、eval 每 10、save 每 5。SFT 8×512、eval/save 每 2。二者 eval 4096、900 秒定时保存、隔离及重置开。SFT 最低 16 例、512 目标、每任务 8、耐心 0，固定评测关工具 64 token | C01。路径是脚本预设，未当作本机资源。formal 还需显式步数和审计、策略、封存套件 | 隔离短训 WD，正式运行绑定数据、依赖和参数身份 |
| CPU 示例 | `runs/runcpu.sh:15–51`。d6、hd64、T512、微批32、B16384、5000 步。SFT 1500 步 | d384、6Q:2KV、累积 1、λ₀≈0.798295、矩阵最大乘积约 0.005644 | WSL 元模型实测算术成立。脚本未显式锁定 device_type | 需要固定 CPU 对照时显式传 cpu 与 FP32 |
| H100 与扫参 | `runs/H100_speedrun.sh:43–67` ratio=8，注释说默认 10.5。`runs/miniseries.sh:16–29` d12…26。`runs/scaling_laws.sh:8–26` d10…20、4 档 FLOP | H100 启用 FP8，后两者用 MHA 和 8 进程默认，调用 `runs/training_helpers.sh:45–64` | C03、C04。T:5 默认 12，注释已过期。FP8 算子预检不含整个运行策略 | 修正注释并在前置检查中使用真实训练参数 |
| formal_cycle.json | `runs/formal_cycle.json:21–76,189,207–208`。数据 data/base、data/dialogue。V32768，d32、hd128、FFN 扩张 2.667、对齐 128，DSA K128、gap4，FIM0.1，T2048、B262144、微批1、131072 步 | WSL 元模型得 2048 宽、16Q:16KV、FFN5504、总参数 1762000986、单进程累积128。4 个 LR 点 [0,.05]、[.05,1]、[.7,1]、[1,.1]。验证每 500、1048576 位置，关 CORE 与 sample | 顶层持续学习与独立文档 DSA 都阻止 Graph。BF16 下 H/attention:6–11 在安装 flash_attn 的部分设备会预选 FA2，而 G:223–226 仅接受 auto/sdpa。后训练可能在加载时失败 | 显式 SDPA，图相关项协同关闭。SFT 在 4096 CPT 后显式传微批、长度及 B。阶段精度明确指定 |
| reasoning YAML | `runs/reasoning_smoke.yaml:1–17` 3/2 步、d2、V13000、累积 2、答案权重 [2]。`runs/reasoning_pilot.yaml:1–17` 2000/240、d4、V 默认 32768、累积 4、[2,4]。`runs/reasoning_a100_candidate.yaml:1–20` 2000/160、d4、固定 V13000、累积 4、[1.5,2] | `scripts/reasoning_run.py:34–88,215–265`，T1024、每设备 1 行、BF16、SDPA、GQA-2、SwiGLU、嵌入 C，BASE B=1024，SFT B 为 2048 或 4096 | smoke BASE 只有 3 微步，自动启用图时 B:884–886 要求至少 4。不同词表、步数和答案权重的横向比较有混杂 | 先处理图和短训衰减，仅在同配置、同初始化内比较权重臂 |
| DSA 性能 YAML | `configs/experiments/dsa_performance_v1.yaml:1–32`。checkpoint、tokenizer 为空，T=2048/4096、微批2、累积2/1、全局8192 | 算术成立。B 的 parser 不接收该 YAML 文件，`inherit` 依赖外部已验证产物 | 计划，未证实直接接入。独立文档还会受 C03 限制 | 由专门执行器转成明确参数并校验来源。不可作实测报告 |

WSL 对当前 `runs/formal_cycle.json` 调用 `validate` 返回 7 个展开前阶段，两个 `load_suite` 校验 SHA-256 成功，分别 15 与 84 例。`sampling_inputs` 识别两份训练分片，train/val 元数据各为 86016+86016 与 84992 行，含 text。index-train 非空 32 行匹配期望步数。对话目录 LCCC train/val 元数据为 69/1 份分片，6,820,506/20,000 行，两首条判定 accepted。仅核对结构与首条，未核实每条内容。两个数据根未见 manifest.json，未据此宣称跨集通过。未执行正式配方全链。

## 4. 模型、分词与数据处理

### 模型及可选扩展

| 参数 | 当前值 | 默认值来源 / 生效点 | 作用 | 是否合理 | 问题 | 推荐值或范围 |
|---|---|---|---|---|---|---|
| vocab_size | 目标 32768，实际读 tokenizer | T:3，B:543，G:150,169–181,514–521 | Embedding 和 LM Head 内部按 64 补齐，输出裁回 V | 合理 | 目标 V 不保证训练达到 | 按实际 V 和 tokenizer SHA 校验，禁止把 padding 行当有效 ID |
| depth / aspect_ratio / head_dim | 20 / 64 / 128 | C:129–131，T:46–65 | Q=ceil(depth×aspect/hd)，d=Q×hd。hd 为偶数，d≥24 | 默认合理 | 默认 d1280。GPTConfig 自身 M:23–31 为 12 层、768、6Q:6KV | 保留合法对齐。变更深度时重算 Q，不能只看 depth×aspect |
| attention / n_kv_head | 空→gqa-2，即 2 KV 头 | C:45–46,132–137，B:692–711，M:112–162 | MHA 或固定 2/4 KV 及实验族。要求 KV 整除 Q，即 Q % KV=0 | 有条件 | d4/aspect64/hd128 实测 Q=KV=2，标为 GQA 但行为为 MHA。4060 YAML 检查更严。原生 BASE 无任意 KV 数 CLI | 需要 GQA 时显式要求 Q>KV。MQA 可通过合法模型配置 KV=1 单测 |
| max_seq_len / sequence_len | 2048 | C:138，B:144，G:568–600 | 名义上下文上限 | 参数合法 | BASE 要求≥2，派生缓存长度不代表已训长度 | 与数据、验证及保存的上下文契约一致 |
| window_pattern / long_window / short_window | L / 空→2048 / 空→512 | C:139–141，M:101–105,157–162，G:395–419 | S 取四分之一向上对齐 128 并封顶，模式循环、末层必为 L | 条件合理 | 全 L 下 short_window 不影响注意力。L ≥ T | 保留全长基线。引入 S 时测每层边界与缓存等价 |
| ffn_activation / ffn_expansion / ffn_hidden_dim / ffn_align | relu2 / 4 / 未指定 / 128 | C:142–146，B:712–717，`scripts/model_scale.py:30–33` | FFN 宽度按倍数向上对齐，显式宽度需整除对齐值 | 有条件 | 倍率与显式宽度互斥。SwiGLU 多一投影，沿用 4 会改变预算 | 原基线保留。比较 SwiGLU 可用约 8d/3 后对齐以接近 2×4d 的矩阵量，核对实参 |
| rope_mode / rope_factor / theta | native / 1 / 100000 | A:64–65,189–193，M:18，G:367–393 | 支持 linear、ntk。原生用全头旋转，qwen4 基数 10000000、部分旋转维另算 | 原生合理 | theta 无统一 CLI。native 不能配 factor≠1 | 保持 native/1。扩长走 CPT 并校验短长度回归 |
| norm_eps / bias / tie_word_embeddings / initializer_range | 无统一 CLI | G:54–55,150–181,240–365 | 无仿射 RMSNorm 默认 eps。原生主投影无偏置。输入输出独立。原生嵌入 std=.8、LM Head=.001，qwen4 均 .02 | 保留基线 | 按层初始化，残差与 x0 有不同线性初值。默认 eps 依 dtype | 保留结构，先固定并记录实际 dtype、eps 和算子版本，再评估改变 |
| attention_dropout / backout_mode / softcap | 0 / midpoint / 15 | A:32,135–139，M:36,97，G:514–521 | 注意力 dropout，历史 backout 为 legacy，原生 logits 截幅 | 需分支核验 | dropout 对特定稀疏结构禁用，qwen4 见 C06 | 默认 0。非零需验证 RNG、重算、推理关闭 |
| text_profile / qwen_gated_streams / residual_gate_probe_every / residual_gate_probe_tokens | native / 关 / 0 / 128 | A:13–14,30–41,104–113，C:171–174，B:740–743,1747 | qwen4 映射 GDN+QSA、SwiGLU。kimi-pro 映射 KDA+DSA、situ。探针需四流读出 | 实验性 | 本地算子组合，名称不证明外部模型等价 | 基准用 native。独立验收每种 profile |
| residual_mode / residual_streams / residual_span / gated_residual | standard / 3 / 0 / 关 | A:17–23,158–181 | 可用 attention、attention-gated、learned、streams。额外跨度残差另选 | 按需 | 标准模式下流数无实际分流。C08 | 非标准模式不叠加 span。span 为 0 或 2…层数 |
| sparse_budget / dsa_top_k / qsa_budget | 对应模式激活才默认 128 | C:135–137，B:693–711，M:130–156 | 稀疏选取或压缩预算 | 有条件 | 不同单位。DSA 与 MLA、QSA 互斥，QSA 需至少 4 层、L | DSA K≥2，QSA 是正的 4 倍数。在实际 T 上测选取覆盖 |
| dsa_mla / dsa_index_heads / dsa_index_dim / dsa_index_pattern / dsa_score_gap | 关 / 空 / 空 / 空 / 空 | A:42–51,114–128,146–148 | DSA 索引配置和筛选 | 需预检 | pattern 长度需等于层数，首 F，复用 S 需全 L | 单独验证共享与每层现算，gap 非负有限 |
| qsa_index_dim / qsa_rope_dim / qsa_kv_heads / qsa_tie_policy | 空 / 空 / 空 / stable | A:46–50,99–103,114–134，M:80–83 | 部分旋转、索引、KV 布局、并列策略 | 需预检 | qwen4 的实际头宽为 2d/Q。索引维和旋转维须偶数且≤实际头宽。qsa_reference_graph 为模型字段，无通用 BASE 参数 | stable。KV 与缓存布局一致 |
| index_refresh_threshold / csa_learned_pool / qsa_multiscale / qsa_adaptive | 空 / 关 / 关 / 关 | A:52–56,140–152 | 索引复用、压缩池化、多尺度混合 | 实验性 | 刷新阈值仅 gated-dsa+indexcache，adaptive 依赖 multiscale | 默认关。阈值 ∈[−1,1]，记录召回、偏差和回退 |
| ngram_eos_id / ngram_buckets | 空 / 0 | A:57–58,153–157 | 哈希 n-gram，边界标记 | 按需 | EOS 仅 qwen4 有表时可设 | 关或桶≥2。EOS 来自同 tokenizer |
| model_type / experts / expert_top_k / shared_expert | dense / 0 / 1 / 关 | A:59–86,162–188 | 单设 moe 且未显式给 experts 时填 8 | 默认合理 | top_k 必须小于专家数。预览不能代替实际分片检查 | 原生 dense 基线。试验时按活跃参数及负载对照 |
| first_dense_layers / expert_hidden_dim / expert_latent_dim | 0 / 空 / 空 | A:34–36,164–170 | 前几层密集、专家中间层与潜维 | 需预检 | 仅 MoE。潜维 < d，首段必须保留路由层。C08 | 显式记录实际专家宽度、首段层数 |
| router_bias_rate / router_balance / router_z_loss | 均 0 | A:37,171，C:189–190，B:870–875 | 路由偏置、负载均衡与 Z 损失 | 默认合理 | bias_rate 与 balance 不能同时非零 | 保留关或单独消融。偏置率 [0,1]，损失权重非负有限 |
| mtp / mtp_depth / mtp_weight / mtp_attention | 空→关 / 0 / .1 / 关 | C:191–194，A:27，B:819–824,868，`scripts/model_scale.py:17–18` | 仅开 mtp 时新训深度 1。qwen4 在启用 MTP 时还会建独立层 | 有阻断风险 | 深度必须 < T。0 权重仍可能执行辅助分支。见 C05 | 默认关。独立层跨阶段验收前不要放入标准链 |


### 分词、数据与装箱

| 参数 | 当前值 | 默认值来源 / 生效点 | 作用 | 是否合理 | 问题 | 推荐值或范围 |
|---|---|---|---|---|---|---|
| seed / split / rows_per_shard / row_group_size / duplicate_policy | 示例 42 / 90:5:5 / 100000 / 128 / drop | `data/parquet/datasets.example.yaml:1–18`，`data/parquet/convert_to_parquet.py:216–235`，`data/cli.py:22–24,145–165,247–254` | 转换、分集、分片、去重 | 有条件 | 直接转换默认 65536 / 1024 / audit。数据集配置覆盖公共项，指定 split_files 会优先用已有集 | 保留已有可信分集，逐源核准重复处理及输出摘要。行组按内存和随机读测试 |
| preserve_turns / workers / reuse_existing / rebuild | 默认不保留对话 / 1 / 按启动命令 | 同上及 `tasks/lccc.py:23–28` | 结构、并发和已有结果处理 | 普通文本可用 | LCCC 需 turns 列。错误复用可混淆原料 | 对话显式保留 turns。复用前校验摘要，新版本用独立目录 |
| min_chars / max_chars / max_replacement_ratio / max_control_ratio | 未配置阈值 | `data/parquet/quality.py:27,98–130` | 长度、替代符和控制符 | 仅适合先测分布 | 没有统一的质量保证，代码与自然语言统计不同 | 逐域抽检和冻结阈值、保留拒收原因与样本数 |
| near duplicate / full_scan / max_docs / max_pairs / min_chars / max_chars | .85 / 关 / 1000 / 1000 / 20 / 10000 | `data/cli.py:167–192` | 近重复试查 | 仅抽样 | 全量时另受索引 50000 文档、500 万 postings 和 shingles、1000 万候选限制 | 全集比对时覆盖短文本、长尾和所有分区，任何截断标为未完成 |
| quality_review / auditor | 42、每组 20 / sources.yaml、1024 行、出错继续 | 同上，`data/data_auditor/audit.py:34,356–361` | 人审样本和源审计 | 可定位异常 | 继续运行不保证无坏源 | 正式门禁要求各源成功、报告齐全 |
| dataset_path / dataset_root_id / max_chars / doc_cap / vocab_size / seed | 可重复指定路径及标识 / 20 亿 / 10000 / 32768 / 42 | `scripts/tok_train.py:298–324,334–365,379–417`，`nanochat/dataset.py:55–69` | 训练分片、字符预算、单篇上限、词表和抽样 | 可作基线 | 字符数与 token 数量不同，未传路径可能从 NANOCHAT_DATASET_DIR 取 | 显式绑定根和训练分片，逐域测压缩率及未见文本往返 |
| quota_field / quotas_json / output_dir / verify_sampled_stream | 配额关，目录默认 NANOCHAT_BASE_DIR 下 tokenizer | 同上，`nanochat/tokenizer.py:598` | 按 source_id 或 domain 抽样，复用检查 | 有条件 | 相同 V 不代表相同 ID 映射 | 配额成对传，重训用新目录。复用验流，锁 NANOCHAT_TOKENIZER_SHA256 |
| model_seed / data_shuffle_seed / shuffle_buffer_size / shuffle_active_groups / shuffle_buffer_bytes | 42 / 42 / 4096 / 4 / 256 MiB | C:95–124，B:420–540,991–1026 | 初始化及洗牌 | 新训可用 | 老检查点可能使用缓冲 0，字节和条数上限分别约束 | 固定所有值及 world size 做游标重放，对照同源邻接率 |
| packing_buffer_size / row_group_cache_mib / prefetch | 1000 / 关闭 / Linux CUDA 默认 16 | 同上，`nanochat/prefetch.py:14` | 装箱搜索、缓存与异步预取 | 按主机资源决定 | 每进程可能复制缓冲 | 先按 0 预取对照，再测 GPU 等待、常驻内存和恢复游标 |
| bad_sample_policy / max_document_chars / max_document_tokens / reject_cross_split_duplicates | error / 空 / 空 / 关 | 同上 | 坏样本、输入限制和分集检查 | 报错合理 | 训练入口不默认拦跨集副本 | 正式开启去重检查，字符和 token 上限独立制定 |
| fair_packing / context_overlap / long_doc_fraction / track_packed_refs / exposure_audit_dir | 关 / 0 / 空 / 关 / 空 | 同上 | 公平调度、长文连续性、曝光追踪 | 可控基线 | 重叠增加读入量。配置审计目录可触发追踪 | 重叠 ∈[0,T)，比例 ∈[0,1]。按不重复目标数验收 |
| independent_documents / reset_document_positions / fim_rate | 开 / 关 / 0 | C:115–124,195，B:420–540，`nanochat/dataloader.py:781–791` | 文档隔离、位置和填空 | 需逐后端测试 | 阻断注意力和重置位置是两个开关 | 严格文档基线两者同开。FIM ∈[0,1]，只对合适的语料单独验证 |

## 5. BASE 更新、精度与保存

令 T 为行长，m 为每进程行数，W 为数据并行进程数，A 为梯度累积次数，B 为全局位置数，d 为模型宽度。下文 s=√(B/524288)，h=√(768/d)。公式针对未覆盖的 BASE 新训练。

| 参数 | 当前值 | 默认值来源 / 生效点 | 作用 | 是否合理 | 问题 | 推荐值或范围 |
|---|---|---|---|---|---|---|
| num_iterations / target_flops / target_param_data_ratio | −1 / −1 / 12 | C:149–156，B:265,559–619,924–949 | 指定更新、计算量或参数比预算 | 条件合理 | 前两项为正时冲突。显式步数仍用比例缩放衰减 | 三选一主预算，记录实际训练位置、有效目标与 N 的计数口径，预检 C01 |
| device_batch_size / total_batch_size | 32 / −1 自动 | 同上，T:79–90，B:1733–1745,1860–1881 | B=mTWA。自动近似 524288×(N/Nref)^.383 后取近邻 2 的幂，按微批满足整除 | 算式合理 | 单进程可按 GPU 下调 m。多卡或显式 m 需重算，见 C04、C10 | 先锁 B，再选能整除的 m。A≥1，按全局有效目标归一化 |
| unembedding_lr / embedding_lr | .008sh / .3sh | C:156–167，G:424–491，B:911–952 | 输出与输入 AdamW，β 分别 (.8,.96)、(.8,.995)，衰减 .01、.001 | 分组有依据 | 直接复制 CLI 值会丢失批量与宽度缩放 | 保留组间关系和 ε=1e−10 为对照，报告实际峰值与逐组更新比 |
| scalar_lr | .5s | 同上 | resid 取 .01 倍，β=(.8,.95)，衰减 .05。x0 取 1 倍，β=(.96,.95)。smear 与 backout 取 .4 倍，β=(.8,.95)，后二类无衰减 | 与矩阵分开合理 | 小参数统计与大矩阵不同 | 跟踪门值、残差尺度与饱和率，避免统一倍率替代分组 |
| matrix_lr / weight_decay / muon_ns_steps / gdn_qkv_split | .02s / .28 参考 / 5 / whole | 同上，U:345–346,711–713，B:1138–1152 | Muon，按矩阵宽高再缩放。β₂=.9，动量前 400 步 .85→.97，尾段趋 .9，衰减余弦 | 正常长程可对照 | C01。GDN 以外不使用拆分选项 | 短程先关闭危险衰减。NS 保持 5，可选 1…5 或 8。GDN 独立比较 head、projection |
| warmup_steps / warmdown_ratio / final_lr_frac / lr_decay / lr_phases | 40 / .65 / .05 / linear / 空 | C:17–42,160–167，B:1128–1137，`nanochat/training_routes/decay.py:4–35` | 预热与下降，另可选 cosine、sqrt，分段点覆盖默认曲线 | 有条件 | 以 N−1 为末点，单步到尾值。短训没有预期平台 | 预览完整倍率、首尾与交点。预热小于计划步数，明确分段端点 |
| run / device_type / gpu_model / compute_dtype / strict_fp32 | dummy / 自动 / auto / 环境或自动 / 关 | C:54–68，B:190–200，`nanochat/common.py:84–140` | 日志、设备和精度。NANOCHAT_TRAIN_DTYPE 可覆盖自动，CPU 默认 FP32，CUDA 主版本≥8 默认 BF16 | 常用基线 | CUDA FP32 路径可能启用 TF32 | 数值对照显式 strict_fp32，部署逐设备验证实际精度 |
| max_fp16_retries / max_grad_norm / recompute / loss_chunk_size | 3 / 空 / off / 0 | C:54–68，`nanochat/training_routes/recompute.py:14–26` | FP16 重试、梯度裁剪、重算和损失分块 | BF16 基线可用 | 无默认裁剪。重算需核对随机状态 | 比较全局范数分布和有限性后选正阈值。显存受限依次实测 mlp、alternate、block |
| embedding_precision / fp8 / fp8_recipe / mx_qat | A / 关 / tensorwise / 关 | C:126–127，A:27–32，G:359–365,460–461 | A 在 BF16 路径降低嵌入精度，C 保留 FP32。后两项为可选低精度路线 | 需验证 | 低精度小更新可能舍入，FP8 与图有冲突 | 数值基线 C。按嵌入实际写回差异、显存、吞吐决定是否降精度 |
| attention_backend / fa2_mode / fa2_chunk_size / full_sequence_backend | 空 / full / 256 / 空 | B:190–200,236–251,746–811 | 训练 CLI 优先于 NANOCHAT_TRAIN_ATTENTION_BACKEND。全序列另按算子、设备及连续 BF16 条件选 FLA 或 Torch | 有条件 | FA2 不支持所有模式。两种后端控制不同算子 | DSA 显式 sdpa。逐路径记录最终实现，固定 mask 比较数值 |
| cuda_graph / compile_projection / compile_rmsnorm / fused_ce / grouped_gemm / moe_fusion / tune_gemm | BASE 自动，已知档位默认开，dense 后三项关 | H/policy:8–30，H/gpu_4060、gpu_4090、gpu_5090、gpu_a100、gpu_a800:3–8 | 图、投影和归一化编译、融合损失与分组优化 | 需修正 | C03、C04、C06。关闭 grouped_gemm 时后两项不能开 | 基准先全关，按能力和训练路径逐个开。图和两项编译联动关 |
| gpu_model 五种档位 | 4060 / 4090 / 5090 / a100 / a800 | 同上，H/detect | SM 为 8.9 / 8.9 / 12.0 / 8.0 / 8.0。配置微批 4 / 8 / 8 / 16 / 16。5090 预设 SDPA，其余 FA2 | 仅启发式 | 指定档位不能变换实际设备，相同 SM 不区分型号。显式微批覆盖档位 | 自动识别并核实设备名、计算能力和每进程显存。正式配方依计划显式微批 1 |
| compile_graph_model / keep_python_gc / timing_warmup_steps / profile_compile / train_profile_dir / train_profile_steps | 关 / 关 / 11 / 关 / 空 / 3 | C:87–94,195–201,209–230，B:877–895 | 编译、GC、计时和跟踪 | 长程可用 | 关闭 Graph 仍可能 torch.compile，短程统计不足 | 同时报告编译、首步、稳态，短于预热时不推断吞吐 |
| gpu_budget_hours / budget_spent_gpu_hours / budget_reserve_seconds / budget_expected_step_seconds | 空 / 空 / 300 / BASE 0、SFT 60 | C:87–94,209–230 | 预算和留存时间 | 有条件 | GPU 小时和墙钟秒单位不同 | 按进程数折算预算，预计单步和保存留余量依实测高分位设置 |
| eval_every / eval_tokens / eval_final_only / core_metric_every / core_metric_max_per_task | 250 / 41943040 / 关 / 2000 / 500 | C:168–186，B:1392–1534 | 验证间隔、预算和 CORE 上限 | 长程可用 | 位置数并非有效监督数，任务截断改变比较集 | eval_tokens≥mTW，优先其整数倍，固定任务子集 |
| sample_every / sample_context_len / sample_max_new_tokens / sample_temperature / sample_top_k / sample_seed / sample_tools | 2000 / 模型上限 / 16 / 0 / 空 / 42 / calculator | 同上，`nanochat/training_generation.py:22–46` | 训练中采样 | 仅诊断 | 16 token 不足评价长答案，计算器影响解释 | 纯文字能力比较关闭工具，单列工具结果 |
| save_every / save_every_seconds / resume_from_step / model_tag | −1 / 0 / −1 / 空 | C:168–186，B:318–370,954–965 | 默认只作终点保存，不恢复 | 短训可用 | 长程中断代价高，自动标签有复用风险 | 唯一标签，正间隔加定时兜底，绑定检查点、优化器和数据状态 |

## 6. SFT 专项

共用精度、重算、梯度、预算、日志和后端字段见第 5 节。SFT 入口 cuda_graph 默认 on，不能套用 BASE 默认求解。

| 参数 | 当前值 | 默认值来源 / 生效点 | 作用 | 是否合理 | 问题 | 推荐值或范围 |
|---|---|---|---|---|---|---|
| init_source / model_tag / model_step / resume_step / load_optimizer | base / 空 / 空 / 空 / 1 | C:204–236，S:98–165,303–390,478–554 | 从 base、cpt、distill 或 dpo 起训，或续 SFT | 有条件 | C02。仅符合来源和分片条件的 Base 可热启优化器 | 跨阶段锁源、步数和 tokenizer。无兼容状态时显式 0，续训单走 resume |
| save_every / save_every_seconds / num_iterations / max_empty_windows_per_update | 0 / 0 / −1 / 64 | C:214–244，S:98–165,778–839 | 按轮或固定更新，限制连续无效窗口 | 有条件 | 轮次、窗口和成功更新不同，默认无周期保存 | 记录成功更新与空窗，正间隔保存前先修 C02 |
| max_seq_len / device_batch_size / total_batch_size / isolate_conversations / reset_conversation_positions | 三项空 / 0 / 0 | S:303–307,399–449 | 优先来源配置或模型长度，缺值常见回退 2048、32、524288 | 需显式 | C10。不同对话可能共享上下文 | 交接显式 T、m、B，独立问答建议隔离和重置均 1，检查前序泄漏 |
| embedding_lr / unembedding_lr / matrix_lr / adamw_weight_decay | 空，缺值回退 .3 / .004 / .02 / 0 | S:478–554 | 可用 Base 已缩放峰值，显式覆盖另走分支，Muon 衰减为 0 | 条件合理 | C07，跨 CPT 时可能丢失 Base 缩放 | 只用完整参数名，记录各组实际峰值，先在固定验证集比较继承与重置 |
| init_lr_frac / warmup_ratio / warmdown_ratio / final_lr_frac | .8 / 0 / .5 / 0 | C:245–260，S:2028，`scripts/chat_sft_core.py:173–182` | 初始倍率与下降 | 注意端点 | 进度 step/N，8 步末次下降倍率 .25，不能按 BASE 的 N−1 推算 | 打印首末次实际 LR，已有作业保持旧日程，新方案显式版本化 |
| loss_mode / answer_loss_weight / region_loss_weight / sparse_lm_head_capacity | 默认均匀 / 空 / [] / 默认 0 | C:239–255，S:98–165,399–449,2044–2059 | reasoning_corpus 可启 token_weighted，按区域赋权。稀疏投影容量控制开销 | 默认可用 | 答案增权会改变分母。稀疏容量与局部 token 数有关 | 基线统一权重。按区域报告有效权重和梯度。稀疏容量为 0 或小于本地位置数 |
| sft_dataset_path / verifiable_task_dir / reasoning_corpus / sft_sampling_recipe / mmlu_epochs / gsm8k_epochs | 前四项空，后两项 3 / 4 | C:270–299，S:558–616,639–656 | 本地 LCCC、可验任务、推理语料或内置 SmolTalk 等混合 | 需区分路线 | 使用配方时重复次数可能只起纳入开关作用 | 每次显式选择一路，核对实际曝光次数及监督占比 |
| sft_shuffle_seed / max_sft_chars / sft_packing_policy / verify_rl_holdout / reject_cross_split_duplicates | 42 / 100000 / 自动 / 关 / 关 | 同上 | 固定步数倾向 epoch_first，另有 best_fit、fair | 有条件 | 装箱可能改变长样本曝光，默认不主动核对 RL 留集 | 联训时开启留集和跨集检查，核对被丢弃的目标数 |
| eval_every / eval_tokens / early_stop_patience / early_stop_min_delta / sft_test_tokens | 200 / 20971520 / 0 / 0 / 0 | C:255–277，S:399–449 | 周期验证、早停和独立测试预算 | 可用 | −1 仍有末次验证。默认不早停，未测测试集 | 先确定有效样本和波动，再决定耐心与最小改善，不用测试集调参 |
| min_val_examples / min_val_targets / min_val_task_examples | 自动 min(128,max(1,P//256)) / min(4096,max(1,P//8)) / 8，受小预算约束 | 同上 | P 为验证位置预算，独立检查样本与目标 | 有基础门槛 | 低预算可缩到缺少统计代表性 | 正式逐任务固定最小样本并报告置信区间 |
| chatcore_every / chatcore_max_cat / chatcore_max_sample / chatcore_context_len / chatcore_max_new_tokens / chatcore_temperature / chatcore_top_k / chatcore_seed / chatcore_tools | −1 / −1 / 24 / 模型上限 / 512 / 0 / 50 / 42 / calculator | C:263–279，`nanochat/training_generation.py:22–46` | 训练期对话评测 | 默认关闭节省时间 | 开启后工具与固定评测默认不同 | 纯文字对照关工具，固定提示、生成限制和任务范围 |

## 7. MID、持续学习、蒸馏、偏好和 RL

P 在本节代表共享训练器。R 是另一路 GSM8K 强化学习入口。两类脚本的优化器、批次单位与验证协议不能互换。

| 参数 | 当前值 | 默认值来源 / 生效点 | 作用 | 是否合理 | 问题 | 推荐值或范围 |
|---|---|---|---|---|---|---|
| source_dir / source_step / output_dir / train / validation / steps / resume_step / save_every / save_every_seconds | 前六项必填，恢复空，保存 0 / 0 | P:86–180 | 绑定父产物和更新计划 | 入口校验合理 | 直接调用没有周期保护，现有末步文件阻止重复输出 | 续训 1≤步数<steps，输出与父目录分离，逐段核验身份 |
| accumulation_steps / max_seq_len / lr / seed / optimizer / lr_decay | 1 / 来源上限 / 1e−5 / 42 / adamw / linear | P:86–106,515–527,624–642,725，O:42–50，`nanochat/training_routes/stage_optimizer.py:44–47` | 按样本累积，预热约 5% 向上取整，尾倍率 .1，裁剪 1，可 CPU AdamW | 可作基线 | 和 BASE 分组及批量缩放不同，短阶段取整敏感 | 以原配置对照，核对每步目标数、尾倍率及实际裁剪率 |
| parallel / ffn_sharding / expert_parallel / cross_rank_experts / compute_dtype / cuda_graph | single / 空 / 关 / 关 / float32 / on | O:8–50，P:86–87,139–210 | 数据并行、TP 或 EP、设备和精度 | 需显式 | 原生 EP 需数据并行 W≥2，不能再叠加 FFN 切分，在线偏好等受限 | dense 多进程选 data，明确 BF16 或 FP32，正式链优先图关 |
| data_guard / example_storage / sampler / initial_fraction / hard_candidates | off / memory / uniform / .25 / 4 | O:38–80，P:139–144,188–210 | 过滤、存盘、按长度或难度采样 | 直接入口不够 | formal 会补 reject。RLVR 与 EP 有 hard 限制 | 正式 reject，先 uniform，再以固定集合验证 length、fair、hard |
| continual_config / retention_every / max_retention_drop / max_loss_drift | 空 / 0 / .05 / .1 | O:9,38–41，P:188–290 | 持续学习策略、保留与漂移门槛 | 默认未周期监测 | 仅有阈值不能保证执行，保留评估状态风险见生命周期报告 | 显式策略与正间隔，测评后恢复训练模式，验证真实越界会阻断 |
| replay / replay_validation / replay_fraction / task / sampling_schedule | 空 / 空 / .2 / [] / 空 | P:103–113,153–172,188–290 | CPT 回放和任务混合 | 有条件 | 无回放源时 .2 无效，附加任务需显式日程 | 回放率 [0,1)，按原始任务与曝光数核查日程 |
| extend_context_to / extension_rope / corpus_context / reject_overlap_tokens / fim_rate | 空 / auto / [] / 0 / 0 | O:16–23,55–64，P:217–223，`nanochat/training_routes/context_extension.py:55–80` | 原生 RoPE 自动扩展可转 linear，另有 ntk、native 与语料长度设置 | 需实测 | max_seq_len 要匹配目标，扩长不自动证明可用长度 | 保留短窗基准，逐档扩展和测各深度检索、组合。重叠检查为 0 或≥2，注意 C09、C10 |
| indexer 的 lr / initial_k / lm_weight / sparse_weight / min_mass / expected_steps | 直接默认 1e−4 / 空 / 0 / 1 / 0 / 空，正式 1e−4 / 512 / .2 / 1 / .5 / 32 | `scripts/indexer_train.py:37–52,97–125,256`，`runs/formal_cycle.json:57–66` | 拟合索引并监测注意力质量，目标 K=128 | 有基础门槛 | 直接入口的 0 阈值不足以做正式验收。V2 禁额外 indexer.args，单卡 CUDA 仍默认启用 Inductor 图 | 初始 K≥目标 K。锁验证集，按距离、层和可见键数核验覆盖，另测有图与无图 |
| 持续学习正式策略 | seed 42，回放比例 .1… .4，KD .5、温度 2，教师 source，重试 2、折减 .5，窗口 8 | `runs/continual/formal.json:1–40`，`scripts/training_cycle.py:198–201,248,381–382` | 中文、数学、代码、逻辑等权，最大退化 .03 / .02 / .03 / .02，各域最大损失增加 .1 | 条件合理 | 与 CPT 的 replay_fraction 及离线教师配置分属不同路径 | 分别记录回放样本、教师调用、最终比例和越界动作，核验中断后历史不丢失 |
| MID 七阶段 | 各 100 步，LR 依次为 [2,1.5,1.5,1.2,1,.8,.5]×10⁻⁵ | `runs/mid_training.json:10–139` | 知识、数学、代码、逻辑、指令、长文、融合，T 由 1024 到 2048 再到 4096，代码 FIM=.5 | 可作初始配方 | 每阶段重开优化器及调度，固定步数不对应等量目标 | 各阶段固定基线，按有效目标、域内和保留集改善决定是否延长 |
| teacher_dir / teacher_step / extra_teacher / kd_loss / teacher_top_k / temperature / soft_weight | 空 / 空 / [] / forward / 32 / 2 / .5 | P:111–115,156–164，O:26–34,65–72 | CPT、蒸馏可启教师分布，含 reverse 和 topk | 按需 | 无教师时实际是硬监督，超参存在不等于做了 KL 蒸馏 | 显式指定成对教师参数，核验词表及 token 映射，温度正、软权重 (0,1] |
| student_candidates / on_policy_fraction | 1 / 0 | 同上，P:134–138 | 在线候选 | 默认关闭 | 多候选依赖在线模式，有教师且软权重 1 和 single | 候选 1…16，比例 (0,1]，对照离线教师 |
| preference / beta / simpo_margin / online_reward | dpo / .1 / .5 / 空 | P:116–118,163–164，O:35–37，`nanochat/training_routes/objectives.py:8–38`、`nanochat/training_routes/preference.py:5–16` | DPO、IPO 或 SimPO，在线偏好可接奖励头 | 有基线 | β 与温度不同，margin 属 SimPO，长度与参考模型影响比较 | β 正且有限，先锁参考模型与配对集，再比较胜率、长度和参考漂移 |
| 奖励头 | 20 轮，AdamW .01，裁剪 1 | `scripts/reward_train.py:81–145` | 偏好、结果、过程与质量监督 | 需校准 | 单一优化设置未证明适配所有标签 | 独立验证配对正确率、分桶校准与分布迁移 |
| verifier / advantage / group_size / reply_budget / episode_budget / rollout_workers / prefetch_groups | exact / grpo / 4 / 128 / 0 / 1 / 0 | P:118–144，V:12–57 | RLVR 分组采样与验证 | 可对照 | exact 不适用于开放式答案，组内同分时无区分信号 | 选适配验证器，组和回复预算≥2，报告有效组比例和截断 |
| policy_epochs / dynamic_retries / rollout_retries / clip_low / clip_high / kl_coef / kl_target / length_mode | 1 / 0 / 0 / .2 / .28 / 0 / 0 / sequence | V:12–57,122,214 | 策略复用、非对称裁剪、KL 约束、长度归一化 | 有条件 | DAPO 默认轮次 2、动态重试 1。默认无 KL 约束 | 复用前检查新旧 logp 和策略滞后，记录裁剪率与 KL，按风险启用正约束 |
| joint_policy / normalize_tasks / difficulty_start / max_repeat / task_controls / turn_discount / max_policy_lag / rollout_queue / rollout_timeout | 关 / 关 / 1 / 0 / {} / 1 / 1 / 空 / 300 秒 | V:12–57，`runs/formal_cycle.json:98–177` | 正式 joint 500 步、组 8、累积 4、回复 256、KL .01/.02、复用 2 次、折扣 .95、每 10 步保存与监测，agent 20 步 | 必须按任务核准 | joint 需 uniform，复用次数−1≤滞后上限。风险和准确率阈值属策略假设 | 冻结任务分布、难度和留集，逐项测拒绝分支与陈旧策略 |
| 正式任务调度 / self_improve | 第 1 步 [ .4,.2,.2,.2 ]，第 201 步起等权。自改进 3 轮、耐心 2、步数 10、LR 5e−6 | `runs/formal_joint_schedule.json:1–20`，`runs/formal_cycle.json:190–206`，`scripts/training_cycle.py:375–399` | 顺序为数学、科学、逻辑、证据。搜索预算 1536，候选 6，细化 2，共识 4，失败重试 | 待实证 | 任务权重不等于最终策略更新占比。候选共识不保证答案正确 | 记录各域成功更新与验证器命中，按冻结开发集停止，独立封存测试 |
| R 的 init_source / resume_from_step / num_epochs / device_batch_size / examples_per_step / num_samples / fair_packing | sft / −1 / 1 / 8 / 16 / 16 / 关 | R:74–146,258–328,481–507 | GSM8K 按问题和轨迹计，成功更新推进 | 规模可解释 | 理论每步 256 条轨迹，不能直接当 256 token 或微批 | 显式锁定 sft、dpo 或 distill 来源，核对全局样本数和有效组数 |
| R 的 max_new_tokens / temperature / top_k / sampling_base_seed / tools / advantage / max_no_signal_windows | 256 / 1 / 0 / 42 / off / center / 16 | 同上 | 训练采样和优势，可选 grpo、rloo | 基线明确 | eval 默认 1、50、42，工具和长度继承，采样分布不同 | 报告两种采样分布，开 audit_logp、audit_logp_update、audit_trajectories 做小批回放，默认均关 |
| R 的 embedding_lr / unembedding_lr / matrix_lr / weight_decay / adamw_weight_decay / init_lr_frac | .2 / .004 / .02 / 0 / 空 / .05 | R:114–121,481–507 | 独立分组和初始倍率 | 需实测 | 不沿用 SFT 峰值，空衰减需看实际组 | 比较成功更新的参数变化及策略 KL，避免按生成尝试数推进 |
| R 的 eval_every / save_every / eval_samples / eval_examples / policy_probe_every / policy_probe_examples | 60 / 60 / 8 / 400 / 60 / 2 | R:122–139,357–401 | 验证、发布、固定策略探针 | 适于诊断 | 两个探针无法支持质量结论 | 分离开发和封存集，核对留集身份及每题轨迹数 |

## 8. 生成、评测与服务

| 参数 | 当前值 | 默认值来源 / 生效点 | 作用 | 是否合理 | 问题 | 推荐值或范围 |
|---|---|---|---|---|---|---|
| temperature / top_k / max_new_tokens / enable_tools | CLI .6 / 50 / 256 / 开，chat_eval 0 / 50 / 512 / 关，fixed_eval 0 / 空 / 128 / 关 | E:81–83,86 起，`scripts/chat_cli.py:136–248` | CLI 显式项优先于配置文件与内置默认，pure_llm_mode 禁工具 | 用途合理 | 文件重键被拒。统一配置未暴露 top_p、重复惩罚。不同入口结果不可直接比较 | 对照采用纯文字、固定种子、温度 0、统一预算与停止条件 |
| seed / num_samples / pure_llm_mode / inference_dtype / resident_weights / packed_mx / moe_skip_empty | 42 / 1 / 关 / 环境或自动 / 开 / 关 / 关 | E:37–46，`nanochat/inference.py:14–55` | 生成种子、多样本、工具关闭、NANOCHAT_INFER_DTYPE 与常驻权重 | 按场景 | 推理精度可以独立于训练。packed_mx 依赖量化来源，跳空专家需核验路由 | 基准固定精度与种子，留存推理后端 NANOCHAT_INFER_ATTENTION_BACKEND，优化逐项测 logits 误差 |
| inference_context_len / context_validation_report | 空 / 空 | 同上 | 进程可降低运行长度。可信报告绑定候选、后端与 tokenizer | 约束合理 | 单改 CLI 不能超过当前策略上限 | 先发布按长度与深度合格的验证报告，限制请求与生成的总长度 |
| source / prefix_cache_mib / prefill_chunk_size / speculative | sft / 0 / 空 / 按需 | 同上，`nanochat/inference.py:14–39` | 模型选择、前缀缓存、分块和推测解码 | 默认保守 | 推测路径受贪心与工具关闭条件约束 | 固定来源及步数，测逐 token 等价、缓存命中与峰值占用 |
| host / port / max_new_tokens / continuous_batch_size / max_pending | 本机 / 8080 / 512 / 指定并发 / 默认随批量 4 倍 | `scripts/chat_serve.py:140–165`，`nanochat/continuous_batch.py:40` | 服务限制 | 本地验证可用 | 超长并发 KV 占用无法由离线单请求推断 | 以真实长度分布压测排队、取消和显存峰值 |
| suite / sha256 / overlap | 固定评测套件和摘要，近重复 .8、4 元组，报告模式 | `eval/base_eval.py:205–234`、`eval/fixed_eval.py:78–104` | 任务身份与重叠检查 | 需显式门禁 | 报告不等于拒绝。反复调参后留集独立性下降 | 封存测试与开发分开，锁提示、生成配置、套件哈希，越界中止 |

### 正式评测阈值

`runs/formal_cycle.json:4–20` 配合 `eval/promotion.py:79–85` 和 `scripts/training_cycle.py:252–291` 在 BASE 起逐阶段检查中文能力与多轮开发集。最低准确率 .60 和 .50，分别即至少 9/15 和 42/84，较历史最佳最多下降 .02。15 例时一次答错的变化约 .067，超出容忍度。短程 RTX 也保留此门槛，BASE 未达标即停止。建议在汇报中分开启动成功与质量通过，不能为跑通而放宽正式门槛。

`eval/strict_policy.json` 另列 22 项。下表为文件值摘要，每对数字依次为最小样本、上限或下限。训练周期在 `scripts/training_cycle.py:395–399` 产出候选清单，并不因此证明达标。策略阈值需要在独立测试数据上检验统计置信度、协议和防泄漏措施。当前不建议依据短程结果调低阈值。

| 口径 | 指标及参数 | 最大回退 |
|---|---|---|
| 损失上限 | validation_loss 500 / 3.5，bpb 500 / 1.5 | .03 |
| 能力下限 | ceval、cmmlu 均 300 / .6，mmlu_pro 300 / .5，gsm8k 200 / .75，math 200 / .5，aime 15 / .2，gpqa_diamond 80 / .4，bbh 200 / .6 | .02 |
| 代码下限 | humaneval 80 / .6，mbpp 150 / .6，livecodebench 100 / .35，swe_bench_verified 100 / .2 | .02 |
| 指令、长文、工具下限 | ifeval 200 / .7，longbench 150 / .45，ruler 200 / .8，bfcl 200 / .6，terminal_bench 30 / .2 | .02 |
| 事实与多轮下限 | fact_qa 200 / .75，unanswerable 200 / .8，zh_multiturn 100 / .65 | .02 |

## 9. 增补启动器核验与状态

当前三个入口 `runs/4060_full.sh`、`runs/A100.sh`、`runs/A800.sh` 都固定单卡单进程。Shell 在导入 PyTorch 前将 CUDA_VISIBLE_DEVICES 截取为第一项，未设置时取 0，显式空值仍隐藏设备。`scripts/launch_text.py:20–39,42–106` 的 --run 要求恰好一张可见卡、无外层 torchrun，实卡名称和计算能力需匹配。--plan 及 --check 不启动训练。原有多进程探针属于开发中间版本，不适用于这三个交付入口。

接入指定教师以前，WSL Linux 在隐藏 GPU 后调用 build_plan，以 compile_plan 展开七个 MID 阶段，加入冷启动、可选蒸馏、joint、agent 和可选 DPO，通过 `scripts/stage_train.py` 真实解析器并替换 StageGroup 构造，在初始化设备前停止。4060、4090、5090、A100、A800 每档 12 组，共 60 组。解析和校验均通过，结果为 cuda、single、sdpa、bfloat16、cuda_graph off。BASE 和 SFT 经 build_plan 校验。可选蒸馏与 DPO 用占位路径，仅检查参数。单独的 indexer 参数按第 7 节所述处理，其图策略不在此断言内。

| 新入口 | BASE 的 T / m / B / 累积 | SFT 的 T / m / B / 累积 | 限制 |
|---|---|---|---|
| RTX 单卡 4060 / 4090 / 5090 | 2048 / 1 / 2048 / 1 | 4096 / 1 / 4096 / 1 | Muon 衰减 0，GQA 不运行 DSA indexer，短程仍需逐阶段达到正式门槛 |
| A100 或 A800 单卡 | 2048 / 1 / 262144 / 128 | 4096 / 1 / 262144 / 64 | DSA 且有 indexer，无多卡折算。未判定实际显存容量或性能 |

### 真实本地输入与验证预算

三种入口的 --check 均通过。另在 WSL 直接运行 `bash runs/4060_full.sh --check`，不指定解释器覆盖，返回 0。使用 `data/base`、seed 42、doc_cap 10000、200 万字符，在内存调用 `scripts/tok_train.py` 同一取样函数及 RustBPETokenizer，得到 V=32768。冷启动数据通过 check_cold。八个持续学习文件每条均可在 2048 窗口内编码。七个 MID 阶段的主训练、验证文件均可编码，长文阶段分别形成 967、146 个窗口，均有完整 4096 位置样本，通过 check_extension_data。未写分词器、数据集或模型文件。上述输入检查使用 RTX 预算，未按 A100/A800 的完整字符上限重训词表。

RTX SFT 原先只评 4096 位置。在 LCCC 验证集使用 `ConversationPacker`，按真实入口设置容量 4097、微批 1、缓冲 100、best_fit，保留完整助手回复。首行有 14 例、1741 个有效目标，低于自动要求的 16 例。当前 `scripts/launch_text.py` 对 SFT 取 max(B,2T)，RTX 为 8192，前两行共 35 例、3524 个有效目标，达到 32 例、1024 个有效目标的要求。将这些实测计数送入 `advance_early_stopping`，固定有限 BPB 与已验证覆盖标志以单独检查数量门槛，判定从 too_few_examples 变为 accepted。该结果只证明当前本地抽样满足数量约束，未测模型 BPB。

### GDN 与统计回归增补

修改前识别 `GPT.forward → Block → GatedDeltaNet.forward → _output` 的参考分支形状风险。按头缩放的值为 [B,T,H,D]，门控投影为 [B,T,H×D]。原实现与单元参考式都直接做不兼容的逐元素乘法。影响启用 qwen4、qsa_reference_graph 的完整序列、分块、单 token 以及损失反传。另有 ModelStats 的测试夹具缺少真实配置的派生头宽。预定验收为保持 BF16 转换顺序、默认路径、参数布局与测试容差，检查前向、梯度、更新及恢复。

| 本地文件 | 修复前 SHA-256 前缀 | 修复后前缀 | 处理 |
|---|---|---|---|
| nanochat/attention/gdn.py | 63da618f43d60b09 | 40ef1d26efb08288 | 每头缩放完再展平最后两维以匹配投影，保留 FP32 sigmoid 和输出转换顺序 |
| tests/test_qwen4_gdn_norm_reference.py | c52c7a3e418f17c9 | 42c21368e3b33aab | 参考式独立还原门值的头维。新增 B=2、T=5、H=6、D=8 输入及参数梯度零容差比较 |
| tests/test_training_stats.py | 8139474082aea80b | efbdd465d75f00c7 | 用真实 GPTConfig 保持两项 FLOP 期望不变，头宽从配置派生 |

在第 2 节的 WSL CPU 环境以 pytest -q --tb=short -p no:cacheprovider 执行上述两份测试及 test_qwen4_local_path_gate、test_qwen4_residual_parity，修复前 4 失败、7 通过、1 跳过，修复后 12 通过、1 跳过。加测 test_gdn_qsa、test_qwen4_attention_formula、test_qwen4_qsa_training_modes、test_delta_chunk 和 test_model_config，共 55 通过，10 个 CUDA 用例因本轮隐藏 GPU 而跳过。

另做小模型更新与内存状态重放。FP32、seed=73、4 层、d32、4Q:2KV、V64、T16、SDPA，启用 Qwen4 参考图与四流残差。AdamW 使用 1e−5 作探针，前两步门控权重梯度范数约 .005159 和 .003473，更新量范数约 .000452 和 .000318。恢复第一步的模型、优化器和 RNG 内存快照，第二步损失 4.1674385，门控梯度、模型及优化器状态与连续执行逐位一致。该探针未走磁盘发布、BASE 的实际分组优化器或多卡通信。

**本节结论。** 上述 GDN 与统计回归的 CPU 定向测试通过。参数组合通过检查不能保证首次迭代、断点重放或质量晋级。本节未验证完整正式链、真实训练质量或所有精度组合。全仓修复与未验证范围以 [总报告](LLM_FULL_AUDIT.md) 为准。

## 10. 指定教师后的增量参数

|参数|当前默认与来源|效果和适用条件|
|---|---|---|
|三入口的 `--qwen4-teacher`|scripts/qwen4_teacher.PACK，即 data/teachers/qwen4_35b_a3b|读取本机采集的 Strata Compact 文字标签。manifest 和两份数据集必须自洽。正式大规模使用应另选复核过的包。|
|`--teacher-steps`|缺省等于 manifest.train.count，随附包为 20|蒸馏更新数，须为正。随附样本用于流程验证，步数不代表达到收敛或完整采样一轮。|
|`--no-teacher` / `--distill`|均未启用|前者用于消融，后者选择其他教师，两者与显式 Qwen4 包互斥。学生训练的其他阶段和晋级线不因此调整。|
|`scripts.qwen4_teacher`|服务为本机 18089，默认 ID qwen4-35b-a3b-compact，温度 0，max_tokens 192，默认 Linux curl，--windows 使用 Windows curl.exe|只允许本机回环，须显式提供新输出目录。验证标答和完整停止，抽查解释质量。教师提示分区和学生样本分区一致。|
|序列蒸馏参数|原生 stage_train，AdamW 默认 lr 1e-5，默认累积 1，BF16、单卡、SDPA、图关闭|不加载教师 logits，学生按对话模板重新分词。原生验证 loss 不得增长，公共能力晋级条件独立适用。|

最终默认参数的实测与重放见[总报告第 6.3 节](LLM_FULL_AUDIT.md)。自建数据的生成和替换方法见[路线图](../规划/LLM_IMPLEMENTATION_ROADMAP.md)。
