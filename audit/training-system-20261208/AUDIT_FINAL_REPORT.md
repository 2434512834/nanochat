# NanoChat 训练系统审计与修复

基线为 `main@431a8de` 上的实际工作树。WSL CPU 使用小型合成数据。审计采用 Git 差异、训练实际调用链及回归测试作为证据。[仓库基线](AUDIT_BASELINE.md) · [分级发现](AUDIT_FINDINGS.md)

## 修复与兼容性

- MID 的归一化修复在审计开始时已存在于工作树。本轮扩充回归，使用 100 和 10 个有效 token 加两个全掩码样本，比较 1/2/4 个 microbatch 的 loss、参数梯度、裁剪前总范数、更新权重和 AdamW state。全窗口为空会在 optimizer step 之前报错。旧 MID checkpoint 仍然可加载。旧目标训练出的权重和动量仍会影响后续轨迹，跨归一化规则的续训不具备旧轨迹等价性。[MID](../../scripts/mid/mid_train.py) · [真实入口测试](../../tests/integration/test_authenticated_base_resume.py)
- MID 新 lineage 允许自行初始化优化器，恢复时要求加载该 lineage 保存的状态。忽略训练契约中的 `configuration.load_optimizer` 差异，其他配置、契约指纹、优化器及游标校验继续生效。回归从 BASE 初始化 MID，用真实 Parquet 对比 4 步连续和 2+2 步重启。[MID 契约](../../scripts/mid/mid_train.py) · [恢复回归](../../tests/integration/test_authenticated_base_resume.py)
- RLVR 的 replay 增加非有限目标拦截。向可微目标注入 Inf 常量，导数仍可保持有限。真实入口回归确认更新会被拒绝，数值训练 checkpoint 不会推进。有效 rollout 和正常恢复仍用原目标与采样流程。[RL 更新](../../scripts/rl/chat_rl.py) · [RL 集成回归](../../tests/integration/test_authenticated_base_resume.py)
- SFT 诊断沿用同一 ChatML 编码和完整轮截断，按实际的右移 target 对齐。既能识别显式 `reasoning_content`，也能识别渲染器支持的内嵌 `<think>` 段。报告按各区域 token 数独立除，空区域的 mean loss 为 null。训练目标、token ID、词表和 checkpoint 序列化结构保持原样。[ChatML](../../nanochat/protocol/chatml.py) · [诊断入口](../../scripts/evaluation/sft_region_loss.py)

## 训练数学与监督

| 阶段 | 一次 optimizer update 的归一化 | 梯度累积与边界 |
| --- | --- | --- |
| BASE | 固定长度全监督路径按窗口名义位置数。启用 carry remainder、边界 mask 或 token 权重后按全局有效权重和。 | 加权窗口已有梯度与参数更新对照。空监督或零权重窗口在更新前拒绝。硬预算只运行可负担的完整窗口。微批次 loss-spike 门限可能随切分变化，条件触发时训练轨迹也会变化。 |
| MID | SUM CE 和辅助项除全局有效 target 数。AMP 用固定局部分母 backward，unscale 后补偿并按有效数归一化。 | 在全窗口缩放与跨 rank 同步后裁剪。1/2/4 步对照看同一批数据。固定 token 日程只接受整窗。 |
| SFT | SUM CE 除全局有效 assistant target 数，忽略 `-1`，含空 microbatch。 | 数据集驱动训练允许结束于不满窗口，实际消费的 microbatch 数决定分母。独立测试包含较短末批。 |
| RLVR | Policy 的 SUM 除全局有效 rollout token 数。Critic 的 SUM 除 replay sequence 数。 | 两个分母独立。零信号、KL 和 critic 分支按各自规则更新。此目标的样本贡献会随有效输出长度变化。 |

合成诊断样本为 system「简答。」、user「1+1?」、assistant 的 reasoning「1+1=2」和 final「2」，配套 fixture tokenizer。下表按右移之后的训练目标统计。模板换行及角色字符串的长度会随 tokenizer 实际编码变化。

| 区域 | 参与当前 SFT loss | 合成样本有效目标 token | 分段平均 loss |
| --- | --- | ---: | --- |
| System | 否 | 0 | null |
| User | 否 | 0 | null |
| Reasoning payload | 是 | 5 | 5.583167 |
| Final answer payload | 是 | 1 | 5.697638 |
| Assistant ending `<\|im_end\|>` | 是 | 1 | 5.608209 |
| Assistant header | 是 | 11 | 5.545896 |
| Thinking wrapper | 是 | 6 | 5.546633 |
| Tool result 与分隔换行 | 否 | 0 | null |
| Assistant tool call payload | 是 | 该样本无工具调用 | null |

合成 checkpoint 对该样本的全局监督为 24 token、均值 5.562764。System、user 和 separator 分别有 17、11 和 3 个目标位置，均被 mask。

```bash
CUDA_VISIBLE_DEVICES= .venv/bin/python -m scripts.evaluation.sft_region_loss \
  --data <local-sft.jsonl> --model-source sft --model-tag <tag> --model-step <step> \
  --limit 128 --output <diagnostic.json>
```

报告是局部数据的 teacher-forced CE。真实自由生成正确率仍用独立的自由生成评测。分段加权实验以全窗口分别归一化 `L_reasoning=sum_reasoning/N_reasoning` 和 `L_answer=sum_answer/N_answer`，模板、结束和工具目标继续有独立 CE 项。某组为零时跳过该项并记录缺失，保留原始 token-mean 对照。记录每组 token 数、组成比例和裁剪前梯度范数来对齐学习率下的更新尺度。

## 18 项交付问题

| # | 结论 |
| ---: | --- |
| 1 | BASE 的默认目标和可变权重目标分母与各自采样/权重语义一致。条件式 loss-spike guard 可使不同切分产生不同停止结果。 |
| 2 | Git 基准的 MID microbatch-mean 算法在有效 token 数不同时有偏差。当前工作树使用真实窗口分母。 |
| 3 | SFT 共享二值 mask 下的更新窗口 token-mean 目标正确。 |
| 4 | 对相同 token、同一位置语义、同一权重和同一裁剪规则，数学等价。浮点归约顺序造成小量数值误差。 |
| 5 | 默认按 token 加权，长样本贡献更多目标。BASE 显式加权规则和 RL critic 使用各自分母。 |
| 6 | 配置权重经采样、过滤、打包和 mask 后会产生不同的实际占比。只在统计最终被消费的目标后才能确认。 |
| 7 | BASE、MID 与 RL 的确定性 CPU 重放已有入口测试，SFT 真入口可在验证前续训。随机算子和 FP16 scaler 的完整恢复仍有缺口。 |
| 8 | Reasoning、final answer、assistant wrapper/header 与结束 token 都受监督。各段独立诊断现已可运行。 |
| 9 | Reasoning loss 下降同时答案准确率下降属于待验证假设。 |
| 10 | 固定答案任务和通用对话能力之间的干扰需要保持数据预算的对照实验。 |
| 11 | RL reward 的有效性取决于 verifier 类型、样本、格式奖励和混合权重。独立 outcome 评测用于确认真实正确率。 |
| 12 | 验证 loss 与 BPB 衡量 teacher-forced 拟合质量。生成正确率用固定 prompt 和解码预算独立测量。 |
| 13 | 已有的 CPU KV cache 和无 cache 前向、prefill 和 decode 对照覆盖了受控形状。CUDA 后端仍需对应设备验证。 |
| 14 | 在合成案例验证了停止机制和缓存路径。正式 checkpoint 的重复和 EOS 学习情况需要自由生成数据。 |
| 15 | 发现并封堵 RL objective 非有限值漏报。FP16 state、异常次数和参数/更新范数的统一诊断尚未完成。 |
| 16 | 投影与 CE、打包/H2D、I/O、decode 都有可测瓶颈候选。当前 CPU 用例依据是正确性，GPU 吞吐量待实测。 |
| 17 | 仓库已有 ChatCORE、中文题、verifier、paired behavior 和生成指标。缺少统一冻结的中文能力集、完整的多轮人名/古诗/数字复制成绩和跨 checkpoint 的联合选择依据。 |
| 18 | 旧 checkpoint 的模型与数据格式继续按原契约读取。FP16 恢复、跨训练目标重放和历史字段缺失需要逐系列验证。 |

## WSL CPU 回归

| 项目 | 证据 |
| --- | --- |
| 初始 CPU 套件 | 625 通过，14 跳过，19 筛除，135 个子测试通过。 |
| 真实训练入口及 ChatML | 20 通过。包含 MID 的 100:10 累积及空窗口、BASE/SFT 续训、RLVR 合成训练与非有限目标拒绝，亦包含 SFT 诊断 CLI。 |
| 分段诊断独立复验 | 1 通过，正式生成上表的合成数据统计。 |
| MID 续训、数据与推理统计 | 22 通过，2 个子测试通过。四步实测的 batch 指纹、raw loss、LR multiplier、模型、AdamW 状态和数据游标完全一致。 |
| 当前工作树 RLVR 复测 | 30 通过，3 跳过。覆盖 BASE→SFT→RLVR 链路、RL rollout 重放与 Inf 目标拦截，以及 log-prob 和 ChatML 契约。 |
| 入口 dry-run | 使用仓库的 pipeline dry-run 测试验证配置和阶段计划。测试确认 dry-run 未创建运行状态。 |
| 静态检查 | `git diff --check` 通过。逐文件 Ruff 与 Git 基准对比，保留 7 条已有报告项，新增诊断及回归文件相关检查通过。 |
| GPU、吞吐和质量 | 本轮数值、流程和协议由 WSL CPU 覆盖。CUDA 性能、真实模型回答质量以及通用能力回归证据待实验。 |

MID 连续与分段恢复的最终模型 SHA-256 均为 `2685a654492e2de9f46b257894ff39d9b8f69210651ba3739a2303bdbf50ac7e`，两份 AdamW 文件均为 `0eca30f37e07b3dccc657bac6e608c9177bb9f0fea8c8ea2ffc26fb8cb72639a`。整个运行的元数据还包含耗时及各自的 lineage 名称，因此用模型与优化器文件哈希验证权重和状态，并以逐步指纹与张量断言验证训练轨迹。

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q \
  tests/integration/test_authenticated_base_resume.py \
  tests/inference/test_chat_protocol_contract.py \
  tests/training/test_supervision_regression.py \
  tests/training/test_parquet_text_filter.py \
  tests/evaluation/test_dialogue_eval_contract.py \
  tests/training/test_pipeline.py
```

| 请求编号 | 新增或复用的测试 |
| --- | --- |
| T01、T03 | 新增 MID 真入口的 100:10 差异监督、1/2/4 microbatch、梯度范数、AdamW 状态和整窗空监督。 |
| T02、T04 | 复跑 BASE 加权 CE 和 AdamW 的已有全批/切分回归。新增 SFT 1/2/4 microbatch、末批较短、空 microbatch、梯度、裁剪及更新对照。 |
| T05、T06、T20 | 新增 ChatML 区域统计、右移 mask 对齐和完整轮截断回归，复用现有 prefill 和控制 token 契约。 |
| T07、T08、T09 | 复跑 Parquet 空串、纯空白、无效类型和恢复测试。新增两来源等权 shard 在不同文本长度下的实际目标占比与快照一致性，复用 SFT mixture 预估权重测试。 |
| T10、T14、T15、T27 | 新增 MID 4/2+2 步训练恢复。复用 BASE、SFT、RL 真实入口恢复，以及对调度和优化器状态的断言。 |
| T11、T23、T24 | 新增 RL 有限梯度/非有限目标的拒绝测试。复用数值、空监督、组间优势、mask、verifier、奖励结果和日志回归。 |
| T12、T13 | 复用现有 AdamW/Muon 冻结参数、分组、权重衰减、LR 与状态恢复回归。 |
| T16、T17、T21 | 复用无 cache 对照、ragged KV、上下文位置及生成停止测试。 |
| T18、T19 | 复用中文/Unicode、随机码点、Rust 与 Python token ID，以及 UTF-8 streaming 合成测试。 |
| T22 | 新增汉字重复和终止率统计回归。 |
| T25、T26 | 复用训练入口、过往 dataloader snapshot 和 checkpoint 兼容性测试。覆盖受测历史格式。 |
| T28 | 此轮隐藏 CUDA。 |

## 留待处理的优先事项

1. 将 BASE/MID/SFT 每源样本、独立样本、重复、过滤、训练有效 token 和 loss 绑定到已完成更新。按真实分母公开比例。
2. 为确实使用随机状态或 FP16 scaler 的路径设计可选版本化 sidecar。先验证老 checkpoint 的加载，再验证随机状态完整时的续训。
3. 在现有独立 suite 中绑定题目指纹、数据泄漏门槛和检查点 ID，报告答案准确率、中文对话保留率、重复、EOS 与 BPB。
4. 使用已加入的分段诊断检查答案稀少、仅推理和超长 trace 的来源，再评估分段权重是否值得进入训练。
5. 对真实 RL 数据按 verifier 类型核对奖励与独立正确率，追踪无效轨迹、重复回答、截断和 reward 上升但正确率下降。

共用训练引擎应逐步聚合跨 rank 归约、数值 guard、裁剪前统计、optimizer 提交和 checkpoint 发布。每阶段继续显式提供自己的 numerator、denominator、batch 语义、已消费数据状态、调度时钟和附加优化器。先建立现有入口回归，再提取函数。统一诊断字段包括有效/屏蔽/padding token、LR、grad norm、parameter norm、update norm 和 NaN/Inf。逐参数统计按 profile 频率运行。

## 固定预算实验

实验统一冻结训练、验证和独立评测 manifest，保存完整配置、起点权重、种子、数据顺序、采样参数、评测制品和 checkpoint。先用一个种子做冒烟，再用至少三个相同种子做配对。固定有效监督 token 或 optimizer updates 预算，并同时报告实际 token 和步数。配比实验允许采样顺序随配置变化。使用自由生成准确率、Exact Match、Pass@1 和 Pass@k、结束率、重复率、长度和通用对话保留率作为独立指标。

| 实验 | 单一变量与判据 |
| --- | --- |
| A · MID | 从同一起点比较旧均值与修复后的有效 token 均值。先验证 100:10 的梯度比，再比较冻结独立集。 |
| B · 数据配比 | 在总预算相同的前提下比较当前策略与预设静态配比。先核对实际消费的每源占比。动态配比后续单测，仅用已提交 optimizer update 切换。 |
| C/D · 分段 SFT | 先比较原 token mean 与分段归一化，再固定其余变量扫 reasoning/answer 权重。单列答案正确率、推理正确率、结束率和裁剪前范数。 |
| E · SFT 前后 | 冻结中文、多轮、指令、知识、逻辑、三位数算术、数字复制、人名、古诗、结束和稳定性题。用同一解码策略比较同一 lineage 的父与子 checkpoint。 |
| F · RLVR 前后 | 从同一 SFT checkpoint 出发，固定 verifier 和生成预算，独立比较未训练与训练后 Pass@1、Pass@k、重复、长度和格式错误。 |

联合选型使用能力、保持率、稳定性、BPB 和吞吐的并列报告。准确率改进同时检查通用能力下限与异常终止率，使用逐题配对比较和置信区间。各候选的评测题与权重在运行前固定。

## RTX 3090 / RTX 4060 Ti 的性能研究

以下为实现状态和待测方向。吞吐、显存及模型质量都尚无本轮正式 GPU A/B 数据。

| 项目 | 当前路径 | 预期性能与成本 | 决策 |
| --- | --- | --- | --- |
| GQA | `n_kv_head` 可配置 | KV 自身容量随 KV head 数近似线性缩减。硬件/回退是否物化重复头会影响训练和 decode 吞吐。改分组会改变模型结构。 | 先测同一 checkpoint 的 backend 和 cache，再用新 lineage 验证不同分组的质量。 |
| QK Norm | 可配置，默认开启 | 增加归一化开销，主要影响训练稳定性。 | 保持默认，出现针对性的数值证据后单独做消融。 |
| RMSNorm | affine RMSNorm | 开销取决于 kernel fusion。改变归一化会改变权重语义。 | 优先比较编译融合，保留数学。 |
| RoPE | 缓存、增长和可选线性 scaling | 提前分配减少反复增长，增加持久缓冲。长上下文设置可能影响能力。 | 保持同一位置语义，先量 prefill。 |
| FlashAttention | FA2/FA3 及选择性回退 | 对长上下文通常降低 attention workspace。3090 与 4060 Ti 测 FA2/SDPA，实际 dtype/head dim/安装决定路径。 | 固定权重和形状比较数值、峰值和 tokens/s。 |
| Fused optimizer | CUDA fused AdamW、Muon 编译内核 | 主要减少更新相关 kernel launch，显存和数值以实测为准。 | 固定 AdamW 参数分组和 LR，比较 fused 与 eager。 |
| `torch.compile` | 训练及部分推理路径可选 | 可能减少 launch 与中间张量，带来首轮编译、显存和形状重编成本。 | 记录 warm-up、steady state 和重编次数。 |
| Multi-Token Prediction | 当前主训练无此目标 | 新预测头和目标增加训练显存及 FLOP，能力收益未知。 | 暂缓。 |
| Speculative Decoding | 当前入口无 draft/verify 路径 | 可能提高 decode 吞吐，需要额外 draft 模型内存和命中率。 | 暂缓，先测单模型 decode。 |
| KV Cache | Dense、paged、prefix、batch 调度 | 影响推理峰值和并发，paged 管理有开销。 | 测 TTFT、TPOT、吞吐和缓存命中。 |
| Attention kernel | SDPA、FA 和受限 mask 路径 | kernel 选择决定中间显存及耗时。长短序列和 ragged 时收益不同。 | 确认实际选中的 kernel 并分形状测量。 |
| Residual scaling | `standard` / `depth_scaled` 残差初始化选项 | 主要影响深层训练动态，吞吐收益有限。 | 固定架构时保持初始化一致。 |

优先性能实验为（1）AMP dtype 与 attention backend，（2）full/chunked/valid-only CE，（3）AdamW fused 和 compile 分项测试，（4）打包、预取、微批率、checkpoint I/O 逐段测量，（5）paged/prefix KV 与 decode batch。每项控制 token 预算和形状，并记录 GPU 峰值、每更新时延、稳态训练 toks/s，以及推理 TTFT、TPOT 和输出 toks/s。训练与推理可分别评估，质量收益需要独立对照。[PyTorch SDPA](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html) · [FlashAttention 硬件支持](https://github.com/Dao-AILab/flash-attention)

当前先完成来源计数、独立回归和 checkpoint 回放。Dense 主干、Tokenizer、词表、现有评测打分规则继续作为实验控制。MoE、多模态、MTP、重训 tokenizer 和大规模上下文扩展留给独立项目。
