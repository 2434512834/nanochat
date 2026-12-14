# 九项优化复核与实施方案

初稿：2026-12-13；复核修订：2026-12-14（Asia/Shanghai）。本文是实施设计及验收清单，不代表九项已经完成。

## 1. 基线与核查结论

本次按附件指定的公开仓库 [`2434512834/nanochat` 固定提交](https://github.com/2434512834/nanochat/commit/1016a54bc2af76edcb56c953ec07b5ed9b68818e) `1016a54bc2af76edcb56c953ec07b5ed9b68818e` 复核，不依赖 `main` 之后是否移动。本地 `D:\Python\nanochat` 的 `HEAD` 为 `92d63d4`，`origin` 指向 `karpathy/nanochat`，并有大量未提交文件。公开仓库和本地工作树是不同的 Git 基线；实施与测试以所选代码快照为准，不混用两者的行号或通过记录。Python 项目在 WSL Linux 下运行。

此前审查的大部分技术判断成立；新一轮审查指出的 SFT 信号缺口、已有 RNG 与训练搜索边界也与代码相符，且已是本方案的实施前提。新审查唯独混淆了两处同名参数：`tokenizer.render_for_completion(max_tokens=...)` 控制**输入 Prompt 截断**，`engine.generate_batch(max_tokens=...)` 控制**输出生成上限**；因此完整评测 Prompt 必须继续显式传 `max_tokens=None`。原第 1 项“独立 SIGINT/SIGTERM 优化项目”维持拒绝，安全退出并入现有训练中断主项目。

| 项目 | 核查结果 | 需要做的事 |
| --- | --- | --- |
| SFT 信号退出 | SFT 未接入 `StopSignals`；Base 已接入。 | SFT 步边界协同停止、保存、故障演练；设置外部退出宽限。 |
| 精确续训 | Base 与 SFT 已有真实新进程的两步轨迹对照；SFT 已保存并恢复每 rank 的 PyTorch CPU/CUDA、Python、NumPy RNG，但测试是 opt-in。 | 纳入正式门禁并扩充逐步输入、多步、随机性、多 rank、目标 GPU 验证。 |
| Chat Eval 上下文 | 预检、生成和类别打分都使用 Tokenizer 默认 2048 Token **输入截断**，并重复取题/渲染。 | 用 `render_for_completion(..., max_tokens=None)` 完整渲染一次，校验后原样复用；生成预算另由 Engine 控制。 |
| BPB/CE 分母 | 当前 BPB 已使用普通 Token 原始字节长度、有效目标和跨 rank 原始量汇总。 | 写清指标契约，补原始分子/分母报告及跨入口逐 Token 测试。 |
| 未见样本 | v1 的字母/数值范围、模板一同随 split 变化；`template_family` 含 split。 | v2 加单因素对照与按切片定义的重叠审计。不能把 v1 的不交检查当成语义隔离证明。 |
| 固定 FLOPs 搜索 | 候选/预检存在，完整训练执行器与排名不存在。 | 复用 Base 训练，记录实际预算、优化日程与质量，隔离不完整结果。 |
| 推理吞吐 | 活跃行 Token 计数已修正；正式请求仍挂同步阶段观察器并逐步同步。 | 分离端到端吞吐和诊断计时；明确单提示多候选工作负载。 |
| 训练 Profiler | Base/SFT 已有同步阶段计时；Base loader 子项已写更新事件。 | SFT 细分数据阶段，另测纯 GPU 时长，报告计时范围。 |
| 实验身份 | `source_fingerprint` 已按实际字节哈希白名单内未跟踪 `.py`（含 `scripts/*.py`）并保存快照；依赖锁、Tokenizer、部分数据和运行环境也已有记录。 | 审计白名单外实际使用的启动脚本、JSONL/YAML 题集与配置，补其内容指纹；正式精确续训禁止旧数据的仅元数据身份退化。 |

Checkpoint Manager 已有同目录暂存、文件完整性校验、最后发布元数据、各 rank 错误归并；ENOSPC、缺片及单 rank 写失败已有组件测试。实施时复用它，不新建第二套 Checkpoint 存储。状态选择应使用已有完整性验证与 Checkpoint 标签/查找接口，不以目录修改时间猜测。

## 2. 全局实施约束

1. 每次正式试验冻结实际代码快照、依赖锁、数据/Tokenizer、模型及训练配置、评测题集、设备、dtype、注意力后端、种子和运行 ID。复用 `nanochat/run_identity.py`、Base/SFT 数据指纹和 `runs/acceptance.sh` 已有的身份记录；仅对实际参与运行且未被覆盖的输入补 SHA256。开始与结束时验证输入指纹，变化则将运行标为无效。
2. 成功 step 只在完整优化器更新成功后推进。Checkpoint 指向已提交边界；保存失败不得把半个累计窗口或不完整元数据发布成可恢复点。
3. 评测预先固定题目集合和分母。超上下文、协议无效或计分数据非有限时整次运行失败；普通错答、空答、长度停止留在题目分母。
4. 固定输入 Token、固定估计 FLOPs、固定占用时间是三个独立实验协议，不得混合排名。首版实现固定估计 FLOPs；报告同时展示 Token、FLOPs、时间和实际生效的优化器日程，不将配方与结构的共同效果写成纯架构因果结论。
5. 正式结果使用 WSL 中的同一快照运行。开发用 15 题、单卡 smoke 与合成预检不能替代封存题集、目标硬件或长程训练验收。

### 2.1 P0：实验输入身份与冻结

在 `RunRecorder` 的现有 `manifest.json` 上增加一份按运行实际依赖展开的输入清单，不建设第二套源码指纹。每项记录 `{role, path_or_artifact_id, size, sha256, schema_version}`；源码项引用现有 `source_fingerprint`，`uv.lock`、Tokenizer 与有 Manifest 的数据分片引用已验证摘要。对未在白名单的 `runs/*.sh`、外部 YAML/JSON 配置、固定题集 JSONL、质量策略以及模型来源另算内容 SHA256。`scripts/*.py` 已在源码白名单，不重复认定为遗漏。正式 Base 精确续训要求 Manifest 分片 SHA 或全字节摘要，拒绝旧 Checkpoint 的仅 `size/mtime` 身份退化。

运行清单另记 Git 提交与未提交源码快照、WSL/Python/PyTorch/CUDA/驱动版本、GPU 型号与数量、world size、dtype、attention backend、所有种子、命令行与生效配置。内容指纹和环境字段分开保存；环境变化默认标为不可直接比较，是否阻止恢复由兼容策略决定。训练前验证输入、恢复前重验兼容性、结束前重验未变化，并把 `run_id` 贯穿训练、评测、性能和搜索报告。验收是改动任一已声明题集、配置、分片或启动脚本都不能复用原试验身份，同时已有白名单文件能继续被原指纹识别。

恢复前采用两层校验：先复用 Base/SFT 现有数据、Tokenizer、训练配置、world size 与优化器策略兼容性校验，再找到来源 Checkpoint 对应的 `run_records/<run_id>/<attempt_id>/manifest.json`，逐项对比 `source_fingerprint`、依赖锁、实际外部输入清单、数据/Tokenizer 指纹，以及影响数学轨迹的生效配置、dtype、后端、拓扑和种子。Checkpoint 元数据应绑定来源 Manifest 的摘要；来源记录缺失或任一精确重放必需字段不匹配时，拒绝 `exact_resume`，不得直接沿用旧 `run_id` 宣称同一轨迹。允许显式 `migration_resume` 时创建新 `run_id`，保留父 Checkpoint/旧运行身份与变更清单，并标记 `exact_replay_verified=false`。所有 rank 在进入首个训练窗口前得到相同的校验结论；只允许日志、报告路径等预声明的非数学配置差异。

## 3. P1：训练安全退出

### 3.1 SFT 信号状态机

**实施状态：尚未实现。** Base 已接入协同信号停止，SFT 已有检查点与每 rank RNG 保存，但 `scripts/chat_sft.py` 尚未接入 `StopSignals` 和跨 rank 统一退出决策。以下是新增实现，复用 `nanochat/cooperative_stop.py`：

1. 在 `compute_init` 后安装 SIGINT/SIGTERM handler。handler 只设本地标志及信号名，不做 CUDA、分布式通信或文件写入。
2. 所有 rank 在主循环顶部、完整更新后、验证返回后、每个 ChatCORE 任务返回后、最终测试集评测前后，以及保存后开始下一累计窗口前，按相同顺序调用 `stop_requested_across_ranks`；只在所有 rank 都会到达的边界调用。收到信号时不再开始新更新或剩余评测。若信号到达累计窗口中间，尽可能完成该窗口；如果更新因故失败，不推进 step。验证、单个生成任务或最终测试集评测内部暂不设检查点时，必须把该调用的最长等待纳入退出宽限；若以后在内部增加检查点，所有 rank 必须以相同顺序执行。
3. 独立使用 `signal_stopped` 状态。跳过原定的后续质量评测，包括尚未开始的 ChatCORE 任务和最终测试集评测；不将信号退出等同于日程结束，不发布 `final` 标签。当前成功 step 尚未保存时，将其加入 `checkpoint_due`；已保存时引用现有完整 Checkpoint。
4. 沿用 SFT 当前模型、优化器、packer、每 rank RNG 和运行记录的保存路径。完整保存后再写 `finished(status=signal_stopped, step=...)`。零成功更新时保留来源 Base Checkpoint，并明确报告没有新的 SFT 可恢复点。
5. 若任一 rank 在更新或保存中异常退出，其他 rank 只能有界失败，并从上一完整 Checkpoint 恢复；不能承诺失去 rank 后仍保存最新 step。

### 3.2 分布式与外部调度器

`nanochat/common.py:compute_init` 目前只对 CUDA torchrun 初始化 NCCL，没有显式进程组超时。增加可配置且有默认值的 `init_process_group(timeout=...)`，在启动清单中记录超时。超时发生时让作业失败并保留上一有效 Checkpoint，不让各 rank 独立继续训练。

外部 Supervisor/作业调度器的退出宽限按 `grace > W_stop + T_checkpoint + 安全余量` 设置。`W_stop` 是信号到达后，所有 rank 抵达下一次协同停止检查点的保守等待上界；按实际控制流覆盖正在执行的完整更新、验证、单个或连续的 ChatCORE 生成任务、最终测试集评测，以及必要的跨 rank 协调。若在验证后及各 ChatCORE 任务后增加上述检查点，可按该实现重新确定最长路径；未加检查点的连续阶段必须合并计算，不能只取训练更新耗时。`T_checkpoint` 是从统一停机决策到最新完整 Checkpoint 发布的全程，包括 rank 状态汇总、保存准备、必要同步、文件写入与元数据发布；须在真实数据、目标设备和存储上测量。P99 耗时可用于容量估计，不是最坏耗时保证；要承诺正常信号保存最新完整更新，还需对上述等待和保存给出充足预算或有界超时。提前 SIGKILL、断电、设备或存储故障、以及宽限不足时，可靠边界是上一完整 Checkpoint。周期保存仍保留，以限制强制终止的最大回退量。

### 3.3 验收

- 新增真实 SFT CLI 子进程测试：累计窗口中、验证过程中、ChatCORE 生成评测过程中、最终测试集评测过程中及更新后收到 SIGINT/SIGTERM；用测试故障钩子精确命中模型文件写入、优化器分片写入、元数据发布前与发布后，分别 SIGTERM/SIGKILL。对评测中断用例核对所有 rank 在相同边界停下、跳过剩余评测、保存最新完整更新；每次从已有完整 Checkpoint 开始，核对成功 step、最终状态、标签、最新可恢复点和续训轨迹。强制终止在元数据发布前只能选旧点；协同 SIGTERM 若让保存完成，可以选新点；发布后仅当新点完整且哈希有效才选新点。
- 复用 `tests/test_checkpoint_faults.py` 的 ENOSPC/缺片组件测试；另做真实训练进程的故障注入，不重写存储层。
- `checkpoint_manager.py` 已对文件和目录 `fsync` 并最后 `os.replace` 元数据；进程 SIGKILL 演练只证明进程崩溃后的选择与可见性。断电持久性须在实际目标文件系统单独演练，尤其不能用 WSL 挂载盘上的进程测试代替。
- 两 rank 训练验收优先在目标多 GPU NCCL 上做。若要用廉价 CPU Gloo CLI 测试，先为 `compute_init` 增加受控 CPU Gloo 分支并核对训练入口的所有 CUDA/DDP 假设；现状不能直接把 `torchrun --nproc_per_node=2 --device-type=cpu` 当成有效验收。

故障注入结果记录 `{injection_point, signal, visible_metadata_steps, selected_resume_step, manifest_verified, resumed_update_hash}`。在退出宽限足以覆盖下一协同停止点及完整保存、没有设备或存储故障且外部未提前强杀的前提下，正常信号必须保存最新完整更新；否则允许回退至上一完整 Checkpoint，但不得选择半成品。发布后终止若出现新旧两点并存，按完整性和已发布元数据选择，不按目录时间排序。

## 4. P1–P2：精确续训轨迹

已有 `tests/test_base_signal_resume.py` 和 opt-in `tests/test_sft_trajectory.py`，不从零建设。现有 SFT 两步 CPU 测试用 `save_every=1`，已比较每步模型、优化器、含 RNG/packer 的 rank 状态及部分 update 量，但没有显式比较每步输入 Token、Target、Mask、样本顺序和有效 LR/动量。正式发布门禁应取消该测试的 opt-in 跳过（或在 `runs/acceptance.sh --cpu` 强制执行并把 `skipped` 视为失败），再将两步扩至足以跨越梯度累计、评测、保存和尾窗的日程。测试矩阵分别覆盖 CPU FP32、目标单 GPU 固定后端和多 rank 固定拓扑；GPU/multi-rank 可作为单独的目标硬件发布门禁，不伪装成普通 CPU pytest 已覆盖。

同一总计划比较 `连续 N 步` 与 `K 步→完整保存→新进程续训至 N`，逐步对照三层：

| 层 | 对照值 | 通过条件 |
| --- | --- | --- |
| 输入与计数 | 每 rank 下一批的 Token、Target、Mask、样本顺序、packer 游标、有效目标数、成功更新计数；测试专用逐步摘要 | CPU/GPU 均精确一致 |
| 配置与离散状态 | 生效配置、参数组、LR/权重衰减/Muon 动量日程、Scaler 状态与每 rank RNG 状态 | 按预先定义的序列化与比较规则精确一致；不得用浮点容差放宽身份、调度或 RNG |
| 数值轨迹 | 每步 Loss 原始和、模型权重、优化器浮点张量及参数更新结果；Loss 分母单独精确比较 | CPU 逐位一致；同 GPU/后端按预先声明的分字段绝对/相对容差比较浮点值，并定位首次分叉 |

诊断时长、Profiler 时间戳不属于重放状态。GPU 浮点值仅达到容差一致时，报告为“数值轨迹一致”，不得写成“逐位精确重放”；所有离散状态与输入仍须精确一致。SFT 现有每 rank PyTorch CPU/CUDA、Python、NumPy RNG 保存与恢复应直接复用；旧 Checkpoint 缺必要 RNG 时可继续训练，但报告 `exact_replay_verified=false`，不把“能恢复”写成“可精确重放”。若 Base 的训练路径新增 Python/NumPy 全局随机操作，应复用同一序列化约定，并在真实训练窗口开始前恢复。测试要实际消耗各类随机数，避免仅在不消耗随机数的两步用例中得到虚假的一致性。

## 5. P1–P2：Chat Eval 与指标契约

### 5.1 一次渲染、一次预检、原样执行

改 `scripts/chat_eval.py` 的生成和类别评测三处调用。建立单题结构 `{task_id, index, conversation, prompt_ids, prompt_sha256, prompt_len}`：

1. 从任务对象读取一次完整 conversation，调用 `render_for_completion(..., max_tokens=None)` 一次。这里的 `max_tokens` 是 **Tokenizer 输入截断上限**：默认 2048，传 `None` 则不在渲染时截断；它不是生成预算。生成预算独立使用 `max_new_tokens`，传给 Engine 的生成接口。
2. 对同一份 `prompt_ids` 检查模型上下文；生成题使用 `prompt_len + max_new_tokens`，类别题检查候选打分所需的实际位置。
3. 预检先确定全部选中题的有效性与总数；任一题超限，所有 rank 一致失败并列出题号。实际生成/打分直接复用缓存，不再次调用任务索引或渲染器。
4. 将 Tokenizer SHA、模板版本、完整 prompt 长度与 Token 哈希、上下文策略、生成长度、停止标记、工具/历史模式写入逐题报告。大题集可按 rank 缓存本 rank 的题，跨 rank 汇总失败和计数，避免在每个 rank 重复保留全量内容。

测试覆盖 2048 边界、超过模型上限、动态 `task_object[index]`、多轮/系统消息、同历史的 CLI/固定评测/Chat Eval 前缀逐 Token 对照。CORE 候选续写保留自己的模板 ID，不强制套聊天模板。

### 5.2 指标定义与报告

普通 Token 的字节数应严格定义为运行中 Tokenizer 的 `len(decode_single_token_bytes(token_id))`；特殊 Token 的字节数为零。单个 Byte BPE Token 可能只是 UTF-8 字符的一部分，因此不能先把单个 Token 解码成 Unicode 字符串再计算长度。BPB 的特殊 Token 不进入分子或分母；协议允许的结束 Token 可进入全监督 CE，两个指标不能共用未声明的 mask。

`BPB = Σ有效文本目标 NLL_nats / (ln(2) × Σ这些目标的原始字节长度)`。SFT 全监督 CE 以 `y >= 0` 的目标 Token 数为分母，包含其协议规定的结束标记；答案 CE 以 `answer_mask & (y >= 0)` 的目标数为分母。多 rank 都先求和原始分子和分母，再计算比值。当前 `nanochat/loss_eval.py` 已实现主要计算，不重复改写。

报告补 `metric_id`、`target_policy_version`、原始 `nll_nats`、`valid_bytes` 或 `valid_targets`、有效题/样本数、Tokenizer/模板/题集哈希。零分母为无效或不适用，不写成零分。训练早停主指标必须在观察结果前预先选定；答案 CE 只能作为辅助诊断或预注册门槛，自由生成完整匹配率单列，不能由答案 CE 推断生成一定正确。

黄金 Token 测试逐位置核对 User/Assistant/结束/Padding 的训练 mask、BPB mask、答案 mask、分子和分母；覆盖 ASCII、中文 UTF-8 字节碎片、packed 边界、特殊 Token、不同 batch 与 rank 汇总。零分母、非有限 Loss、模拟多 rank 与答案 mask 已有基础用例，新测试聚焦跨入口一致性和未覆盖边界。

## 6. P2：可归因的未见样本泛化

保留 `data/verifiable_tasks.py` v1 的文件与旧结果，新增 v2 生成器与固定评测导出。v1 的 `template_family = task:split:template_index` 因含 split，其集合不交不能证明语义模板隔离；但当前配置的模板文本与实体范围确有 split 区分，不能据此断言已经发生泄漏。

v2 每题至少记录 `source_family_id`（原始来源/对话题族）、`task_family_id`、稳定的 `template_semantic_id`（指令含义）、`template_structure_id`（句式与占位符顺序）和 `template_surface_id`（去实体后的具体措辞）、`entity_group_id`/`operand_group_id`、`operation_graph_id`、`comparison_group_id`、`generalization_axis`、输入长度及答案 oracle 版本。ID 从规范化生成规格确定，不能把 split 拼进 ID 制造不交。`source_family_id` 的训练/开发/测试精确或近重复交叉须审计；模板 ID 是否允许跨 split 出现由测试轴决定，不能一律要求零交叉。

| 轴 | 测试组和对照组 | 有意共享 / 留出 |
| --- | --- | --- |
| 未见值 | 同一已见模板、相同长度桶下的两组未见数值；结果按配对组比较 | 共享模板与操作，留出输入值 |
| 长度 | 同模板、同字符/数值生成分布，比较训练长度内与超训练长度 | 共享模板与操作；控制字符分布并报告长度 |
| 未见表达 | 对同一组**未进训练集**的输入，分别用已见和留出措辞提问 | 共享评测输入、操作语义和句式，留出 `template_surface_id`；避免训练原题重现 |
| 未见模板 | 对同一组未进训练集的输入，分别用已见和留出句式提问 | 共享评测输入与操作语义，留出 `template_structure_id`；与未见措辞分开报告 |
| 未见姓名 | 同轮数、同模板、同更正/指代关系，替换训练外姓名 | 共享结构，留出实体组 |
| 组合 | 固定基础操作及输入范围，对照已见操作图和留出操作图 | 留出操作顺序/组合图；分别统计每一种图 |

组合任务要选语义明确、能区分操作顺序的非交换操作；“复制→提取”一类可能退化为单步任务，不应自动当作有效组合探针。现有生成器只有 `copy/extract/add_3digit`，若要检验多轮未见姓名、纠错与指代，须新增独立多轮任务和 oracle，不能只把字母替换为姓名。每题答案由独立 oracle 重算，生成器测试验证逆序、边界和异常输入。对每个轴维护允许/禁止重叠矩阵，并检查同一来源的改写和近重复。现有训练读取已有 train 限制，固定题集已有精确训练源交叉检查；结构搜索仍须增加候选阶段的 test 禁用规则。开发集用于修改模型/提示；独立审题的封存测试集只在阶段验收运行。

导出 `fixed_eval` 格式 JSONL 与完整 SHA256，逐题保存 `correct/total`、结束原因、输入/输出长度、题族 ID、轴及组合 ID。空答和长度停止仍在分母。每个切片预先确定所需独立题族数或目标置信区间宽度；仓库现有 15 题开发集不能作为正式泛化结论。

## 7. P3：推理与训练性能测量

### 7.1 推理基准双测量模式

在 `scripts/infer_bench.py` 增加与现有 `natural/fixed` 工作负载模式正交的 `throughput/diagnostic` 测量模式：

- `throughput`：请求前清场并记录起点；不挂 `phase_observer`，不在首 Token 或每个后续 step 插入**额外诊断同步**；请求结束后同步一次，记录完整墙钟和按 `active_mask` 计算的实际 Token 数。Engine 本身必要的同步仍计入真实请求耗时。
- `diagnostic`：允许阶段观察器、逐步同步、纯 Prefill CUDA event，报告 TTFT、TPOT、首采样和 KV 复制。诊断同步的时长不得标为端到端正式吞吐。

保留 `valid_output_tokens`、`visible_output_tokens`、`sampled_tokens`、`forced_tokens` 及合成固定步标记；明确哪些吞吐包含结束 Token 或工具注入。每条原始请求绑定模型/Checkpoint、完整 prompt Token 哈希、长度、batch、生成预算、种子、温度、工具状态、dtype、后端、硬件与测量模式。现有 JSON 已有逐请求原始结果，吞吐计算并非把最后一次请求 Token 数当作所有请求的分子；需补缺项并让展示摘要的耗时、Token 与吞吐来自同一统计口径。

当前 Engine 的 batch sweep 是**同一提示的多个候选**并共享 Prefill，不代表不同用户提示的服务吞吐。报告标明 `workload=single_prompt_multi_sample`；若需要服务批处理结论，另做不同提示、多长度、实际 EOS/压缩的独立基准，不混到现有曲线。

验收使用模拟 CUDA 同步计数：正式吞吐路径没有阶段/逐步诊断同步；混合早停、首 Token 停止、工具注入的有效 Token 数可由原始步记录复算。目标设备上以冻结提示集合重复运行，比较吞吐分布、P95 延迟和峰值显存。

### 7.2 训练 Profiler

保留现有 `TrainingPhaseProfiler` 同步阶段 wall time，并明确它包含等待设备完成，会改变原本的 CPU/GPU 重叠。Base 的 loader 已有读取、分词、装箱、CPU 构造、同步 H2D 子项并写入更新事件；SFT 的 `data_pack_h2d` 仍需拆成来源读取、渲染/Tokenize、Packing、CPU Tensor 与 H2D。

诊断需要纯 GPU 传输/前向/反向/优化器时间时另用 CUDA event 或 trace，不把 CPU 提交时间叫作 GPU 执行时间。SFT 非阻塞拷贝的外层同步阶段 wall 已包含完成等待，不能说它只测提交。按 rank 输出 P50/P95/最大值和最慢 rank 包络；CPU 与 GPU 可重叠时不可简单相加。最终有效监督 Token/s 与峰值显存在关闭 Profiler 的同配置运行中测量。

## 8. P4：联合结构与 FFN 固定预算搜索

复用 `scripts/optimization_experiments.py` 的候选构造、真实形状、隔离进程预检和推荐 Base CLI 参数。新增一个小型搜索执行器（如 `nanochat/architecture_search.py` 的纯规划/校验/排名，以及 `scripts/architecture_search.py` 的 `plan/run/report` CLI）；按职责拆分即可，首版不强制四文件 package。

每个候选 × 种子独立生成不可变 `candidate_id`、配置哈希、run ID、model tag、日志、Checkpoint 与结果。状态机为 `planned → preflight_passed → running → checkpoint_verified → evaluated → eligible`，失败、预算中止或不完整状态不得进入排名。恢复搜索时按身份核验已完成试验并跳过，不重复覆盖。

主协议固定 Base 训练估计 FLOPs `F`、全局每更新输入 Token `B`、数据与 Tokenizer 版本、序列长度、dtype、后端、优化规则和评测协议。候选 `i` 的步数为 `N_i = round(F / (C_i × B))`，其中 `C_i` 是该模型每输入 Token 的估计 FLOPs；记录 `N_i × C_i × B` 与目标的偏差，并预先给出可接受容差。microbatch 可由预检决定，梯度累计必须恢复同一 `B`。训练计算预算与预检、评测、保存产生的 GPU 小时分别记录；固定估计 FLOPs 不声称固定真实 GPU 时长。

结果至少包含：计划/实际估计 FLOPs、成功更新、名义输入 Token、有效监督目标、文档边界 Mask/拒绝数、训练/评测 GPU 秒、Val BPB 原始分子分母、CORE、吞吐、峰值显存、Checkpoint 完整性、所有身份指纹及失败原因。Base 数据流无 Padding 时标 `0` 或不适用；只有将 SFT 纳入联合搜索，才增加独立的 SFT Padding、丢弃及有效 Target 预算，不把两阶段混算。

公平性审计必须记录 `scripts/base_train.py` 中候选相关的 `weight_decay_scaled`、各参数组 LR、Muon 固定前 400 步动量及 warmup/warmdown 占比。每次成功 update 的结构化事件新增各参数组**实际生效**的 LR、weight decay、Muon momentum、成功更新序号；Checkpoint 内保存完整调度状态。当前只在 Checkpoint 记录部分缩放值、每百步记录部分训练曲线，不足以还原全部逐步日程。第一版排名的是“结构 + 预先冻结的训练配方规则”在固定估计计算预算下的表现；若要解释为纯结构因果效应，另做有效权重衰减及相对进度动量日程的受控消融。过短导致大部分训练处于 400 步动量预热的候选应事先排除或单列。

排名规则在运行前冻结：达到本协议计划的成功更新和预算容差、完整验证、有效 Checkpoint、未变输入身份、有限指标且无 OOM/NaN/数据异常，才是 `eligible`；中途停止的低 Loss 不入榜。主指标为同一开发集的 Val BPB，CORE 退化与显存为门槛，耗时/吞吐另列。单种子先筛选，基线与前两名至少做三个配对种子，报告各次原始指标、配对差值及不确定区间；差距未超出预注册判据时报告并列，不强行宣布赢家。候选阶段禁止执行 SFT 的 `--sft-test-tokens` 或其他 test 评测；封存测试集只对预先选定的模型做最终验收，记录解封次数、题集哈希与选择规则，不用其反复挑结构。

FFN 搜索沿用同一执行器，冻结 depth/width/head dimension，只改变最终整数 `ffn_hidden_dim`。在 Base CLI 加与 `--ffn-expansion` 互斥的精确 `--ffn-hidden-dim`，检查正整数、对齐与恢复冲突，对齐后去重；`GPTConfig` 已支持保存精确整数形状。候选预检不是质量排名，仍须走完整固定预算训练和同协议验证。

搜索执行器测试用假进程/小模型覆盖：无效候选过滤、预算偏差、配置/数据指纹不一致、重复启动、暂停恢复、坏 Checkpoint、非有限指标、缺题、单种子/多种子排名。真实 WSL GPU 先以两候选小预算跑完整闭环，再按预注册预算运行正式搜索。

### 8.1 三种预算协议的边界

| 协议 | 固定量与步数 | 回答的问题 | 排名与完成资格 |
| --- | --- | --- | --- |
| 固定输入 Token | 固定全局输入 Token `T` 与每步 `B`，所有候选 `N≈T/B`；估计 FLOPs 和耗时各异 | 读同样多数据后谁更好 | 只在此协议内按预注册验证指标排名；达到 `T` 及完整验证 |
| 固定估计 FLOPs（首版） | 固定 `F` 与 `B`，各候选 `N_i≈F/(C_iB)` | 同理论计算量下谁更好 | 只在此协议内排名；达到各自计划步数及 FLOPs 容差 |
| 固定占用时间（后续独立实现） | 同设备拓扑、专用 GPU、固定端到端 `GPU-seconds`；预先规定编译、加载、验证、保存的计费范围和停止预留 | 同实际资源时间内谁更好 | 需单独设计时间截止、完整 step、最终 Checkpoint 与 LR 日程资格；现有 `budget_stopped` 不可直接当作合格完成 |

`BudgetGuard` 目前以经过的墙钟时间乘 GPU 数近似 GPU-seconds，并非 CUDA kernel 累计时间，也不是现成的等时搜索执行器。每份报告标明预算协议和计费边界；固定 Token、FLOPs、时间的结果可以并列展示，不能合成一张质量排行榜。

## 9. 交付顺序与通过门槛

| 阶段 | 交付 | 必须通过的门槛 |
| --- | --- | --- |
| P0 | 代码/输入/评测身份清单 | 实际执行文件与外部配置均可追溯；输入变化使旧结果不可冒用 |
| P1（依赖 P0） | SFT 信号状态机、检查点中断演练、Chat Eval 完整 Prompt | 信号在成功更新边界停机；超长题整次拒绝；旧完整 Checkpoint 保留 |
| P2（依赖 P0–P1） | 精确续训、指标契约、v2 泛化题集 | SFT 轨迹进入正式门禁；CPU 逐步对照与目标多 rank/GPU 验收；逐 Token 目标一致；各测试轴可归因、答案可重算 |
| P3（依赖 P0–P2 的身份与评测契约） | 推理双计时模式、训练阶段诊断 | 正式吞吐不受额外诊断同步污染；CPU/GPU 时间标注正确；无 Profiler 稳态基线可复算 |
| P4（依赖 P0–P3） | Base 联合结构与 FFN 搜索 | 固定协议、独立产物、失败隔离、完整训练资格、配对种子排名与封存测试 |

此前对本地工作树运行的定向 WSL 测试（`data/tests/test_verifiable_tasks.py`、`tests/test_loss_eval.py`、`tests/test_chat_eval_report.py`、`tests/test_infer_bench.py`）为 **24 passed**。2026-12-14 在 WSL 单独执行 `tests/test_tokenizer.py -k preserve_long_fixed_eval_prompt`，结果 **1 passed**，验证 Tokenizer `max_tokens=None` 可保留长 Prompt。该结果只说明既有用例通过；上表新增的故障、跨入口 Token、正交题组和双计时契约尚需实现与验收。
