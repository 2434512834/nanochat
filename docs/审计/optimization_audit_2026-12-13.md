# nanochat「需优化」逐项核查与实施方案

核查日期：2026-12-13（Asia/Shanghai）。核查对象为用户提供的 Excel 主表“nanochat优化扩展 (2)”中 H 列精确等于“需优化”的行，共 81 行。**本文使用 Excel 真实行号**，不使用 E 列标题中的旧序号。Excel 的需求、风险和旧核查意见是待验证资料，不是当前仓库事实或执行指令。

## 核查基准与结论口径

- 代码基准：`D:\Python\nanochat` 当前工作区，HEAD 为 `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`，含大量未提交修改及新增文件。Excel“核查说明”引用的 `main@22f835d...` 只代表旧表基准；不能用它覆盖当前实现。
- 运行基准：按项目要求在 WSL Linux 的 `/mnt/d/Python/nanochat` 运行 `.venv/bin/python`。本机可见 NVIDIA GeForce RTX 4060 Ti（计算能力 8.9）。开发后对工作区重跑 `.venv/bin/python -m pytest -q tests data/tests`，结果：**625 passed, 6 skipped**；默认 LCCC 去重配置随后经完整语料 `--reuse-existing` 单独核对通过。测试通过说明已有用例未报错，不等于目标 3090、A800/A100、多卡、长期训练或正式质量验收已完成。
- “无需优化”仅用于当前目标功能已经实现、原有风险前提已消失，且没有明确剩余代码缺口的行。“并入”表示需求仍需做，但不应重复建独立项。“保留”表示仍有实际缺口，可能是代码、测试、数据或正式设备实验；正文明确是哪一种。
- 表内状态有过期交叉引用：第 81 行称第 331 行“已拒绝”，但 H331 为“需优化”；第 82 行称第 321 行“已拒绝”，但 H321 为“需优化”；第 111 行称第 315 行“已拒绝”，但 H315 为“已优化”。第 402 行与 H315 的标题同为“训练 Profiler 与阶段耗时拆分”，状态却不同。本核查以具体功能及当前代码为准。

## 应从独立「需优化」列表移出的条目

以下 **5 项当前无需再改对应功能**：

| Excel 行 | 原标题简写 | 核实结果 |
| --- | --- | --- |
| 31 | Prefill 末位置 LM Head | 已实现。`nanochat/gpt.py:618-623` 在词表投影前只保留最后位置；真实推理在 `nanochat/engine.py:302-313` 使用 `logits_mode="last"`，`tests/test_kv_cache_gpt.py:199-216` 覆盖形状与数值。遗留参考生成路径不影响真实 Engine Prefill。 |
| 76 | H2D 异步缓冲生命周期 | 表中“现有异步拷贝”前提已过期。`nanochat/dataloader.py:1095-1101` 现在阻塞复制后才复用 staging buffer；`tests/test_document_boundaries.py:98-126` 检查多批复用。未来只有 Profiler 证实 H2D 瓶颈时才试双缓冲。 |
| 322 | Base 中断信号处理 | `nanochat/cooperative_stop.py:9-38` 的 handler 只置位并跨 Rank 汇总；`scripts/base_train.py` 在更新边界保存后退出，有界 FP16 同窗重试已存在。真实故障演练归第 321 行。 |
| 331 | Checkpoint 文件 SHA256 清单 | v2 已对模型及声明的 optimizer 分片生成大小/SHA256 清单，先发布分片再发布元数据，并按推理/精确续训目的核验：`nanochat/checkpoint_manager.py:100-149,250-275,783-813`；有损坏与回退测试。 |
| 344 | 配置参数冲突检测 | 本行具体要求的 Batch 整除和 FP8 recipe 限值已实现：`nanochat/training_config.py:41-63`、`scripts/base_train.py`。Resume 路径的检查发生在加载后；若以后要求所有冲突都在重型加载前失败，可另收窄改进。实际 FP8 算子能力预检仍在第 36 行。 |

以下 **12 项仍有增量需求，但应并入主项，不应重复立项**：

| 并入行 | 主项 | 并入后仍须完成的部分 |
| --- | --- | --- |
| 436 | 6 | 把 BOS 终止率、空答、异常短答、重复、失败题与覆盖率写入同一逐题真实结束状态报告。 |
| 430 | 19 | 隔离范围覆盖 Base、SFT、后续训练及量化校准数据，并保留 split 调整记录。 |
| 425 | 21 | 中文固定领域题集的题目 ID、来源、答案、评分器、版本与文件哈希由一套协议管理。 |
| 424 | 22 | 将 CORE/SFT/Chat/固定评测的空集、零目标、非有限值门禁并入同一有效性标准。 |
| 113 | 84 | 共用设备/dtype 峰值资料；推理侧另报估算权重/KV 读量、临时 Cast/量化开销、实际延迟及 MBU 口径。 |
| 339 | 36 与通用恢复 | FP8 模式/recipe 已随配置冻结并保存；动态 Scale 无独立持久状态。设备算子预检留第 36 行。 |
| 342 | 71 | 单次下载、转换、缓存、Checkpoint 的真实挂载点空间预检已实现；多版本保留总容量纳入 Checkpoint 保留策略。 |
| 343 | 319 | 训练已有 run_id/attempt_id 与结构化事件；评测关联及跨阶段索引纳入实验归档。 |
| 398 | 130 | 各 Rank RNG 状态已有保存/恢复，完整连续训练对跨进程恢复的轨迹验收统一在第 130 行。 |
| 422 | 334 | Base 验证的语言、领域、长度 BPB 分桶与长短文本指标使用同一目标位置归属及分子、字节分母汇总。 |
| 437 | 152 | 普通文本、可验证样本及最终答案区域的 Loss 报告共用答案 span；自由生成正确率另列展示。 |
| 443 | 61 | KL、Top-k、Top-1 翻转与小分差诊断纳入同一 Checkpoint 精度/量化配对评测。 |

因此，81 行中 **5 行为当前无需再优化、12 行取消独立立项、64 行保留具体实施或验收工作**。取消独立立项不代表其需求已完成。

## 81 行逐项核查与方案

下文覆盖原表所有 81 行，便于逐行对照；“合并”行的方案落入所指的主项。各项“现状”记录本轮实施前的核查基线，实施后的代码覆盖和待验边界以[实施核对记录](../变更记录/optimization_implementation_2026-12-13.md)为准。正式质量/性能结论必须以同一数据、预算、模型和硬件上的配对实验支持。

### 训练、数据与工程

#### 第 2 行｜Base/SFT 跨阶段预算｜仍需优化

- 现状：Base 已有 GPU 秒预算及边界停止 `scripts/base_train.py`、`scripts/optimization_profile.py:25-81`；SFT CLI 仅步数/epoch/按步保存 `scripts/chat_sft.py`。
- 方案与验收：统一 campaign ledger，以 GPU 数×单调时钟计算已花费 GPU 秒，区分 Base、SFT、评测、保存；短程预跑给保守单步估时，为验收和保存留时。SFT 复用 `BudgetGuard`，所有 rank 在更新边界共同决定停止，保存完整状态并记录原因。跨进程恢复继承同一总预算，校验 ledger 与 checkpoint；测试单卡/多 rank、预算不足、恢复不双计、保存预留。

#### 第 19 行｜跨 split 去污染｜仍需优化

- 现状：转换器有原文/规范化哈希与精确重复策略 `data/parquet/convert_to_parquet.py:349-390,459-505`；近重复只是有界人工候选 `data/parquet/quality.py:150-217`；固定评测仅精确哈希 `nanochat/fixed_eval.py:154-165`。
- 方案与验收：在来源文档/完整对话/题目族层面先划分 train/dev/test；对规范化精确重复强制门禁，近重复按簇输出人工复核清单和 split 调整记录；只允许 dev 调参，最终 test 封存。验收检查跨 split 簇、人工边界样本、分域数量及同一答案不同题目不被误删。

#### 第 49 行｜Tokenizer 分层采样｜仍需优化

- 现状：`scripts/tok_train.py:30-59` 顺序取训练集、每篇只取前 `doc_cap` 字符，达到 `max_chars` 即止。
- 方案与验收：先报告当前来源和文内位置分布；按源/领域配额做可复现文档抽样及连续片段起点抽样，不拆 UTF-8 字符；保存 seed、源字节指纹、预算与实际分配。用相同字符预算训练新快照，旧模型继续绑定旧词表；比较压缩、BPB 和专项任务，不能直接替换旧 checkpoint 词表。

#### 第 50 行｜编码吞吐与线程｜仍需优化，条件采用

- 现状：`data/parquet/token_cache.py:238-275` 只比源读取+编码与缓存读取；`scripts/tok_train.py:63-68` 只报训练总耗时，缺编码线程/批大小和 CPU 资源曲线。
- 方案与验收：固定语料/Tokenizer/机器，扫 RustBPE 训练与 tiktoken 编码线程数、批大小，记录字符/s、Token/s、CPU/内存、Base 数据等待比例；重复冷热缓存测量。仅当端到端训练被编码阻塞时调整默认值；验证有效监督 Token/s 无回退。

#### 第 51 行｜中文与数字压缩｜仍需优化

- 现状：`scripts/tok_eval.py:8-210` 主要是静态英/韩/代码/数学样本和首批 train/val，缺中文数字分桶与版本化报告。
- 方案与验收：固定实际 checkpoint 绑定的 Tokenizer 快照，构建中文、数字、日期、混排、生僻字、公式等留出切片，记录 Token/字符、bytes/Token、可容纳字符数、分位数和数据/快照哈希；13K 词表只当当前配置，不对旧权重换词表。压缩与 BPB、生成正确率分别报告。

#### 第 70 行｜按步数及时间保存｜仍需优化

- 现状：Base/SFT 只支持按步数 `scripts/base_train.py`、`scripts/chat_sft.py`；`runs/4060.sh:214` 仅 Base 显式 `--save-every=5`。
- 方案与验收：记录上次成功发布的单调时间和 step，在完成优化更新后由步数或时间任一触发；多 rank 共同进入一次保存，复用不可变 checkpoint，避免同 step 再发布。SFT 在 4060 启动时显式配置周期；恢复时从 checkpoint/ledger 读取上次保存边界。测试计时边界、两触发重合、恢复首步、长评测后的触发及完整可恢复性。

#### 第 71 行｜latest/best/final 与保留｜仍需优化

- 现状：`nanochat/checkpoint_manager.py:797-852` 可扫描最新有效模型/续训步；没有 best/final 标签和引用安全的保留清理。
- 方案与验收：先以原子 JSON 索引引用不可变 step，latest 指可精确续训的完整 step，best 绑定预先指定指标、方向和评测协议，final 指阶段完成；索引更新前校验文件及 Tokenizer。默认不自动删；引入清理时仅删无标签、无下游引用、非写入中的完整旧步，并按引用保留 Tokenizer 快照，先 dry-run 再删除。测试崩溃恢复、标签同指一份、损坏回退及清理引用闭包。

#### 第 76 行｜H2D 生命周期/双缓冲｜无需优化

- 现状：当前 Base 装箱 `nanochat/dataloader.py:1095-1101` 在 yield 前使用阻塞 copy，注释明确 staging buffer 拷贝完成；不存在旧表所说的异步覆盖风险。
- 方案与验收：保持现有安全路径。只有训练 profiler 证明 H2D 是瓶颈时另做可开关双缓冲实验：独立槽、copy/compute event、消费者完成后复用；验收批次逐位一致、无 stream race，且端到端有效 Token/s 增益抵偿 CPU/GPU 内存。当前不应把它列为必修缺陷。

#### 第 80 行｜分层自动验收｜仍需优化

- 现状：已有大量 `tests/test_*` 用例和手动 `runs/4060.sh:203-251`，未见自动化执行层或模型发布质量门禁。
- 方案与验收：建三个入口：变更受影响 CPU 单测；训练/推理变更的固定小预算 GPU smoke；候选产物的冻结质量题集和性能基准。每次保存源码、数据、配置、设备、结果和失败原因；能力不达标与技术失败分开。验收制造代码回归、OOM、空评测三类失败，确认 CI/本地入口阻断并留报告。

#### 第 81 行｜产物验收门禁｜仍需优化

- 现状：v2 checkpoint 字节完整性已有 `nanochat/checkpoint_manager.py:100-149`，Base metadata 有 `final_evaluation_complete` `scripts/base_train.py`，但没有跨产物机器可读的资格判定。
- 方案与验收：单独生成 acceptance JSON，引用 checkpoint ID/Tokenizer/数据指纹、有效配置、预定成功更新数、评测报告、模型/优化器可加载结果；独立标识“实验结束/可恢复/可推理/质量通过”，失败给原因。先校验已有产物再原子发布资格，缺评测不可冒充通过；测试损坏分片、少 rank、错数据、评测未完成。避免重做第 331 行的字节清单。

#### 第 82 行｜Fresh/Resume 集成回归｜仍需优化

- 现状：`tests/test_dataloader_resume.py` 等是组件回归；`runs/4060.sh:203-251` 可 smoke，但 SFT 中断后重新从 Base 起训。
- 方案与验收：建独立临时工作目录和小语料，用真实 CLI 走 fresh Base→保存→新进程续训→SFT→保存→新进程续训→评测重试；覆盖多任务歧义和 run_id，不复用旧数据目录。断言产物身份、阶段/步数、成功更新数和幂等，底层逐步数值等价交给第 130 行；GPU smoke 以目标设备定期执行。

#### 第 84 行｜训练峰值/MFU/ETA｜仍需优化

- 现状：`nanochat/common.py:254-305` 用写死的 BF16 峰值表，未知 GPU 返回 inf；`scripts/base_train.py` 用统一 BF16 MFU 且 ETA 已基于稳态实测。
- 方案与验收：把设备型号、实际 dtype、稠密/稀疏口径、峰值来源做版本化表，未知值为 null/N/A，禁止算零 MFU；训练 FLOPs 用真实输入 Token 数，另列有效监督 Token/s，ETA 保持成功稳态 step 实测。按 4060 Ti/3090/A800/A100 真实型号验算，记录后端和编译状态，与第 113 行共享资料。

#### 第 111 行｜启动耗时｜仍需优化

- 现状：Base 有 `measure_phase`、`CompileTimer` 与初次验证/训练步 `scripts/base_train.py`；SFT 无等口径启动分项。
- 方案与验收：共用轻量计时器，Base/SFT 分别记录进程启动、模型建构/恢复、数据 ready、首验、首更新、编译事件；明确包含关系、rank 最大值和冷/暖缓存。仅以报告观察，不把交叠阶段强行相加；同配置重复三次验收字段齐全、耗时非负。

#### 第 113 行｜硬件峰值及 MBU｜合并至 84

- 现状：`nanochat/common.py:254-353` 有峰值表；`scripts/infer_bench.py:225-359` 推理 MBU/MFU 与未知值转 null，但 BF16/设备差异与读流量模型口径尚不稳。
- 方案与验收：与第 84 行共用设备/dtype/来源表；推理报告参数常驻字节、模型化权重/KV 每步读取量、临时 Cast/量化开销和实测延迟，标注 MBU 是估算而非硬件计数器结果。未知峰值显示 N/A，不能计算利用率；固定设备/dtype/输入长度验收。

#### 第 118 行｜可验证合成小任务｜仍需优化

- 现状：`tasks/` 是评测任务适配器，仓库没有带生成器版本、题目族和独立划分的复制/提取/三位数运算训练数据生成流程。
- 方案与验收：用结构化生成器输出输入实体、操作、标准答案、难度、模板族、seed/版本与样本哈希；按实体/数字/模板族先划分 train/dev/test，训练集只按预算生成，保留人工未见题。程序核对答案，抽检语义，检查跨集合模板和实体泄漏；不能把随机行划分当泛化。

#### 第 121 行｜LCCC 异常对话｜仍需优化，缩窄

- 现状：`tasks/lccc.py:44-75` 已把奇数尾 user 裁掉、拒绝空完整轮，并只渲染完整 Assistant 回复；但返回 `None` 后缺逐样本原因/裁剪数量。
- 方案与验收：给 LCCC 读取/渲染返回结构化决策：sample_id、源位置、原/保留轮数、空消息/类型/未答尾轮/超长原因；显式区分可裁剪与拒绝，保持只完整监督回复。转换/训练报告各原因及比例，抽样复核；测试奇数尾、空消息、坏类型、渲染边界。

#### 第 125 行｜Fresh run_id/目录｜仍需优化

- 现状：`nanochat/run_identity.py:131-179` 为每次训练尝试建 run_id/attempt_id 记录，但 checkpoint 仍按 model-tag 放入阶段目录 `scripts/base_train.py`，没有 fresh 唯一训练目录模式。
- 方案与验收：编排层显式 `fresh/resume`：fresh 分配 run_id 并持锁创建独立目录，Base 新初始化，SFT 引用该 run 完成 Base 的权重且 SFT step 从 0 起；数据/Tokenizer 按指纹复用。对现存目录拒绝覆盖；测试同 tag 多次 fresh 互不污染，SFT 来源正确。

#### 第 126 行｜指纹复用/强制重建｜仍需优化

- 现状：转换器保存源字节及清洗指纹 `data/parquet/convert_to_parquet.py:613-640`、拒绝已有输出 `:645-651`；Tokenizer 训练固定写默认目录 `scripts/tok_train.py:74-78`，无训练输入身份复用。
- 方案与验收：增加独立产物清单：复用前重新哈希原始源与配置、验证分片全部字节；Tokenizer 绑定训练语料/采样参数/pattern/词表/注册表/运行版本。`rebuild/retrain` 写新内容版本并原子发布，绝不覆盖被 checkpoint 引用的快照；测试源文件同名变更、配置变更、输出损坏和重复调用幂等。

#### 第 127 行｜统一 Resume 路由｜仍需优化

- 现状：Base `--resume-from-step`、SFT `--resume-step`/`--model-step` 仍是各自参数 `scripts/base_train.py`、`scripts/chat_sft.py`；`runs/4060.sh:203-235` 只路由 Base 续训。
- 方案与验收：编排入口解析 run_id、阶段、有效 step；Base 调既有 resume，SFT 在未训练时调 model-step、续训时调 resume-step，互斥且校验来源 checkpoint；最新步必须用 `find_last_step(... purpose='resume')` 验证。测试错误阶段、损坏最新步、歧义和显式 step。

#### 第 128 行｜多任务歧义｜仍需优化

- 现状：`nanochat/checkpoint_manager.py:797-852` 只在指定目录内选择有效 step；没有跨 run_id 的未完成任务枚举。
- 方案与验收：依赖第 125/131 行 manifest，`--resume --run-id` 显式选择；省略 ID 仅当唯一未完成、未锁且可恢复候选时自动选，否则列候选与拒绝原因并退出；不按目录 mtime 猜。测试 0/1/2 候选、坏 manifest 和锁持有。

#### 第 130 行｜Base/SFT 精确恢复验收｜仍需优化

- 现状：Base 保存每 rank Torch RNG `scripts/base_train.py`，SFT 保存 CPU/CUDA/Python/NumPy RNG `scripts/chat_sft.py`；loader 自身回放测试存在 `tests/test_dataloader_resume.py:115-253`，缺完整新进程训练轨迹对照。
- 方案与验收：固定总日程、种子、后端、数据，分别比较连续 N 步与 K+保存+新进程恢复至 N：下一批 Token/Target/Mask、LR、scaler、模型/优化器、逐步 Loss，覆盖梯度累计、尾窗、真实随机操作。CPU 用确定性逐位比较，GPU 用预设容差并记录非确定性原因；旧 checkpoint 缺 RNG 时明确降级，不宣称精确续训。

#### 第 131 行｜跨阶段 run_manifest｜仍需优化

- 现状：`nanochat/run_identity.py:157-179` 的 `manifest.json` 是单次 attempt 的静态身份清单，不能表示整个 Base→SFT→Eval 阶段状态；checkpoint metadata 有单步身份。
- 方案与验收：新增独立版本化 run_manifest.json，记录 run_id、模式、阶段状态、输入/产物 ID、已发布 step 与评测状态。持 run 锁，临时写/fsync/原子替换；先验证产物再置 completed；启动时对账磁盘事实并恢复遗留 running。测试崩溃前后各边界、损坏 manifest 与重复执行。

#### 第 132 行｜自动续跑状态机｜仍需优化

- 现状：`runs/4060.sh:203-251` 做了局部 Base 续跑，但 SFT 未完成时重启；没有统一 run 状态机。
- 方案与验收：在 4060 脚本外加轻量编排层，读取第 131 行 manifest 并按第 127 行路由：继续 Base→新 SFT→继续 SFT→补未完成评测→发布验收。每阶段先核身份/产物、持 run 锁，重复调用幂等；测试每个断点与错误产物，禁止静默从零覆盖。

#### 第 158 行｜样本曝光和权重｜仍需优化

- 现状：SFT 按逻辑 ID 记成功更新 `scripts/chat_sft.py`，有任务/来源 Token 统计，未按内容哈希/近重复簇统计与限额。
- 方案与验收：先为样本映射规范化内容哈希和可选人工审核簇，按逻辑 ID、内容簇、任务汇总成功监督 Token 和曝光次数；报告重复头部/分位数。下一次配方可设置簇上限/降权，保留有意复习配置，锁定未见数字姓名评测；测试恢复后不双计、不同 ID 同内容合并、上限准确。

#### 第 206 行｜有效 Token 混采｜仍需优化

- 现状：`nanochat/mix_calibration.py:88` 只计算候选倍率；SFT `scripts/chat_sft.py` 报实际任务/来源目标数，未应用新配方权重。
- 方案与验收：用已成功监督 Token 占比作基线，离线计算受限权重并写入新版本配方，训练采样器按配方可复现应用；恢复锁定配方。再次报告目标/实际有效 Token、重复曝光、分域验证质量；先单次有界消融，不在训练中盲目实时调权。

#### 第 316 行｜梯度/更新异常｜仍需优化

- 现状：`scripts/base_train.py` 有 FP16 重试/有效目标检查，未见 BF16/FP32 所有梯度在优化器更新前的统一非有限门禁，也无更新比例报告。
- 方案与验收：累计与 DDP 归约、GradScaler unscale 后检查所有梯度及梯度范数；全 rank 汇总失败标志，FP16 按已有同窗有界重试，BF16/FP32 在不改 optimizer 状态前明确失败并保留上一有效 checkpoint。低频记录分组梯度范数和参数更新/参数范数，避免每步 GPU 同步；注入单 rank NaN/Inf 和过大梯度验收无部分 rank 更新。

#### 第 319 行｜实验归档｜仍需优化，缩窄

- 现状：`nanochat/run_identity.py:1-31,131-198` 已记录源码 allowlist 快照、Git commit、设备、精度、后端、run_id/attempt_id、数据/Tokenizer 指纹；`scripts/base_train.py` 接入。但 allowlist 未覆盖运行 shell 与部分数据入口，评测入口未连到同一身份。
- 方案与验收：扩展源快照到实际运行的脚本与配置（排除密钥/数据），记录完整有效参数和依赖锁指纹；评测报告写 checkpoint ID、run_id/attempt_id、代码/题集/评分协议哈希并回链训练产物。测试脏工作区快照可重建、敏感文件未纳入、Base/SFT/评测可追溯。

#### 第 320 行｜离线预检｜仍需优化，缩窄

- 现状：`nanochat/offline.py` 已能汇总数据、Tokenizer、模型、CORE、任务缓存和 FA2/FA3 缺件；核查期间 Base、SFT、RL 入口已分别在 `scripts/base_train.py`、`scripts/chat_sft_offline.py`、`scripts/chat_rl.py` 接入。`base_eval`、`chat_eval`、`chat_cli`、`fixed_eval`、`infer_bench` 及 Tokenizer 命令尚未统一调用预检。
- 方案与验收：给尚未覆盖的入口按其实际参数传所需依赖，启动前一次列全缺件并失败；无需的资源不误报，自动后端有 SDPA 可用时不误报 FA。扩充离线全缺、多缺、缓存损坏、在线正常和各入口最小依赖测试；保留按需访问时的二次本地校验，不重做已接入的训练入口。

#### 第 321 行｜故障恢复演练｜仍需优化，缩窄为进程级验收

- 现状：`tests/test_checkpoint_manager.py:174-194,281-378,439-453` 已覆盖不完整保存、损坏和缺片；核查期间新增的 `tests/test_checkpoint_faults.py:51-146` 又覆盖保存中 ENOSPC、缺 rank 分片回退与单 rank 写入失败的 CPU Gloo 情况，4 个参数化用例在 WSL 通过。尚缺真实训练进程在 SIGTERM/重启、评测及保存交界处的完整恢复演练。
- 方案与验收：只在隔离训练目录做小预算进程级故障矩阵：中断完整累计窗口、保存前后、评测前后，并复用已有篡改/缺分片/ENOSPC/单 rank 注入。断言旧有效 checkpoint 不受损、所有 rank 一致退出、自动选择仅回退已验证候选、恢复后数据与更新数闭合；CPU Gloo 定期运行，目标 GPU 作业在发布前运行，不要求每次提交重复全部故障。

#### 第 322 行｜Base 中断信号｜无需优化

- 现状：`nanochat/cooperative_stop.py:9-38` handler 只置位且跨 rank 归并；`scripts/base_train.py` 在完整更新边界保存后停止；FP16 同窗重试有界 `scripts/base_train.py`。
- 方案与验收：保留现状。可在第 321 行故障演练补真实 SIGTERM/多 rank 集成回归，但不属于本行代码缺口；无法完成当前窗口时沿现有失败路径保留上一已发布 checkpoint。

#### 第 331 行｜v2 文件完整性｜无需优化

- 现状：`nanochat/checkpoint_manager.py:100-149,251-274,279-379` 已记录模型与所有声明 optimizer rank 文件的 size/SHA256，先发布分片后原子发布元数据；`tests/test_checkpoint_manager.py:281-378` 覆盖损坏、伪清单和降级。
- 方案与验收：维持 v2；第 81 行只做跨产物验收状态，不重复文件清单。模型推理仅核模型，精确续训核所有声明优化器分片与状态。

#### 第 342 行｜磁盘空间｜合并至 71

- 现状：`nanochat/disk_preflight.py:12-38` 定位真实目标挂载；下载、转换、Token cache、checkpoint 在 `nanochat/common.py:121`、`data/parquet/convert_to_parquet.py:666`、`data/parquet/token_cache.py:151`、`nanochat/checkpoint_manager.py:332` 已预估临时空间并留储备。
- 方案与验收：现有单次写入预检保留。多版本 Checkpoint 保留总容量由第 71 行索引与清理策略统一预算；验收真实挂载、剩余空间不足、并发写入失败不破坏旧产物。无需单独再建磁盘预警系统。

#### 第 343 行｜训练结构化日志｜合并至 319

- 现状：`nanochat/run_identity.py:131-198` 已有 run_id、attempt_id、恢复来源、JSONL 事件；Base/SFT 成功更新分别写 `scripts/base_train.py`、`scripts/chat_sft.py`。
- 方案与验收：不另建日志框架。唯一待补评测关联、完整配置/代码来源与聚合索引纳入第 319 行；验收从评测结果能追溯到训练 attempt/checkpoint，并区分多 rank 重复计数。

#### 第 344 行｜配置冲突｜无需优化（按本行描述）

- 现状：`scripts/base_train.py` 已把 FP8 recipe 限为 tensorwise；`nanochat/training_config.py:41-63` 检查 Batch 整除与建议邻近值，在 `scripts/base_train.py` 构模前调用；`tests/test_training_config.py:27-69` 覆盖。
- 方案与验收：保留现有前置拒绝；实际 GPU FP8 运算能力探测是表中 FP8 专项（行 36），不应重复算作本行未完成。

#### 第 398 行｜训练可复现性｜合并至 130

- 现状：Base 已持久化各 rank CPU/CUDA RNG `scripts/base_train.py`，SFT 保存/恢复 CPU/CUDA/Python/NumPy RNG `scripts/chat_sft_core.py:18-90`、`scripts/chat_sft.py`；缺的是完整跨进程同轨迹验收。
- 方案与验收：不另做一套恢复状态；第 130 行执行连续 N 与 K+resume 比对，明确旧 checkpoint 缺 RNG、不同 GPU/后端、非确定性算子的精度边界。

#### 第 401 行｜Device Batch 探测｜仍需优化

- 现状：`scripts/optimization_experiments.py` 有单候选一步 GPU preflight，`scripts/base_train.py` 需手选 device batch，暂无独立进程的稳态多步搜索。
- 方案与验收：在隔离 fresh 子进程按真实模型/上下文/dtype/后端/编译、完整累计窗口预热并跑多步，二分或候选列表找可用 batch；多 rank 取最紧张显存并保守留余量，不推进正式数据游标。保存候选/峰值/OOM 原因，只把通过候选传正式训练；目标 GPU 重跑，验证无 OOM、有效 Token/s 和质量口径不变。

#### 第 402 行｜训练 Profiler 分段｜仍需优化，缩窄

- 现状：`scripts/base_train.py` 有轻量计时，`scripts/optimization_profile.py:84-150` 有真实完整更新 trace，尚无稳定的读取/装箱/H2D/前后向/优化器/评测/保存分段报告及 SFT 对应视图。
- 方案与验收：在真实步骤加范围标记和异步安全计时，按 rank 汇总分位数与关键路径；CPU 数据读取与 GPU 计算可能重叠，分段不可直接相加。先 WSL 单卡，再目标多卡复测；关闭 profiler 测端到端有效 Token/s 与峰值，确认定位后的改动收益。

### 模型、推理和数值

#### 第 4 行｜单卡显存构成报告｜仍需优化

- 现状：推理已输出参数驻留字节、KV 估算和峰值显存（`scripts/infer_bench.py:53-55,224-249,339-365`）；训练仅输出峰值（`scripts/chat_sft.py`），尚无统一分项报告。
- 方案：在训练和推理各自的固定预热/测量边界采集 `allocated/reserved` 峰值；由参数、梯度、优化器状态实际张量求字节，KV 按实际 cache dtype/shape 求字节，激活及临时工作区仅给差额或分析器估计并明确标记。训练、推理分别报告，绝不把不同时间点的分项峰值相加称为总峰值。
- 验收：4060 Ti、3090 上记录同配置的两次报告与原始测量；分项口径可复算、总量与 CUDA 峰值不矛盾。本次未做这些分项实测，结果不能预报。

#### 第 17 行｜Top-K 并列值确定性处理｜仍需优化

- 现状：`nanochat/engine.py:194-209` 用 `torch.topk` 恰好抽 K 个，`nanochat/gpt.py:665-671` 用阈值保留并列项，两条路径语义不同。
- 方案：统一为“最多 K 个有限候选”；先求第 K 大阈值，全部保留严格大于阈值的 Token，再按 Token ID 升序填满边界并列位；greedy 也固定相同并列规则。将候选选择封成单一函数供 Engine 和遗留 `GPT.generate` 使用，概率计算仍在同一候选序列上完成。
- 验收：构造跨第 K 名的并列 logits、K 大于词表、仅少数有限候选、CPU/CUDA 输入；两路径候选 ID 与概率一致。同 seed 输出只在 RNG 调用顺序也一致时要求逐 Token 相同。

#### 第 18 行｜低温度与非有限 Logits｜仍需优化

- 现状：Engine 只断言 `temperature>=0` 并直接除以温度后 softmax（`nanochat/engine.py:194-209`），入口仅排除负值（`nanochat/engine.py:258-259`）；`NaN`、正无穷、全掩码及极小正温度没有统一契约。
- 方案：入口要求有限、非负温度；采样前拒绝 NaN/正无穷，允许 `-inf` 表示被掩码候选但拒绝全掩码；先按第 17 行选择有限候选，在 FP32 中减最大值再除正温度并 softmax；温度零走已验证的 greedy 分支。异常用带行号/输入类别的错误显式报告。
- 验收：有限常规/极小温度、并列、NaN、正无穷、全 `-inf` 和混合 mask 的批量测试，概率有限、归一化且异常不被静默转换。

#### 第 30 行｜Chunked Prefill 与 SDPA 回退等价性｜仍需优化

- 现状：CPU 模型测试已比较整段/分块/逐 Token logits，且 fixture 含 GQA 与非零 Smear（`tests/test_kv_cache_gpt.py:12-29,176-195`）；注意力层有 GQA 分块后端比较（`tests/test_attention_fallback.py:298-324`）。尚未完整比成功路径的 KV/`prev_embedding`、跨局部窗口及目标 GPU 的模型级组合。
- 方案：同一权重与序列，比较整段、跨窗口分块和逐 Token 的末位 logits；逐块检查 cache 位置、KV 有效切片、`prev_embedding`；在 SDPA 与目标设备可用的 FA2/FA3 跑相同矩阵，按 dtype 定独立数值容差；不支持的后端形状明确拒绝。
- 验收：CPU/SDPA 全套回归及目标 GPU 后端矩阵通过；同时有非零 Smear、GQA、历史长度超过短窗、跨块边界和失败前不写 cache 用例。本次未执行完整后端组合矩阵，未执行的组合标未验证。

#### 第 31 行｜Prefill 仅计算末位置 Logits｜无需优化

- 现状：`GPT.forward` 有 `logits_mode='last'`，在 LM Head 前执行 `x=x[:, -1:, :]`（`nanochat/gpt.py:502-508,618-623`），真实 Engine prefill 调用此模式（`nanochat/engine.py:302-313`）。测试核验投影输入形状、末位 logits 数值及 cache 位置（`tests/test_kv_cache_gpt.py:199-216`）。训练 targets 路径仍用全部位置。
- 验收边界：现有遗留 `GPT.generate` 仍全量投影（`nanochat/gpt.py:638-674`），仅见于 `nanochat/engine.py:443-460` 的参考对照入口；正式 Engine 路径已满足本行要求。无需重复建设。

#### 第 32 行｜SFT 仅监督位置 LM Head｜仍需优化

- 现状：`nanochat/gpt.py:618-631` 对全部位置执行 LM Head，再用 `ignore_index=-1` 在 CE 中忽略目标，因而没有节省高掩码比例时的投影。
- 方案：仅 SFT loss 分支按 `targets!=-1` gather 隐藏状态进行投影/CE；`mean/sum/none` 保持原 API 形状和精确定义，零有效位置返回与图相连的零损失，所有 Rank 仍参与反向和同步。固定形状/动态位置数分别测 compile 重编译与 gather 成本；净收益不足时保持默认旧路径。
- 验收：与原路径比较 loss、有效位置梯度、DDP 全局归一化、全 mask Rank、`loss_reduction='none'`；在真实 SFT mask 比例下比较峰值显存与 step 时间，不能只看平均 loss。

#### 第 36 行｜FP8 recipe CLI 与能力校验｜仍需优化（CLI 已完成）

- 现状：CLI 已只允许 `tensorwise`，恢复时再次拒绝 `rowwise`（`scripts/base_train.py`）；现有 `--fp8` 校验仅要求 CUDA（`scripts/base_train.py`），未证实目标算子/形状可运行。
- 方案：设备绑定后按真实 Linear 形状、布局、dtype 执行一次有限的 `_scaled_mm` 前向与反向预检；检查所有 Rank 能力一致。失败时在训练和 checkpoint 写入前报具体设备/算子/形状原因；报告实际转换层数，禁止静默回退后仍记为 FP8。
- 验收：受支持与不支持 GPU、错误 shape/后端、resume 配置测试；需目标 FP8 GPU 才能确认真实 kernel 路径，当前标未验证。

#### 第 37 行｜实际设备绑定后的 dtype/TF32｜仍需优化

- 现状：`COMPUTE_DTYPE` 在 `nanochat/common.py:25-40` 模块导入时检测默认 CUDA，脚本随后才解析 `--device-type` 和绑定 local rank（`scripts/base_train.py`）；`compute_init` 对 CUDA 设 matmul precision=`high`（`nanochat/common.py:200-230`）。强制 CPU 与严格 FP32 参考可能用错配置。
- 方案：在设备选择和 rank 绑定后解析一个显式 precision policy，并传给模型、cache、训练/评测入口；验证设备是否支持所选 BF16/FP16。严格 FP32 模式设置 TF32 关闭并记录实际开关；把设备、dtype、TF32、后端写入运行清单与 checkpoint 并在恢复时比较。
- 验收：CPU 强制选择、单卡、多 Rank 不同设备、无 BF16 GPU、严格 FP32 及恢复冲突用例；CPU/GPU 数值对照在 WSL 目标设备执行。

#### 第 40 行｜跨精度端到端回归｜仍需优化

- 现状：存在局部单元测试及后端比较（如 `tests/test_attention_fallback.py`、`tests/test_kv_cache_gpt.py`），没有覆盖同一 checkpoint 的 Loss、梯度、更新、生成和恢复的设备/精度矩阵。
- 方案：建立小而固定的 CPU 严格 FP32 基准和目标 GPU 默认精度核心矩阵；按支持情况测 eager/compile、无 cache/KV、短程训练+恢复。FP8、量化、多卡和扩展上下文按实际启用作为扩展矩阵；每个组合记录实际 kernel、容差、异常和“未运行”原因。
- 验收：固定种子/输入下比较损失、梯度、参数更新、终止原因和恢复首步；不支持组合必须显示未验证，不能计入通过率。本次未执行该精度矩阵，GPU 结果待执行。

#### 第 60 行｜BF16/FP16 权重常驻｜仍需优化

- 现状：`Linear.forward` 每次将权重转到输入 dtype（`nanochat/gpt.py:53-58`）；加载模型按 checkpoint 原 dtype `assign=True`（`nanochat/checkpoint_manager.py:659-678`），没有推理专用常驻精度设置。
- 方案：定义权重/计算/KV/logits dtype 合同；仅 `phase='eval'` 下按模块白名单一次性转可转换的 Linear 权重，保留敏感标量、RoPE 和 logits 的必要精度；训练 master 权重策略不变。记录转换后参数字节和实际常驻 dtype，输出可复原配置。
- 验收：同一 checkpoint 重新加载后对比 greedy 答案、固定前缀 logits 容差、TTFT/TPOT、加载峰值和常驻显存；仅目标 4060 Ti/3090 上证实收益与质量。

#### 第 61 行｜同一 Checkpoint 精度配对评测｜仍需优化

- 现状：固定评测已固化题集、Tokenizer、checkpoint 和后端指纹（`scripts/fixed_eval.py:109-134`），但每次只运行一个实际精度配置，没有配对矩阵或量化差异报告。
- 方案：把固定题集协议作为外层锁定项，按同一 checkpoint 运行实际可用的 FP32/BF16/FP16/量化组合；记录设备、kernel、dtype、量化配置和随机种子，greedy 为主，多种子采样为辅。配对汇总 BPB、任务正确率、结束率、时延/显存；第 443 行的 KL/Top-k 仅作诊断。
- 验收：输入/tokenizer/题目/预算/Checkpoint ID 一致，后端不能保持一致处显式列出混杂因素；缺目标 GPU 或量化实现的组合标未验证。

#### 第 63 行｜RL FP16 GradScaler 兼容｜仍需优化

- 现状：RL 接受由模块常量决定的 FP16（`scripts/chat_rl.py`），训练直接 `loss.backward()`/`optimizer.step()`，无 scaler 或显式拒绝（`scripts/chat_rl.py`）。Base/SFT 已有各自 scaler，不可视作 RL 已具备。
- 方案：当前最小稳定修复是在 RL 启动时拒绝 FP16，提示使用受支持的 BF16/FP32；如果以后支持，需完整实现 scale、unscale、裁剪、全 Rank 溢出同步、整窗口重试/跳步、checkpoint scaler 状态与恢复。
- 验收：FP16 启动在任何参数更新前失败；BF16/FP32 正常。可选完整实现需用正常/溢出梯度、累积、多 Rank、resume 对照证明一致。

#### 第 317 行｜RULER 式有效上下文长度｜仍需优化

- 现状：`nanochat/context_policy.py` 和 `nanochat/engine.py:266-270` 控制可接受长度，只证明边界合法，不证明长距离信息可被模型使用；固定评测引擎可复用。
- 方案：构造固定位置 × 长度 × 干扰密度的中文检索、数字复制、姓名承接、约束保持题集；保留输入 token 长度、目标位置、题族和期望答案，独立 dev/test。逐长度报告准确率、结束率、截断/拒绝率及相对短上下文基准的下降。
- 验收：仅在实际 checkpoint 已验证的上下文范围内测；512/2K 结果不得外推到 4K–32K。缺目标 checkpoint/长上下文训练数据时仅交付协议，不宣称有效长度。

#### 第 327 行｜FP8 前反向误差分布｜仍需优化

- 现状：`nanochat/fp8.py` 有 tensorwise `_scaled_mm` 实现，`scripts/base_train.py` 可启用；当前 `tests/` 未见 FP8 专项数值回归。
- 方案：在目标 GPU 的真实层形状与激活分布上成对运行 BF16 与 FP8，记录前向、输入梯度和权重梯度的最大/分位相对误差、非有限数和饱和比例；然后做固定种子短训和质量对照，保持 batch、数据顺序及 checkpoint 相同。
- 验收：目标 FP8 GPU 上通过预先声明的误差阈值和短训质量门槛；单个 Linear 通过不能替代整模型。本次未执行 FP8 对照，无法判定数值收益或风险。

#### 第 338 行｜FA2/FA3 加载失败诊断｜仍需优化

- 现状：显式后端加载失败会报错，auto 失败只以 `logger.info` 记录然后回退（`nanochat/flash_attention.py:91-138`）；测试覆盖候选顺序与显式失败（`tests/test_attention_fallback.py:652-699`）。导入成功不等于真实 GQA/窗口前反向可用。
- 方案：在模型建构后的实际 dtype、head_dim、GQA/窗口组合上做一次有界前反向/缓存预检；结构化记录尝试后端、失败阶段、异常摘要、设备/库版本和最终后端。显式指定失败直接退出；auto 可回退但必须告知用户并保留原因。
- 验收：模拟缺包/不兼容 kernel/运行时失败，确认无静默标记 FA 成功；目标 GPU 真实形状预检和训练首步一致。目标后端环境待验证。

#### 第 339 行｜FP8 Checkpoint 精度状态保存与恢复｜合并第 36 行及通用恢复验收

- 现状：Base CLI 限定 tensorwise（`scripts/base_train.py`）；resume 将 `fp8/fp8_recipe` 作为冻结选项并拒绝冲突（`scripts/base_train.py`），拒绝计算 dtype 不一致（`scripts/base_train.py`），保存精度和 recipe 到训练策略/元数据（`scripts/base_train.py`）。
- 验收边界：本行提出的“并入配置冲突校验”已经存在；实际设备能力/FP8 kernel 预检属于第 36 行，跨设备短训恢复属于第 40 行。按这两项的验收补 FP8 resume 测试，无需另建独立 checkpoint 机制。

#### 第 372 行｜Prefill、TTFT、TPOT 分段计量｜仍需优化（表格现状有过时部分）

- 现状：现代码已用 CUDA events 单测纯 Prefill，与 TTFT 分离（`scripts/infer_bench.py:138-161,281-298`）；按 active row 统计有效/可见输出及吞吐，并有逐步 P50/P95（`scripts/infer_bench.py:68-80,110-134,319-357`）。表格关于“TTFT 当 Prefill”“吞吐按 B×步数”的批评对当前工作树不成立。仍缺 KV 复制/首 Token 采样单独时间、完整请求重复分位、首次运行单列以及实际后端/版本字段。
- 方案：在 Engine 的 Prefill、缓存复制与首次采样边界插入只读计时 hook；同配置多次冷/热运行，按请求分别报告 TTFT、TPOT、有效吞吐的 P50/P95，并写实际 backend、PyTorch/CUDA/kernel 版本；继续标明同 Prompt 复制成多样本的工作负载语义。
- 验收：分段时间之和与 TTFT 在同步/CPU 开销解释范围内，提前终止样本不计无效 token；目标 GPU 重复运行结果保留原始样本。本次未执行重复 GPU 计时。

### 评测协议与题集

#### 第 6 行｜模型输出退化检测｜仍需优化

- 现状：Engine 已产生每步 `finish_reason`/计数（`nanochat/engine.py:229-233,334-353`），CLI 在长度截断时人工补 `assistant_end`（`scripts/chat_cli.py:124-128`）；固定评测仅保存生成文本和得分（`nanochat/fixed_eval.py:182-216`），未记录真实停止原因及退化统计。
- 方案：让固定评测使用 `generate_steps` 的真实终止事件，逐题保存输出 token 数、stop reason、重复 n-gram、替换字符与空/短答标记及原始答案；阈值按任务类别配置，仅作回归告警，不自动改正确率分母。
- 验收：自然结束、BOS、长度上限、工具强制 token、合法重复的用例；CLI 补充 token 不得被计为自然结束。与第 436 行共用记录层。

#### 第 21 行｜中文专项能力评测集｜仍需优化

- 现状：`nanochat/fixed_eval.py:68-106,182-216` 已有题集格式、指纹和逐题计分；`docs/运行与评测/eval_protocol.md` 只有示例与人工审核要求，工作树未见正式中文题集文件。
- 方案：以中文日常问答、姓名/上下文、复制/提取、三位内运算、基本指令为第一版题族，逐题保存 ID、来源、目标、标准答案、评分器、版本/哈希、预算；按来源/模板族隔离 dev 与最终 test，人工审题并锁版本。固定 greedy/pass@1 报告逐题、领域、结束率、分母与置信区间。
- 验收：每题可复核、无精确或人工确认的近重复训练泄漏；题集经人工审核后方可称正式基准。缺用户目标语料与实际 checkpoint 时不能给模型分数。第 425 行与此项共建。

#### 第 22 行｜BPB/CORE 非有限与空评测｜仍需优化

- 现状：BPB 拒绝零步/零字节（`nanochat/loss_eval.py:29,84`），SFT 拒绝零有效目标（`:98,137-138`）；但 BPB 用 `loss2d * mask` 归约（`:68,73`），被遮挡 NaN 仍可传播。CORE 任务空数据直接 `mean()`（`nanochat/core_eval.py:254-272`），总任务列表空时除零（`scripts/base_eval.py:122-153`），候选 loss 未校验有限性（`nanochat/core_eval.py:242-247`）。
- 方案：先选有效计分位置再归约，检查所选 loss/logits 有限；对空数据、空任务、空答案 span、零有效字节明确信息化失败。多 Rank 先 all-reduce 失败标志再共同终止；未参与计分的填充末列不误报，模型错答仍留在分母。
- 验收：空集/空任务/空候选、有效位置 NaN/Inf、仅 mask 位置 NaN、单 Rank 空但全局非空、多 Rank 协调失败的回归。第 424 行共用此门禁。

#### 第 334 行｜长短文本分组指标｜仍需优化

- 现状：`evaluate_bpb` 只返回整体 BPB，按累计 nats/bytes 正确归一（`nanochat/loss_eval.py:10-17,80-86`）；固定评测仅按 domain/slice 正确率分组（`nanochat/fixed_eval.py:182-216`），不是 BPB 长度桶。
- 方案：在原样本/原文档级记录目标 token 所属长度桶与领域，把每个有效目标的损失和 UTF-8 字节数归到唯一桶；输出每桶 nats、bytes、BPB、样本数和截断/拒绝率。默认保留整体指标，不按逐篇 BPB 简单平均。
- 验收：各互斥长度桶的字节数、有效目标数精确回和总量，nats 容差内回和；边界长度、mask、跨 Packed row 和零字节特殊 token 用例。第 422 行共用实现。

#### 第 422 行｜Base 验证 BPB 按字节分桶｜合并第 334 行

- 现状：Base 调用整体 `evaluate_bpb`（`scripts/base_eval.py:345-348`），其分母按有效目标字节累计（`nanochat/loss_eval.py:80-86`），没有 Base 专属语言/领域/长度桶。
- 方案：沿用第 334 行的目标位置归属与分子/分母汇总，为 Base 输出语言、领域、长度分组；维度可重叠时分别成表，不能跨维度相加。保留原整体 BPB 作为回归基准。
- 验收：单个分组维度内总字节、目标数精确回和，BPB 与现整体结果在数值容差内一致。

#### 第 424 行｜无效评测结果拦截｜合并第 22 行

- 现状：Chat 有空题集/样本数/预算检查（`scripts/chat_eval.py:52-63,126-130`），固定题集拒绝空集（`nanochat/fixed_eval.py:106`），BPB/SFT 有零目标检查；CORE 与非有限值缺口见第 22 行。
- 方案：以第 22 行的共享有效性门禁覆盖各入口；保留“模型答错/空答=有效但得零分”和“协议无效=运行失败”的区分，报告覆盖率与失败题，不允许静默跳过。
- 验收：每个入口的空数据、无效目标、非有限值及 DDP 退出测试；固定题集全部题 ID 必须有一个结果或整次失败。

#### 第 425 行｜固定领域评测集｜合并第 21 行

- 现状：已有固定评测脚本及格式（`scripts/fixed_eval.py:43-58`，`nanochat/fixed_eval.py:68-106`），`docs/运行与评测/eval_protocol.md` 明确正式题目仍需人工审核；仓库没有可直接验收的正式领域题集。
- 方案：作为第 21 行的领域切片建设：先中文会话、数字复制、三位内算术、基础逻辑、姓名承接、指令遵循，按用途再扩知识、诗词、代码；记录每题标准答案、评分规则、来源和哈希。
- 验收：题意和答案抽检、独立 dev/test、题集完整 SHA256 与逐题结果可重跑；用户未提供目标领域与题目时只能先做协议和样例，不能声称题集已合格。

#### 第 430 行｜训练/验证/最终测试隔离｜合并第 19 行

- 现状：固定评测只检查声明 `unseen` 来源哈希与训练数据精确重叠（`nanochat/fixed_eval.py:154-164`）；说明文件明确改写和语义泄漏仍需审核（`docs/运行与评测/eval_protocol.md`）。SFT 有 val/test 路径（`scripts/chat_sft.py`），但无法据此证明所有 Base/SFT/RL/量化校准来源隔离。
- 方案：与第 19 行共享来源文档、完整对话和题族级 split manifest；逐阶段登记训练/开发/最终测试及校准数据，精确与近重复审计并留人工复核记录。最终测试只在阶段验收使用，不参与 checkpoint、prompt 或评分器选择。
- 验收：每题/样本能追溯来源和 split，跨 split 精确重叠为零，近重复边界有审核结论，测试集访问日志可证明未用于调参；缺完整数据清单时状态待证实。

#### 第 433 行｜评测清单与逐题追溯｜仍需优化

- 现状：`scripts/fixed_eval.py:109-134,187-197` 已存协议指纹、部分设置和逐题文本/得分，且已有输出覆盖控制；Base CORE 仅写汇总 CSV（`scripts/base_eval.py:357-370`），Chat 也主要输出汇总（`scripts/chat_eval.py:259-283`）。实际 dtype、工具状态、评分器版本、代码/环境/Checkpoint 内容标识不齐。
- 方案：统一运行清单 schema：代码提交/工作树状态、Checkpoint 内容 SHA、Tokenizer/题集/评分器指纹、设备与实际 dtype/后端、生成参数、工具开关、种子、运行 ID；各入口逐题保存输入 ID/指纹、原始输出、结束原因、评分和异常；每次唯一目录，原子写入且默认拒绝覆盖。
- 验收：同协议不同模型可区分、同模型重复运行可追溯；报告输入和题目计数相符，改变评分器/工具/精度使清单指纹变化；并发运行无覆盖。

#### 第 435 行｜模型本体与工具辅助分开评测｜仍需优化

- 现状：Engine 默认 `enable_tools=True`，生成计算器标记时注入强制 token（`nanochat/engine.py:243-265,356-370`）；固定评测调用 `generate_batch` 没有传 `enable_tools`（`scripts/fixed_eval.py:165-169`），因此模型分数可能含工具帮助，但报告未显式区分。
- 方案：固定评测加显式 `--tools off|calculator`；模型能力协议默认 off，工具协议单独运行并单独展示；逐 token 保留采样/工具注入来源，逐题记工具调用次数、成功/失败和注入结果，写入协议指纹。
- 验收：同题固定两协议的工具状态与输出 provenance 可核查；禁止把工具成绩混入无工具正确率。只有生成工具标记的题才实际触发工具。

#### 第 436 行｜结束状态、重复与失败统计｜合并第 6 行

- 现状：Engine 已有 `finish_reason` 与 `generated_count`（`nanochat/engine.py:229-233,334-353`），固定评测报告未存这些指标；SFT 的 `assistant_end_accuracy` 是真实前缀下目标预测（`nanochat/loss_eval.py:125-145`），不能充当自由生成结束率。
- 方案：在第 6 行的逐题记录基础上聚合 EOS/BOS/长度上限、空答、异常短答、重复 n-gram、生成长度及覆盖率；解析失败单独计数，内容正确率与结束率分别呈现。
- 验收：人工构造各类停止/失败样本，分母与题集总数一致，部分失败不会被当作健康零或被静默删除。

#### 第 437 行｜普通文本与固定答案分别报告｜合并第 152 行

- 现状：SFT 评测已有整体 target CE 与文本 BPB（`nanochat/loss_eval.py:90-145`），未保存答案区域 span，因此无法计算最终答案专属 loss。固定评测已有自由生成逐题正确率。
- 方案：沿用第 152 行的任务标签/答案 span，分别聚合普通中文文本 BPB、可验证样本整体/监督 CE、答案区域 CE 和自由生成正确率，报告每项分子、分母及是否包含过程文本。
- 验收：答案 span 与渲染后目标 token 一致，三类 Loss 不互相误用；跨 rank 求和后归一，零答案目标明确报告不可用。

#### 第 438 行｜Base→SFT 共同评测与退化｜仍需优化

- 现状：固定评测 `--source` 只允许 SFT/RL（`scripts/fixed_eval.py:47-50`），尚不能用同一入口跑 Base；也没有 Base→SFT 的逐题配对比较或共同任务加原生文本的退化门禁。
- 方案：为固定评测增加显式 Base 入口，定义 Base 适用的聊天模板/任务范围；同题集、Tokenizer、预算和评分器跑 Base 与 SFT，逐题配对比较，同时保留 Base 原生普通文本 BPB/CORE 与 SFT 会话能力；把聊天模板适配单列解释，不把格式差全判作语义能力退化。
- 验收：两个模型共享协议指纹（仅 checkpoint 身份变化），列出旧对新错、旧错新对与领域分母；原生文本回归不能因聊天题低分而被忽略。

#### 第 439 行｜中文多轮与姓名一致性｜仍需优化

- 现状：固定题集 `messages` 可含多轮正确历史（`nanochat/fixed_eval.py:39-55`），每题独立渲染和生成（`scripts/fixed_eval.py:153-169`）；没有把模型上一轮实际回复接回下一轮的闭环测试。
- 方案：按姓名初始/更正、双方身份、代词、跨轮约束、话题切换建对话族；同族同时测“给定正确历史的最后一轮”和“模型逐轮自产生历史”两模式，逐轮保存历史与得分。
- 验收：报告逐轮/整段成功率、错误累积位置、停止原因和上下文长度；同一题族的变体留在同一 split，避免泄漏。

#### 第 440 行｜开放式中文回答评分规则｜仍需优化

- 现状：固定评测只支持 `exact/numeric_last`（`nanochat/fixed_eval.py:88-97,167-179`），无法公正评价允许多种表达的日常对话。
- 方案：确定性题继续程序评分；开放题制定 0–2 或 0–4 级人工量表，分别评相关性、事实、上下文、流畅度、指令遵循，写锚点和扣分例。版本间盲评并保存原答、评分人、理由与争议复核结果。
- 验收：双评者在同一固定样本上达到事先约定的一致性，争议可复核；评分规则锁版本，修改规则需新协议指纹。

#### 第 441 行｜逐题回归与统计不确定性｜仍需优化

- 现状：固定评测报告单次每题正确和领域正确率（`nanochat/fixed_eval.py:182-216`），未提供版本配对差异、置信区间或题族相关性的处理。
- 方案：按题 ID 对齐同协议的旧/新结果，列旧对新错与旧错新对，领域比例给 Wilson 区间；比较版本时按题族/对话聚类做配对 bootstrap 或 McNemar 类检验，预先锁核心退化阈值。
- 验收：缺题/协议不一致直接拒绝比较；小分母和同模板衍生题给不确定性提示，统计不能把相关题视为完全独立。

#### 第 443 行｜KL、Top-k 与小分差诊断｜合并第 61 行

- 现状：固定评测只保存生成文本/得分，不保留同前缀的概率向量（`scripts/fixed_eval.py:165-197`）；已有模型 `logits_mode` 可为同一输入产生 logits（`nanochat/gpt.py:502-508,618-635`）。
- 方案：固定少量共同前缀与目标位置，FP32 参考和候选精度在同一 Tokenizer/模型上下文上取 softmax，报告有方向定义的 KL、Top-1 翻转、Top-k 集合/排序差和参考前两名分差；自由生成分叉后的上下文不得直接比较。
- 验收：一致模型得零或容差内差异，人工扰动 logits 触发预期翻转；仅比较部分词表必须标注近似，指标不得代替第 61 行的任务正确率。

### SFT 与 RL 训练评测

#### 第 24 行｜RL 奖励校准与投机检测｜仍需优化

- 现状：RL 调用 `train_task.reward`（`scripts/chat_rl.py`），GSM8K 奖励直接复用答案字符串提取/相等判断（`tasks/gsm8k.py:21-33,86-116`）；没有黄金正误、格式变体或解析器投机回归。
- 方案：建立独立人工核对的正答、错答、空答、格式变体、尾随数字、异常输出样本，先验证真值解析可靠性；真值 `extract_answer` 为 `None` 时拒绝题目，避免预测也解析为 `None` 时 `None == None` 错给满分。技术故障单列，不把普通错答过滤。只在有可信步骤标注与独立收益时研究 PRM，当前不作为启动 RL 的必需组件。
- 验收：校准集误判率达到预设门槛，典型投机样本不得获 1 分；更换奖励解析器必须重跑并比较训练/留出题成绩。

#### 第 26 行｜Overlong 与截断轨迹质量｜仍需优化

- 现状：`Engine.generate_steps` 有真实停止原因（`nanochat/engine.py:334-353`），但 RL 使用 `generate_batch` 只拿最终序列与 mask（`scripts/chat_rl.py`），终止 Token/结束原因在奖励前没有持久保留。
- 方案：RL rollout 改为保留采样 Token、Mask、真实 stop reason、完成状态和技术异常；默认保持当前结果奖励含义，只记录长度/截断诊断。Overlong filtering 或 soft shaping 作为关闭默认值的单独消融，不能把一般错答误判技术故障。
- 验收：EOS、BOS、达到长度上限、未完成答案、工具强制 token、技术失败各有明确轨迹与奖励处理；对准确率、平均长度、有效更新数做同预算对照。

#### 第 27 行｜Rollout 分布与 LogP 一致性｜仍需优化

- 现状：RL 默认 `temperature=1`、`top_k=50`（`scripts/chat_rl.py`），rollout 采样走截断分布，训练 `logp` 却来自原始全词表 CE；策略梯度目标不一致。
- 方案：最小修复是默认 `temperature=1,top_k=0`，明确训练目标为原始策略；保留实际采样配置/Mask。若必须用温度或 Top-K，明确定义截断归一化策略并在训练重算同一分布 logp；支持集外概率为零，不能声称简单重要性校正可恢复原始策略无偏梯度。
- 验收：固定 logits/种子比较 rollout 候选与重算 logp；工具注入与 prompt token 均不计策略目标；短训更新方向与定义的目标一致。

#### 第 151 行｜SFT 训练与推理模板回归｜仍需优化

- 现状：SFT 使用 `tokenizer.render_conversation`（`scripts/chat_sft.py`），评测通过 `render_for_completion` 去掉标准答案并加 assistant 起始标记（`nanochat/tokenizer.py:433-451`），CLI 手工拼接标记（`scripts/chat_cli.py:50-53,93-104`）；尚无跨入口同历史逐 Token 契约测试。
- 方案：抽出唯一 prompt builder 或建立黄金 token 序列；只比较答案开始前的公共历史前缀，覆盖 BOS、系统消息并入、角色边界、换行、多轮、工具输出和超长拒绝。CLI 不得把标准答案拼进 prompt。
- 验收：同一历史在 SFT/固定评测/CLI 的公共前缀 Token ID 完全一致，超长时行为有明确定义；仅训练 target 区域可不同。

#### 第 152 行｜SFT 固定答案区域专项 Loss｜仍需优化

- 现状：`nanochat/loss_eval.py:90-145` 只统计全部监督目标 CE、文本 BPB 和结束目标；`scripts/chat_sft.py` 按全局目标数缩放，当前数据流没有答案区域 span。
- 方案：为可验证题保存任务标签及经 tokenizer 渲染后的最终答案 span，按有效 mask 对齐；分别聚合普通样本、可验证样本整体、答案 span 的损失分子和目标数。默认维持现有训练权重；若加答案权重，显式定义与整体 Loss 重叠的系数并可关闭。
- 验收：跨 microbatch/rank 的总损失分子与目标数可复算，零答案目标不导致 NaN；同时看普通对话退化与未见题自由生成正确率。

#### 第 155 行｜SFT 多指标过拟合预警与自动早停｜仍需优化

- 现状：SFT 每次验证记录 BPB/target CE/结束 token 准确率及历史最小 BPB（`scripts/chat_sft.py`），但没有 `patience/min_delta`、可信样本门槛、best checkpoint 选择或可恢复的早停状态。
- 方案：预先固定一个开发集主指标和方向、min_delta、patience、预算上限；其他指标只作退化告警。只有通过第 156 行有效性门槛的验证计入 patience；保存 best、last 与早停计数到 checkpoint，resume 恢复；最终测试不参与选择。
- 验收：改进、平台期、无效验证、恢复中断、多指标冲突的状态机测试；相同训练轨迹 fresh/resume 选择同一 best/停止步。

#### 第 156 行｜SFT 验证最小有效样本/目标门槛｜仍需优化

- 现状：已要求验证至少一批，且汇总全局有效 target/bytes（`scripts/chat_sft.py`，`nanochat/loss_eval.py:90-145`）；没有完整题数、独立来源数或任务覆盖门槛。
- 方案：按任务报告完整独立样本数、来源/题族数、监督 token 数和必要类别覆盖；门槛由正式试验配置，未满足时给 `diagnostic_only` 标记，不驱动早停或能力达标。重复曝光只计曝光，不充当独立样本。
- 验收：单条超长样本不能冒充多题；缺某类、零目标、多 Rank 局部无题但全局有题能正确分类；小规模 smoke 可显式豁免但不能标正式验收。

#### 第 328 行｜RL 无效轨迹过滤｜仍需优化

- 现状：RL 对所有 rollout 直接算奖励和优势后执行更新（`scripts/chat_rl.py`），没有独立技术故障状态；错误答案按零奖励正常参与是对的。
- 方案：把“普通错答/全零组”和“生成、解析、设备故障”分开；技术故障先有界重试，仍失败则排除整个失败组并重新计算有效目标/优势，所有 Rank 同步更新或跳过决定。
- 验收：模拟单轨迹/全组/单 Rank 故障，普通错答仍在分母，技术故障不进入梯度，Rank 参数保持一致。

#### 第 329 行｜RL 奖励分布诊断｜仍需优化

- 现状：仅汇总平均 reward、平均长度并写日志（`scripts/chat_rl.py`），不记录全零/满分组、组内方差、技术失败或实际有效更新数。
- 方案：按组记录奖励均值/方差、全零/满分、失败/重试、采样及有效目标数、梯度有效更新数；先跨 Rank 汇总原始计数再算比例，分开“有目标但零优势”与“零有效目标”。
- 验收：人工构造全零、满分、混合和故障组，分组计数精确回和全局样本数，比例无分母零错误。

#### 第 330 行｜RL 策略更新幅度监控｜仍需优化

- 现状：RL 脚本明确不设 KL 正则，现日志仅 reward/长度（`scripts/chat_rl.py`），没有更新前后策略差异诊断。
- 方案：固定低频小上下文集，在更新前后或相邻 checkpoint 比较完整词表 KL；若只能用 rollout token，则明确命名为采样 token logp 差，不能冒称全策略 KL。独立 RNG 和 eval 模式，恢复原状态；仅作告警，不偷偷增加 KL 惩罚。
- 验收：零更新近零、显著扰动可检出、监控开关不改变后续训练 RNG/参数轨迹；多 Rank 仅汇总一致口径。

## 实施顺序与统一验收

1. **先修正确性门槛**：评测非有限值/空集、采样数值稳定、精度/设备解析、RL 分布与有效轨迹、数据污染与异常对话。这些问题会使后续对照的结果不可解释。
2. **再补运行身份与恢复闭环**：唯一 run_id、阶段 manifest、预算/时间触发保存、恢复状态机、跨进程连续训练对照、产物验收报告。所有发布状态必须先校验产物，更新边界才允许宣布可恢复。
3. **建立固定评测集和性能基线**：冻结题集及评分器版本、训练/开发/测试切分、实际设备与 dtype，保存逐题结果、真实 stop reason 和运行清单。模型能力、工具辅助、训练目标 Loss 与延迟/显存分开报告。
4. **最后做可选性能改动与消融**：稀疏 LM Head、权重常驻精度、H2D 双缓冲、Batch 探测和 FP8 等先用真实 Profiler 证明瓶颈，再对照有效监督 Token/s、质量、峰值显存和恢复一致性。未知硬件峰值输出 `N/A`，不生成伪 MFU/MBU。

验收记录至少包括：工作区代码指纹/提交、输入数据与 Tokenizer 指纹、Checkpoint ID、完整配置、设备与后端、固定题集哈希、成功更新数、逐项测试结果、跳过项与原因。需要 3090、8 卡或长期数据的场景只可标为“待目标环境验收”，不能凭本机 4060 Ti 的测试宣布完成。
