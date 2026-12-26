# 纯文字训练实施路线图与三个启动入口

适用目录为本地 `D:\Python\nanochat`。先完成基线审计与改造计划，再按照后续要求补充单卡入口、修复已复现问题。以下保留实施顺序与验收标准，实际完成情况和未验项以[总报告](../审计/LLM_FULL_AUDIT.md)为准。正式发布仍受能力门槛约束。

## 一、已经提供的入口

|脚本|用途|实际计划|
|---|---|---|
|[runs/4060_full.sh](../../runs/4060_full.sh)|单张 RTX 4060/4060 Ti、4090 或 5090 实验|原生 d2、宽 256、4 Q/2 KV、ReLU²、2048、全局 2048 token、20 步、短跑 Muon 衰减关闭。七段 MID 默认各 2 步，SFT 8 步。GQA 没有 DSA indexer。|
|[ampere.sh a800](../../runs/ampere.sh)|A800 正式计划|从 `scripts/formal_plan.py:12–90` 的 d32 DSA 稠密配方编译。BASE 131072 步，B=262144，T=2048，设备微批 1，索引训练 32 篇，七段 MID 各 100 步，SFT 500 步。|
|[ampere.sh a100](../../runs/ampere.sh)|A100 正式计划|沿用相同 d32 配方与门槛，单独绑定 A100 和输出目录。没有证据支持为设备名另造学习率。|

原 [runs/4060.sh](../../runs/4060.sh) 仍用于既有 LCCC 实验和算术入口。审计时它的默认短训衰减触发 OPT-01，现已在 BASE 层加入保护，上表的全链实验请用 `4060_full.sh`。A800 与 A100 旧文件是 GPU profile，并无同名正式 SH。三支共用 [scripts/launch_text.py](../../scripts/launch_text.py)，避免复制三套阶段命令。Python 解释器优先取 `NANOCHAT_TRAIN_PYTHON`，其次取兼容变量 `NANOCHAT_4060_PYTHON`，再用 `UV_PROJECT_ENVIRONMENT` 指定的环境或根目录 `.venv/bin/python`。所有相对路径按项目根目录解释。

### WSL 使用

```bash
cd /mnt/d/Python/nanochat
bash runs/4060_full.sh --check
bash runs/4060_full.sh --plan --gpu-model 5090
bash runs/ampere.sh a800 --check
bash runs/ampere.sh a100 --check
```

无参数等于 `--check`。该模式读取现有输入、构造 meta 模型、核对参数及本地数据，临时生成 MID 调度后自动清理。不会创建训练目录。离线 RTX 预览默认用 4060，指定 `--gpu-model 4090` 或 `5090` 即可审阅对应计划。`--plan` 读取配置与所选教师清单后打印 V2 配方，未扫描训练集和检测卡。正式计划应保留原始命令与环境，执行时由包装器设置训练、推理及通用注意力变量，单独运行导出的 JSON 不包含进程环境。

下列命令是实训示例，各选择匹配的一条。使用 WSL Linux、已安装项目 GPU 依赖的解释器和预先验收的数据。正式放行前按后面的 P0 清单完成验收。

```bash
bash runs/4060_full.sh --run --run-dir outputs/rtx-trial-01
bash runs/ampere.sh a800 --run --run-dir outputs/a800-d32-01
bash runs/ampere.sh a100 --run --run-dir outputs/a100-d32-01
```

- 三个入口固定单卡单进程。外层直接执行 Bash，无需 torchrun。没有指定 `CUDA_VISIBLE_DEVICES` 时选择 0，已指定时只取第一个设备，例如 `CUDA_VISIBLE_DEVICES=3,1 bash runs/ampere.sh a800 --run` 使用原编号 3。显式空值继续隐藏所有卡。实训时校验卡型、SM 和可见数量，拒绝嵌套的分布式启动。
- A100、A800 均为单卡，BASE 以微批 1、长度 2048 累积 128 次，SFT 以微批 1、长度 4096 累积 64 次，两者每次更新均为 262144 个输入位置。索引器、七段 MID、蒸馏、联合 RLVR、Agent、DPO、评测和自动纠错继承同一卡的可见范围。rollout 并发线程不会分配额外训练卡。
- 三入口均显式使用 BF16 计算以及 BASE 的 C 型 FP32 嵌入。BASE、SFT 和通用 stage 使用 SDPA 并关显式 CUDA Graph，BASE 同时关闭投影与 RMSNorm 图编译和融合 CE，规避独立文档、持续学习、分布式图捕获和目标兼容问题。索引器与自动纠错另有自己的图策略。关显式图不等于关 `torch.compile`。本次单卡实测另设 `TORCH_COMPILE_DISABLE=1`，默认编译路径另行验收。
- 需要增加实验时长时可传 `--base-steps 2000 --mid-steps 20 --sft-steps 100`，这里是用法示意，未证实收敛。仅限 RTX。实验默认保留联合训练的完整采样日程，含第 201 步的配比变化。保持所有原有门槛，没有“忽略失败继续训练”选项。
- 正式默认 d32 采用 16 头、宽 2048、SwiGLU 中间宽 5504、DSA Top-128。该计划依赖本地配方，尚未在目标设备校准。持续学习每次更新的备份、域验证和失败重试会消耗额外内存和时间。先测小规模完整链，再制定正式容量与运行时长。

### 数据、阶段和输出契约

1. `--run --prepare <平铺BASE分片目录> <对话Parquet根目录> <KdConv根目录>` 可显式调用 `scripts/prepare_formal_data.py:prepare`，写入项目的 `data/`。只应在这些源与目标配套时用，已有预制数据按字节核验，和当前目录冲突时停止。它按既定规则划分原始分片，不做任意 HTTP 采集。现有项目已具备 `data/base/{train,val}`、`data/dialogue/{train,val}`、`data/mid`，本次没有调用此写入选项。正式训练还需要 `data/formal`、`data/repair`、`runs/continual` 和评测套件，随附小样本只证明接口。
2. `choose_device → build_plan → check_inputs → training_cycle.run_cycle`。先训练 tokenizer 和 BASE，正式版增加 indexer。MID 按知识、数学、代码 FIM、逻辑、指令、长文、融合顺序运行，扩至 4096。SFT 显式以微批 1、T=4096 和相应全局批量加载最后晋级的 CPT，使用新的优化器。跟随八技能冷启动、Qwen4 序列蒸馏、联合多域 RLVR、项目 Agent、可选 DPO、自动纠错。持续学习按 `runs/continual/formal.json` 和各阶段原合同执行。各段存在发布和评测门槛，失败时退出非零。
3. 三个入口默认加入 Qwen4。可以使用 `--distill data/distill/train.jsonl data/distill/val.jsonl 200` 指定其他教师，或使用 `--dpo data/preferences/train.jsonl data/preferences/val.jsonl 200`。这两个示例路径需有真实输入。前者是硬标签序列蒸馏，后者需 prompt/chosen/rejected。步数由调用者提供，两者都要求验证 loss 相对本段开头不升高，再通过公共门槛。V2 顺序固定，DPO 排在联合 RLVR 和 agent 后，见 `training_cycle.py:18–20`。教师 logits、多教师、显式单任务 RLVR、独立奖励头等可以用已有 V1/V2 原生配方配置。GSM8K 的 `scripts.chat_rl` 有单独的留出要求，三入口采用联合 RLVR 作为 RL 阶段，不会把同一批样本再跑一条替代 RL。
4. 运行目录初次应为空，`plan.json` 一旦写入，改参数或换卡请使用新目录。后续比较 `decision-*.json`、`eval-*.json`、`promoted.json`、`best.json` 和 `training_candidates.json`。前一阶段没有通过时不能沿用其权重训练下一阶段。BASE 后即要求两组开发题达到 60% 和 50%，后续单项退化不超过 2 个百分点。20 步 RTX 实验已经实测被正确拦截。短计划只证明能跑到门槛。已分离 SFT 初次加载和中断续训参数。整条正式 V2 的多次中断与所有分支尚需实卡验证。
5. 训练候选交由独立开发集选模与封存评测，见 [eval/STRICT.md](../../eval/STRICT.md)。训练脚本不会打开最终保留集或自行部署。已增加开发与终测样本交叉检查，仍需另做大规模语料精确和近似交叉审计，不得将自动报告当作独立性凭证。当前预检覆盖本地字段、非空、阶段 JSONL、MID 切分、索引条数、部分留出与评测套件哈希，未证明全部数据来源和所有数据分区完全隔离。

### Qwen4-35B-A3B 离线教师

三个脚本都默认使用同一套[已验证的教师文本](../../data/teachers/qwen4_35b_a3b/manifest.json)，在八技能冷启动后、联合 RLVR 前插入 `distill`。默认步数取训练记录数。本例为 20 步，采样由原生训练器负责，步数等于记录数不保证逐行只读一次。普通 `--run` 从本地 JSONL 读取回复，无需同时加载教师或保持服务运行。输出由学生自己的分词器重新编码，只有回答与结束符受监督。师生词表不同，直接使用教师 token ID 做 KL 不适用。

|操作|含义|
|---|---|
|`--qwen4-teacher DIR`|替换默认数据包。目录应包含 manifest.json、train.jsonl、validation.jsonl。计划保存服务标识与摘要，重启和阶段开始前再核验。|
|`--teacher-steps N`|为 Qwen4 阶段指定正整数更新步数，显式配置后使用新运行目录。|
|`--no-teacher`|显式省略该附加蒸馏阶段，用于复现无教师基线或做消融。原八技能冷启动仍保留。|
|`--distill TRAIN VAL STEPS`|以自备序列教师取代默认 Qwen4，不能和上面的数据包或关闭开关混用。|
|`--dpo TRAIN VAL STEPS`|在 Agent 后追加有真实偏好对的 DPO，能与 Qwen4 一起使用。|

**扩展本地数据。** [输入示例](../../data/teachers/qwen4_prompts.jsonl) 每行包含唯一 sample_id、split、prompt、answer，可选 group_id、parent_id 和 match。split 只接受 train 或 validation。match 使用 exact 或 last_line，后者只查最后一行，推导仍需复核。该生成器面向有参考答案的任务。开放问答应另行审核后走通用蒸馏入口。教师只会收到 prompt，不会收到标答。只在训练分区准备题目，独立留出用于验证。不得把开发或终测题拿去发给教师再加入训练。

要重新生成，可先启动本机已有的 Qwen4 纯文字服务。本次用了 Windows 目录 `D:\Python\Strata` 的 `Strata.ps1 -Action Start`，模型 ID 为 `qwen4-35b-a3b-compact`。服务只监听本机 127.0.0.1。下列例子在 WSL 中使用 Windows 自带 curl 调用回环接口。若服务位于同一 Linux 网络空间，移除 `--windows`。自有 Qwen4 服务还可显式设置 `--port` 和 `--server-id Qwen/Qwen4-35B-A3B`，要求兼容 models 与 chat/completions 且返回相同 ID。未验其他服务。命令拒绝覆盖已存在的生成目录。

```bash
python -m scripts.qwen4_teacher --windows --prompts data/teachers/qwen4_prompts.jsonl \
  --output outputs/qwen4-targets-v2 --port 18089 --max-tokens 192
bash runs/ampere.sh a800 --check --qwen4-teacher outputs/qwen4-targets-v2
```

自建教师数据必须在相同相对路径部署到实际训练主机。读完生成结果后停止自行启动的服务，本机对应 `Strata.ps1 -Action Stop`。不可停止其他人正在使用的服务。正式训练只需拷贝校验过的数据包。温度为 0 也不能保证服务跨版本逐字重现，训练复现需保留已生成文件。带摘要的数据包保证内容一致，不能证明任何自建服务真实加载了声称的权重。此批 20 训、6 验仅供验证接线，生产前须替换为已复核的代表性样本。新增包的学生编码长度须适合 4096 上下文。实际运行会在 tokenizer 就绪后、BASE 开始前用学生模板逐条校验长度。训练仍执行原定验证 loss 不增长与两套公共门槛。

**独立连通性检验**　可以在已安装依赖的 WSL 环境运行以下命令。第一条使用合成数据和独立临时目录，逐段验证真实训练与重载。第二条检查本地真实教师数据包、摘要、样本隔离、学生编码和三入口约束。两者都不会降低正式晋级门槛。

```bash
NANOCHAT_TEST_TEXT_CHAIN=1 python -m pytest -q tests/test_text_curriculum_smoke.py
python -m pytest -q tests/test_qwen4_teacher.py tests/test_launch_text.py
```

## 二、从基线开始的改造顺序与剩余验收

### P0　先恢复训练正确性与结果可信度

|批次|需要修改的位置及做法|阻断范围与验收标准|
|---|---|---|
|01 更新安全|在 `scripts/base_train.py:911–950,1738–1745` 调用共享策略函数，复用 `nanochat/optim.py:345` 的形状倍率，计算每个组全日程最大 ηλ。增加输出最大值、触发组/步的预检，未经明确校准不允许非收缩的衰减。短验收独立指定 WD=0。|OPT-01。回放原 4060、B=2048 极短计划及 D20 正常计划。超界的旧组合在更新前报错且无坏快照。合法计划和历史恢复仍按原版本。零梯度单步核对符号和更新量，检查 20 步范数及有效目标。|
|02 模型目标与参数组|将 raw/softcap 规则放到 `GPT._project_logits` 与 `gpu_profiles/loss.configure` 共享的模型能力判断。修 `attention/gdn.py:_output`，在逐头门控前显式对齐形状，保持参考 BF16 cast 顺序。对 `--mtp-attention` 联合解析目标深度，切换阶段时按需冻结专用头并显式迁移组。|OPT-02/03、M1。重跑原 4 个 Qwen4 失败例和受控 logits 梯度，CPU、CUDA、分块和 token decode 一致。单开 MTP 必须提前解释拒绝，联合目标要有梯度，转 SFT/RL 成功。严禁把任意缺失梯度填零。|
|03 编排恢复|改 `training_cycle.train_direct` 的首次加载和续训互斥分支，恢复使用 `purpose="resume"`，验证父 ID、组顺序及保存步。将 `stage_metrics.evaluate_stage` 做成 try/finally 恢复原 mode。将 SFT 的 T、微批、global 写入所有扩窗配方并按 rank 数预检。|L1–L3。真实 V2 BASE→MID→SFT 首步中断及二次恢复，验证退出码、模型、优化器、游标、RNG、学习率、验证和累计成功量。保留 dropout=0 和非零、验证抛错、131072 长窗的形状测试。|
|04 盲评隔离|在 `eval/strict.py:check_inventory,select,final` 与 `eval/strict_run.py` 执行规范化样本 ID 交集检查。增加磁盘集合或有序流合并，冻结 dev 样本集合摘要和每个来源的覆盖声明。|L4。训练/探针与 dev、final 任一撞题或 dev 与 final 全相同都必须拒绝。增加变换题族、跨文件混入与唯一干净对照。失败不得产生新的 selection/final。独立验证清单完整性。|
|05 后端和正式启动|在 `gpu_profiles/policy.resolve`、`execution.configure`、`graph.graph_blocker` 与历史 Launcher 中统一自动选择和显式必需开关，提前检测分布式、持续学习、图捕获、FP8 与 CE 容量。|旧配方有条件阻断。保存请求、解析与实际执行三套值及原因。显式要求不支持的组合必须失败。4060 Ti、4090、5090 实验卡及 A100/A800 各做一次真实最短可行更新、重载和推理，之后测多卡。|

优先将原始失败输入移入现有测试文件。不同训练契约必须带新版本。老模型如能推理但不能精确恢复，应明确限定用途，不修改旧快照。

### P1　补齐关键工程能力

1. **数据和监督。** 在 `stage_train.load_examples`、`training_routes/pipeline_audit.py`、`scripts/chat_serve.py:_handler` 复用严格 JSON 解析，检测重复键、非有限数和未配对代理。分离解析、校验与发布。为 `data/base`、`data/dialogue` 补可验证的 manifest，覆盖 tokenizer、预训练和所有后训练/验证来源。验收 L5、重复 prompt 不同答案、近重复、跨域重复、指纹变化、损坏分片，拒绝原因应可审计。合法共享训练回放不应被误杀。
2. **优化器与分布式。** `MuonAdamW.load_state_dict` 检查 step、矩、参数身份及完整覆盖。阶段间优化器参数的继承或新建策略显式化。给 `StageGroup.sync_gradients` 增加统一预检，减少单 rank 先抛错。用两 rank 注入缺梯度、NaN、坏 shard、磁盘不足和一侧退出。要求有界失败，所有 rank 的发布结论一致。Gloo 与 NCCL 各验收一次，校验 AllReduce、ReduceScatter、AllGather 和参数回写。
3. **加载与边界。** 将 `checkpoint_manager.CHECKPOINT_FAMILIES` 与训练输出映射统一。为 RLVR 候选增加明确的只读加载路径，禁止把单任务 RL 当作同一目录。为 `Engine.generate_steps` 和 `GPT.generate` 入口复用逻辑词表检查。按公开契约定义严格 Top-K 与保留并列两种策略，对历史采样按版本重放。验证 L6、填充 ID、非法 token、刚好满窗口、缓存与无缓存同种子对照。区分受控扩窗实验与产品上限。
4. **回归与安全。** 扩展 `eval/capabilities.py`、`eval/fixed_scoring.py` 和 `eval/strict_policy.json`，按语言、拒答/误拒、证据充分/不足、幻觉、越狱鲁棒性、多轮、工具权限分层。候选绑定模型、tokenizer、评测数据、采样参数、评分规则和审核记录。先定门槛再开盲测。单项不达标保留上一版本，最终集不参与挑模型。
5. **可复现流水线。** 扩展 [tests/test_launch_text.py](../../tests/test_launch_text.py) 至有固定资源的小模型端到端验收。分别验证真数据预检失败、首个门槛拦截、合法晋级、跨段恢复、最终加载。独立测试双重失败不能覆盖旧产物。短批训练不代替长程验收。发布候选必须有数据和模型身份、训练日志、跨阶段恢复结果和独立质量报告。

### P2　只做有可测收益的优化

- 先修 `tests/test_training_stats.py:24` 的配置替身并加真实 `GPTConfig` 对照。核实 `model_stats.py:estimate_flops` 对 GQA、滑窗、特殊头宽及稀疏路径的估算边界。没有公式的变体显示未测。
- 在 `scripts/bench_train_segments.py`、`scripts/bench_attention_ab.py` 及 `eval/infer_bench.py` 分别测分块 CE、稀疏监督投影、重算、编译、图与缓存。固定数据和顺序、模型、初始参数、dtype、后端、微批、全局批、T、卡及预热。用 CUDA Event 和同步边界记录有效目标/s、输入 token/s、峰值分配/保留、延迟分位、CPU/GPU 利用率和总墙钟。先核首步、完整梯度、更新、恢复和生成，再比较多次稳态区间。
- 对 `nanochat/continuous_batch.py:_gather_cache` 所在模块的同位置合批复制做显存流量抽样，若成为瓶颈再考虑页池和连续调度。验证取消、共享前缀、跨请求隔离、失败回收、滑窗不读旧页。针对外部权重交付先做可重载转换及量化前后的同一任务协议，不能用文件变小替代加速证明。

### P3　有明确假设才实验

先用相同有效 token 和同墙钟两种口径对比 GQA、MLA、GDN、DSA 和混合方案，记录索引召回、长距检索、短任务回退和训练稳定性。FP8、MXFP4、MuonClip、投机解码、复杂 RL、跨模型路由分别立项。一个变体未超过同预算基线且增加维护成本时，保留隔离实验或停止维护。A800/A100 的正式计划不依赖这些可选优化全部可用。

## 三、可缩减项与不建议删除的代码

|位置|处置与移除条件|
|---|---|
|`scripts/post_train.py` 与 `scripts/stage_train.py`，多个损失及评测实现|先明确损失按序列还是目标计量、参照和掩码是否相同，统一底层数值与验证函数。保持历史命令和元数据可读，双实现同批对照通过后再删重复逻辑。|
|`nanochat/attention/index_reuse.py:select_indices`|当前主要由研究测试使用，和 DSA 内置刷新逻辑分开。若没有调用需求，移动到实验区。禁止将其测试当作生产索引缓存已接入的证据。|
|`nanochat/gdn.py`、`qsa.py`、`dsa.py` 及薄评测转发层|是兼容导入。先查外部入口和旧加载，再决定弃用周期。现在无需删除。|
|旧试验参数、历史环境、重复启动逻辑|保留独立基准及迁移说明，不将 git 版本提取脚本当作当前训练依赖。先验证无调用、无快照字段约束再移除。不要叠加第二套 Trainer、数据游标或优化器所有权。|
|依赖|核 `pyproject.toml` 的 data extras、`data/requirements.txt`、独立审计器依赖和环境锁。为 FA2、FLA、XLS 测试分别声明适用环境。可选训练依赖应延迟加载，不能因某实验缺包阻断基础 CPU 路线。|

没有在本轮删除上述代码。P0、P1 均应在与本轮相同的本地负例上先失败再通过，并保留原容差、失败状态与历史样本。
