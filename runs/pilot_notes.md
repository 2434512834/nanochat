# WSL 小规模验证

[实测记录](pilot_results.json) 包含 12 组校正预算后的训练结果、数据计数和 22 项评测的缺项清单。
单张 RTX 4060 Ti，单种子，词表 1024，每次验证预算仅 4096 tokens。最大预算误差 5.55%。
完整网格要求 16、24、32、40 层和 32768 词表，合计目标 5.6×10²⁰ FLOPs，尚未运行。
小网格的 BPB 拟合无法支持规模外推。

| 层数 | 48.4 GFLOPs | 96.8 GFLOPs | 193.6 GFLOPs |
|---|---:|---:|---:|
| 2 | 3.6962 | 3.4701 | 3.2044 |
| 3 | 3.9759 | 3.8062 | 3.5286 |
| 4 | 4.0173 | 3.9783 | 3.8154 |
| 5 | 4.0255 | 4.0097 | 3.9585 |

开发探针另用 3 层、50 步、2048 上下文的小模型。语言指标共用 512 条验证文档。
C-Eval 仅使用逻辑验证子集，GSM8K 使用本地训练分区前 200 条作为开发探针。
这些样本不应用作正式保留集。未读取最终保留集，未晋级。

## 复现

使用 WSL 中已安装 PyTorch、PyArrow 和项目依赖的 Linux 环境。下列路径变量指向本地语料。
Base 按文件名排序留出最后一个分片，LCCC 使用已有 train 和 val。
中训知识和长文取自 KdConv，数学、代码、逻辑等使用合成样例，不能代表真实工程语料质量。

```bash
python -m scripts.prepare_formal_data --base "$CLIMBMIX" --dialogue "$LCCC" --kdconv "$KDCONV"
export NANOCHAT_BASE_DIR="$PWD/outputs/new-pilot"
export OMP_NUM_THREADS=2 WANDB_MODE=disabled
python -m scripts.tok_train --dataset-path data/base --vocab-size 1024 --max-chars 1000000 --doc-cap 10000
python -m scripts.scaling_law runs/pilot_scaling.json --execute --output "$NANOCHAT_BASE_DIR/grid"
python -m scripts.formal_plan --depth 16 --attention dsa --cpt-ep 2 --output "$NANOCHAT_BASE_DIR/ep.json"
```

分片配方涵盖索引器、七阶段 CPT、冷启动、联合 RLVR、Agent 和自我提升中的离线蒸馏。
索引器各进程使用相同文档，保持每步一篇文档的训练约定。原生 Base 和 SFT 也支持分片。加载与初始化时仍会短暂持有完整模型。
独立生成和评测会临时聚合完整专家权重。两进程 CPU Gloo 测试无法衡量多卡 NCCL 加速比。

## 离线工程任务

```bash
python -m scripts.repository_task nanochat/agent/examples/repository nanochat/agent/examples/repository.json "$NANOCHAT_BASE_DIR/task.jsonl"
```

只使用可信的任务定义和审核过的 UTF-8 文件清单。清单中不得包含密钥。模型只能修改 editable 中的路径。
公开命令由 build.argv 指定。最后一次修改后必须通过公开测试。提交时在独立临时目录中运行 goal.build.argv，核对退出码及预期输出。
隐藏命令和预期结果保存在训练端任务文件中，不能将整个任务文件发送给模型。
沙箱依赖 Linux bubblewrap 和系统预装工具，禁用网络，临时盘 128 MiB，墙钟上限 15 秒。
不支持在线安装依赖、完整系统服务或超出限额的大型构建。隐藏命令测试不能保证抵御恶意提交对同一进程的干扰。


## 原生分片与扩充语料验证

WSL 双进程 Gloo，4 个路由专家，Top-2，每个进程持有两个专家。
Base 和原生 SFT 各运行两步。SFT 从 Base 第 2 步加载两个优化器分片，两个阶段都通过 resume 完整性检查。
模型存放在 outputs/scale-pilot/{base_checkpoints,chatsft_checkpoints}/nativeep。
分片前仍有初始化峰值。原生分片训练须禁用周期生成、CORE、ChatCORE 和单卡图优化。
正式网格 12 组预计共 459915 步，120563957760 tokens，未实训。单组小规模 CUDA 实验完成后，使用 --resume-grid 验证了结果复用。

下列命令在新输出目录中使用。CHAT_ROOT 指向含 math_corpora 和 datasets 的本地数据根目录，OASST_DATA 指向 OASST2 的 data 子目录。

```bash
python -m scripts.reviewed_mid "$OASST_DATA" --specialist "$CHAT_ROOT" --output data/mid_specialist
python -m scripts.formal_plan --depth 16 --attention dsa --expert-processes 2 --specialist-mid --output outputs/ep-specialist.json
```

保留原始训练及验证分区。新增 OASST2 1931 条，PRM800K 人工验收数学训练数据 4328 条，
SmolTalk 中文代码 16272 条、推理 6372 条。后两项按来源评分和内容规则筛选，含生成数据，尚未逐条执行代码或验证推理。
训练前需按实际来源核对许可及基准污染。新配方通过十阶段分区检查，不保证语义近似样本完全隔离。

扩展开发评测使用原 devprobe，52 个 C-Eval 科目验证分区共 1346 条，
剔除答案冲突的同题两条，余下 1344 条。GSM8K 仍是同一训练分区探针。
分别见 outputs/scale-pilot/dev52c/report-ceval.json 和 report-gsm8k.json。
该模型未使用新增语料训练。此处不报告正式基准成绩。

## 大型离线依赖

把可信构建所需的固定源码放在 bundle 的 project/，Python 依赖放在 python/，可执行工具放在 bin/。
使用 nanochat.agent.repository.bundle_digest 对准备好的目录计算摘要，将目录以摘要命名，放入
NANOCHAT_BUILD_BUNDLES 指向的只读仓库。任务 build.bundle 与 goal.build.bundle 都填同一摘要。
额外目录不允许符号链接或设备文件，不能包含秘密或隐藏答案。可编辑文件仍由任务清单提供，与固定源码路径互斥。
每次构建都重新校验内容，临时盘限额 2 GiB，单进程地址空间 4 GiB，墙钟 150 秒。
当前只测试了 Make 和 Python 依赖。其他工具链须自行预装并验证兼容性。
