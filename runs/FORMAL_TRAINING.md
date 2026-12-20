# 正式规模实验与训练

以下命令在项目根目录的 WSL Linux 中执行。模型配置和测量口径见 scripts/model_scale.py，所有规模数字均为形状推算。正式训练默认关闭 N-gram Embedding。

## 规模实验

```bash
.venv/bin/python -m scripts.scaling_law runs/formal_scaling.json --estimate --output out/scale
.venv/bin/python -m scripts.scaling_law runs/formal_scaling.json --execute --output out/scale
```

第一条仅构建 meta 模型，第二条启动 12 次独立训练，需要已有分词器、训练和验证数据、全新输出目录。预览词表为 32768，实际训练使用分词器词表。4 个深度和 3 档 FLOPs 预算共用相同的 MHA、SwiGLU、批量和数据设置。FLOPs 是估算值，不能替代实测时间。active_matmul_params 仅计入每 token 使用的线性矩阵权重，排除未选专家和词表查找。

summary.json 中 frontier 仅在同档至少两个试验的实际估算量与目标偏差不超过 1% 时选出最低验证 BPB。dense_bpb_forecast 对稠密模型用 6ND 近似拟合验证 BPB，extrapolated 表示建议规模超出观测区间。拟合不可靠时查看 forecast_unavailable。不能用这些结果直接预测 MoE、DSA 或 CSA2 的任务准确率。拟合不会自动改写正式配方。

## 两种训练计划

```bash
.venv/bin/python -m scripts.formal_plan --depth 32 --attention dsa
.venv/bin/python -m scripts.formal_plan --depth 32 --attention csa2 --cpt-ep 8 --output runs/local_moe.json
.venv/bin/python -m scripts.formal_plan --depth 32 --attention dsa --compute-dtype=bfloat16 --output runs/local_bf16.json
```

训练计划支持深度 16、24、32 或 40。可用 `--steps` 指定基础训练更新次数。使用 `--output` 时生成新文件，命令本身不启动训练。默认 32 层的 DSA 配方已保存为 runs/formal_cycle.json。两种架构都默认使用原有单路残差。可追加 `--residual-mode attention-gated` 开启带门控的跨层注意力，或用 `--residual-mode streams --residual-streams 4` 启用四路残差。

`--compute-dtype=bfloat16` 或 `--compute-dtype=float32` 为生成配方中的各训练阶段显式设置计算精度。直接调用 `base_train`、`indexer_train`、`cpt_train`、`chat_sft`、`distill_train`、`rlvr_train`、`chat_rl` 或 `chat_dpo` 时也可传同名参数。若在配方中单独设置 Indexer，使用该阶段的 `compute_dtype` 字段，其余训练阶段使用 `args`。自动纠错训练使用 `self_improve.compute_dtype`。需要 DPO 时，在配方中增加 `dpo` 阶段并指定训练与验证偏好数据。

- DSA 使用 Top-128 和分差裁剪。独立索引训练阶段从 512 降至 128，LM 损失权重 0.2，验证集稀疏注意力质量下限 0.5。
- CSA2 启用可学习池化，跳过 DSA 专用索引训练。--cpt-ep 8 将基础架构改为 64 个路由专家、Top-4、一个共享专家和两层前置稠密层。七个 CPT 阶段使用 8 进程，每进程持有每层 8 个路由专家及对应优化器状态。基础训练、SFT、RLVR 和推理仍使用完整模型。不要把 CPT 并行度当成全流程并行度。

## GDN 的 Muon 基准

GDN 的正式训练对照采用三个独立的 Q、K、V 权重矩阵，每个矩阵按自己的形状执行 Muon 更新。可运行的原生 GDN 对照见 [A22 基准脚本](../outputs/a22_gdn_muon/benchmark.py) 的 `separate` 组。当前正式配方采用 DSA，GDN 训练入口目前只提供融合 QKV 权重。

融合 QKV 的 `whole`、`projection`、`head` 保留用于实验。A22 实测显示三种融合模式均与独立 Q/K/V 更新存在差异。[A22 审计结果](../outputs/a22_gdn_muon/audit.md)

## 数据与训练

data/formal 已附 32 组流程验证样本。可用以下命令生成另一份。替换正式训练数据后同步修改配方中的路径和 indexer.steps，索引阶段每篇文档对应一次更新。

```bash
.venv/bin/python -m scripts.formal_curriculum data/new-formal --groups 128
```

训练前需要准备 data/base、data/dialogue 和 runs/mid_training.json 引用的 data/mid 语料。附带的合成题、回放样本和工程任务只适合验证流程。正式训练应替换为独立且足够多样的数据。大规模运行前先用小模型核定初始门槛和成本，尤其是每步能力保持检查涉及模型与优化器备份。

```bash
.venv/bin/python -m scripts.stage_pipeline runs/formal_cycle.json
```

训练流程包含 tokenizer、base、可选索引训练、七阶段中期训练、SFT、八技能推理冷启动、联合 RLVR、Agent 工程任务和自动纠错。每个回放窗口为 8 次更新，四个保留领域各有一次固定机会，其余按退化压力抽样。联合 RLVR 优先训练数学，随后均衡采样，并按任务表现动态调整。总体准确率和四个领域必须分别达标。工程 Agent 使用隔离的函数执行和虚拟项目文件系统，提交前必须重新通过公开测试，并另过隐藏测试。自动纠错仅重试训练样本，mining.json 记录纠错任务数、通过数及 token 用量。

运行结束后使用 [严格评测说明](../eval/STRICT.md) 完成独立开发集选模和最终保留测试。训练期 best.json 不等同于最终选模结果。
