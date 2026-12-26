# 预训练入口与 22 个生命周期环节

## 范围与基线

**PASS WITH LIMITATIONS**。本页按 ce3656f 及本轮实际代码核对入口。单卡微型验证见
[MID](10_MID_TRAINING.md)、[SFT](11_SFT.md) 和 [回归记录](../../实验报告/专项测试/23_REGRESSION_RESULTS.md)。
其余条目仅指明已有入口与缺口。没有执行正式训练、100～500 步试训练、分布式验证、盲测或发布。
原正式 BASE 为 32 层、窗口 2048、全局 262144 个输入位置、131072 次计划更新，
总计 34,359,738,368 个计划输入位置。扣除掩码、填充、无效监督与重试后才可统计实际有效监督。

## 命令约定

在 Linux 仓库根目录用已激活的 Python 环境执行。下文的 shell 变量都应绑定已审核输入或全新输出目录。
先执行只读计划与数据检查。以下函数只是命令定义，调用 `start_cycle` 或 `resume_cycle` 都会启动训练。
本例显式选择无额外教师的路径。需要 KD 时将 `--no-teacher` 改为经核验的
`--qwen4-teacher "$TEACHER"`，新增偏好阶段使用 `--dpo "$PAIR_TRAIN" "$PAIR_VALID" "$PAIR_STEPS"`。
原正式对话版可去掉 `--sft-local-recipe`。改变任何训练参数必须另选新目录。

```bash
cycle() {
  python -m scripts.launch_text a800 --run-dir "$RUN" --no-teacher \
    --mid-budget "$MID_BUDGET" --sft-local-recipe "$FROZEN" --exact-view "$@"
}
start_cycle() { cycle --run; }
resume_cycle() { cycle --run; }
inspect_parent() {
  python -m scripts.inspect_checkpoint --run-dir "$RUN" --stage "$PARENT_STAGE" \
    --model-tag "$PARENT_TAG" --step "$PARENT_STEP"
}
restore_parent() {
  inspect_parent && python -m scripts.stage_pipeline "$ROLLBACK_MANIFEST"
}
```

`RUN` 是新一轮目录，`MID_BUDGET` 是七段实测预算，`FROZEN` 是与该轮 tokenizer 一致的冻结配方。
`cycle --stage-data` 仅建立或验证数据视图。`--exact-view` 只和 `--stage-data` 或 `--run` 共用。
不要求精确视图的离线计划检查如下。

```bash
python -m scripts.launch_text a800 --dry-run --no-teacher --mid-budget runs/mid_coverage.example.json
python -m scripts.launch_text a800 --check --no-teacher --mid-budget "$MID_BUDGET" --sft-local-recipe "$FROZEN"
```

晋升失败时先读取 `decision-*.json` 和 `promoted.json`，停止向后传递失败候选。
`PARENT_STAGE`、`PARENT_TAG`、`PARENT_STEP` 来自最近一次批准的记录，检查输出须与其 ID 相同。
`restore_parent` 仅适用于已另行准备的 V1 原生阶段清单，清单的 `source` 须绑定此父模型，
每个 `output_dir` 都使用新路径并保留门禁。它会开启新分支训练。V2 正式训练不允许直接替换已冻结的历史计划。
没有合法回滚清单时仅执行 `inspect_parent` 并保留旧指针。不要删除、更名或改写旧权重。

## 生命周期矩阵

表中 V2 统一启动命令为 `start_cycle`，恢复命令为 `resume_cycle`。仅在同计划、同来源、同硬件合同允许时恢复。
V2 回滚指停止晋升并执行 `inspect_parent`，原生阶段可按上述条件用 `restore_parent`。
各命令的参数在下方给出。可选阶段需在生成计划前选定。重启不允许临时跳过失败门禁。

| 环节 | 启动或实际入口 | 恢复、回滚与缺口 |
|---|---|---|
| 01 数据接入 | `read_sources` 和 `scripts.prepare_formal_data` | 源文件和切分须复核，重跑只接受相同已有文件，回滚重新指向上个输入版本 |
| 02 数据质量 | `validate_sources`、`audit_base` | 重新生成或逐字比对报告，异常停止接入，抽样不证明全量合格 |
| 03 清洗 | `clean_sources`，规则由转换 YAML 指定 | `reuse_sources` 复核现成转换。改规则须用新目录，旧版本保留 |
| 04 去重和污染 | `find_duplicates`、`verify_splits`、`cycle --stage-data` | 重新核验完整清单和人工决定，未完成近重复复核时暂停。精确去重不足以排除语义重写 |
| 05 配比 | `freeze_sft`、七阶段采样权重和 BASE 源配置 | 冻结源与分词摘要，重放失败时回到已核验版本，不同时修改数据与模型 |
| 06 Tokenizer | V2 调用 `scripts.tok_train`，独立入口 `train_tokenizer` | 复用同指纹目录，轮次起点验中英混合往返。改词表需新计划，禁止把新 tokenizer 插入旧链 |
| 07 编码与 Packing | V2，BASE 数据加载器与 SFT packer | V2 恢复游标、已提交曝光、RNG，错位时回滚父模型。没有独立训练更新 |
| 08 BASE | V2 进入 `scripts.base_train` | `--resume-from-step` 由流程注入。检查 BPB、Token 及更新。首阶段失败无上级模型可晋升 |
| 09 MID | `mid_train.compile_plan` 展开七段，见 [MID](10_MID_TRAINING.md) | V2 或独立 `python -m scripts.mid_train "$MID_SPEC" --execute` 原命令重入，保留上一批准阶段 |
| 10 CPT | V2 或 V1 的 `scripts.cpt_train` | V1 `python -m scripts.stage_pipeline "$CPT_MANIFEST"` 原命令续跑。显式 CPT 与整组 MID 互斥 |
| 11 SFT | V2 `scripts.chat_sft`，见 [SFT](11_SFT.md) | V2 复核父代、配方、提交数和终评。固定正步数与单轮配方分开配置 |
| 12 推理冷启动 | V2 `cold_start` 映射到 `scripts.distill_train` | 必须有 SFT 父代和验证门禁。仅在计划中明确删除该阶段时跳过 |
| 13 知识蒸馏 | V2 可选 `distill`，支持指定教师包或训练与验证对 | V2 校验教师清单、学生分词和监督。替换教师须新计划 |
| 14 偏好训练 | V2 可选 `dpo` 映射到 `scripts.chat_dpo` | V2 验证偏好损失，不允许把偏好数据当作 SFT 配方 |
| 15 奖励模型 | V2 的 `reward` 字段或独立 `fit_reward` | 复用已核验奖励头。无中途精确恢复证据，失败用新输出重拟合，不提升策略 |
| 16 RLVR | V2 `rlvr` 或 `joint` 映射到 `scripts.rlvr_train` | V2 保留活跃轨迹、预算和验证门禁。可选择不加入该阶段 |
| 17 Agent RL | V2 `agent` 注入 `--require-agent-steps --verifier=mixed` 后走 RLVR | V2，不把仅有最终答案的样本算作工具轨迹。与独立 agent 程序区分 |
| 18 对齐 | 由偏好、奖励、RLVR 及评测组合 | 各自按 V2 恢复与回滚。没有单独名为 alignment 的 V2 训练阶段 |
| 19 持续学习 | V2 `continual_config` 传入各训练入口，可叠加 `self_improve` | 复核回放来源、漂移和重试。自我改进失败保留原候选，新尝试使用独立目录 |
| 20 评测 | V2 阶段门禁或 `probe` | 绑定模型、题集与摘要，失败停止晋升。终测隔离，不能用终测调参 |
| 21 晋升 | 训练期 V2 加独立 `select_candidate` | 只读核对冻结选择，已锁定目录禁止继续训练。失败回到先前已批准服务版本 |
| 22 导出 | `export_config` 导出经核验的配置 | 输出文件独占创建，失败保留旧版本。配置导出不包含完整可部署模型包 |

```bash
read_sources() { python -m data.cli inspect --config "$DATA_YAML" --dataset-path "$RAW"; }
validate_sources() { python -m data.cli validate --config "$DATA_YAML" --dataset-path "$RAW"; }
clean_sources() { python -m data.cli convert --config "$DATA_YAML" --dataset-path "$RAW" --output-dir "$CLEAN" "$@"; }
reuse_sources() { clean_sources --reuse-existing; }
find_duplicates() {
  python -m data.cli verify --dataset-dir "$DATASET" --reject-cross-split &&
  python -m data.cli near-duplicates --dataset-dir "$DATASET" --full-scan
}
verify_splits() { python -m data.cli split-audit --dataset-dir "$DATASET" --review-file "$REVIEW" --output "$AUDIT"; }
train_tokenizer() { python -m scripts.tok_train --dataset-path "$DATASET" --vocab-size 32768 --output-dir "$TOK"; }
audit_base() { python -m scripts.pretraining_audit --dataset "$DATASET" --tokenizer "$TOK" --context 2048 --output "$BASE_REPORT"; }
freeze_sft() { python -m nanochat.local_recipe "$MIX_SPEC" "$FROZEN" --max-seq-len 4096; }
fit_reward() {
  python -m scripts.reward_train --source-dir "$PARENT_DIR" --source-step "$PARENT_STEP" \
    --kind pair --train "$PAIR_TRAIN" --validation "$PAIR_VALID" --output "$HEAD"
}
probe() {
  python -m eval.fixed_eval --checkpoint-dir "$PARENT_DIR" --step "$PARENT_STEP" \
    --suite "$SUITE" --suite-sha256 "$PINNED_SHA" --output "$PROBE_OUTPUT"
}
select_candidate() { python -m eval.strict "$RUN" select "$DEV_REPORTS" "$RUN/training.sha256"; }
export_config() { python -m scripts.export_model_config --checkpoint-dir "$PARENT_DIR" --step "$PARENT_STEP" --output "$CONFIG_OUTPUT"; }
```

每个变量均指向其同名实物。`DATASET` 是包含 manifest.json 的具体转换目录，
`CLEAN` 是输出根目录。保留 LCCC 回合时用 `clean_sources --preserve-turns`，重用时加相同标志。
`freeze_sft` 通过 `NANOCHAT_BASE_DIR/tokenizer` 加载分词器，必须与计划实际训练的一致。
`DEV_REPORTS` 为独立评测方产出的报告目录。`select_candidate` 会冻结选择，须在严格清单和评测协议核实后单独授权。
详细终测流程见 [严格评测](../../eval/STRICT.md)。

## 控制面缺口

V2 固定先 tokenizer 再 BASE，DSA 可有 indexer，MID 在其后展开。
正式计划的阶段顺序、依赖及门禁由 `training_cycle.validate` 和 `stage_pipeline` 共同限制。
`optional` 仅针对允许的后训练阶段处理质量回退。数据污染、契约不符和未完成的训练不可当作可跳过。
V2 各入口已有独立参数，但没有统一的 22 组优化器、预热、调度、停止和恢复设置。
例如 CPT 采用窗口累积及有效监督下限，有限 SFT 依照准入样本推进，RLVR 按轨迹和策略轮次记账。
现有数据转换、奖励拟合、阶段评测和导出也没有等同于模型逐步训练的完整断点契约。
统一任意编排、所有阶段精确恢复、正式数据污染排除和端到端发布验收仍受阻。
