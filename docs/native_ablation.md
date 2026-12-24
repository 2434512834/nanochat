# Native 单组件消融与研究模块隔离

## 修改前记录

基线 31e2930e1b3369a477deff0ea391c583f2e4c2db，main 和 origin/main 一致。工作树只有既有未跟踪实验与备份。已读 regression-audit-policy、ampere_quality、pruning_validation、text_lab_validation。上次 plain 同时关闭四项混合，无法单独归因。A100 单卡 Linux 原 Python 3.11.10，沿用独立环境、原合成数据和分词器，不运行本地项目代码。

1. training_cli → base_train → native 模型初始化或恢复 → 优化器分组、训练及保存。每次固定一项中性值，禁止恢复时变更或覆盖已有参数。用相同预算和三种种子对照原记录，检查起始权重、有效目标、BPB、吞吐、更新和断点续训。
2. attention_class → AttentionBase / GatedMLA → GPT 初始化、前向、KV、统计，Block → 跨层残差和诊断。将独立实验实现改为按需加载，保留旧权重名称和原生 GDN、KDA、MLA、Qwen 门。检查公共路径依赖、旧模型加载、门控梯度、缓存、重算和数值一致性。
3. evidence_train 和 text_skills 检查新旧配方和归档边界。保留复现及恢复能力。主要风险是误停必要门、参数错组、冻结丢失、改变随机数消耗、训练与缓存不一致。以旧快照权重对照、CPU/CUDA 定向测试、真实入口和哈希核对验收。

## 1. 修改摘要

- 新增 BASE 专用的 `--native-ablation` 参数，一次中性化一个组件。初始化逻辑和计算图保持原样，把对应系数固定在中性值，并从优化器排除相应参数。该方式用于比较训练效果，不能测量删去算子的节省量。
- 实验性输出门、跨层残差、注意力残差、可学习残差、多流残差及门控诊断在 `nanochat/experiments/` 按需加载。常规 native 和 plain 不加载该包。保持原参数键名，旧配置选中相应实验时仍能构建。每个前向有独立的跨层状态，普通前向不分配历史列表。
- `AttentionBase.project_output` 保留常规投影，显式门控子类和 GatedMLA 才执行对应 sigmoid。Qwen4 的 StreamGate 及 GDN、KDA、DSA 自带门保留。普通更新诊断仍在 update_diagnostics，旧门控诊断导入名转发到实验模块。
- 动作、状态和表达控制适配器在原目录标为归档，保留旧测试和调用路径。证据余弦辅助权重已从推荐配方与 CLI 帮助撤下，旧命令仍可复现、恢复。未改学习率调度、证据和复制任务、长文配对评测及旧模型。
- 候选生成的投票、首个、最后一个、验证器选择已有统一入口 `reasoning.scaling._best_sample`。给定回答的似然排序还需要处理前缀、长度、分差和已通过检查的草稿，因此保留 `reasoning.phrases.rank_replies`。没有继续扩展初始化、QSA 和专用预测头。

## 2. 影响范围与复现

只影响主动选择实验的 BASE 训练和旧实验模型的实现位置。未配置消融时省略该训练记录键，不改默认模型摘要。恢复时由 user_config 取回选择，显式指定不同组件或检查点系数不满足中性值时停止。模型仍是 native，另起一个后训练任务时不会自动延续 BASE 的冻结策略。

| 参数值 | 固定值 | 停止更新 |
| --- | --- | --- |
| smear | 0 | smear_lambda 和 smear_gate.weight |
| backout | 0 | backout_lambda |
| resid | 1 | 每层 resid_lambdas |
| x0 | 0 | 每层 x0_lambdas |

使用 [上一轮 A100 的 BASE 设置](ampere_quality.md#架构实验)。ROOT 指向云端验证目录，NANOCHAT_BASE_DIR 指向具备同一分词器的新输出目录，DATA 为相同合成数据目录。各实验必须使用独立标签。下面给出一组命令，分别替换种子和组件即可。对照组去掉最后的消融参数并换新标签。

```bash
arch=native
mb=4
s=42
comp=x0
tag=single-$s-$comp
python -m scripts.base_train --device-type=cuda --gpu-model=auto --compute-dtype=bfloat16 --embedding-precision=C \
  --attention=gqa-4 --attention-backend=sdpa --text-profile=$arch --model-type=dense \
  --ffn-activation=swiglu --ffn-expansion=2.667 --window-pattern=L --max-seq-len=512 \
  --depth=4 --aspect-ratio=128 --head-dim=64 --device-batch-size=$mb --total-batch-size=4096 \
  --dataset-path="$DATA" --model-tag=$tag --num-iterations=64 \
  --timing-warmup-steps=4 --eval-every=16 --eval-tokens=8192 --core-metric-every=-1 \
  --sample-every=-1 --warmup-steps=2 --save-every=32 --packing-buffer-size=64 \
  --independent-documents --no-mtp --fused-ce=off --cuda-graph=off \
  --compile-projection=off --compile-rmsnorm=off --run=dummy --model-seed=$s \
  --native-ablation=$comp
```

## 3. 历史 Bug 防复发检查

| 风险 | 执行情况 |
| --- | --- |
| CUDA 异步及生命周期 | 单卡 BF16 训练，未测多流竞态和 CUDA Graph |
| 数值稳定性 | 每次检查 64 次更新的损失有限、权重变化有限，FP32 旧实现比对 |
| 训练正确性 | 检查中性值、入组、监督数、更新及 BASE 恢复，未跑完整后训练 |
| 生成与边界 | 定向推理和缓存测试，未评测开放式生成质量 |
| KV、注意力与服务 | 分块、合批和门控测试，外部内核另列 |
| 检查点与恢复 | 校验清单、发布 ID、优化器、数据游标、随机数和错误配置拒绝 |
| 数据与分词 | 复用原分词器和合成数据，未改采样器，不推断真实语料泛化 |
| 分布式与优化器 | 单卡真实训练和 CPU Gloo 专家回归，未测多卡 NCCL |
| 性能及维护 | 相同 token 预算，记录稳态吞吐、显存及进程用时，核对默认导入 |

## 4. 发现与处理

| 级别 | 风险 | 处理及回归 |
| --- | --- | --- |
| P1 | 续训若重新初始化被消融系数，会覆盖已有状态 | 校验保存值，禁止跨组件恢复，真实 CLI 负例 |
| P1 | 共享注意力直接去门会改变 GatedMLA 和已保存的输出门模型 | 保持原投影顺序、权重名称与初始化，检查旧版对照 |
| P2 | 单层 midpoint 模型没有 Backout，容易把无效果的配置当消融 | 增加显式拒绝和定向测试 |
| P2 | 诊断依赖和跨层状态进入普通执行路径 | 延迟导入并检查新进程中的模块集合 |

## 5. 执行记录

云端 Linux，A100-SXM4 40 GB，驱动 535.216.03，原 Python 3.11.10，项目独立环境 PyTorch 2.9.1+cu128。离线、单线程、关闭 torch.compile。基线和消融使用同一台卡。运行时未更换系统 Python。按用户要求未运行本地 WSL。

```bash
python -m pytest -q -rsf tests/test_native_ablation.py tests/test_update_diagnostics.py tests/test_gate_ablation.py tests/test_plain_profile.py tests/test_text_lab_routes.py tests/test_model_config.py tests/test_expert_upgrade.py tests/test_text_evidence.py tests/test_evidence_training.py tests/test_qwen4_residual_parity.py tests/test_research_modules.py tests/test_attention_upgrades.py tests/test_vendor_attention.py tests/test_continuous_batch.py tests/test_ampere_quality.py tests/test_kv_cache_gpt.py tests/test_ffn_registry.py tests/test_text_skills.py
python -m pytest -q -rsf tests/test_native_ablation.py tests/test_launch_text.py tests/test_formal_plan.py
python -m pytest -q -rsf tests/test_text_refinement.py tests/test_text_refine_entry.py
```

第一组 244 通过、2 跳过。第二组 51 通过，第三组 8 通过（另有 9 个子测试通过）。第二组含新增单层拒绝测试，扣除 5 个重复用例共 **298 通过，2 跳过，0 失败**。外部 FA2 包及 FA3 离线内核不可用，跳过的是对应的 KV 测试。首次收集时缺少部分测试文件，补齐后执行。云端与本地 17 个改动源码和测试文件的最终 SHA256 清单摘要均为 `a96969364f7bc562393c613f91feb80b9c4cf67d78699aca4d2fb5ea31c5c070`。本地 git diff --check 通过。

云端验证目录 `/hy-tmp/nanochat-check.98DGH8EX` 保存 singlecheck.log、abmeans.log、gold-compare.log、compare-isolate.log、gatepytest.log、gate3.log、gate4.log 和 gate-final.sha256。消融与隔离在两个代码副本运行，避免训练过程中切换实现。

## 6. 数值与恢复

复用上一轮的 3 份 native 基线。本轮新增 12 次单组件训练。对每个种子，逐项检查第 0 步除指定系数以外的权重与基线一致，指定系数在第 64 步仍保持中性值。核对模型配置摘要、语料及验证指纹、分词器、精度、验证协议、数据游标和批次。每次 262144 个输入 token，250140 个有效目标，重复模板中文验证集仅 16 篇、7750 字节。每行最后两列按同种子与 native 配对，BPB 越低越好。

| 组别 | 42 | 43 | 44 | 平均 BPB 差 | 变差次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| native | 0.117843 | 0.124116 | 0.115329 | 0 | — |
| 无 Smear | 0.120061 | 0.120784 | 0.117801 | +0.000453 | 2/3 |
| 无 Backout | 0.128145 | 0.127602 | 0.121880 | +0.006780 | 3/3 |
| 无 Residual Lambda | 0.120174 | 0.120381 | 0.117867 | +0.000378 | 2/3 |
| 无 X0 Lambda | 0.135766 | 0.139278 | 0.140072 | +0.019276 | 3/3 |

各步记录的损失有限。每次 native 更新 35 个张量，Smear 组 33 个，其他消融 34 个，消融组权重总变化 L2 为 69.71 至 93.91。专项测试检查门控梯度、增益分位数与实际更新。64 步训练未逐步采集全模型梯度范数。

- 用隔离前保存的十组 CPU FP32 参考，在隔离后比较配置摘要、初始权重、两步 AdamW 后的 logits、梯度、权重和矩阵参数量，误差容忍为零。覆盖默认、plain、注意力输出门、两种跨层连接、四种非标准残差、输出门加 learned。
- 对种子 42 从第 32 步的 X0 消融恢复到第 64 步，省略参数可正确恢复。校验独立发布 ID 后，模型和优化器分别 38 和 127 个叶项一致，验证 BPB、数据游标、配置和随机数状态相同。指定冲突的 smear 返回退出码 2。
- 隔离后重新运行种子 42 的 native 和 plain 各 64 步，与上次完整模型及优化器、数据游标、配置、验证 BPB 和随机数状态一致。没有修改旧检查点。

## 7. 性能对照

单卡 A100，4 层、宽度 512、GQA-4、SwiGLU、序列 512、微批 4、全局 4096 token、独立文档、BF16、SDPA，前 4 步不计入稳态。下表为三种种子的中位数。原对照每 64 步计划保存，消融每 32 步计划保存。两者均每 16 步验证。

| 组别 | 有效 token/s | 峰值分配 MiB | 进程用时，秒 |
| --- | ---: | ---: | ---: |
| native | 47185 | 582.94 | 24.528 |
| 无 Smear | 52177 | 582.84 | 24.540 |
| 无 Backout | 48973 | 582.94 | 24.872 |
| 无 Residual Lambda | 48707 | 575.81 | 24.655 |
| 无 X0 Lambda | 46760 | 582.94 | 25.862 |

隔离前后重跑种子 42，native 输入吞吐 47420 → 50455 token/s（+6.4%），峰值 582.94 MiB 不变，耗时 25.042 → 25.698 秒（+2.6%）。plain 为 52703 → 51603 token/s（−2.1%），峰值 572.20 MiB 不变，耗时 23.558 → 25.481 秒（+8.2%）。复跑期间有并行测试且未重采 CPU 和 GPU 利用率。各组执行时段不同，未证明隔离有稳定加速或减速。

## 8. 结论

**PASS WITH LIMITATIONS**。维持正式入口默认值。X0 和 Backout 对这组短训的贡献方向一致，Smear 与 Residual Lambda 的净差小且种子间有反向结果。四项一起去除的影响远大于各单项差值之和，单因素试验无法确定交互来源。不能据此推出在真实中文写作、推理或长文上的质量结论。未复验 A800、跨卡、NCCL、图捕获、外部 FA2/FA3、长上下文及长期正式训练。
