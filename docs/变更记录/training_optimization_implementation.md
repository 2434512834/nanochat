# 训练优化实现与操作

## 3d4f8b6 复核后的增量

以下变更不新增训练开关。只在相应离线命令和本地冻结配方入口生效。原有参数、权重、模型与优化器保持不变。新增测试均在 `tests/test_training_optimization.py`。

|项目|已证实的缺口和改动|回归及回退|
|---|---|---|
|P0-02 监督审计|`scripts/audit_supervision.py` 的 audit 先判断记录类型，每行检查 ID、Mask 与区域对齐。保留 rejected 标记，增加 rejection_reason。拒绝样本才额外检查完整监督位置，合法样本维持原有路径|test_audit_rejections_are_local_and_distinguishable。旧消费者可忽略新字段。需恢复旧输出时仅回退该文件的本轮差异|
|P0-03/04 本地采样与曝光|`nanochat/local_recipe.py` 在 _records 以完整会话 Token ID 的 SHA256 联结等价表示。仍保留规范化消息哈希的等价关系。build 汇集所有别名的人工簇标注，冲突时拒绝。相同输入共用首个内容键，划分、上限、重复比例及提交分布按同一键计算|test_recipe_rendered_identity。无别名配方继续原样重放。有冲突的历史计划会拒绝，须查清来源并以新计划另开训练。仅为复核历史运行可使用原提交，禁止改写检查点|
|P0-05 评测矩阵|`eval/training_matrix.py` 用首个检查点的分词器检查整个题库的渲染提示。select 和 measure 共用 _prompt，答案不参与提示身份。后续检查点仍校验同一分词器|test_matrix_rejects_equivalent_rendered_prompts。回退该文件可重现原评分协议。单独调用 select 未传 tokenizer 时只检查原始消息及 ID|
|P1-03 离线调权|`nanochat/offline_mixture.py` 的 compare 在差值截断之前分别检查两侧有效位置的交叉熵。拒绝非有限值或负数，忽略位不影响统计|test_mixture_checks_individual_supervised_losses。停用差值实验改用核准的静态配方，无需修改训练器|

监督审计的 invalid_record 表示类型、角色、空回答或协议错误。zero_supervision 表示完整样本没有任何有效目标。prompt_too_long 表示给定容量内尚未出现监督位置。incomplete_reply 表示已出现监督位置，但首个完整回答未能放下。仍有完整前缀时沿用 complete_reply_prefix。坏记录会写入 JSONL，命令最终返回非零。此处处理的是可解析的 JSON 记录，文件语法损坏仍在读取时失败。

校验只覆盖传入的样本、划分及分词器。冻结配方检查整段会话，评测检查不含答案的完整提示。不同 Token 序列的近义改写仍需人工簇或外部去重。代码不会自动删除样本、纠正冲突答案或读取未传入的封存语料。相同归一化内容指向多个不一致的已登记内容键时会报告冲突并停止冻结。

## 原有入口与历史实验

[审计基线](../审计/training_optimization_audit.md) · [原始数值与复现命令](../../实验报告/训练性能与显存/training_optimization_benchmark.md) · [验收、风险和默认值](../../实验报告/模型与能力验证/training_optimization_acceptance.md)

各项按编号关联四份文档。下表列出现有能力、缺口、变更文件、机制、参数、测试及回滚。验收文档按同一编号给出正确性、质量、速度、显存、恢复、建议和局限。所有候选均需主动选择。对已经开始的任务，恢复时应保持原运行策略与数据不变。切换方案请使用独立运行目录。

|项|原有能力与实际问题|变更与配置|测试与回滚|
|---|---|---|---|
|P0-01 会话隔离|已有分段注意力与重置，默认关闭时可看到前文|experiments/packing_ab.py 比较关闭、仅隔离、隔离加重置。沿用 --isolate-conversations=1 和 --reset-conversation-positions=1|T1、T2、B1。新任务省略两项即恢复原默认|
|P0-02 监督|已有区域和全局分母，普通数据受 CLI 限制|scripts/chat_sft.py 允许普通 token_weighted，scripts/audit_supervision.py 逐列核对 worker 和打包。仅 --detail 输出全文和 Token 字节|T1、D1。省略权重与审计命令|
|P0-03 本地配方|内置 TaskMixture 可冻结，本地路径被拒绝|nanochat/local_recipe.py、scripts/chat_sft.py、scripts/chat_sft_offline.py、scripts/training_cli.py。--sft-sampling-recipe 自动识别 local-sft-v1|T1、D2。新任务去掉配方，用原数据路径|
|P0-04 曝光|有按阶段提交的统计，续块会被物理曝光数混淆|nanochat/local_recipe.py 在冻结前检查 caps 与 repeat_limits。nanochat/exposure_audit.py 与 scripts/base_train.py 按事务另存文档起点、重叠、续块和重试|T1、T3。取消本地配方，原汇总字段保持不变|
|P0-05 矩阵|原有分桶与固定题打分分散|eval/training_matrix.py、experiments/zh_matrix_suite.py。--run STAGE TAG STEP 可重复，--split 选择单一评测划分|T1、D3。停用独立报告脚本|
|P0-06 归一化|已有全局有效计数，无需再实现|tests/test_training_optimization.py 增加不同长度、局部全掩码、稀疏加权和重启比较|T1、T2。仅测试，无训练改动|
|P1-01 GAP|原先仅聚合更新抽样|nanochat/layer_monitor.py、scripts/base_train.py、scripts/training_cli.py。--gap-every N，单设备非 continual、--cuda-graph=off|T3、T4。新任务设为 0|
|P1-02 异常|原有非有限梯度检查，缺时序基线|同 GAP，20 次观测窗口、EMA、MAD 和连续 5 点增长告警。记录裁剪系数变化与最近验证 CE 差值|T3、T4。关闭 GAP，保留原非有限梯度处理|
|P1-03 配比|有有效 Token 校准，无参考模型差值|nanochat/offline_mixture.py、experiments/width_and_mix.py。freeze_next 接收参考和代理模型、质量布尔表、low/high/rate|T3、B2。改用人工或原校准配方|
|P1-04 长度|已有固定长度与阶段评测，缺同一次训练内切换|nanochat/length_warmup.py、scripts/base_train.py、scripts/training_cli.py。--length-warmup 解析步数或 Token，状态在 loop_state，严格重放策略在 training_schedule|T4、G1。新任务省略调度|
|P1-05 宽度|已有 AdamW 的宽度倍率，迁移性未证实|experiments/width_and_mix.py 组合三种宽度、两套 KV 规则与三个 LR。候选读出及矩阵 LR 除宽度比，词嵌入和输出 LR 抵消原相对平方根缩放|B2。实验局部生效，不发布候选权重|
|P2-01 投影 CE|已有分块重算与 softcap，重复投影有成本|experiments/projected_ce.py 标量在块内提前计算梯度，向量回退现有分块实现。支持固定权重和 -1，均值按有效权重和计算|T3、B3。原训练调度未变|
|P2-02 长文分词|已有整文 BPE 与批处理，无训练瓶颈证据|experiments/long_text_profile.py 测整文编码、队列等待、解码和首尾。experiments/summarize_optimization.py 汇总所有计时|B4。停止分析脚本即可|

## 外部注意力依赖和选择

[pyproject.toml](../../pyproject.toml) 与 [uv.lock](../../uv.lock) 增加 Linux x86-64 可选组 `fa2`，与 CPU 组互斥。源码包依赖信息来自 2.8.3，构建环境用 match-runtime 匹配 torch。遵循 [README 安装说明](../../README.md)，在 A800 上用 `--extra gpu --extra fa2`。回滚时新环境省略 fa2 并显式选用已验证的后端。已有运行继续使用原环境及模型策略。

项目根据 SM 版本在 [offline.py](../../nanochat/offline.py) 选择仓库。[上游 FA3](https://github.com/Dao-AILab/flash-attention#flashattention-3-beta-release) 针对 Hopper，A800 实测使用 [社区构建](https://huggingface.co/kernels-community/flash-attn3/tree/e29f138fc363b396e5d2706c8a5f6fa7d36f41e0/build/torch29-cxx11-cu128-x86_64-linux)。保留原有设备策略。连续注意力用 `--attention-backend=fa3` 可选社区内核。开启独立文档时，[GPT](../../nanochat/gpt.py) 对外部 FA2 构造变长偏移，FA3 选项下带文档掩码的计算使用分段 SDPA。不能把连续序列的加速比计入独立文档、DSA 或完整训练。

`tests/test_training_optimization.py` 增加变长 FA2 文档隔离测试。`tests/test_long_warmup_resume.py` 接受测试变量 `NANOCHAT_WARMUP_BACKEND=fa2`，在独立文档全窗口下请求确定性反传。默认仍验证 SDPA。两者均沿用原断点验收要求。

## D1 逐 Token 监督审计

```bash
python -m scripts.audit_supervision lccc "$LCCC" audit.jsonl --limit 128 --detail
```

可选 jsonl、reasoning、verifiable。默认容量 2049，行过长只保留完整 assistant 前缀。输出 sample_id、source_id、有效/忽略数、比例、截断原因。详细模式中 token_id 所在的当前列决定 loss_mask 和 region，target_column 指向预测它的前一列。忽略区 target_id 为 -1，loss_weight 为 0。跨会话 BOS 与 padding 不进入监督。字节级字词可能单独显示为替换符，token_bytes_hex 保留无损字节。原始文本中看起来像特殊标记的普通字符串用普通编码处理。非法角色、意外 BOS、空回答和不合法工具结构会报错。审计明细会含原始文本，仅在受控目录使用。

## D2 冻结、运行与恢复

将以下内容保存到新的 spec.json，环境变量 NANOCHAT_BASE_DIR 下应有 tokenizer 目录。NANOCHAT_TOKENIZER_SHA256 应绑定实际使用的 tokenizer.json。任务目录须有对应格式的 train 和 dev 文件，LCCC 使用 train 和 val。普通 JSONL 一行一个 messages 对象，可含 sample_id、task 和 domain。

```json
{"sources":[{"id":"lccc","kind":"lccc","path":"/hy-tmp/datasets/LCCC-Base/parquet/lccc_base","train_limit":32,"dev_limit":16}],"weights":{"lccc":1},"field":"source_id","seed":14,"samples":32}
```

```bash
python -m nanochat.local_recipe spec.json plan.json --max-seq-len=256
python -m scripts.chat_sft --sft-sampling-recipe=plan.json --max-seq-len=256 --num-iterations=-1 \
  --chatcore-every=-1 --isolate-conversations=1 --reset-conversation-positions=1 \
  --loss-mode=token_weighted --region-loss-weight=end=1.25 --attention-backend=sdpa
```

- field 可选 source_id、domain、task，一次选择一个配额轴。weights 为相对权重。先用最大余数取整，再按配额缺口交错，每轮按固定种子排列。冻结文件绑定实际纳入的 train/dev 快照、源路径、分词器、上下文、种子、索引和内容簇。数据版本可放在 source 的 version 字段。测试集不参与构建。恢复重新构建并严格核对，checkpoint 同时绑定配方与 packer 状态。内置 TaskMixture 路径保留。
- caps 的 sample_id、content、cluster 默认各 1。clusters 由审核后的规范化内容 SHA256 映射到相似簇，未映射时按精确内容处理，不会自动识别近义改写。repeat_limits 示例为 {"source_id":{"lccc":0.10},"task":{"copy":0.15}}。比例是组内同一内容除首次外的次数除以样本数。上限对完整冻结计划生效。配额冲突直接报告并拒绝，不自动放宽。贪心分配不保证找到所有可行解。
- 计划的 inputs 指各样本单独 shift 后的输入数。实际 local_distribution 根据按秩顺序打包的有效输入统计，含作为下一位置输入的结束符，核对实际计数。supervised 按有效目标统计。打包、反向重试和成功提交分别计数。只允许一次有限 epoch，避免无界重复。过长、无监督、跨划分同内容/簇或不完整会话会拒绝。使用显式 limit 控制离线内存开销，未指定时遍历全部选定划分。该实现不适合直接在有限内存下物化全量 LCCC。
- 普通会话只产生 general、end、tool_call 与 ignore，不推断答案。若未使用区域权重，仍按原全局目标数归一化。分布式进程必须共享同一只读输入快照。

## D3 固定题矩阵

```bash
python -m experiments.zh_matrix_suite zh.jsonl
python -m eval.training_matrix zh.jsonl report --device cuda --attention-backend sdpa \
  --run base trajectory 0 --run base trajectory 4 --run sft trajectory 7 --budget 16
```

按同一套题顺序比较相邻检查点，锁定分词器、题目摘要、输出上限、划分。只评分该划分，拒绝输入文件内重复 ID 或完全相同提示。发布前还须按现有 fixed_eval 审核外部训练集和封存测试集，矩阵无法证明未提供语料的无污染性。生成贪心解码，独立评估给定历史。Loss 与 Top-1 使用正确答案正文的教师强制，BPB 对正文总字节加权。EM 为原始相等，新增与退化按声明的评分规则。文本长度按答案字节，上下文长度按提示 Token。无主体标注的行不进入主体分母。长检索使用构造记录，不读取封存题。八字复制是长度探针，只有已知训练长度范围时才可判定为未见长度。

## BASE 长度与诊断

```bash
export NANOCHAT_STRICT_REPLAY=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
# 在原 BASE 参数后按需增加
# --max-seq-len=12288 --length-warmup=steps:0=2048,1=4096,2=8192,3=12288
# --gap-every=1 --cuda-graph=off
```

调度按成功更新数切换，也支持 tokens:0=2048,24576=4096,49152=8192,73728=12288，阈值必须对齐全局槽位批量。四步仅作恢复测试。正式运行需设足够长的末段，代码拒绝末段零步，不推定足够训练量。全局槽位批量沿用原整除检查和累积规划。每个最大长度 loader 微批内部把等长片段并入 batch 维，无法整除的尾段单独反向，同一全局有效目标分母，未重新读取语料。示例在单卡一个 12288 行时，前两段分别是 6×2048、3×4096，第三段是 1×8192 加 1×4096，末段 1×12288。无论哪一段都保留原始目标，包括片段末端对下一 Token 的预测。新片段按独立上下文计算，RoPE 容量取最大长度。验证仍按最大长度运行。限制 MTP、专家、FA2 非 full 模式及重叠上下文。非整除或 GAP 明确要求禁用图。整除时切换后新建图并预热，静态编译由 Torch 按形状专门化。

GAP 在抽中更新的第一微批首片段安装临时 hook，退出即移除。梯度与参数是层内完整范数，更新范数和比例来自每张参数表前 1024 个值的样本。Residual RMS 取块输入，Activation 取块输出。观察窗口随 checkpoint 保存。验证差值用最近的验证前缀统计，不保证与当前训练步同步。警报不修改参数、LR 或跳过更新。GAP 开启时不编译整模型且关闭图，可能有额外性能成本。严格模式在优化器更新范围内强制 eager，避免恢复进程重新专门化，普通模式训练策略不变。
