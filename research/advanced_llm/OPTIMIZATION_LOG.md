# 实验日志

## 初轮诊断

A0–A8 的 CPU 两步和 GPU 八步都完成了前反向，早期训练和检索不能说明架构优劣。A1–A3 首轮 12K 检索均为 0/10。另测 72 token 输入与 96 token 容量混用，发现 MoE 监控按照最大长度断言，四项测试失败。A9 的初始实现只记录了 LCCC 指标，待增加独立监督开发集。早期产物只用于开发诊断。

## 补充影响分析与验收计划

P1。发现高级模型自建 cache 有所有者，Engine.generate_steps、_PrefixCache.restore、ContinuousBatch.tick 却构造普通 KVCache，缓存拷贝或跨模型复用缺少身份约束。普通缓存复现用相同形状、不同权重。拟在本分支 nanochat/engine.py 的 KVCache 初始化、reset、prefill 及 nanochat/continuous_batch.py 的 _gather_cache、_scatter_cache 中透传可选的所有者，原模型保持空值。两文件均有用户修改，基线内容摘要分别为 bc6b1c06ff3ce33fa3fe28e84fcb7fb67f87b3176fad9793cb1fcc6c902886b3、0de7af9832299ee429f8728296d10b9c813b51a6f1e4d5c64688c96d3c4c942c。仅应用必要增量，检查本机和干净基线。风险涉及推理、分块、模型版本、批次生命周期、前缀命中、取消与恢复。验收包括跨模型拒绝、重置、连续批与分开生成一致、直接解码与复制前缀一致、原 Engine 和批处理回归。无新增 GPU 张量和通信。

P2。修正路由统计的实际输入槽数。验证短微批、容量溢出、并行副本，补齐推理样本入训前检查、SFT 验证分母、源数据身份及异常输入。首次跑完的评测单独保留，源码变化后使用独立目录复跑。

## 离线对照补充计划

核对现有 scripts/qwen_downstream_check.py 及本地缓存。Qwen4 官方分片清单未完整验证，拒绝把残缺权重作为对照。新增 local_reference.py 只读本机 Qwen3-0.6B 指定快照和不含参考答案的 109 条固定问题，经过原生模板、无采样生成和停止符计数，输出交给独立 comparison.py。不开启远程代码或下载。检查模型版本、预算、总数、EOS 和漏答，抽查保留失败样本。风险为误用模型版本、错误分词、模板差异、预算截断和泄漏。该入口无训练或缓存写回，独立运行，输出路径不可覆写。

## 最终代码审计

### 变更与调用链

- fe7ed80。KVCache.reset、prefill 和 ContinuousBatch 的 _gather_cache、_scatter_cache 透传所有者。只增加七行。常规模型默认无绑定，研究模型负责校验和失效。没有更改张量维度、分词器、权重、采样分布或稳定版的训练参数。
- 3559514。新增高级分支下的网页采集、源定位、任务、判分和测试。详见 [网页审计](../../实验报告/前沿研究/WEB_UNDERSTANDING.md)。
- c579ce6。增加推理三模式、质量校验、训练、推理与后训练对照，调用原脚本。详见 [推理审计](REASONING_RESEARCH.md)。
- 8148cf4。高级 runner、配置、模型组装、位置、单卡训练和恢复、搜索、外部比较与 CLI，以及测试。详见 [入口与架构](ARCHITECTURE.md)、[计划](MASTER_PLAN.md) 和 [配置](HYPERPARAMETERS.md)。高级实验拒绝通过稳定版配置直接续训。
- 7b18b1e。独立加载实验，检查完成状态、检查点与身份，显式选择 SDPA 后端。增加缓存数值探针和异常输入测试。

### 复发风险清单

|历史类别|实际检查|结论与边界|
|---|---|---|
|1 CUDA 生命周期|原预取和图回归、实际 BF16 训练与事件、前缀缓存|已测单卡路径，未覆盖任意多流交错与跨节点|
|2 数值|FP32 Dense 梯度与 AdamW 逐值对照、NaN 目标、Inf 导致非有限梯度、BF16 真实步|异常更新前中止，单卡样本无零更新。未证明任意极端组合，研究入口拒绝 FP16|
|3 训练|有效目标整窗归一，空窗口、混合掩码、SFT、短程后训练与真实入口|已测。多来源权重、正式长训未验|
|4 生成|末个合法位置、超长拒绝、贪心、截断、固定题和配对评分|记录所有失败，外部模型的私有采样不可验证|
|5 注意力缓存|普通和混合缓存、未写区污染、跨模型复制、重置、前缀命中、连续批、实际 SDPA 记录|已测。未验大规模并发页池与跨主机缓存|
|6 检查点|真实跨进程 GPU 恢复与 CPU 训练重启，重复发布、摘要损坏、配置错配、RNG 和优化器|A3 实例逐值通过。未模拟物理断电、网络文件系统或 SFT 960 步中断|
|7 数据|Excel 六列逐值、本地字节身份、全文去重、固定题子串排除、来源隔离、推理逐步审核|有效范围为指定样本。近似改写和全网污染未知，未授权用作正式语料|
|8 分布式|原分布式回归、双进程 Gloo、可变标签和单进程误启拒绝|见 [数据并行](DISTRIBUTED.md)。无多卡 NCCL、跨机恢复或专家并行实测|
|9 性能与质量|真实 CUDA Event、显存、利用率、吞吐、CPU 时间，Ruff F 和 Shell 语法|见 [对照](../../实验报告/前沿研究/BENCHMARK_RESULTS.md)。仅研究入口小规模单种子，禁止升级为生产速度结论|

### 新发现与处置

|编号|严重度|问题、处置与复验|
|---|---|---|
|A-01|P1|普通缓存未绑定，跨模型复用可能读到其他权重的状态。统一透传 owner，测试复制、切换、装载、重置与批处理|
|A-02|P2|首轮四项 MoE 测试使用 72/96 时计数误判。修为实际槽数，复跑 A6/A7、容量截流与连续批|
|A-03|P1|初版 SFT 只看 LCCC，无法判定监督收益。补独立 dev 评估、入训前审核和父检查点校验。A9 监督 CE 下降，同期通用损失恶化，冻结晋级|
|A-04|P1|模型自身生成配置覆盖了贪心默认值。中止初次试跑，明确传入生成选项和禁用默认覆盖，校验 RNG，重跑全部 109 个请求|
|A-05|P2|首次导出的干净验证夹具缺推理记录，短测试语料不能形成 512 词，Inf 输入经过 softcap 在梯度阶段抛错。补齐归档和字符覆盖，分别校验 NaN 目标、Inf 梯度在更新前拒绝，原有容差不变|
|A-06|P1|五种原生长窗检索均失败，A9 留出推理与网页全错。能力发布受阻，保留全样本供分析|
|A-07|P1|A9 的自动后端与数学后端输出存在差异。新增显式选项并量化影响，精度风险仍在，未降低验收要求|

### 实际测试

WSL Linux，Python 3.12.3、torch 2.9.1+cu128、RTX 4060 Ti 16 GiB。独立 Qwen 控制使用专用环境。[JUnit 摘要及哈希](benchmarks/regression.json) 按 classname 和 name 去重后 2197 项通过，0 项未解决测试失败，1 项跳过。此处仅统计最终套件，开发过程失败列在上表。本机 outputs/advanced_llm_v1 保存 XML 和分组文件列表。

|套件|通过|跳过|说明|
|---|---:|---:|---|
|post0 与 post1|1115 + 949|1 + 8|本机快照的 195 个原有测试文件，分组参数见 end0.txt、end1.txt。修改缓存后整组重跑|
|final|470|1|独立 FLA 环境，注意力、上下文、Engine、MoE、新测试，补齐 8 个 FLA 条件用例|
|extra、docs|17 + 7|0|临时仓库夹具、图像、Agent、研究目录、历史审计模块|
|compare|2|0|外部回答核对|
|allnew|100|0|当前工作区六个新增测试文件|
|branch|100|0|直接从 8148cf4 导出，在独立目录重跑，和 allnew 重叠|
|infer、checked|101 + 101|0|增加推理身份校验与后端测试后分别在工作区和独立导出的 7b18b1e 上重跑|

跳过项为 FA3 GQA FP16 padded head，本机选择条件只支持 BF16。没有重跑原独立 Qwen 26 个量化与集成测试。无正式合并。复现时使用预先安装依赖的 WSL Linux 环境和全新运行目录。

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export NANOCHAT_RUN_SFT_TRAJECTORY=1 NANOCHAT_RUN_PRECISION_MATRIX=1
export NANOCHAT_RUN_CAMPAIGN_SMOKE=1 NANOCHAT_TEST_TEXT_CHAIN=1 NANOCHAT_TEST_FA3_RELOAD=1
python -m pytest -q -ra -p no:cacheprovider @outputs/advanced_llm_v1/end0.txt
python -m pytest -q -ra -p no:cacheprovider @outputs/advanced_llm_v1/end1.txt
python -m pytest -q -ra -p no:cacheprovider tests/test_advanced*.py
python -m pytest -q -ra -p no:cacheprovider tests/test_{engine,continuous_batch,attention_dropout,attention_fallback,attention_kernels,attention_upgrades,gdn_qsa,dsa,full_sequence,kv_cache_gpt,moe_grouped,qwen4_attention_formula,qwen4_gdn_norm_reference,context_policy,vendor_attention,infer_bench}.py
python -m pytest -q -ra -p no:cacheprovider tests/test_{agent_environments,git_snapshot,repository_task,vision_chat,research_progress}.py
python -m pytest -q -ra -p no:cacheprovider docs/audit_20261215/test_audit.py
python -m scripts.research_progress --check
python research/advanced_llm/verify.py
bash -n runs/advanced_llm.sh
```

### 数值、性能与结论

各配方的每步目标、实际标签数、学习率、梯度、更新、验证 CE、峰值内存、步耗时和计算规模见 [完整表](../../实验报告/前沿研究/BENCHMARK_RESULTS.md)。A9 延长实验首尾训练批目标 9.44433 和 0.28148，末步梯度范数 0.65373，更新范数 0.07879，不代表泛化。A3 的 [重放](benchmarks/replay.json) 严格相同，不能移用于其他模型。没有将短跑最快者改为默认。**工程范围 PASS WITH LIMITATIONS，模型能力晋级 BLOCKED。**

### A9 末位偏差补验计划

两次 960 步训练的 BF16 末位差远高于短训，列为 P1 推理发布阻塞。仅新增本目录 cache_precision_probe.py 和对应结果，不改训练链。用工作区原模型重建，核对验证张量和分词器，在 FP32 math、BF16 math、BF16 自动后端分别对齐整段与相同分块，记录所有位置 Top-1、有限性与误差，不修改原容差。

补验确认自动后端 2048 个位置有 1 个首选变化，BF16 math 在同样本 0 个。拟新增 advanced_llm/infer.py 用显式指定的数学或自动后端加载独立实验，校验代码、分词器及权重身份，再运行原评估器和用户问题。保留旧结果，限制新推理入口对二次显存的暴露。验证错误摘要、未知后端、无更新/未完成阻止推理、单条提问及全题输出。稳定 Engine 和原训练代码不变。

### 补验结果

工作区和独立检出均通过。已验证拒绝未完成训练、损坏的分词器、未知后端及超过 4096 的 math 请求。真实 A9 推理在两种后端下有 13 条文本不同，判分全部相同，见 [逐项比较](../../实验报告/前沿研究/BENCHMARK_RESULTS.md)。核对原始 1321 个文件的字节摘要，1319 个一致，另两项为计划内的 KVCache 所有者传递改动。仅提交这两个文件的目标增量，保留用户原先的未提交修改。
