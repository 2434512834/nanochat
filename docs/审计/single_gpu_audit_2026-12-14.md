# nanochat 单卡审计记录（2026-12-14）

## 范围与方法

目标是 `D:\Python\nanochat` 当前工作树（HEAD `92d63d4` 加已有未提交修改），不是同名 GitHub 仓库的其他分支。审计覆盖单卡 Base 训练、模型与注意力、优化器、数据转换与 Token 缓存、SFT/RL、评测、checkpoint 和 4060 工作流。验证在 WSL Linux 中进行，设备为 RTX 4060 Ti 16 GiB。已有未提交改动未清理、重置或提交。

采用代码路径审查、最小复现、针对性回归和小模型 CUDA 前后向检查。对于数据集 split 和注意力语义，核对了 [GSM8K 数据集说明](https://huggingface.co/datasets/openai/gsm8k/blob/main/README.md)、[MMLU split 元数据](https://huggingface.co/datasets/cais/mmlu/blob/main/dataset_infos.json)、[Inspect Evals 的 MMLU 说明](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/src/inspect_evals/mmlu/README.md)及 [FlashAttention 接口](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py)。

## 已确认并修复

| 级别 | 问题与触发条件 | 修复位置与验证点 |
| --- | --- | --- |
| 高 | 默认内置 SFT 把 SmolTalk、MMLU、GSM8K 的官方 test 当训练期验证集；即使不启用早停，验证改善也会影响 best checkpoint 标签，人工选模同样会看到最终测试信息。 | `scripts/chat_sft.py` 将 SmolTalk/GSM8K 的固定打乱 train 后段留作 dev，MMLU 使用官方 validation；训练与 dev 视图互斥。边界、版本和 GSM8K 源指纹进入恢复身份。默认关闭周期性 public-test ChatCORE。SFT 单元测试覆盖视图和元数据，未运行完整续训轨迹测试。 |
| 高 | RL 每次周期评测及固定策略探针读取 GSM8K 官方 test，造成训练期反复暴露最终指标。 | `scripts/chat_rl.py` 从 GSM8K train 固定留出 dev，最终 `scripts/chat_eval.py` 仍使用 test。RL v3 checkpoint 绑定源字节、train/dev 边界和 SFT 来源证明；旧 SFT/RL checkpoint 缺证明时拒绝干净续训。 |
| 高 | 数据文件在转换读取期间变化时，原逻辑只在读完后计算源 SHA256；输出可来自旧字节而 manifest 绑定新字节。 | `data/parquet/convert_to_parquet.py` 在读取前后核对完整 SHA256，前后哈希不一致即拒绝发布；有中途改写源文件的回归复现。 |
| 高 | Token 缓存内部索引与 manifest 同时缺行时，`token-cache-verify` 仍可能返回 `ok`。 | `data/parquet/token_cache.py` 对照源 Parquet 每分片元数据行数和 split 总行数；有缺行且缓存内部自洽的回归复现。 |
| 高 | Chat 评测渲染使用 tokenizer 默认 2048 token 截断，超长题目可能在上下文预检前被静默裁短并计分。 | `scripts/chat_eval.py` 的预检与评分均渲染完整 prompt；超限题目在生成/评分前统一拒绝。 |
| 中 | `--target-flops` 四舍五入或数据比例整除可推导出零训练步，随后把 step 0 当终点保存未训练模型；`--max-seq-len=1` 晚至模型前向才失败。 | `scripts/base_train.py` 在分配真实权重前拒绝零步计划，训练上下文至少 2 token；有两种零步及长度边界测试。 |
| 中 | campaign 包装器在子进程 spawn 或登记窗口收到 SIGINT/SIGTERM 时，原异常处理会跳到清理阶段直接 SIGKILL，绕开 Base/SFT 安全停止与 checkpoint；清理期二次信号也可能中断收尾。 | `scripts/campaign.py` 在 spawn 尚未返回时延迟处理信号，取得子进程句柄后转发并给予有界保存宽限；清理阶段记录二次信号。`tests/test_campaign_budget.py` 覆盖竞态、二次信号与预算超时。 |
| 中 | `GPT.generate()` 的单 token prompt 调用无 KV 前向时触发 `T > 1` 断言。 | `nanochat/gpt.py` 在没有相邻 token 时跳过 Smear 计算；单 token 生成回归和 CUDA 烟测通过。 |
| 中 | FP8 Linear 转换后 FLOPs 统计漏计线性层，影响 `--target-flops` 训练计划与 MFU。 | `nanochat/gpt.py` 统计兼容 FP8 的 `nn.Linear`；Base 计划估算也提前到转换前。 |
| 中 | SDPA 回退忽略公共接口的 `causal=False`，非因果窗口和不等长 Q/K 给出错误注意力结果。 | `nanochat/flash_attention.py` 按因果标志及左右窗口构造 mask；等长和不等长数值测试通过。 |
| 性能 | 单卡优化器每步对多个标量依次 `.item()`，造成重复 GPU→CPU 同步。 | `nanochat/optim.py` 用一次全局范数同步完成非有限判定与裁剪系数计算；保留 NaN/Inf 拒绝语义。 |
| 性能 | 精确去重时，一个分片只要有重复便对每个保留/删除行做一次 SQLite SELECT。 | `data/parquet/convert_to_parquet.py` 每分片一次取得待删 ID，批量过滤时用集合查找。 |
| 性能 | SFT 有限验证源耗尽后，全忽略的占位批次仍执行完整模型前向与交叉熵。 | SFT 验证路径跳过无有效目标的批次；保留覆盖率和分母语义。 |
| 性能 | Chat 评测先完整读取/分词预检，然后评分循环再读取/分词相同题目。 | `scripts/chat_eval.py` 在 64 MiB 估算上限内复用本 rank 的预检结果，超额回退原路径；生成式和分类式测试覆盖。 |
| 性能 | CORE few-shot 每题建立排除自身的长度为 N 的索引列表，整任务累计 O(N²)。 | `nanochat/core_eval.py` 从 `range(N-1)` 抽样后映射跨过自身索引，保持均匀无放回抽样。 |

## 验证与边界

- WSL 中原 `.venv` 的 PyTorch 安装不完整（缺 `torch._utils`），已从本地 uv 缓存恢复 CUDA 版 PyTorch 及数据可选依赖。该问题属于本机环境状态，未改项目依赖锁定。
- 最终稳定代码快照在 WSL 执行 `.venv/bin/python -m pytest -q tests data/tests`：**667 passed、20 skipped、0 failed**，耗时 489.31 秒。`compileall` 与 `git diff --check` 也通过。
- 分领域验证：数据相关回归 142 passed、1 skipped；SFT 定向回归 44 passed；Chat 评测定向回归 30 passed；campaign 信号定向回归 6 passed；RL 定向回归 10 passed。核心模型/优化器/注意力定向回归分别为 9、37、1 passed。
- RTX 4060 Ti 上的小模型 `fa2-torch` 前向、反向、有限梯度和单 token 生成通过。此检查只证明该小配置可运行，未代表长时间训练吞吐或最终模型质量。
- 改动后的内置 SFT/RL 数据边界与旧 checkpoint 的训练轨迹不同；旧 checkpoint 的指标无法追溯变成独立测试结果。至少需要以新分割重新训练，并完成跨 split 内容重复核验，才可报告干净的最终 test 成绩。
- 内置训练视图扣除了 dev 留出样本，RL 以新的训练长度计算计划步数；对比旧实验时须固定总更新数或有效监督 token 预算。
- 目前只证明 train/dev **索引**不重叠；原始语料中的精确或近重复内容尚未做全量跨 split 聚类核验。正式能力结论仍需冻结数据和质量协议后完成该检查。
- Token 缓存的完整字节验证和再次建立内存索引仍有启动开销；它们保护源/缓存完整性。没有对真实语料做配对 profiler，暂不以削弱校验换取未经证实的吞吐收益。
- 去重过滤现在为每个需重写的分片暂存待删 sample ID，内存占用与该分片待删行数成正比；尚未用极端高重复率的大分片做峰值内存测量。
- 本轮范围是单卡。没有宣称多卡同步、其他 GPU、长时间正式训练或最终模型质量通过。
