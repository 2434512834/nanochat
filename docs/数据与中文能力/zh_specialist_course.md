# 第 12 项 · 中文数学、逻辑和文本操作进阶课程

## 开发前记录

本地 `main` 的基线是 `3f2d0953706270667cc6b3a6ad47c6bb46988f07`，与需求指定版本一致。工作区已有未提交的 `zh_skills`、专项生成器、发布脚本和训练入口改动。以工作区为准，保留现有 `zh_reason.py`、`scripts.zh_specialists` 和默认数据集。项目声明 Python ≥ 3.10、PyTorch 2.9.1，实际 WSL 依赖版本未核实。

已有 `specialists` 能生成算术、有限逻辑世界、字符和表格操作。其独立 JSONL 配方按行混排，不能直接使用限定单个 `kind=zh` 数据源的分组课程。计划增加可选课程，逐级指定题型和组数，让同一道题的多个要求进入同一组。训练效果、样本效率与硬件表现尚无实测。

预计修改 `data/zh_skills/publish.py`、`specialists/__init__.py`、`specialists/logic.py` 和 `specialists/math.py`，新增 `specialists/course.py`、`runs/zh_specialist_course.json`、`tests/test_zh_specialist_course.py` 和本文。沿用 `scripts.zh_curriculum` 的 data、near、freeze 入口，依次接入专项生成、原子发布、训练投影、`local_recipe.build` 和 `group_order`，再由 `scripts.chat_sft` 重放配方并绑定断点身份。闭式题沿用已有 RLVR 投影。

P0 风险包括错误监督、训练和封存问题重合、把私有字段暴露为提示。P1 风险包括碰撞后少题、计算器输出遮罩错误、超长截断、配方身份改变和恢复漂移。计划覆盖独立复算、非法配置、分区碰撞、整组复习、原子发布、摘要篡改、冻结和重放。之后再做 WSL 真实入口、空监督与梯度更新、精确续训、多 Rank 和吞吐显存验收。此次不改模型、词表、特殊 Token、KV、CUDA 流、优化器或通信实现。按本轮要求，所有验收均未执行。

## 开启和调整

仅在选择 [zh_specialist_course.json](../../runs/zh_specialist_course.json) 时启用。其他课程继续使用原配置。已有 [专项生成器](zh_specialists.md) 仍可单独发布普通 JSONL。新课程用 `data.specialist_course = zh-specialist-course-v1` 标识，复用分组发布入口。使用四个级别，每个级别从下列三科选一科或多科。

| 科目 | 示例配置中的题型 | 每组目标 |
|---|---|---|
| `math` | 26 项，含正负数、算术、时间日期、分数百分数、方程、统计和多步应用题 | 按 `train_math_views` 在同一题上给出直答、简短步骤、JSON 或计算器调用；工具观察不受监督。小数、分数等不能由现有整数协议精确处理的题型拒绝工具视图。 |
| `logic` | 17 项，含传递、必要与充分条件、排除、排序、冲突、信息不足和多跳 | 五种严格传递关系共享一份事实，分别询问正向、反向和无连接关系，再用同一个世界求解。其他题型单独求解。 |
| `text_ops` | 35 项选择，含复制、大小写、定位与编辑、字段提取、表格转换、组合操作和顺序对照 | 使用 `家族.技能` 选择子项。单独的 `instruction` 在同一输入上训练七种指令及其等价或顺序差异。 |

每级 `level` 严格递增，取 1 至 4。操作数范围为 1 至十亿内至少两个整数，基础文本长度范围为 4 至 4096 字符，均含端点。OOD 使用第 5 级，两个区间的下界须分别高于所有普通级别的上界。区间约束的是采样参数，日期、角标、派生数值和完整提示长度另按各题型确定。复用原字符生成器的 OOD 编辑和指令题沿用其超长区间，可能达到设置上界的两倍。训练外的数学题统一用纯文本直答，开发、测试与 OOD 可交给原生中文评测器。评测不代表工具或步骤质量。

示例按每个题型 train 16 组、dev 2 组、test 3 组、ood 2 组配置。训练计划共 1,248 个新组，另在第二至第四阶段各复习 8 个旧组。这些数字来自配置，尚未生成数据。分区使用不同的指令模板和姓名池。生成时对完整提示、去掉外层模板的题面、带 `source` 的载荷做精确去重，冲突时整组重试。找不到足量唯一组会终止发布。近重复另做审计。

单独训练一科时，只保留该科的选择和相应阶段。移除数学还需移除 `train_math_views`。同步调整 `mixture.weights` 和各阶段的 `weights`、`groups`，例如一级只取 `math: ["add", "subtract"]`，训练每项 16 组，则该阶段设 `weights: {"math": 2}`、`groups: 32`。示例要求训练行全覆盖，复习次数包含在每组最多两次曝光之内。实际目标 Token 份额由 `phase_stats` 给出。完整组会相邻进入冻结序列，但原生装箱和多 Rank 分发不保证同组进入同一微批。

## 后续使用

下列命令供 WSL Linux 使用，均未执行。先准备独立的新输出目录 `OUT` 以及与模型一致的原有 13000 词表目录 `TOKENIZER`。逐步发布、审阅近重复候选，再冻结训练配方。

~~~bash
cd /mnt/d/nanochat
export NANOCHAT_OFFLINE=1
CFG=runs/zh_specialist_course.json
python -m scripts.zh_curriculum data --config "$CFG" --data "$OUT/data"
python -m scripts.zh_curriculum near --data "$OUT/data" --report "$OUT/near.json"
python -m scripts.zh_curriculum freeze --config "$CFG" --data "$OUT/data" \
  --tokenizer-dir "$TOKENIZER" --recipe "$OUT/epoch.json"
~~~

发布拒绝覆盖已有目录。`manifest.json` 记录课程版本、配置、各分区各题型的组数、碰撞重试、行数和文件字节 SHA256。可给 near 追加 `--other-train 其他训练集.jsonl`。存在候选时 near 写出报告并以非零状态退出，需区分共用短语与实际泄漏。未提供的外部历史数据不在扫描范围内。

冻结仅载入 train/dev，检查清单、字节摘要、课表、题型、回答视图、样本身份、上下文长度与监督掩码。test 和 ood 的参考答案保持封存。仅 `scoring=exact` 的 train/dev 行进入 `rlvr/`。分步、工具和 JSON 视图不进入精确匹配奖励。SFT 配方沿用 `local-sft-v1`，保存分词器、容量、数据、索引和分布摘要。

按照 [原生训练说明](zh_training.md) 配置父检查点和设备，给 `scripts.chat_sft` 使用 `--sft-sampling-recipe "$OUT/epoch.json" --max-seq-len=2048 --num-iterations=-1 --chatcore-every=-1`。也可给原有 `scripts.launch_text` 传 `--sft-local-recipe "$OUT/epoch.json"`。改变上下文后需要重新冻结，任何数据、分词器或配方变动都应使用新的实验目录。恢复使用同一配方、设备策略与已发布的完整断点。

## 验收记录

新增 [测试代码](../../tests/test_zh_specialist_course.py) 覆盖全课表选择、逻辑对照组、数学和文本复算、观察遮罩、发布与分区、课程标签冒用、非法参数、配额耗尽、原生冻结和重放、内容篡改。后续在 WSL 可按如下命令运行。

~~~bash
python -m pytest -q tests/test_zh_specialist_course.py tests/test_zh_specialists.py tests/test_zh_publish.py tests/test_zh_reason.py
~~~

**BLOCKED，未验证。** 本轮执行测试 0 项，未运行数据发布、近重复扫描、训练、模型评测或 GPU 验证。所有测试结果、实际生成量、Loss、梯度、参数更新、优化器状态、随机状态和精确续训均未知。RTX 4060 Ti 16GB 与 A800 的显存、耗时和吞吐没有实测数据。
