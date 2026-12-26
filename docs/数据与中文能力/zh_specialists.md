# 可复算中文专项数据

## 开发前记录

基线为本地 main cd653c842443d208b06b96d3e91307753fcd1327 及已有未提交工作。未改动并行中的 zh_skills、控制、训练和评测文件。依赖按 pyproject.toml 的 Python >=3.10、Torch 2.9.1 声明，执行环境留到 WSL Linux。当前 curriculum.generate_group 提供分组种子与分区，zh_text 已有字符操作，zh_dialogue 有代码样本，nanochat.control 按首个用户指令选择等级。既有任务枚举、发布与评测有固定契约，不能直接把任意新增任务或多段计算器回答塞入旧评测器。增补专项信号是否改善学习尚无实测。

拟新增 data/zh_skills/specialists 下的生成和投影模块、scripts/zh_specialists.py、runs/specialist_mixture.json、tests/test_zh_specialists.py 和本文。新 CLI 经按任务分区的生成器向独立路径发布私有参考、SFT 和 RLVR。SFT 复用 nanochat.local_recipe → chat_protocol.render_supervised_conversation → chat_sft。闭式 RLVR 沿用 training_routes.admission 和独立 exact 验证器。代码任务只产出文本和测试向量。

P0 风险为派生题跨集、答案泄漏、代码执行和错误目标。P1 风险为分区碰撞、精度舍入、无效工具监督、截断、破坏配对与身份漂移。后续要覆盖所有题型、无效参数、四分区、工具结果遮罩、计算和逻辑独立复算、条件档位、风格保真、发布失败重试与哈希、SFT 真实打包、RLVR 采样、空监督、梯度与参数更新、检查点恢复、跨 rank 一致性与吞吐。未涉及 KV、注意力、CUDA 流或优化器实现。按本轮要求不运行生成器、测试或任何验证。

## 专项入口

以下为后续 WSL 调用说明，本轮未运行。先给 OUT 指定全新目录，准备本地 tokenizer。第二条命令的上下文必须与将来训练的真实上下文一致，2048 只为示例。

~~~bash
python -m scripts.zh_specialists --config runs/specialist_mixture.json --output "$OUT"
python -m nanochat.local_recipe "$OUT/sft_spec.json" "$OUT/epoch.json" --max-seq-len 2048
~~~

脚本显式执行时，按种子在同一临时目录中写各视图。已有目标目录不会接收追加。根目录四个 JSONL 留存私有样本，manifest.json 记录配置、分区统计、数量和逐文件 SHA256。SFT 使用 sft/{train,dev}.jsonl，其中 task 是任务族、domain 为子项、document_id 与 group_id 关联同一组、sample_id 标识样本。answer、逻辑世界、证据位置与函数测试不会作为输入注入。封存 test、ood 不生成训练视图。rlvr/{train,dev}.jsonl 只包含 exact 单答案题，若某分区无此类题目则该文件不存在。

自动附带的 sft_spec.json 是一次完整曝光用的本地配方草稿，记录当前实际绝对路径。移动目录后需另建配方。冻结时由原生 local_recipe 读取真实 tokenizer、渲染和重算摘要。将 epoch.json 交给已有 chat_sft 的 --sft-sampling-recipe，其他训练开关沿用 [中文训练说明](zh_training.md)。也可在自有配方添加 kind=jsonl 且 path 指向 sft 目录的数据源。按记录全量曝光无法保证任务等权、同组同一批次或目标监督 Token 比例。

## 参数与任务

Python 入口 data.zh_skills.specialists.generate_specialists 返回整组迭代器。CLI 从 tasks 的键选择 task_family，splits 的键选择 split，模板中的值只影响新入口。

| 参数 | 约定 |
|---|---|
| seed、language、length_range | 整数种子，语言允许 zh 或 zh-CN，基础载荷闭区间 4 至 4096 字符。复用旧字符任务时 ood 使用原有超长区间。长度不含额外说明、表格等上下文。|
| splits.*.sample_count | 每项任务的组数。配对、四档风格和多指令一组含多条。不同模板发布前应另做近重复和跨版本审计。|
| template_family | direct、question、work_order、exercise 分别对应直接委托、提问、任务单和题目。四个分区各用一族，隔离外层指令，内部运算和基础句式可共享。|
| difficulty、entity_pool | 可选固定难度 1 至 5，默认 train/dev/test 轮换 1 至 4，ood 为 5。姓名默认用现有分区池。自定义时提供互不重叠的中文姓名列表，逻辑最高难度需至少八个名字。|
| number_range | 1 至十亿内至少两个不同的正整数，约束抽样操作数。百分数、日历、索引、系数推导结果另有自然范围。ood 示例仅留出基础操作数区间。|
| tasks.math.output_format | direct、steps、json、tool 或 mixed。tool 只选能由原生受限计算器精确求值的整数题。工具结果为非监督观察。其余任务使用 native。|
| tasks.style.language_control | style_id 可取 notice 或 memo。verbosity_level 为 null 生成配对的正常、简洁、精炼、极简，0 至 3 则固定一档。prompt_control 管理档位名称，conditional_embedding 表明计划使用条件表，两者至少选一个。首条输入保留精简等级数字，实际条件注入仍需在 SFT 显式指定 --conditional-embedding。|
| code_source | 可选离线本地 JSONL，必须绑定 path 和 sha256。各行包含 origin_id、split、kind、difficulty、prompt、answer。kind 为 description_to_code、explanation、repair、examples_to_function 或 spec_to_tests。可给 tests 数组，每项用 args 和 expected 表示输入输出。提供 function 时按原生 code_suite 保存测试。来源不可跨集，重复问题或摘要变化将阻止发布。外部材料须由提供方负责许可与参考正确性。|

* text.py 复用 zh_text、precision_data 和 capability_tasks，补充 copy、edit、extract、format、grammar、instruction、constraints、compose。涵盖分字段、多行、字符定位、自然语言和表格字段、JSON、CSV、条件约束以及筛选再计算。题型轮换，少量组不能覆盖所有子项。
* math.py 使用整数、最简分数、明确的两位小数四舍五入及日历运算。金额、单位、日期、方程、数列、统计和多步算术由可复算函数给出。私有行记录 question、answer、steps、output_format。
* logic.py 提供 solve_logic(logic_world) 独立复算。严格关系用传递闭包，必要与充分条件通过所有相容赋值，排除与排序通过有限候选枚举。真假、信息不足、条件冲突分开，集合和筛选使用确定输出。
* grounded.py 保存 question、context、documents、answer、evidence、source_id、answerable 和 difficulty。配对问题稳定，改变当前材料中的实体、地点、数字、日期或关系。冲突问题列双方标识，资料不足时依据为空。style_metrics(row, text) 分开返回长度精简率、档位匹配、词面保留和事实标记。只有封闭句式的已知目标可直接标为保真，意译为 UNKNOWN，需人工确认。
* code.py 复用 zh_dialogue.code 并补充字符串、列表、字典、算法、测试理解、输入输出反推函数等。生成及离线导入不执行代码。后续执行评分只能显式接入已有 Linux 隔离器，缺失时仅保留静态任务。

## 当前边界

状态为 IMPLEMENTED_UNVERIFIED。私有行中工具答案是分段对象，旧版只接受纯字符串的中文评测程序不能直接读取包含此类题目的整套私有文件。需单独提取适配的视图，禁止将参考动作或观察作为首轮提示。未接教师、网络、额外分词器或任何在线服务。后续测试代码见 tests/test_zh_specialists.py。未运行、本轮不据此推断模型能力。
