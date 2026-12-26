# 中文泛化课程与过程监督

正式配置 [zh_formal.json](../../runs/zh_formal.json) 开启新版课程，采用证据、步骤、答案的输出顺序。
这是一项可替换的实验设置，尚无训练对照结果。现有模型结构和学生分词器保持不变。
旧配置省略新增选项时保留旧题型和原有字段顺序。旧课程、旧配方及其检查点应按原有身份继续使用。

## 1. 生成与冻结

后续运行时使用 WSL Linux，从仓库根目录调用原有入口。每份数据和配方使用新的输出路径。

```bash
python -m scripts.zh_curriculum data --config runs/zh_formal.json --data "$OUT/course"
python -m scripts.zh_evidence_probe --data "$OUT/course"
python -m scripts.zh_curriculum near --data "$OUT/course" --report "$OUT/near.json"
```

审阅近重复结果后再冻结。开发集用来验证，测试集和 OOD 只用于独立评测，禁止将其用于训练、候选筛选或回放。

```bash
python -m scripts.zh_curriculum freeze --config runs/zh_formal.json --data "$OUT/course" \
  --tokenizer-dir "$TOKENIZER" --recipe "$OUT/course.json"
```

在 [原生训练流程](zh_training.md) 中使用这份配方。冻结会比对整个数据配置。
切换生成选项要重新发布和冻结，不能续用其他组的训练游标。旧课程的文件摘要和历史评测结果不应改写。

## 2. 三组输出顺序

复制正式配置，只改变 `data.generator.reasoning_order`，保留 `generalization: true`、相同种子、任务、题组数和难度。

|组|选项|训练目标|评分|
|---|---|---|---|
|A|`answer_only`|纯文本答案|精确匹配并正常终止|
|B|`answer_first`|依次输出 answer、steps、evidence|结构、顺序、答案、步骤、引文和正常终止|
|C|`evidence_first`|依次输出 evidence、steps、answer|同 B|

同一场景在三组中使用相同的 group_id 和事实标签。不同的消息会产生不同样本 ID 和文件摘要。
三组各自从同一父检查点开始，使用相同解码参数和足够的生成预算。比较 A、B、C 时单独看答案正确率，
再看 B、C 的步骤、引用和字段顺序。直答不要求模型输出证据，也不适合用要求结构化引文的验证模式。
普通回答长度不同，相同题数不代表相同监督 Token 数。需记录实际监督量，避免将预算差异归因于字段顺序。
跨组的数据指纹不同，不能当作同一评测协议送入遗忘检测。

## 3. 证据与成组对照

新版 reasoning 的运算、关系链和条件题并列两组同类型资料，题目明确限定日期和场地。
每组另含四道记录题，使用同一问题、相同标号和展示顺序，区分人物、日期、场所、动作和书籍种类。
模型必须按问题里的日期顺序列出两次数量，证据按字母升序排列。缺任一必要记录时返回“资料不足”，两个数组都留空。
引文和步骤由公开题面校验，参考答案只供生成后的评分使用。

|评测输出 `summary.record_contrasts`|成功条件|
|---|---|
|`relevant_change`|原题和交换关键数量后的题都正确，答案随事实改变|
|`irrelevant_change`|原题和改动无关场所数量后的题都正确，答案保持一致|
|`missing_evidence`|原题正确，缺失记录时按要求拒答|
|`all_correct`|整组四题全部正确|

上述指标观察对事实改动的反应，不能证明模型内部采用了哪条推理路径。
只有完整组才计分。没有对照组时分母为零并标记为未验证。

在生成前可用 `python -m scripts.zh_evidence_probe --config runs/zh_formal.json` 检查“排除含借了的资料”规则。
发布后用 `--data` 读取四个分区，按清单核对摘要和行数。探针分别统计原文和仅将无关资料中“借了”改成“借走了”
后的证据集合完全匹配率，并统计关键词在正确和干扰资料中的覆盖。它不调用模型，也不适用于直答课程。

## 4. 语言、知识与后训练

* 概念任务增加实体类别和从用途反推实体的题目。类别层级、干扰事实和实例均使用各自分区的数据。
* 四档精简使用多种动作、量词及句式。同一事实派生主语、动作、宾语、改写、问答及组合指令。
  [批评与复核入口](../../实验报告/模型与能力验证/zh_revision.md) 只接收训练集样本。两种限定删词改写支持自动复核，未识别的自由表达留给人工。
* [离线教师入口](teacher_targets.md) 接收外部教师的文本候选。知识、指令和后训练视图保留学生分词器。
  过程题需提供可信事实和目标，核验步骤及最终答案，保留首错信息。只检查末行的历史数据不具有逐步验证含义。
  过程标签供已有的 `scripts.reward_train --kind process` 独立训练奖励头使用。当前未产生可部署的奖励权重。
* [回放和遗忘检测](zh_replay.md) 用 0%、5%、10%、20% 四个比例冻结相同监督 Token 预算的配方。
  若完整题组无法拼出所需预算，入口会拒绝发布。训练后分别在同一批通用题和专项题上比较父子检查点。

## 5. 本轮开发记录

开始时本地 main、origin/main 及附件基线均为 `be9264d`，已有未提交的步骤校验、专项课程、候选转换和评测修改。
开发过程中其他流程将分支推进到 `199d4e2` 和 `5669ed5`，部分在途代码进入这些提交。
本轮没有执行 Git 提交或推送。

|改动|入口和实现|主要风险与防护设计|
|---|---|---|
|课程、知识、证据和顺序|zh_curriculum → curriculum.generate_group → zh_reason、zh_text → publish → local_recipe|P0 固定词捷径和错标，使用同类事实和整组对照。P1 历史数据漂移，显式配置和生成器版本区分|
|公开核对和评测|zh_eval → zh_generation → zh_verification、zh_steps、zh_format → zh_scoring|P0 错引、错误拒答和参考泄漏，分离题面核对与生成后评分|
|教师、修订和过程奖励|qwen4_teacher → teacher_targets → 学生数据和过程标签。review_zh → revision → 复核后的训练数据|P0 答对但过程错、错改原意。只给可验证步骤和指定改写生成自动标签|
|回放和保持率|zh_replay → local_recipe → chat_sft → 已提交监督量及 zh_eval 报告|P0 预算失真或跨集泄漏，整组计量并绑定训练和评测身份|

本轮按用户指示只交付开发。停止前做过部分文件和接口查阅，没有完成静态检查。未运行任何 Python 用例、CLI 或训练实验。
后续验收可先在 WSL 运行以下测试，再按各入口文档验证实际课程发布、冻结和训练。

```bash
python -m pytest -q tests/test_zh_generalization.py tests/test_zh_reason.py \
  tests/test_zh_publish.py tests/test_zh_steps.py tests/test_zh_verification.py tests/test_zh_eval.py \
  tests/test_zh_revision.py tests/test_qwen4_teacher.py tests/test_teacher_targets.py tests/test_zh_replay.py
```

|历史回归范围|本轮状态|
|---|---|
|数据与分词、生成边界、训练阶段、数据身份和恢复|增加相关代码及测试用例，未执行验证|
|数值、梯度、梯度范数、非零更新、优化器、RNG、续训|未运行训练，未验证|
|CUDA 流、KV 缓存、注意力、分布式与多 Rank|本功能未改变这些核心实现，未运行 GPU 与多卡验收|
|性能与质量|未做优化，原始与新吞吐量、峰值显存、耗时及差异均未实测|

本机未发现可用 WSL 发行版，未采样实际 Python、PyTorch、GPU 和 CUDA 版本。
测试执行数为 0，模型收益未知。验收状态为 **BLOCKED**，本次开发交付不代表训练或发布验收通过。
