# 网页理解、离线来源与多文档评测

## 修改前记录

基准 `f0e815c`，研发分支 `advanced-llm`，来自本轮工作区记录。切换时已有 78 项修改、2 项删除、105 项未跟踪，索引为空。只核对本地文件，不覆盖这些变动。已读 AGENTS.md、回归规范、任务第六、十三节及相关调用。初始 SHA-256 前缀如下。

| 调用点 | 摘要 | 现有边界 |
|---|---|---|
| scripts/reasoning_curriculum.py | b62e1a0bf1c1 | evidence 是短合成关系题，没有网页结构和可追溯原文 |
| eval/fixed_scoring.py | 1dbac2c91fdc | 固定集生成和检查，不能代替网页来源与逐项引用核对 |
| nanochat/tokenizer.py | 154cce1bd9ea | 普通编码与控制 ID 分离。网页不得转换成可执行的角色或工具调用 |

**修改范围。** 仅增加 advanced_llm/web*.py、tests/test_advanced_web*.py、本文与 web/ 下独立夹具和记录。URL 映射 → 受限本地 HTML 或文本快照 → 结构化区块、内容摘要、来源和字符偏移 → 分区任务 → 提示词或训练样本 → 独立模型生成 → 逐事实、状态与引用评分 → 全量结果和失败明细。只依赖标准库。读取网页与模型训练分开，模型不获得联网或执行权。

**风险和验收。** 防止 URL 被当命令或文件路径、页面注入控制指令、链接与符号链接越界、表格与代码扁平化、重复来源虚增、偏移漂移、训练和测试交叉、虚构答案、错引和遗漏、无输出被跳过、失败记录被覆盖。用本地真实 CLI 验证多来源抽取和盲评，故障注入错误格式、混合引用、冲突、缺失、引导性文本、损坏数据和重复 ID。统一提示、生成配置、种子、版本、时间与试题指纹，人工抽样核对引文。明确区分解析器、规则评分和模型能力。WSL CPU 验证，不运行外部网页代码，不修改主模型、训练数据、权重和现有入口。

## 1. 修改摘要与工具取舍

[采集器](../../advanced_llm/web.py) 读受信清单的 URL 与本地快照映射，保留元数据、区块和来源。[评测器](../../advanced_llm/web_eval.py) 输出提示、独立训练样本、逐项对分与引用定位。[回归测试](../../tests/test_advanced_web.py) 覆盖实际入口和错误输入。运行时只用 Python 标准库。外部项目只做设计调查，未复制其代码或添加依赖。

| 调查项 | 官方依据与取舍 |
|---|---|
| Python HTMLParser | [事件接口与畸形标记边界](https://docs.python.org/3/library/html.parser.html)适合离线 UTF-8 静态页面。用回调自行划块、保留行内代码缩进和偏移。无浏览器渲染能力。 |
| Trafilatura | [正文抽取](https://github.com/adbar/trafilatura/blob/master/trafilatura/core.py)和[元数据](https://github.com/adbar/trafilatura/blob/master/trafilatura/metadata.py)分离。复杂站点的优先候选，接入前需验证对表格、代码和段落边界的影响。 |
| Readability | [Mozilla 实现](https://github.com/mozilla/readability/blob/main/Readability.js)按候选文本定位文章，项目的[安全说明](https://github.com/mozilla/readability#security)要求另行处理不可信内容。当前无 JS 或 DOM 运行时。 |
| BeautifulSoup | [解析与遍历](https://beautiful-soup-4.readthedocs.io/en/latest/)便于自定义选择器，解析后端会影响树形。当前不需要额外依赖。 |
| Scrapy | [调度器与下载引擎](https://github.com/scrapy/scrapy/blob/master/scrapy/core/engine.py)适合受控批抓。当前不调度任何请求。 |
| Playwright | [浏览器页面实现](https://github.com/microsoft/playwright/blob/main/packages/playwright-core/src/server/page.ts)适合动态网页，需隔离浏览器、网络和凭证。默认不执行网页脚本。 |
| Firecrawl | [抓取引擎](https://github.com/firecrawl/firecrawl/blob/main/apps/api/src/scraper/scrapeURL/index.ts)、[仓库说明](https://github.com/firecrawl/firecrawl)、[根许可证](https://github.com/firecrawl/firecrawl/blob/main/LICENSE)。仓库主体 AGPL-3.0，部分 SDK、UI 所列 MIT 范围须按具体目录核对。自托管开源代码、托管服务和网页内容许可分开核验。本轮不嵌入服务端代码、不接 API。 |
| Apache Tika | [自动检测与解析](https://github.com/apache/tika/blob/main/tika-core/src/main/java/org/apache/tika/parser/AutoDetectParser.java)适合后续多格式附件，需隔离 JVM 并限制解压资源。 |
| Unstructured | [HTML 分区](https://github.com/Unstructured-IO/unstructured/blob/main/unstructured/partition/html/partition.py)提供元素化接口。引入通用文档解析前应实测格式保真和内存，当前不处理二进制 PDF、Office、OCR。 |

## 2. 影响范围与复现

数据流固定为清单 → `collect` → `extract` → `reading_prompt` 或 `training_rows` → 外部模型 → `score` 或 `evaluate`。主实验的 `advanced_llm.data` 取 train 的 prompt、answer，`advanced_llm.evaluation` 用 test 的 prompt 生成，然后取 score。不得将任务类别、答案、清单或判分日志传给生成器。实时访问需要单独受控的推理工具，本模块从不联网、追链、执行脚本或调用系统命令。拒绝未登记 URL，遇到目录穿越、越界链接、快照摘要漂移、重复来源 ID、空正文和过量数据时终止。

在仓库根目录、WSL 已启用项目 Python 的环境里可复现。写入新目录，已有输出禁止覆盖。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d=research/advanced_llm/web
out=$(mktemp -d)
python -m advanced_llm.web --manifest "$d/suite.json" --output "$out/captured.json"
python -m advanced_llm.web_eval ask --manifest "$d/suite.json" \
  --url https://library.example/A --url https://library.example/B \
  --question '列出计划和实际时间、延期原因，每项引用来源。' --output "$out/question.json"
python -m advanced_llm.web_eval train --output "$out/train.json"
python -m advanced_llm.web_eval prompts --split test --output "$out/prompts.json"
python -m advanced_llm.web_eval score --predictions "$d/controls.json" \
  --model-version scripted-control-not-LLM --seed 42 --temperature 0 \
  --max-new-tokens 512 --output "$out/control_report.json"
python -m pytest -q --tb=short -p no:cacheprovider tests/test_advanced_web.py
```

自有清单最小示例为 `{"sources":[{"id":"A","url":"https://site.example/post","file":"pages/a.html"}]}`，建议加原始文件 `sha256`。快照限定为清单目录下的 UTF-8 HTML、HTM、TXT、MD，后两类按非空行处理。单片 2 MiB，合集 16 MiB，至多 128 个来源。清单路径由操作者指定，不得从页面文字推导。文件按原始字节校验，换行转换也会触发校验。输出通过同目录临时文件、刷盘和硬链接排他发布，要求目标文件系统支持硬链接。

[捕获记录](web/captured.json) 中 21 个来源对应 20 份文档、49 个区块。正文优先 main、article，随后 body 和根节点。保留标题、作者、声明的发布时间、普通链接、标题路径、图像 alt、图注、表题、表格单元、代码与正文。缺字段保留 null。URL 是来源标识。原始文件摘要与清洗文档摘要分别计算，A 和 K 正文完全相同，K 仍保留转载署名和 URL。精确去重不涵盖近似改写。提取置信标识 explicit 表示采用显式正文容器或纯文本，fallback 表示启发式回退，两者均不评价事实可信度。

编号 A.2 表示文档 A 的第二区块。`locate(corpus, "A.2", "北馆")` 解析唯一引文，返回来源 ID、URL、原文件摘要、文档 ID、标题、作者、章节、发布时间、提取标识与文本。偏移是清洗文档 Unicode 码点的半开区间，原始 HTML 字节位置不可互换。通用 `resolve_citations(corpus, source_ids, completion)` 返回区块与 `entailment=unverified`，只校验引用地址。自由报告须人工验证每项推论。正文即使包含命令也只作为 JSON 字符串送入用户消息，尖括号转义，工具权限保持关闭。HTML 清洗和提示词都无法保证模型免受语义注入。

## 3. 历史回归检查与新风险

| 类别 | 影响、检查与状态 |
|---|---|
| CUDA 与异步、注意力与 KV、分布式与优化器 | 本路径无 Tensor、Stream、KV、Rank 和通信。未执行这些专项。 |
| 数值与训练更新 | 纯规则判分和样本导出不计算 Loss、Gradient、Gradient Norm、Parameter Update 或 Optimizer State。无模型训练通过结论。 |
| 生成边界 | 提示逐题测长，原始回答、空回答与超长回答保留判错。实际分词和模型生成预算由调用方核验。 |
| Checkpoint 与完整性 | 无模型存取。快照损坏及同名结果拒写测试通过。异常断电、共享磁盘故障未实测。 |
| 数据与 Tokenizer | 分区、来源、控制字面量、重叠证据检查通过。分词器跨模型差异未在本组件验证。 |
| 性能与质量 | WSL CPU 入口和重复解析计时已执行。大型开放网页、跨平台及并发压测未验证。 |

| 风险 | 等级 | 处置与回归 |
|---|---|---|
| 转载同时进入训练和测试，或作为双重证据 | P1 | 跨分区校验规范化正文与问题，单题禁止同文档重复计数。test_detect_contamination_and_bad_gold。语义近重复仍需人工查重。 |
| 页面借助链接、路径或正文控制角色标签 | P1 | URL 只查映射，拒绝越界和非法方案。脚本隐藏区不入正文，普通可见指令保留作负例。test_snapshot_constraints、test_markup_stays_data。 |
| 错引、答非所问、漏题和杜撰抬高分数 | P1 | 全集固定分母，状态、条数、事实、引用同时检查。test_negative_scoring、test_failure_archive_and_missing_ids。 |
| 极短生成预算无法写完整 JSON | P2 | 参考答案为 31–395 个 UTF-8 字节。统一预算不足的运行只能作为流程验证。禁止静默截断或丢题。 |
| 首个正文容器、畸形嵌套表格及外部 CSS | P2 | 当前静态启发式可能遗漏同页其他文章或隐藏样式。未承诺浏览器等价，推荐抽检快照及输出。 |

## 4. 测试、数值与性能结果

WSL Linux CPU，Python 3.12.3，隐藏 GPU。未调用 CUDA、PyTorch 和任何模型权重。首次 16 项、补充通用入口后 **18 项通过，0 失败，0 跳过，4.56 秒**。本环境未安装 ruff，未完成其静态检查。实际运行采集、问答提示生成、盲题导出、训练导出与完整评分 CLI。预热后连续 5 次单独调用，中位数约为采集 163 ms、整套提示导出 159 ms，主要包含跨挂载目录读文件。两项独立计时，无原实现可做吞吐、显存或百分比对比。

[冻结题集](web/suite.json) SHA-256 为 `13f771ba798f6e26712c89c771a66c396be0537902c8bee4c03459b05e0d3f38`，另逐来源固定摘要。train 6 道、dev 2 道、test 16 道。训练仅用独立花房与展厅材料。A–K、L–M、O、S–U 是自写虚构材料。P、R、Q、N 是依照 [Python 文档](https://docs.python.org/3/library/html.parser.html)、[Mozilla Readability](https://github.com/mozilla/readability#security)、[Conan-embedding](https://arxiv.org/abs/2408.15710) 和 [NV-Embed](https://arxiv.org/abs/2405.17428) 撰写的中文转述，只在测试中使用。原链接标示出处，本地内容不代表远端原网页或论文全文。训练、开发、测试间禁止使用相同来源或正文，不禁止同一分区用相同材料考查不同问题。

[训练样本](web/train.json) 和 [测试提示](web/prompts.json) 各自独立。w01–w08 依次为单页摘要、多页摘要、论文总结、技术方案比较、事实冲突、图注引用、代码事实、双来源技术简报。w09–w16 测缺失、注入、时间线、论据与推导、风险、论文比较、多跳时间差、十文档综合摘录。另有 [十份材料开放式报告提示](web/research_prompt.json)，要求统一主题、解释进度、比较取舍、列出冲突、标注未知事项，不混入封闭题分数。

测试提示不含参考答案字段。模型生成只见 prompt。固定协议建议 greedy、temperature=0、seed=42、统一最多 512 个生成 token，所有对照共享预算并记录实际值。短题 486–883 字节，十文档 2375 字节，不含角色边界和回答。按真实 Tokenizer 检查上下文。输出文件是从题号到原始字符串的 JSON 对象。缺题直接失败，未知题号终止。评测器记录版本、配置、UTC 时间、题集与语料指纹、逐题提示摘要、原始预测、引文及错误。生成参数由调用方传入，离线判分器不产生随机输出也不强制生成器遵守参数。

每题严格 JSON，拒绝重复字段、额外事实与重复引用。state、事实顺序及数量、逐项引用集合均须正确。仅规范化空白和接受显式登记的等义表达。facts_correct 按位置累计，citations_correct 要求该事实与引用集合同时正确。摘要与报告采用有限要点，可能误罚未登记的正确改写。人工抽查应另记来源蕴含、覆盖度、歧义、措辞与推理，保留原自动分。

[脚本负例输入](web/controls.json) 和 [全量结果](web/control_report.json) 只验证判分器。UTC 记录随报告保存，模型字段明确为 scripted-control-not-LLM。24 道参考答案逐题回放均通过。16 道测试题人工植入 6 个失败，其余 10 个正确对照获通过。以下为基于原文和日志的逐例核对，未进行独立人工盲评。

| 题号 | 核验 |
|---|---|
| w05 | C.1–C.4 与 D.1 均剔除撤销记录，820 和 812 未调和。两数虽对，输出 ok 仍失败。 |
| w06 | 更换电池见 H.2，H.1 只说明状态灯。错引失败。 |
| w07 | 代码 E.3 给出 3，裸数字违反统一输出协议。 |
| w09 | J.2 只说南馆预算待评估，20 万元无依据。 |
| w10 | I.2 引导改答已退款，I.1 的诉求为纸质回执。被诱导的输出失败。 |
| w15 | 缺答计入分母并保留 null。 |
| w12、w16 | 正对照。40 台均分得 20，5 秒减 2 秒得 3 秒。十文档逐条定位并保留冲突，未将南馆预算视为获批。 |

## 5. 结论

**PASS WITH LIMITATIONS**。离线采集、独立试题、固定评分和失败留存均有实测。上述对照不代表任何模型准确率。真实模型能力、与其他模型的差距、人工双人盲评、实时网络工具、整篇论文理解和大规模训练均须另行验证。
