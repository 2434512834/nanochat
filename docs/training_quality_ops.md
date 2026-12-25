# 本地数据质量与分区隔离

开发状态 IMPLEMENTED，运行状态 NOT VERIFIED。本轮没有执行命令。以下示例在 WSL 仓库根目录使用项目 Python 环境。需要已有数据，JSON 数组的流式解析还要求项目 data 可选依赖 ijson。

## 直接检查

```bash
python -m scripts.training_quality \
  --source base train data/mid/base.jsonl \
  --source base validation data/mid/base_val.jsonl \
  --output out/quality-base-v1
python -m pytest -q tests/test_training_quality_ops.py
```

省略输出目录时只在终端显示汇总。状态 BLOCKED 或读写失败返回 2。单分区、缺少来源信息、启发式发现和不完整的近重复召回会发出告警。质量报告只覆盖显式提供的文件，不能单独证明正式准入或封存集隔离。

## 配置示例

把下列 JSON 保存为 `quality.json` 后可执行 `python -m scripts.training_quality --config quality.json --output out/quality-code-v1`。示例只适用于未混入人工审阅样本的原始程序模板数据。

```json
{
  "sources": [
    {"source_id":"code","path":"data/mid/code.jsonl","split":"train","origin":"TEMPLATE","task":"code","code_language":"python"},
    {"source_id":"code","path":"data/mid/code_val.jsonl","split":"validation","origin":"TEMPLATE","task":"code","code_language":"python"}
  ],
  "options": {
    "policy":"report_only",
    "rules":{"min_chars":2,"max_chars":100000,"max_control_ratio":0,"max_replacement_ratio":0},
    "near_method":"prefix","near_threshold":0.85,"examples":20,
    "reject":["possible_sensitive","duplicate_normalized"],
    "block_cross":["gold_in_prompt","near"],
    "task_groups":{"binding":["name","attribute"],"copy":["source_string","length"],
                   "composition":["operations"],"logic":["rule","graph_signature"]}
  }
}
```

- 文件来源使用 `source_id, path, split`。可以提供 `sha256` 钉住字节身份。每个文件扫描前后核对版本、字节摘要，版本或哈希变化将终止发布。额外字段包括 dataset_name、dataset_version、created_at、license、parent_dataset、language、domain、task、stage。配置中保留来源声明，授权有效性仍需人工确认。
- reader 沿用 data.dataset_reader 的 TXT、CSV、JSON、JSONL、Parquet 设置。原生连续长文可使用一篇一行的 JSONL 或 Parquet，注明 `long_type=native_document` 及行级 `source_document_id`。TXT 默认一行一条，分隔符切分可用 `{"text_mode":"separator","separator":"\\n\\n"}`。文件模式只适合单个可放进内存的文档。
- split 可选 train、dev、validation、test、ood、sealed_test，val 和 valid 归入 validation。蒸馏、奖励、回放、旧模型生成数据指定 train 并注明 stage。只有训练记录可出现在导出的训练视图里。样本分区声明与实际不一致、跨分区重复文本、提示、问答、会话、反事实组、语义簇或任务组均阻塞。task_groups 为每种任务指定必需的组合键，缺键阻塞。模板、实体组合、操作序列、种子、局部重叠默认只提供复核线索，可用 block_cross 增加拦截项。与保留集答案的子串匹配只检查长度至少 answer_min_chars 的标注答案，默认 12 字符。不能证明不存在语义改写泄漏。
- 保持原始文本和 NFC 加换行规范化的身份分离，标点、大小写、空格和宽度不改写。局部片段默认采用 96 字符窗口、半窗步长。near_method 选 prefix 会按全局有序前缀筛选，再确认字符 5-gram Jaccard，选 lsh 使用 32 个 MinHash、8 个分带做近似召回，选 off 关闭。默认每种比较最多 1000 万对，超限停止。语义去重默认 NOT EXECUTED，可配 semantic_model 为本地模型版本，记录需带同名 embedding_model 与有限非零 embedding 向量，逐对计算余弦相似度。没有自动下载或外部请求。
- quality_rules.configuration 中声明阈值和可选标记。reject 默认空，只按指定规则和结构性问题拒收。空回答、乱码、非法角色、错误顺序、无监督记录等逐项统计。重复字符、广告、HTML、敏感信息、数字与标点比例、汉字比例、相同问答均属于线索。精确复制任务应保留合法相同问答。字符熵和字符多样性仅作统计，语言正确性、可读性、问答相关性、可验证性及模型和人工评分无证据时留空。
- report_only 仅写 manifest.json 与逐来源 findings。filter 新增 accepted.jsonl，quarantine 再新增 quarantine.jsonl，按来源编号区分。隔离项采用文件 SHA、记录位置、原因和记录指纹定位原始内容，避免重复导出敏感数据。目录必须全新。发现拒收项后原始输入仍标为 BLOCKED，新视图必须另建版本并重新审计，不能直接替换正式配方。所有文件在本机处理，临时 SQLite 索引随审计结束释放。磁盘需预留文本、索引、候选集合及输出空间。

## 真实与合成来源

`scripts.prepare_formal_data.mid_rows` 的 long 将 64 条独立对话拼接，fusion 合并独立任务，code 使用重复程序结构，math 等由任务生成器构造。此类 long 应标为 concatenated。另可声明 continuous_dialogue、related_documents、constructed_dependency 或 unknown。拼接长度不能说明已学会长距离依赖。`scripts.reviewed_mid` 将审阅回复和其他数据追加到同一文件，缺少独立来源证明时整文件应标 MIXED 或 UNKNOWN。

origin 支持 REAL、SYNTHETIC、TEMPLATE、DISTILLED、HUMAN_REVIEWED、MIXED、UNKNOWN。优先使用行级声明，按分区报告样本、来源、模板和唯一内容数。Python 代码仅用 AST 统计语法、函数、结构重复和测试存在性，未执行样本或测试。输入及监督占比只采纳已提供的整数 inputs 和 supervised，存在缺失分母时留空。配方端可调用 `audit_rows([{"source_id":"s","split":"train","rows":records}, ...])`，其中 records 是已解析的一次性迭代器，调用方负责核验源文件、Tokenizer 和渲染身份，未提交的曝光量不能计为参数更新量。

## 变更与待验

基线 `main@cd653c8` 与本地 origin/main 一致，工作区已有多项并行改动。本模块仅增加 quality、quality_index、quality_rules、CLI 和测试，复用现有读取器、会话协议、Parquet 质量规则和指纹。调用链为 CLI 或配方 → 流式读取 → 结构检查 → SQLite 分区和重复索引 → 生成报告和可选新视图。主要风险涵盖错误解析、分区污染、过期指纹、误筛和临时磁盘耗尽。待在 WSL 运行上述回归并补充大语料、并发发布与中断恢复测试。模块不改动模型、优化器、CUDA、KV 或训练计数器。
