# Phase-02 纯文字清洗审计

## 修改前基线与范围

- Git HEAD：`969605f505095606950f5ed4fa35be52d92606be`。工作区有大量既存修改与删除；`data/cli.py` 修改前已有用户更改，未清理。
- WSL `.venv/bin/python -m pytest data/tests/test_quality_provenance.py tests/test_training_quality_ops.py tests/test_session_quality.py -q`：54 passed。
- 调用链：`scripts/training_quality.py` → `nanochat.training_ops.quality.audit_sources` → `data.dataset_reader.iter_records` → `quality_rules` 与 SQLite `QualityIndex` → findings、accepted、quarantine、manifest 原子发布。`data.cli` 原有 inspect、validate、convert、verify、quality-review 等入口，未提供 clean 命令。
- 现有规则默认 `report_only`；`quarantine` / `filter` 可以输出训练视图，但未通过 YAML 的统一数据 CLI 暴露。评分中可读性、语言正确性、问答相关性、可验证性明确列为 `unscored`。

## 影响、根因与修改前计划

确认的工程缺口（P2）：现有文件级质量审计只能经独立脚本和 JSON 配置进入，缺少用户要求的 YAML 清洗入口。修改 `data/cli.py`，复用 `audit_sources`，新增小型 YAML 样例和 CLI 回归测试。风险为配置路径解析、旧 CLI 兼容、清洗结果被误认为可直接训练。验收包括真实 CLI、原始文件哈希不变、隔离输出、无覆盖、配置异常、相关回归。此次不改变规则阈值或训练准入逻辑。

## C01–C50 状态

状态“部分”表示发现相关代码，尚不代表达到任务列出的完整标准。“未验证”表示本次没有足够静态与动态证据。

| 项目 | 修改前 | 本次修改后 |
|---|---|---|
| C01 Unicode 规范化 | 部分：比较哈希 NFC | 未变 |
| C02 编码识别 | 部分 | 未变 |
| C03 乱码处理 | 部分：检测 | 未变 |
| C04 不可见字符 | 部分：控制字符检测 | 未变 |
| C05 空白规范化 | 部分：比较规范化 | 未变 |
| C06 HTML 正文 | 部分：标签信号 | 未变 |
| C07 Markdown 保护 | 未验证 | 未变 |
| C08 文档完整性 | 未验证 | 未变 |
| C09 特殊 Token | 未验证 | 未变 |
| C10 格式验证 | 部分：现有 reader 与协议校验 | 未变 |
| C11 精确去重 | 部分：SQLite 身份索引 | 未变 |
| C12 近似去重 | 部分：prefix/LSH 候选 | 未变 |
| C13 分区隔离 | 部分：held-out 先注册 | 未变 |
| C14 评测污染 | 部分 | 未变 |
| C15 血缘追溯 | 部分：source/row/哈希 | 未变 |
| C16 语言识别 | 未验证 | 未变 |
| C17 语言比例 | 部分：汉字占比信号 | 未变 |
| C18 重复字符 | 部分：规则信号 | 未变 |
| C19 重复短语 | 未验证 | 未变 |
| C20 重复句子 | 未验证 | 未变 |
| C21 重复段落 | 部分：规则信号 | 未变 |
| C22 N-gram 重复 | 部分：字符 shingle | 未变 |
| C23 信息密度 | 部分：不同字符占比 | 未变 |
| C24 信息熵 | 部分：字符熵 | 未变 |
| C25 广告垃圾 | 部分：基础规则 | 未变 |
| C26 网页噪声 | 未验证 | 未变 |
| C27 可读性 | 未评分 | 未变 |
| C28 语言正确性 | 未评分 | 未变 |
| C29 语义连贯性 | 未验证 | 未变 |
| C30 多维评分 | 部分；四项 unscored | 未变 |
| C31 可选 PPL | 未验证 | 未变 |
| C32 语义去重 | 部分：可选本地向量路径 | 未变 |
| C33 模板去重 | 部分：身份信号 | 未变 |
| C34 合成数据质量 | 未验证 | 未变 |
| C35 PII | 部分：possible_sensitive 信号 | 未变 |
| C36 多轮对话 | 部分：角色与顺序校验 | 未变 |
| C37 问答相关性 | 未评分 | 未变 |
| C38 无效回答 | 部分：空答案检测 | 未变 |
| C39 上下文一致性 | 未验证 | 未变 |
| C40 推理完整性 | 未验证 | 未变 |
| C41 数学/RLVR | 未验证 | 未变 |
| C42 代码结构 | 部分：Python AST 解析 | 未变 |
| C43 偏好数据 | 未验证 | 未变 |
| C44 奖励标签 | 未验证 | 未变 |
| C45 蒸馏数据 | 未验证 | 未变 |
| C46 统一 CLI/YAML | 未实现 | 部分：`data.cli clean` 可用 |
| C47 流式并发 | 部分：流式、SQLite；并发未验证 | 未变 |
| C48 中断恢复 | 未验证 | 未变 |
| C49 隔离复核 | 部分：隔离与 review 输出 | 未变 |
| C50 自动报告 | 部分：审计 Manifest 与统计 | 未变 |

Phase-01 采集此前只完成局部修复，不能假定已完成。本阶段未访问或修改封存评测集。
