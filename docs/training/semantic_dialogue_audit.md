# BASE 对话离线语义审核

先用 `data.base.profile_base_dialogue --semantic-sample-per-stratum 1` 生成完整画像。画像目录旁的 `.<目录名>.checkpoint/state.sqlite` 须保留。审核入口只读该索引，核对已发布画像、SQLite 完整性、逐文件处理游标和原始 SHA256。带部分画像、未收录的文件或不一致的指纹均会被拒绝。

复制 `configs/base/semantic_audit.yaml` 并填写完整画像目录、独立输出目录和审核人员身份。相对路径以配置文件目录为基准。`sampling` 配置种子、每层样本和总体上限。配置或输入快照变化时使用新的输出目录。`review` 声明维度和每类最低人数，`quality_gate` 分别约束每层每维度的覆盖率、一致率、Flag、Uncertain 及仲裁。YAML 使用 PyYAML，人工工作簿读取需要 `openpyxl`，导出复用项目已有的 XlsxWriter。

```powershell
$config = 'configs/base/semantic_audit.yaml'
python -m scripts.data.semantic_audit validate --config $config
python -m scripts.data.semantic_audit sample --config $config
python -m scripts.data.semantic_audit export-excel --config $config --reviewer human_01
python -m scripts.data.semantic_audit import-human --config $config --reviewer human_01 --input completed-human_01.xlsx
python -m scripts.data.semantic_audit import-ai --config $config --reviewer ai_01 --input ai_01.jsonl
python -m scripts.data.semantic_audit analyze --config $config
python -m scripts.data.semantic_audit adjudicate --config $config --reviewer adjudicator_01 --input adjudication.jsonl
python -m scripts.data.semantic_audit analyze --config $config
```

每位人工审核者单独导出模板。导入逐格校验源文本、样本身份及审核维度，拒绝公式和重复提交。AI 和仲裁 JSONL 每行包含 `sample_id`、`sample_fingerprint`、`reviewer_id` 和 `checks`。`checks` 按维度保存 `verdict`、可选 `reason`、`error_category`、`evidence`、`confidence`（0–1）和 `score`（1–5）。`flag` 需填写理由和错误类别，`uncertain` 与仲裁需填写理由。仲裁提交允许只包含有争议的维度，原始意见保留在独立制品中。身份字段是人工交接约束，审核者身份最终以组织的工作簿分发和回收过程为准。

`analyze` 对各层各维度汇报 AI 内部、人工内部和交叉配对一致率及 Cohen's kappa。无有效变异时 kappa 为 `null`。争议清单展示需要仲裁的样本及维度，人工共识或仲裁生成最终意见。样本权重为该层总体除以所选样本数，缺失判定的权重保留在分母。门禁未通过时退出码为 1，报告仍保留。提交和报告由指纹绑定，重复分析相同提交可重跑。

`sampling.strata_fields` 可选择来源、`split`、`script`、`language`、`turn_bucket` 和 `length_bucket`。按语言抽样需要重新生成 v9 画像，启用 `--language-id` 后使用已有的对话语言预测，未识别或未启用时记录 `unknown`。仍可按旧字段读取旧画像已保存的索引。创建新画像时为 v9 准备新的输出目录。

AI 默认离线，可直接导入现有意见。需要调用 OpenAI 或 Anthropic 时，将 `ai_execution.offline` 置为 `false`，在 `ai_execution.models` 中为审核员指定 `provider` 和 `model`，并通过环境变量提供 `OPENAI_API_KEY` 或 `ANTHROPIC_API_KEY`。执行 `review-ai --reviewer ai_01 --allow-send-dialogues` 前确认样本可发给所选服务。每次请求只包含当前样本，超时和可重试 HTTP 错误由配置控制，成功响应逐样本缓存并绑定模型、提示版本和样本指纹。重复执行复用已验证缓存。

`analyze --summary-excel` 生成包含门禁、分层统计、争议和仲裁 Gold 结果的汇总工作簿。Gold 分析仅使用独立仲裁的确定性结论，分别报告误报、漏报和不可比较样本。整个流程不触发训练或修改原始语料。

## 验证记录

本地定向回归 5 项通过，耗时 6.23 秒。覆盖完整画像索引、原始源文件变动拒绝、重复抽样、人工模板防篡改、重复提交、仲裁门禁、加权统计、汇总工作簿、动态语言分层和 AI 请求的失败重试及缓存恢复。语言分层测试使用可控分类器，AI 测试替换了网络传输，离线端到端测试禁止打开网络连接。真实 OpenAI 与 Anthropic 调用仍待凭据及数据授权验证。

云端验证尚未执行。原 RTX 3090 实例的 SSH 端口再次拒绝连接，复查超时。实例恢复后可将本次文件同步到隔离目录，执行 `python -m pytest -q tests/data/test_semantic_audit_workflow.py tests/data/test_profile_base_dialogue.py -k 'semantic or language_strata or weighted_report or resume'`。

实现文件为 `scripts/data/semantic_audit.py` 和 `data/base/semantic_audit_{config,inputs,results,workbook}.py`。已有 `data/base/semantic_dialogue_audit.py` 增加可选抽样上限和审核维度参数，旧的调用默认保持原有设置。测试位于 `tests/data/test_semantic_audit_workflow.py`。
