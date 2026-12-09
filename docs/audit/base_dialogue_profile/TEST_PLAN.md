# 测试方案与复现

## 固定基线

GitHub HEAD 和本地 main 都指向 8ca07797fe40cb05bec720a7ae55c1dca98fcfd9。若工作树有改动，从该提交的 git archive 解包到 WSL 临时目录，用项目 .venv 运行。测试夹具完全合成，只在 TemporaryDirectory 中创建中间目录。

在源代码根目录执行，AUDIT_DIR 指向仓库内本报告目录，PYTHON 指向 Linux venv 的 Python。使用提交原始测试文件。

```bash
PYTHONDONTWRITEBYTECODE=1 "$PYTHON" -m pytest -q -rs -p no:cacheprovider \
  tests/data/test_profile_base_dialogue.py \
  tests/data/test_prepare_base_dialogue.py \
  tests/data/test_dialogue_cleaner_consistency.py \
  tests/data/test_raw_format_ingestion.py \
  tests/data/test_semantic_audit_workflow.py \
  tests/training/test_base_packing.py \
  tests/tokenizer/test_tokenizer_artifact_full_contract.py

PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 "$PYTHON" "$AUDIT_DIR/evidence/probe.py" all
```

独立探针支持单个场景名及 --output 文件。探针用断言固定本轮实际行为，包括已知异常。修复时将对应用例翻转为预期断言，再迁入生产测试目录。中间报告写入新建的临时目录。依赖清单在有 Git 元数据的工作区内，用 evidence/import_inventory.py <输出 JSON> --revision 8ca07797fe40cb05bec720a7ae55c1dca98fcfd9 生成。

## 分组测试与回归

| 组 | 夹具、独立预期与判定 | 对应 |
| --- | --- | --- |
| readers | 五格式、BOM、坏 UTF‑8、空文件/记录、数组、包装、单条跨 chunk、截断、错误 role/content、重复和空白差异。以手工记录数及异常类型核对，通过已发布工件验证状态和跨模式定位。 | B03–B06、R02 |
| languages | 20 条人工定向标注，脚本、整段 LID、片段覆盖分别取值。开关两种模式，各语言、Han-only、技术名词、SQL/JSON/公式、短文本和 emoji；手工核对分母。修复后扩大至多评委金标及逐类指标。 | D01 |
| quality | 小样本逐字符/句/段/n-gram 验算，合法短答、代码、公式、Markdown 和模板做负对照。Token 频次现有测试与真实 bundle 核验，后续补长文、locale 标点、角色块混入空白。 | D04、R06 |
| near_duplicates | 独立标明 12 对实质近重复/负例，先运行真实 signature 再以 SQLite screen 评估；分开容量限制的控制实验。扩大测试时按来源、模板、跨语、长度和数据集 split 划分金标，核对 top-k、截断覆盖和误报。 | D02 |
| parity | 三项政策同输入，核对正式及模拟逐条理由、角色、规范化、渲染、分集、exact/normalized、代表 ID、首问、轮次、标记。另验证漏标 split、跨 split、坏 gzip 和拒绝发布。 | B05、B06、D05 |
| tokens | 小型 BPE bundle、真实加载器与转换。固定语义指纹、词表、特殊 ID、普通编码、中文、分解式 Unicode、emoji、角色、分隔符、BOS；按位比较 x/y 和 crop/carry。复测加入 word bundle、多 shard/多 rank 和 GPU。 | B07 |
| reliability | SIGKILL 两种批次时点及发布暂存，两个进程争锁、库文件破坏、SQLite FULL、报告 ENOSPC、输入中途与晚变、状态篡改、同名目录争用。校验异常、退出码、旧游标及所有非 manifest 产物哈希。 | B01–B03、B08、R03 |
| performance | 360 条相似模板，哈希计数、cProfile、SQLite trace 和阶段计时。优化前定义保真断言，再比较逐条输出和吞吐/峰值内存。 | R05 |

## 后续关闭要求

- Frozen 语料、脚本版本和 SQLite 兼容模式下重放成功。每次修复必须证明训练语料、Tokenizer 契约及已有有效 checkpoint 的行为。
- 新读者/行为版本不得共用旧缓存签名。明确旧报告能否安全解读或需重跑。在 ext4 与实际部署文件系统运行 no-replace/integrity 回归。
- 真实评估集需要足量双标、裁决、置信区间和跨源/分集分布。当前 12 对为确认反例，用于定向回归。
- 根据精确/规范化重复、正式 split 和评测数据分别做门禁。近似与语义评分只做复核。
