# 云端候选池下载和核验

## 开发前记录

- 本地 main 与 origin/main 为 cd653c842443d208b06b96d3e91307753fcd1327，已有修改和未跟踪材料清单在 outputs/fetch-initial-status.txt。按 AGENTS.md、docs/regression-audit-policy.md 与前轮语料审计执行，WSL 未安装发行版，在获授权的云端 Linux 跑 Python。隔离目录 /root/nanochat-fetch.tFZAl9/current 复用前轮副本，生成器 data/capability_tasks.py 和 data/verifiable_tasks.py 哈希与本地一致。
- 现有通用下载函数与模型权重脚本未覆盖本轮数据集版本、分区、断点与独立重验需求。新增可单独调用的离线数据准备入口。清单来自魔搭公开仓库树，指定文件、固定版本和大小、SHA256 → tmux 下载 → 断点及内容校验 → 分类与格式验收。LCCC 复用已隔离版本，未找到 KDConv，采用 OmniData/KdConv。未收到文本内 sandbox 链接指向的脚本或压缩包。
- 风险包括下错大型变体、重复下载合并版和分区、损坏续传、部分文件被误用、覆盖历史、跨集重复和磁盘耗尽。仅在新的独立数据目录运行，拒绝清单外路径、未校验文件和错误断点，完成后再发布文件。计划测试伪造长度、哈希、异常中断、离线复验和实际文件读取。回滚只需停止使用新目录，既有语料、分词器和默认训练不变。不启动训练、不推送 GitHub。

## 实际结果

下载和文件完整性 **PASS**。训练数据准入 **PASS WITH LIMITATIONS**，仅针对下列离线处理和读取验证。正式 D32 仍为 **BLOCKED**。未改训练参数，未运行训练、评测打分或 Git 推送。

云端数据根目录为 `/hy-tmp/datasets/nanochat-tFZAl9`，代码目录为 `/root/nanochat-fetch.tFZAl9/current`。会话名为 `nc-fetch-tFZAl9`。本轮下载仅访问魔搭数据接口。5 个仓库共 19 个文件，合计 5,885,531,042 字节。下载和两次离线重验均通过文件大小及 SHA256 检查。清单锁定每个文件的仓库、路径、版本、大小及摘要。MiniMind 的四个摘要额外对照作者文件。

| 来源与原始目录 | 读取结果 |
| --- | --- |
| [MiniMind](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files) · `base/minimind` | pretrain_t2t_mini.jsonl 共 1,270,238 条 text |
| 同源 · `sft/minimind` | sft_t2t_mini.jsonl 共 905,718 条 conversations |
| 同源 · `dpo/minimind` | dpo.jsonl 共 17,166 对 |
| 同源 · `agent_rl/minimind` | agent_rl.jsonl 共 39,988 条含 conversations 和 gt，仅检查外层结构 |
| [TinyBrain](https://www.modelscope.cn/datasets/caiwangzsnm/tinybrain-dataset) · `base/tinybrain` | pretrain_nano.parquet 共 540,616 条 |
| [中文维基精选](https://www.modelscope.cn/datasets/AI-ModelScope/wikipedia-cn-20230720-filtered) · `base/wiki` | 254,547 条 completion，接入仅接受 text 的入口时需映射 |
| [COIG-CQIA](https://www.modelscope.cn/datasets/m-a-p/COIG-CQIA) · `sft/coig` | 44,694 条。仅取 full 版，避免和分目录重复计数 |
| [KDConv](https://modelscope.cn/datasets/OmniData/KdConv) · `sft/kdconv` 和 `knowledge/kdconv` | 电影、音乐、旅游合计 4,500 段对话，每领域 train/dev/test 分别为 1,200/150/150 段，三个知识库各含 8,090/4,441/1,154 项。原始消息没有显式角色，不默认推断角色 |

已有 LCCC 在 `/hy-tmp/nanochat-corpus.bdzPfZ/v3/dialogues/accepted`，保留 train/val/test，未下载副本，未计入 19 个文件。

### 分类和排除规则

以 `views_v2` 为分类目录。`views` 是初次分类的对照结果。`window_2048` 来自二次分类。原始、分类、不同窗口和 MID 子集包含相同来源，切勿递归混为一个训练集。所有 *_review.jsonl 均为原文件行号及原因索引，不含训练样本。

- `views_v2/tinybrain/` 保留原文、类别、来源、质量和许可。中文文章 zh_education 210,260 篇（仅 fw22_3_4 与 fw22_4_5，供 MID 筛选），英文网页 web_en 109,788 条，数学 math 68,466 条，代码 code 38,508 条，百科 encyclopedia 37,061 条，古文和公版书 classics 32,756 条，论文 papers 23,727 条，合成 synthetic 14,151 条，英文书 books_en 5,083 条，法律 law 816 条。逐类回读 Parquet 元数据，合计与原始行数相同。类别沿用来源标签，不表示逐篇内容已人工审查。
- MiniMind 的普通会话转为 messages，保留 source_line。第一版因额外字段只识别出 7,209 条。复核 539,821 条仅带空推理占位的记录后，在派生数据中仅移除空字符串 reasoning_content，再检查正文及角色顺序。现有单轮 489,224 条、多轮 57,768 条，合计 546,992 条。另 273,823 条含推理、84,832 条含工具、71 条其他异常均保留原文并索引。未删除真实推理或工具字段来强行放行。
- COIG 使用 instruction、非空 input 和 output，44,693 条映射成功。第 41,971 行回答为空，转入复核。其他元数据通过原始行号追溯。DPO 仅转换共享提示且回答不同的偏好对，保留 prompt 消息和 chosen/rejected 文本。17,145 对通过，去除首尾空白后正反答案相同的 21 对单列。
- `synthetic/` 使用仓库生成器、种子 20261225 独立构造。附件仅提供 sandbox 链接，无法核对原包，不主张与原包内容相同。SFT 训练/开发 5,400/380，DPO 1,200/80，RLVR 1,950/150，独立评测开发/测试各 400 条。偏好负例为合成绑定错误，RLVR 覆盖复制、字段提取和三位数加法。分区、问题指纹、评测加载和判分测试限于此包。外部语料和该包之间仍需做交叉去重与语义近重复检查。

### 现有分词器的实读验证

使用云端已有的 /hy-tmp/lccc-bpe/tokenizer（词表 32,768，快照 SHA256 `23ce12c79ba79270665513d6f9511faee88a4f5db9ef38522d8d08acc2d8a389`）。这是离线数据检查条件，不修改正式词表或上下文长度。全量读取四类派生 JSONL，SFT 走 render_complete_supervised_prefix，计入移位前 2,049 个位置，仅保留完整回复，无截断。DPO 走 encode_row，正负两条均须通过 2,048 输入位置、监督和结束符检查。

| window_2048 下的主要文件 | 完整记录 | 同类其他记录 |
| --- | ---: | --- |
| sft_single_turn_han_both.jsonl | 392,427 | 96,630 条完整但未满足汉字条件，另 167 条过长 |
| sft_multi_turn_han_both.jsonl | 57,002 | 758 条完整但未满足汉字条件，另 8 条仅部分轮次放得下 |
| coig_instruction_complete.jsonl | 38,993 | 5,700 条放不下完整回答 |
| dpo_preference_complete.jsonl | 14,757 | 2,388 对过长 |

han_both 要求最后一轮用户、助手文本都含汉字，可能包含混合语言，不代表全中文或高质量。其余完整对话保存在 *_other.jsonl。过长样例按原文件行号可复核，单轮第 88,626 行、多轮第 545,384 行、COIG 第 1,011 行、DPO 第 4 行。复读检查 18 项分类输出、10 项窗口数据和索引、8 份合成分区及训练指纹的摘要。原始、两轮分类、窗口及合成数据合计约 12 GiB，数据盘剩余约 68 GiB。云端 /hy-tmp 为实例数据盘，保留策略由平台决定。本机只留脚本、清单和验证记录。

### 验证范围与历史回归

- 云端 Linux 离线 CPU 模式。下载与分类的新增用例在 tests/test_fetch_training_corpora.py、tests/test_prepare_downloads.py、tests/test_zh_supplement.py。和 test_chat_protocol、test_training_optimization 合跑，47 通过，2 跳过（CUDA、显式启用的 SFT 训练进程对照）。日志保留首轮及最终轮，计数不累加。
- 数据完整性和恢复（4.6）覆盖缺件、错误摘要、错误 Range、服务器忽略 Range、硬链接和软链接、部分下载、发布前校验、离线复查。数据管线与分词器（4.7）检查 JSON 解析、字段和来源追溯、分类计数、监督边界、真实分词和判分。上下文边界（4.4）检查完整回答与超长样本，未测试在线采样。训练正确性（4.3）限数据入口和监督掩码。
- CUDA 与异步生命周期（4.1）、模型数值（4.2）、KV 缓存与推理（4.5）、多卡与优化器（4.8）均无修改，未做专项复验。性能和代码质量（4.9）检查并发下载和文件大小，未做训练性能、显存或收敛对比。未验证全仓回归、梯度、检查点恢复、能力提升、完整语料授权范围或奖励多样性。下载校验不构成训练放行。

### 复查与复现

```bash
tmux attach -t nc-fetch-tFZAl9
# 在云端 shell 内执行，下列命令不需要联网
cd /root/nanochat-fetch.tFZAl9/current
source /hy-tmp/nanochat-a800/.venv/bin/activate
export PYTHONPATH="$PWD:$PWD/data" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export D=/hy-tmp/datasets/nanochat-tFZAl9
python -m scripts.fetch_training_corpora "$D" --offline
python -m pytest -q -rs --tb=short tests/test_{prepare_downloads,fetch_training_corpora,zh_supplement,chat_protocol,training_optimization}.py
```

首次在新目录下载时，复制本次 sources.json 到新目录可锁定相同版本，再执行以下命令。若需要重现 2048 窗口统计，在新的数据目录中使用本轮 window.py 和相同分词器。所有派生输出需指向尚不存在的路径。

```bash
export D=$(mktemp -d /hy-tmp/datasets/recheck.XXXXXX)
cp /hy-tmp/datasets/nanochat-tFZAl9/sources.json "$D/"
python -m scripts.fetch_training_corpora "$D" --workers 4
python -m scripts.prepare_downloads "$D" --output "$D/views_v2"
python -m scripts.prepare_zh_supplement --output "$D/synthetic"
python ../window.py
```

本地 outputs/fetch-tFZAl9 内保存清单、测试、执行脚本、检查脚本和校验记录。云端同份记录位于 /root/nanochat-fetch.tFZAl9/evidence。初版并行下载日志有行交错，已将下载器改为整行输出，逐文件校验以 verify2.log 为准。SHA256 如下。

| 文件 | SHA256 |
| --- | --- |
| sources.json | `0111e374389083ccc9fd3c19fc022b64ea266f1cc361facfc39de63ba079a272` |
| views_v2/inventory.csv | `94700c44a7ed13d3de40118d558fb587d2779f669c9c3143acdee681d396248a` |
| views_v2/report.json | `a1573987a141937ef0ac9fbc6c565212635ad9f449e40a191af3b99872d8320e` |
| synthetic/manifest.json | `863bf8406ce0a67e018e2955f88ba73f0bbc3b6df203714ccdc3e152d65e5841` |
| window_2048/manifest.json | `a14abf012ee2a923a421e40dfa070472e3f619a640d6c07987fbe03e969ea10e` |
| results.tgz | `08846cdd06f387760d64d980bc8576a5a34d83ab930977feba96fbfa298d1669` |
