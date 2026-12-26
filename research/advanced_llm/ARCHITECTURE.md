# 文字模型研发入口

[进度与阻塞](PROGRESS.md) · [基准数据](../../实验报告/前沿研究/BENCHMARK_RESULTS.md) · [配置约束](HYPERPARAMETERS.md) · [稳定版地图](../ARCHITECTURE.md)

在 WSL 的仓库根目录执行，使用已配置 torch、PyArrow、rustbpe、tiktoken 的 Linux Python。每次指定未使用的输出路径。Shell 仅暴露第一张可见卡，保留显式隐藏。未指定动作只打印帮助。实验只读既有语料。以下示例中搜索动作只生成配方。

```bash
export NANOCHAT_TRAIN_PYTHON="$(command -v python)"
data=/mnt/d/data/nanochat/lccc_base
bash runs/advanced_llm.sh train configs/advanced_llm/A{0..8}.json --device cuda --dataset "$data" --out outputs/short-new
bash runs/advanced_llm.sh train configs/advanced_llm/A{1..5}_12k.json --device cuda --dataset "$data" --out outputs/long-new
bash runs/advanced_llm.sh curriculum cuda "$data" outputs/reading-new
bash runs/advanced_llm.sh search configs/advanced_llm/A1.json --kv-heads 1 2 4 --gdn-every 0 2 --rotary 1 .25 --out outputs/grid-new
```

最后一条加上 `--device cpu --dataset "$data"` 后会真实训练。小模型复现和正式从零训练使用不同配置。正式档 `runs/ampere.sh a100`、`runs/ampere.sh a800` 仍为单卡，消费卡实验档 `runs/4060_full.sh` 仍兼容 4090 与 5090。硬件未在本轮复测。高级配方不接受这些稳定版的检查点。

## 共享与隔离

|边界|实现与证据|
|---|---|
|配置|[config.py](../../advanced_llm/config.py) 保存不可变 Recipe，先做强类型、用途和组合检查，再交由 GPTConfig 校验维度。整张配置随检查点保存。单独的 base() 不能还原按层布局|
|装配|[model.py](../../advanced_llm/model.py) 的 AdvancedGPT 复用本地 GPT、Block、FFN、Smear、Backout、RMSNorm 与 LM Head。构造时安装指定层，随后统一初始化。主循环不解读层比例。训练采用本地交叉熵和路由接口，评测重新创建同配方并逐张量检查|
|位置与状态|[position.py](../../advanced_llm/position.py) 按原生长度生成表。GDN 更新状态与卷积历史，其他层用 KV，QSA 还保留索引历史。每次成功前向后提交待定状态。Cache reset、复制、连续批收集和拆分携带模型所有者。训练或重新载入后旧缓存失效。禁止直接修改参数后沿用旧缓存|
|数据|[data.py](../../advanced_llm/data.py) 从同一份内存字节解析和计算指纹。先保留验证文档，再排除训练重复。BASE 以 BOS 分隔、屏蔽 BOS 的预测。SFT 只监督完成段及结束符，使用独立开发集|
|实验|[experiment.py](../../advanced_llm/experiment.py) 单进程训练，按全窗口标签总数归一并检查梯度、更新及优化器矩。显存包含诊断参数副本。训练路径未加入自动多卡分派。双进程验证单列于 [分布式记录](DISTRIBUTED.md)|
|恢复|[checkpoint.py](../../advanced_llm/checkpoint.py) 在同目录暂存、fsync 并无覆盖链接，先发布数据后发布摘要，加载仅接受配套记录。中断会留下孤立文件，应从先前完整步骤恢复到新目录。目录须支持硬链接。不对不可信外部权重开放|
|评测|[evaluation.py](../../advanced_llm/evaluation.py) 整段输出、分块位置、末位 logits、独立生成与失败记录。禁止工具代答。中文套件用固定历史，多轮自由历史另测。跨模型协议见 [EVALUATION](EVALUATION.md)|
|搜索|[search.py](../../advanced_llm/search.py) 枚举 KV 头数、GDN 间隔和旋转比例，同一批张量逐项训练。只按开发损失排序，不自动发布或反馈测试集。当前没有宽度、FFN 与专家数联合搜索|

## 中断重启

```bash
bash runs/advanced_llm.sh train configs/advanced_llm/A3.json --device cuda --dataset "$data" --stop-after 4 --out outputs/part-new
bash runs/advanced_llm.sh train configs/advanced_llm/A3.json --device cuda --dataset "$data" --resume outputs/part-new/A3/step-000004.json --out outputs/rest-new
```

训练步数写在配方内，中途停用 stop-after，不能把总步数改短。续训使用相同工作树的代码摘要、设备、语料、token 顺序、词表与配方，SFT 还须提供同一个父记录。恢复只覆盖本研究入口实际使用的 torch CPU、CUDA RNG，固定数据顺序重建，无 FP16 scaler。已运行的历史工作区含未提交基线，干净分支可重新训练，若摘要不同将拒绝交叉续训。

本机稳定版的三份硬件 Shell、教师清单和根目录旧审计包含基线未提交文件。它们留在原工作区，本分支提交未代为纳入。在其他机器上检出高级分支时，使用随附的 runs/advanced_llm.sh 和自备合规语料。稳定版脚本、私有数据与离线权重依赖本机环境。

## 从本地已完成的实验推理

[推理入口](../../advanced_llm/infer.py) 强制选择 SDPA 后端。auto 由 PyTorch 自动分派，math 用于短窗口对照，上限 4096，避免在长窗口显式构造过大的注意力矩阵。仅加载可信的本地实验。出现源文件、词表、配方或权重摘要不匹配时应回到原训练环境。对新训练请替换目录，输出文件需使用新路径。

```bash
model=outputs/advanced_llm_v1/A9_extended
probe=$(mktemp -d)
python -m advanced_llm.infer "$model" --device cuda --backend math --prompt '只输出数字，三加四等于几？'
python -m advanced_llm.infer "$model" --device cuda --backend math --evaluate "$probe/math.json"
python -m research.advanced_llm.cache_precision_probe "$model" /mnt/d/data/nanochat/lccc_base "$probe/cache.json"
```

独立提问实测返回 `24+2`，计算和格式均失败。[全部试题与误差](../../实验报告/前沿研究/BENCHMARK_RESULTS.md) 单独保留。此入口不启用计算器、搜索或教师模型。
