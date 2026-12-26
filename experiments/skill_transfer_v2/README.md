# nanochat 23 项联合迁移 V2

本轮只进行微型研究。建议先阅读输出目录 REPORT.md，用浏览器打开 compare.html，或在 runs.csv 定位模型。所有训练和推理均在 WSL Linux 下完成。以当前仓库 .venv、CUDA BF16、PyTorch 2.9.1+cu128、已安装的 rustbpe 为环境。固定工作目录为仓库根目录。离线归档不是独立的 Python 环境，仍需仓库和相同依赖。

## 复用交付权重

本机使用已有目录。如果从压缩包恢复，在全新目录展开 research.zip 和 weights.zip，两个包按相对路径合并。将下列 o 设为新目录，v 设为其中的 code。使用仓库中现存实验时直接运行下列命令。

```bash
cd /mnt/d/Python/nanochat
py="$PWD/.venv/bin/python"
o=outputs/skill_transfer_v2_1226
v=experiments/skill_transfer_v2
export PYTHONPATH="$(realpath "$o")/frozen:$(realpath "$o")/frozen/skill_generalization:$(realpath "$v"):$PWD"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 NANOCHAT_OFFLINE=1 WANDB_MODE=offline
"$py" "$v/ask.py" "$o" aux/wording-s127 '复制ADC给的我' '复制ABC123456给我'
"$py" "$v/ask.py" "$o" main/Xfixed-s127 '复制ADC给我' '计算23+49'
```

必须用 plan.json 指明的切分、固定种子位置向量、权重和分词器。训练得到的 model.pt 是 state_dict，权重本身不包含输入位置钩子。ask.py 按题逐次生成，批大小不同可能带来近似并列 logits 的选词差异。逐题评测以保存的批次和停止标记为准。额外数字位置信号只从提示部分计算。无答案或任务标签输入。不加载来源不明的权重。

## 全新复现实验

不要将下列命令指向旧实验目录。上段变量需已定义，包含快照的旧目录作为只读源。Linux 文件校验区分换行符，请保留包内原始字节。

```bash
set -euo pipefail
src="$o"
o="$(mktemp -d "$PWD/outputs/transfer_run_XXXXXXXX")"
cp -r "$src/frozen" "$src/tokenizer" "$src/d32_formal.json" "$src/lccc" "$o/"
mkdir "$o/logs"
export PYTHONPATH="$o/frozen:$o/frozen/skill_generalization:$(realpath "$v"):$PWD"
"$py" "$v/corpus.py" "$o/data"
"$py" -u "$v/driver.py" "$o"
"$py" -u "$v/queue_eval.py" "$o"
"$py" -u "$v/lowmem.py" "$o" fault ctx special replay ablations
"$py" -u "$v/lowmem.py" "$o" ladder
"$py" -u "$v/practice.py" "$o"
"$py" -u "$v/wording.py" "$o"
"$py" -u "$v/crosscheck.py" "$o"
python3 "$v/results.py" "$o" strict
python3 "$v/ui_check.py" "$o"
```

非空数据目录禁止重复生成。从断点继续时复用同一目录、文件和硬件环境，跳过创建目录与生成样本的命令，重新运行未完成的训练程序。每四分之一训练保存一次状态，先检查摘要，再恢复模型、优化器、固定日程游标和损失记录。受损的状态只在隔离目录 fault2 中模拟。所有末步权重打包，体积较大的中间恢复文件只保留在本地。历史对照的重训见 logs/history.cmd，依赖上轮已有的 copy192 工件。report.py 是本次现场报告生成器，需要历史对照和数值修复前后证据，不能将新运行套用为本次现场报告。

## 证据说明

- data/train.jsonl 包含去重后的训练题、逐位演算目标、进位练习和同载荷替换字段。flags 控制是否启用替换。data/held.jsonl 为保留题。score.bench 另构造切换改写和训练抽样。aux 中的 JSONL 是附加训练集、长距离检索题与新挑战题。
- main 与 aux 下每个训练目录的 plan.json、done.json、trace.json、eval.jsonl、eval.json 分别记录配置、摘要、逐步损失与梯度范数、逐题生成和得分。stage 文件只在回放等指定方案上生成。challenge.jsonl 为追加盲题对照，fixedpair 的同题输出在 blind.jsonl，wording 的同题输出在 eval.jsonl 的 blind 组。
- A0～A7 为主实验，X 系列为消融，A7noreplay 为无回放。ladder 与 mixed 比较同一样本日程的排序。A5copy、A5math 和 A5both 比较单项与双项。A5long 与 XdigitLong 在一至四位上训练，不能把三位得分视作外推。practice、fixedpair 和 wording 均限定双任务。其中前两者共用 A5both-train.jsonl。标签 A5 或 Xfixed 在 plan.json 中代表网络开关，训练分组以目录名为准。
- 工程回归使用当前工作树，与冻结能力研究分开。数值复查在设置环境变量后执行 PYTHONPATH="$PWD:$PWD/experiments/skill_transfer_v2" "$py" "$v/numeric.py" "$o" numeric_new。目标目录必须未创建。未修改原阈值。logs 下 .cmd、.log、.exit 分别给出运行命令、标准输出与退出码。命令包含本地相对路径，需从本仓库根目录执行。初次失败的日志原样保留。
- 任务名、均值、标准差、最差种子、分母、失败样例和隐私标记见 CSV。所有原始输出优先查看 JSONL。示例均为合成数据。现有权重不适用于生产服务。
