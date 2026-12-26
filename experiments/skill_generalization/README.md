# nanochat 小样本泛化实验

从项目根目录在 Linux 或 WSL 运行。目录中的脚本互相按文件名导入，运行前将仓库根路径放入 PYTHONPATH。实验使用 nanochat.gpt.GPT 的 plain 架构，训练需要支持 BF16 和 CUDA Graph 的 GPU。请给每组实验指定新的目录。复制实验的字符位置编码只用于这里的实验分支。正式模型加载器没有修改。

## 加载随报告交付的复制模型

```bash
export PYTHONPATH="$PWD"
E=experiments/skill_generalization
O=outputs/skill_generalization_20261225
python "$E/predict.py" "$O/copy192" '复制ABC给我' '复制ADC给我' '复制ADC给的我'
python "$E/predict.py" "$O/copy192" --replay "$(mktemp -d)/replay"
python -m pytest -q "$E/test_lab.py"
```

使用交付包时，若在其他位置解压，请把 O 改为解压后含 copy192 的目录，E 改为包含 predict.py 的目录。运行需要仓库及依赖。模型只接受 metrics.json 中列出的字符，遇到未知字符会明确报错。传入新的提示时只读取权重、字符表和位置向量。重放时加载历史题面与答案，只有题面进入生成函数。

## 重建实验

```bash
export PYTHONPATH="$PWD"
E=experiments/skill_generalization
R=$(mktemp -d)
python "$E/copy_run.py" "$R/cfirst"
python "$E/transfer.py" "$R/explore" --sizes 96 192 384 768
python "$E/confirm.py" "$R/blind"
python "$E/catalog.py" "$R/indiv"
python "$E/catalog.py" "$R/joint1" --joint --steps 5000 --dim 192
python "$E/paired.py" "$R/paired"
python "$E/commands.py" "$R/cmd4"
python "$E/permute.py" "$R/permute"
python "$E/phrasing.py" "$R/phrase"
python "$E/audit.py" "$R"
python "$E/bpe_run.py" "$R/bpe32" --tokenizer /hy-tmp/lccc-bpe/tokenizer --modes raw position split
python "$E/bpe_run.py" "$R/bpeplain" --tokenizer /hy-tmp/lccc-bpe/tokenizer --modes plain_split
python "$E/addition.py" "$R/sums"
python "$E/extra_audit.py" "$R"
python "$E/contrast.py" "$R/contrast"
python "$E/contrast.py" "$R/longer" --long
python "$E/finish.py" "$R"
```

audit.py 对照训练数据摘要、模型参数更新及逐题生成重新判分。extra_audit.py 复核 BPE 和加法，finish.py 复核后续多指令实验。不要使用 Python -O 关闭校验。BPE 实验需提供报告中同指纹的本地 tokenizer。初筛和独立确认的题目、图捕获、数据量与模板分开保存。复现时硬件、库版本和并发负载可能影响结果。

## 数据与评估

- modules.py 按 23 个编号构造代表任务，variants.py 扩充训练说法。paired.py 控制内容、标签、输入顺序、初始化和训练预算。export.py 从证据目录的 overview.json 校验生成数据，viewer.py 结合 demo.json.gz 构建离线查看页。
- copy_cases.py、transfer.py、confirm.py 分别负责基础样本、字母数字混合与独立确认。commands.py 至 contrast.py 进一步检验操作切换、符号置换、问法变化、逐位加法。answer 只作为训练目标和评估标准。训练标签忽略提示，监督答案和 EOS。
- lab.py 用因果前缀和当前解码步生成位置提示。字符连续段在非字母数字处分界，训练时源段和回答共用随机位置偏移，测试时偏移为零。end 组另外标记连续段后的可见边界。它针对单段大写字母和数字设计。没有用真实答案长度限制输出，也不调用字符串执行器。
- 复制演示中 ABC 是训练样本，ADC 从训练排除。examples 是明确标出的探针，包含训练题，不能加入无人见过的题集分数。所有百分比要求完整解码与 EOS，不能按逐 token 命中率解释。
