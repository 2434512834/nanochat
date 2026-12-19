# WSL 训练与评测运行说明

[实测记录](workflow_verification.json) 分开记录小模型验证、工程构建和正式运行状态。
所有命令均在项目根目录的 WSL Linux 环境运行，使用已经安装依赖的 Python 环境。

## 工程环境

准备经过审查的目录。固定代码放入 project/，离线工具放入 bin/，依赖按用途放入 python/、node_modules/、include/、lib/。
项目中的可编辑文件只保留在任务清单中。构建目录不得包含隐私信息、隐藏答案和凭证。
目录中不能有符号链接，不能直接打包包含 .git 的工作区。应在 Linux 文件系统中存储以保留可执行位。

```bash
export NANOCHAT_BUILD_BUNDLES="$HOME/nanochat-bundles"
python -m scripts.build_bundle /path/to/reviewed-tree
```

把输出摘要同时填入公开 build 和隐藏 goal.build 的 bundle 字段。以下是公开构建配置的示例。

```json
{
  "bundle": "<sha256>",
  "setup": [
    ["cmake", "-S", ".", "-B", "out", "-G", "Ninja"],
    ["cmake", "--build", "out", "-j", "2"]
  ],
  "argv": ["ctest", "--test-dir", "out", "--output-on-failure"]
}
```

每个构建在独立的临时工作区中执行，最多 16 个准备步骤，任一步骤失败立即停止。
隐藏测试需要稳定的 expected 输出，避免把耗时等可变文本作为期望值。不要将隐藏命令或结果放入可读的 project/。
模型可以分页列出、读取固定源码。已运行 2304 个头文件、一个 main.cpp 和一个 CMakeLists.txt 的合成工程测试。
实际项目仍受本机 Linux 工具链、2 GiB 临时空间、150 秒墙钟和依赖兼容性限制。
禁止网络，未验证需要特权服务、外部数据库或在线安装依赖的项目。

## 正式规模实验

须预先准备 32768 词表的 tokenizer 和数据。设置 NANOCHAT_BASE_DIR 为正式训练根目录，避免复用试训的 1024 词表。
多进程使用单机 torchrun，workers 应与可用设备数和批量匹配。以下以两卡为例。

```bash
python -m scripts.scaling_law runs/formal_scaling.json --output outputs/grid --workers 2 --estimate
python -m scripts.scaling_law runs/formal_scaling.json --output outputs/grid --workers 2 --execute --chunk-steps 1000
python -m scripts.scaling_law runs/formal_scaling.json --output outputs/grid --workers 2 --resume-grid --chunk-steps 1000
```

不指定 chunk-steps 时将持续执行。该参数限制当前试验从本次启动开始的更新数，完成后会继续下一组。
progress.json 中 paused 是可续训状态，complete 才代表全部试验完成。
保持数据、解释器、启动参数及目录不变。每 1000 步保存一次正式检查点，请按磁盘预算调整初始配方。
超出 FLOPs 容差的试验保留原始分数，排除在排名和拟合之外。计算量估算不代表实际训练进度。

## 22 项评测

配置是包含 split 和 metrics 的 JSON。metrics 必须使用 [严格策略](../eval/strict_policy.json) 的所有指标名和协议名。
dev 与 final 各准备独立配置和数据。每项固定 sha256。可先用部分 dev 配置检查缺项，退出码 2 表示需要补齐。
正式运行前执行 [训练数据指纹登记](../eval/STRICT.md)，并确认候选检查点已通过训练期晋级。

```bash
python -m eval.run_matrix outputs/formal dev.json --split dev --check
python -m eval.run_matrix outputs/formal dev.json --split dev
python -m eval.strict outputs/formal select outputs/formal/matrix-dev outputs/formal/training.sha256
python -m eval.run_matrix outputs/formal final.json --split final
```

- language 使用 corpus、window、device。Validation Loss 和 BPB 可复用一次模型前向统计。
- fixed 使用 suite、max_new_tokens、device。仅适用于与项目固定答案评分协议一致的题目。
- runner 使用 dataset、argv、timeout。需要可信任的外部评测程序，支持代码执行、软件工程、工具、盲测等专项协议。执行器本身在宿主机运行，不能直接在宿主机执行模型生成的程序。实际提交必须由执行器在隔离环境内处理。

runner 的 dataset 为 UTF-8 JSONL，每行带唯一 prompt，其他字段由专项程序解释。
程序以 argv 加一个输出文件路径启动。标准输入是 JSON，含 checkpoint_id、directory、step、split、benchmark、protocol、dataset、dataset_sha256、sample_hashes。
输出 JSON 必须回传 checkpoint_id、split、benchmark、protocol、dataset_sha256，并提供 scores 对象，将每条 sample_hash 映射到 0 至 1 的分数。
仅适用于等权样本均值。执行器须负责官方协议、隔离、授权和盲评。不会根据答案伪造分数。

运行器逐项落盘，复用结果前核对绑定和样本。冻结后不再运行开发评测，最终报告仅接受已选 checkpoint。
只有四项小模型开发探针实测，其他协议的调度生命周期由测试替身验证。未运行任何真实最终保留集。

