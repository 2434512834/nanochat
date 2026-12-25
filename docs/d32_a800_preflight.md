# A800 单卡 D32 预演 · 2026-12-25

[修改前记录](../outputs/d32_a800/r1358/before.md) · [证据目录](../outputs/d32_a800/r1358/raw) · [性能与预算](d32_a800_benchmark.md) · [验收](d32_a800_acceptance.md)

## 基线与范围

本地 main 与 origin/main 的本地引用均为 42f6db638d0d551a99802503c2481aeb4a4b0a45。未 fetch、提交或推送。原工作树有 README、exposure_audit、pyproject、base_train、chat_sft、chat_sft_offline、training_cli、test_base_four_step_resume 和 uv.lock 九处跟踪修改，另有未跟踪模块、实验、备份及工具目录。见 [状态清单](../outputs/d32_a800/r1358/local.status)，其中包含本次刚创建的 before.md。未覆盖用户文件。云端 /root/nanochat-opt-42f6db6 为无 Git 元数据的快照，保留 /root/nanochat。按 LF 规范化比对 [937 项清单](../outputs/d32_a800/r1358/local.sha)，包括 nanochat、scripts、tasks、configs、runs、data、eval、tests、experiments 的主要源码和配置、依赖声明及锁文件，含未跟踪训练模块。见 [差异](../outputs/d32_a800/r1358/raw/compare.txt)。排除 BF16 实验数据的路径模式也排除了 dataset.py，单独核查。未认定文档、工具、产物、忽略项或整个目录逐字节相同。

本机 WSL 命令未提供可运行发行版。Windows 只做版本核对、SSH、清单与报告，Python 与 CUDA 验证使用指定云端 Linux。/hy-tmp/nanochat/.venv，Python 3.11.10，torch 2.9.1+cu128，驱动 535.104.05，A800 80GB PCIe SM80，单 Rank。默认系统 Python 的 torch 2.4.0+cu121 不是本次环境。FA2 2.8.3 和 kernels 0.11.7 加载的社区 FA3 e29f138fc363b396e5d2706c8a5f6fa7d36f41e0 分别执行 scripts.verify_flash，BF16 全窗 MHA、局部 GQA、FP32 Math 参考、KV 写入和解码通过。见 [FA2](../outputs/d32_a800/r1358/raw/fa2.json)、[FA3](../outputs/d32_a800/r1358/raw/fa3.json)、[构建摘要](../outputs/d32_a800/r1358/raw/fa3-sha.txt)。

## 解析与数据

从 bash runs/ampere.sh a800 --plan --no-teacher 的 [实际计划](../outputs/d32_a800/r1358/raw/plan.json) 取 BASE，scripts.d32_preflight.resolve 通过。其 main 对 A100 及短步数有硬限制，观测器直接执行 scripts.base_train。Native 32 层，宽 2048，Q/KV 各 16 头，头维 128，SwiGLU 5504，RoPE，DSA Top-128 gap 4，非 QSA，词表 32768。嵌入与头各 67,108,864，层矩阵 1,627,783,168，标量 90，共 1,762,000,986，模型估算 11,779,965,072 FLOPs/输入位。

[输入摘要](../outputs/d32_a800/r1358/raw/data.sha) 与 [身份](../outputs/d32_a800/r1358/raw/identity.json) 绑定 /hy-tmp/datasets/LCCC-Base/parquet/lccc_base，71 个分片的集合、长度和 SHA-256 与 manifest 一致。train/val/test 为 6,819,450/19,996/9,997。/hy-tmp/lccc-bpe/tokenizer 的 tokenizer.json 为 23ce12c79ba79270665513d6f9511faee88a4f5db9ef38522d8d08acc2d8a389。未重训词表或更换样本。文件校验不证明无近重复。

保留 131072 步调度、每步 262144 输入位、独立文档、FIM 0.1、BF16 计算、FP32 权重和梯度、未分块 Muon + AdamW、默认 CPU 预取。模型与数据种子 42，严格重放，禁用编译和 Graph。相对正式计划显式选已有整段 torch DSA，缩短为每 2 步验证 32768 输入位，grid_pause 限步，隔离输出。未验默认 standard 分块执行与整段路径逐位等价。正式 [GPT 绑定](../nanochat/gpt.py#L233) 对 DSA/QSA 强制 SDPA，外部 FA 选项报错。修改为 MHA 会改变模型，未采用。

## 存储与发布

初始 /hy-tmp 可用 27.68 GiB，overlay 28.34 GiB，彼此不能相加用于同目录原子发布。第 0 步无完整动量。第 2 步模型 7,048,133,833 B、优化器 7,588,587,929 B、元数据 221,563 B，共约 13.63 GiB，另有共享词表、日志。按 [写入预检](../nanochat/checkpoint_manager.py#L198) 估算新写入约 17.06 GiB（1.25 倍加 16 MiB）。临时文件同盘 rename，元数据最后提交，不另算一份全量复制。两代裸文件约 27.26 GiB，保留一代再安全发布约需 30.69 GiB，保留两代写第三代约 44.32 GiB。另计 step 0、best、预留标签、其他阶段及日志。加载只读校验和反序列化，不需复制完整文件。持久盘均不满足单盘安全轮换。未删除或扩容。

本轮在 /dev/shm/d32-r1358 分组，初始共享内存与 cgroup 上限均约 255.5 GiB，检查点与 CPU 快照共享此额度。仅验证进程退出后的同实例恢复。实例关机、重建或内存盘清空会丢失检查点，不能用于正式持久恢复。
