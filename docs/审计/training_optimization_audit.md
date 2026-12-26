# 训练优化审计

## main 3d4f8b6 正向收益复核前记录

本轮 GitHub main 与本地 HEAD 同为 3d4f8b605137a8d5b94e017465a5d41ee3aaaa11。保护已有的 D32 验收文档改动、未跟踪的审计资料及实验产物。WSL 无发行版，在已运行的云端 Ubuntu 22.04 独立目录验证，Python 3.11、PyTorch 2.9.1+cu128。A800 有其他任务，先屏蔽 CUDA。以下旧记录及后续三份文档的旧数据均属于历史批次。

- P0 先重跑隔离和归一化。scripts/audit_supervision.audit 在异常处理前读取行属性，非对象可能中断全批。检查 chat_protocol → packer → worker，区分未监督、提示超限与回答被截，验证角色、掩码、shift、无明细默认值及异常退出。
- P0 检查 scripts/chat_sft → nanochat/local_recipe.build/replay → 采样、曝光和恢复。原始消息包含不影响模型的 metadata，怀疑能绕过重复与划分检查。eval/training_matrix.select → measure 有类似风险。先构造同 Token 异结构、同答异题及独立划分，验证不改变有效配方的内容摘要、索引、续训和评分。防止错误合并近似文本、丢失簇限制或误读封存集。
- P1 检查 nanochat/offline_mixture.compare → bounded_weights 的非有限参考损失能否被正部截断掩盖。验证忽略位、有效位、领域质量门禁和极值。复测 GAP、长度尾段和四步对二加二。只纳入能用反例证明的修复，测试置于 tests/test_training_optimization.py 及相关原套件。
- P2 复核既有基准及数值测试。无独占 GPU 和完整端到端证据时，不升级算子、分词和正式默认值。不修改模型或优化器、CUDA 流、KV、生成与分布式协议。九类风险、命令、未验证范围及回滚见本轮验收与实现记录。

## 修改前记录

本地 main 与 origin/main 均为 42f6db638d0d551a99802503c2481aeb4a4b0a45。开始时跟踪文件干净，保留未跟踪的既有实验、备份、日志和密钥指纹。对照 docs/regression-audit-policy.md 和 docs/训练方法/checkpoint_current_only.md。上轮 GPU MHA 重启存在微小浮点差异，不作为放宽本次容差的理由。Windows 主机没有 WSL 发行版，按授权在云端 Linux 独立副本验证，单 A800 80GB，数据盘余 33 GiB。禁止改变正式默认值或启动正式训练。

追加 FA2 依赖前，A800 的计算能力为 8.0，Python 3.11 与 torch 2.9.1+cu128 已安装，缺少 flash_attn，CUDA 定向回归中三项跳过。沿 pyproject → uv.lock → flash_attention → verify_flash → 训练前反传探针检查。风险包括 CPU 误装、构建期 torch ABI 不同、CUDA 架构选择错误和静默回退。计划独立可选安装，校验锁文件、设备前反传和 KV 缓存，重跑相关测试，保留原有后端选择。

|优先级|已有调用链与缺口|风险与验收计划|
|---|---|---|
|01|chat_sft → ConversationPacker → GPT → SDPA/FA2，已有隔离与位置开关|跨会话泄漏、padding、状态污染，检查 A/B/C 单独与拼接的输出、扰动和梯度|
|02|chat_protocol → supervised_loss → training_batches，普通会话被 CLI 拒绝加权|错位、忽略区、空监督，逐位置核对，保留 uniform|
|03/04|mix_calibration → TaskMixture → packer → checkpoint，缺本地混合入口|划分污染、重复、游标和重试，检查哈希、限额和跨进程重放|
|05|eval_buckets、fixed_eval 和中文题库已有独立评分|跨阶段题目不一致与分母错误，比较配对样本和微平均|
|06|有效目标全局计数 → loss → MuonAdamW|检查零目标、不同分块及累积的梯度、更新和恢复|
|P1 01/02|update_diagnostics → 训练记录，缺逐层及历史窗口|同步开销、异常误报，低频启用并验证只读|
|P1 03|已有校准和曝光统计|噪声增权，离线比较固定、校准和参考差值|
|P1 04|BASE loader → GPT → checkpoint，已有独立长上下文阶段|尾部丢失、长度切换、编译与捕获，检查 4 与 2+2、全局批量和预算|
|P1 05|GPT.init_weights → 优化器参数组|宽度、KV 分组和学习率混杂，等深度对照|
|P2 01/02|softcap、稀疏头、分块 CE，现有 tokenizer 及预取|先核数值和瓶颈，避免破坏 BPE、异步生命周期或引入未经验证的内核|

回归覆盖范围按 CUDA 生命周期、数值、训练、生成边界、KV、恢复与数据身份、分词、分布式与优化器、性能九类记录。按实测区分 CPU、单 GPU 和未覆盖环境。

## 调用链复核与参考实现

- SFT 的训练 worker 从第 1 列提取 targets 和 regions，从第 0 列提取 inputs 和 documents。验证路径 packed_to_tensors 使用同一错位规则。同一条会话的多轮共享一个文档编号，边界与 BOS、padding 由 packer 生成。GPT 用相邻文档变化生成 starts，分别传给 SDPA 掩码或 FA2 变长偏移、Smear、N-gram、PLE。RoPE 可减去最近起点。文档模式与 KV cache 并用时拒绝。现有 GDN/QSA、DSA 和分段 FA2 有独立约束，不能从 MHA 实验推出所有变体的严格一致性。
- 监督取自 chat_protocol 的正向渲染，系统消息是双 user 标记，assistant_start 忽略，assistant_end 监督，工具输出忽略。普通文本没有显式 answer。预取、读入、打包、尝试、提交和 checkpoint 是不同事件。原有 SQLite 按物理行计数会把多个片段列成多个 exposures，增加成功窗口的文档起点和续块独立计数。
- [OLMo GAP](https://github.com/allenai/OLMo-core/blob/adeccd3654097d6b8541f65fce5de53b68551c95/src/olmo_core/train/callbacks/gap_monitor.py) 监控梯度、激活和参数。本实现复用小样本更新探针，降低保留副本开销。[长度调度器](https://github.com/allenai/OLMo-core/blob/adeccd3654097d6b8541f65fce5de53b68551c95/src/olmo_core/train/callbacks/sequence_length_scheduler.py) 区分拆分与截断，采用保留所有目标的拆分方式。
- [Nanotron DoReMi](https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/examples/doremi/doremi/loss.py) 在逐 Token 差值上取正部，使用对数权重更新和混合平滑。本轮只做一次离线更新，增加显式质量准入与上下限。没有联合在线代理优化、历史权重平均或在线重采样，也没有按原始高 Loss 直接增权。
- [Cerebras GPT2](https://github.com/Cerebras/modelzoo/blob/d76e028d6a5f784954b1329b3ae44721ca8da36a/src/cerebras/modelzoo/models/nlp/gpt2/gpt2_model.py) 和 [μP 工具](https://github.com/Cerebras/modelzoo/blob/d76e028d6a5f784954b1329b3ae44721ca8da36a/src/cerebras/modelzoo/common/utils/model/mup_utils.py) 涉及初始化、输出缩放和参数组 LR。[Cerebras 主页](https://huggingface.co/cerebras) 可访问，指定 GPT 权重配置直链返回鉴权错误，未复现该权重。
- 本仓库原生路径词嵌入与输出权重初始标准差为 0.8 与 0.001，个别 profile 另有设置。AdamW 两组 LR 乘 (d/768)^(-1/2)，默认衰减分别为 0.001 和 0.01。残差标量与 x0 分组有独立倍率和衰减。Muon 使用矩阵形状校正和独立衰减日程。BASE 的全组 LR 还乘全局批量相对参考值的平方根。候选保留原初始化、标量策略和优化器，仅按 d/256 调整矩阵 LR、输入和输出 LR 以及 softcap 前的读出。未实现完整 μP，也未把实验规则写入生产模型。
- 现有 softcap_ce 已融合 tanh 和 CE，projected_loss 重算分块投影，稀疏头先提取目标。实验只改变保存与反传时机。Tokenizer 的 Regex、BPE 和特殊标记逻辑保持原样。长文连续汉字可构成一个 Regex 片段，任意字符截断可能改变合并边界。

## FA2 与 FA3 复核

A800 的原验证环境缺少 flash_attn、kernels 及对应缓存。第一次源码安装误用了环境变量名，触发预编译包下载并断开。根据源码改成 `FLASH_ATTENTION_FORCE_BUILD=TRUE`。从镜像下载的 [flash-attn 2.8.3](https://pypi.org/project/flash-attn/2.8.3/) 源码 SHA-256 为 `1e71dd64a9e0280e0447b8a0c2541bad4bf6ac65bdeaa2f90e51a9e57de0370d`。nvcc 12.1 与 torch 的 CUDA 12.8 次版本不同，需以本机运行结果判定。

采用 uv 0.14 生成 revision 5 锁文件，既有包版本不变。新增 flash-attn 2.8.3 与 einops 0.8.2。离线 lock 检查和三种安装计划见[依赖检查](../../outputs/optevidence/flash/fasync.log)。最后的 CPU 与 FA2 冲突是预期拒绝。实际云端使用已存在的 venv，单独编译和安装匹配 wheel。未在空环境执行完整的 uv sync。

初步判断只看了[上游 FA3 的 Hopper 限制](https://github.com/Dao-AILab/flash-attention#flashattention-3-beta-release)和当前环境缺包。复核[仓库已有 A800 报告](../../实验报告/训练性能与显存/flash_validation.md)及其原始压缩包，SHA-256 为 `b61e2edcb48c44b093793167f56f1c1b996c71c85e1d4aff487aa958aedeea95`。据此复验项目锁定的 kernels 0.11.7、huggingface-hub 0.34.4 和[社区内核快照](https://huggingface.co/kernels-community/flash-attn3/tree/e29f138fc363b396e5d2706c8a5f6fa7d36f41e0/build/torch29-cxx11-cu128-x86_64-linux)。从镜像获取后，执行前逐项比对 Hugging Face 官方仓库的五个 Python 文件 Git 摘要及共享库 SHA-256 `385c5960f738f6c2f217ca93a46fb9be003e7076d60a5711cef8bebdf19eee20`。使用单独的客户端目录与缓存，强制离线探测。成功加载 BF16，包括前反向、KV 预填充和解码。该结论仅适用于此构建和设备。
