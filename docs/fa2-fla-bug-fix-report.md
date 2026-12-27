# FA2 / FLA 修复及发布状态

> 本文记录历史跨后端实验。当前发布验收按所选后端执行，见[仓库审计规范](regression-audit-policy.md#所选注意力后端的发布验收)。FA2 实验脚本及历史记录可在 Git 标签 `archive/fa2-blockwise-backward-experiment` 中查阅。下文路径和判定均对应当时的实验版本。

**BLOCKED**。本轮修复正式数值比较器的漏检，并提交 FLA 0.6.2 短卷积反向的可版本化补丁。补丁在隔离副本的 FP32/BF16 算子回归通过。已安装后端和真实 BF16 跨后端权重门禁仍失败。

| 编号 | 问题 | 根因 | 是否真实 BUG | 修复位置 | 修复前 | 修复后 | 状态 |
|---|---|---|---|---|---|---|---|
| BUG-001 | FA2 第 0 层分歧 | 量化后相同 QKV 和反向种子即可复现融合反向差异；内部指令级来源未完全分解 | 未证实 FA2 数学定义错误 | 独立 dense 探针 | Math BF16 与 FA2 不一致 | 30 个 FA2 前向用例均在原阈值内，dQ 仍超差 | FAIL |
| BUG-002a | FLA 短卷积 SiLU 反向 | 融合反向在重算预激活时提前写回 BF16，随后使用该值求导 | 是，此舍入点可以独立复现并修复 | FLA 0.6.2 `fla/modules/causal_conv1d/ops.py:633,750`，[补丁](../outputs/fa2_fla_operator_audit/fla-conv-silu.patch) | 8 个 BF16 长度中 dx 9 个、dw 3 个元素超差 | 仅在隔离副本把反向预激活缓冲改为 FP32，所有受测输出、状态和梯度均通过 | PASS |
| BUG-002b | 已安装短卷积验收 | 安装版本仍含同一舍入点 | 是 | 同上 | 当前生产基线 BF16 反向超差 | 补丁未部署，已安装版本继续失败 | FAIL |
| BUG-003 | Q/K 归一化 | 两个公式的 epsilon 契约不同；FLA 自身的 BF16 反向还复用了舍入后的归一化输出 | 已定位低精度中间量导致的梯度误差 | `scripts/audit_delta_frontend.py:15` 局部候选 | 同一组 21 个 BF16 探针有 11 个梯度元素超差 | 保存 FP32 归一化中间量后 0 个；实际模型验收仍失败 | FAIL |
| BUG-004 | 递推反向超差 | 块内 WY 的 beta×V 提前舍入，以及反向计算 dAkk 时投影伴随量的 BF16 转换，均有独立证据 | 已证实两处精度损失；剩余误差来源未完全确定 | `scripts/audit_wy_candidate.py:18` 及 `scripts/audit_kda_backward_stages.py` | 前向 u 补偿组 dK 为 1,431 个超差；独立反向补偿组为 315 个 | 两种单变量候选分别降到 1,329 和 297 个，真实更新仍失败 | FAIL |
| BUG-005 | Chunk 32/64 失败 | 两种块宽均在单块遇到 u 与 dQ 超差，慢衰减头更明显 | 未发现 32 独有缺陷 | 保留原块宽；两个值分别实测 | 旧 38 例 BF16 反向失败 | 新 30 个长度/块宽组合及三种损失独立记录 | FAIL |
| BUG-006 | Embedding 更新 | 上游小梯度差异经自适应项放大，超差发生于活跃输入行 | 未发现共享 AdamW 算式错误 | 更新坐标快照 | 原审计 FA2/FLA 为 334/970 | 两轮正式入口为 334/970、332/970 | FAIL |
| BUG-007 | LM Head 更新 | 同上；相同初始权重的解耦衰减项相同 | 未发现 LM Head 或优化器独立错误 | 同上 | 2,103/5,574 | 正式入口复测 2,103/5,574 | FAIL |
| BUG-008a | 正式比较器接收无穷值或漏掉更新 | 两侧同号 Inf 被 assert_close 接收，梯度最大误差报告为 0。完整证据比较器曾只遍历候选权重 | 是 | `scripts/bench_full_sequence.py:20,62`、`scripts/bench_kda_mha.py:261` | 同号 Inf 的 logits、loss 或权重可通过；缺少更新键仍可通过 | 梯度、logits、loss、权重的非有限值及不完整更新分别有回归 | PASS |
| BUG-008b | 诊断比较器漏掉形状/观测点、超长分位数异常 | 展平早于形状检查，两臂取交集；torch.quantile 输入上限为 2²⁴；非有限分支曾把整张量计为超差 | 是 | `scripts/audit_attention_consistency.py:18,291` | 2×3 与 3×2 同值即通过；12K 探针报错 | 原形状、微批观测点、非有限坐标和长张量精确插值均有回归 | PASS |
| BUG-008c | 跨后端放行标准 | 数学正确性、参数更新及精确恢复回答不同问题 | 新替代阈值缺乏充分标定 | 数值门禁评审稿 | 旧门禁失败 | 待人工审批，旧门禁继续生效 | BLOCKED |
| BUG-009 | 4K 时延长尾 | 不同运行间慢步数变化，旧样本缺少同步归因证据 | 未确认单一源码缺陷 | 分段计时及 GPU 遥测 | 旧 14/30；上一轮原口径复测 0/30 | 新主机暂存口径两轮分别 6/30 和 0/30 | BLOCKED |
| 回归新增 | 同进程推理后训练 Graph 捕获失败 | PyTorch 2.9.1 在 inference mode 首次捕获并保留该 Graph，随后普通捕获可因更新 inference tensor 而失败 | 是，纯 PyTorch 程序可复现；全仓触发它的具体先行用例未唯一确定 | 诊断候选 `outputs/fa2_fla_operator_audit/graph-capture-order.py` | 两个环境均复现异常，普通捕获在先则通过 | 只在普通模式创建捕获元数据，推理计算继续用 inference mode，最小程序在两个环境均通过；生产调用点尚未验收 | FAIL |

## 回归和影响面

真实打包 BASE 路径从 `nanochat/attention/fa2_train.py:54` 派发 FA2，FLA 短卷积与归一化入口分别在 `nanochat/attention/fla_train.py:23,34`。BUG-001 的独立反向重建位于 `scripts/audit_fa2_backward.py:11`。BUG-004/005 的逐块观测与局部反向补偿在 `scripts/audit_kda_internals.py:14,58` 及 `scripts/audit_kda_backward_stages.py:101`。BUG-006/007 的 Loss 和 AdamW 源码入口为 `nanochat/gpt.py:1174` 和 `nanochat/optim.py:41`，坐标重放位于 `scripts/audit_update_coordinates.py:14`。BUG-009 的分段计时入口为 `scripts/audit_staged_tail.py:20`。历史样本缺少同一步的内核、主机与频率记录。

短卷积补丁的真实双微批结果为 Embedding 958、LM Head 5,574 个超差，基线为 970、5,574。单进程、1×512×1536、4 抽头、5 次预热与 20 次前反向的局部事件 P50 为基线 0.058 ms、补丁 0.053 ms，P95 为 3.702 ms、4.451 ms。两轮都有长尾。峰值 allocated 增量为 4,952,064 和 6,524,928 字节，增加的 1.50 MiB 与预激活缓冲由 2 字节增至 4 字节一致。[基线](../outputs/fa2_fla_operator_audit/conv-cost-baseline.json) · [补丁](../outputs/fa2_fla_operator_audit/conv-cost-patch.json) · [实际更新](../outputs/fa2_fla_operator_audit/conv-recheck/conv-candidate/updates.jsonl)

新 CPU 数学参考经过 autograd 数值有限差分检查。定向回归一组 22 项通过，打包注意力、RoPE 与比较器一组 32 项通过、2 项跳过。最终含 GPU 归一化和完整证据有限性的一组 [13 项通过](../outputs/fa2_fla_operator_audit/evidence-regression.log)。各组有重合。官方 CUDA 环境的全仓 pytest 在收集时报告 5 个导入错误，欠缺 jsonschema、ijson、openpyxl。仓库自带环境的活动工作区运行中途停止，记录 690 通过、39 跳过、2 失败，其间 BASE 源文件发生变动。这两项在冻结源码中重跑均通过。训练、推理、优化器及 checkpoint 的生产实现没有采用候选更改。上一轮 9 项 BASE 精确续训证据沿用，本轮未重复长训或性能排名。[全仓收集](../outputs/fa2_fla_operator_audit/repository-pytest.log) · [活动工作区](../outputs/fa2_fla_operator_audit/repository-native.log) · [冻结复测](../outputs/fa2_fla_operator_audit/frozen-recheck.log)

回归风险涉及浮点有限性、广播、GPU 归约、有效目标归一化、数据复用、文档边界、训练输入、梯度存在性和状态保存。CUDA Graph 的形状检查区别对待无逐层钩子的真实捕获；已有 Graph、KV 与 RoPE 用例按文件执行。多卡通信、长期训练质量及候选的生产性能尚未验收。

将锁定版本的收集依赖安装在独立临时目录后，CUDA 环境成功收集 7,163 项，此前受影响的五个测试模块全部通过（99 项）。复现此环境可用 `uv pip install --python "$py" --target "$overlay" ijson==3.6.0 jsonschema==4.26.0 openpyxl==3.1.5`，再将 `$overlay` 加入该进程的 PYTHONPATH。实际解析的全部版本保存在[依赖日志](../outputs/fa2_fla_operator_audit/collection-deps-py312.log)。冻结的仓库自带环境跑到第 2,658 项时，训练 Graph 在 `nanochat/gpu_profiles/graph.py:170` 的 `capture_begin` 抛出 inference tensor 原地写入异常。此轮累计 2,579 通过、78 跳过、1 失败。该测试单独运行通过，先运行指定的推理 Graph 采样用例再运行它，2 项也通过。该失败不经过本轮改动的比较器。[CUDA 收集](../outputs/fa2_fla_operator_audit/cuda-overlay-collection.log) · [补装后的五个模块](../outputs/fa2_fla_operator_audit/cuda-overlay-tests.log) · [全仓失败栈](../outputs/fa2_fla_operator_audit/frozen-suite-env.log) · [独立运行](../outputs/fa2_fla_operator_audit/graph-isolated.log) · [推理后运行](../outputs/fa2_fla_operator_audit/graph-after-inference.log)

在仓库 Python 3.10 与 CUDA 实验 Python 3.12 中，保留首个在 inference mode 捕获的 Graph，然后在普通模式捕获第二个 Graph，均在 PyTorch 2.9.1+cu128 抛出与全仓日志相同的异常。首个 Graph 也用普通模式捕获的对照均通过。最小程序不导入 Nanochat。将同一前置条件接入仓库训练测试，两个环境都稳定出现原异常。另建 PyTorch 单文件副本，只在 `CUDAGraph.capture_begin` 创建元数据时退出 inference mode，推理算子仍在原模式运行。两次训练回归均逐步通过梯度、权重、AdamW 和回放次数检查。该补丁未进入安装环境。全仓具体哪一个先行推理入口触发了该状态仍待确认。[最小复现](../outputs/fa2_fla_operator_audit/graph-capture-order.py) · [纯 PyTorch 基线](../outputs/fa2_fla_operator_audit/graph-capture-order.log) · [补丁](../outputs/fa2_fla_operator_audit/torch-graph-capture.patch) · [CUDA 环境](../outputs/fa2_fla_operator_audit/torch-graph-patch-cuda.log) · [仓库环境](../outputs/fa2_fla_operator_audit/torch-graph-patch-native.log)

冻结快照中首个失败之后的 4,505 个节点已在新进程全部执行，4,445 通过、60 跳过。按冻结收集顺序合并两段且不重复计数，**7,163 项中 7,024 通过、1 失败、138 跳过，全仓状态 FAIL**。这一次续跑从新进程开始，因此不能证明所有后续用例在原失败进程中的行为。快照创建后补充的审计比较器和候选分别使用上述定向回归和真实双微批复验。[冻结收集清单](../outputs/fa2_fla_operator_audit/frozen-native-collection.log) · [续跑节点](../outputs/fa2_fla_operator_audit/frozen-remaining.txt) · [续跑结果](../outputs/fa2_fla_operator_audit/frozen-remaining.log)

[算子审计](fa2-fla-operator-audit.md) · [候选门禁](numerical-gate-design.md) · [原始证据](../outputs/fa2_fla_operator_audit/) · [复现脚本](../outputs/fa2_fla_operator_audit/reproduce.sh) · [本轮 Git Diff](../outputs/fa2_fla_operator_audit/changes.patch)
