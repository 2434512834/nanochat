# Phase 16 验收结论 PARTIAL

仅覆盖 WSL 真实微型原生 GPT，单卡 4060 Ti 和 CPU。关联回归 441 通过、0 失败、1 跳过（未安装 flash_attn）。含新增 68 项。基线及重复执行不叠加。Ruff 对新增 Python 文件通过；保留既有 CRLF，按 cr-at-eol 复查变更。核对运行副本和工作区相关 Python 文件内容一致。未运行全仓全部测试。

|判定|结果|范围|
|---|---|---|
|NUMERICAL_PASS|PASS|编解码、原精度矩阵、同编码核对照；没有真实模型精度合格结论|
|QUALITY_PASS|FAIL|微型模型能力探针无命中，W4A16 示例门禁 BPB、NLL、正常结束未过|
|MEMORY_PASS|PASS|只针对本次 W4A16 持久存储节省至少 25% 与峰值不超过 40000000 B 的示例|
|PERFORMANCE_PASS|FAIL|该次 W4A16 每秒 510.94 token，示例下限 600|
|EXPORT_PASS|PASS|15 个独立副本，临时 HOME，摘要、后端、生成和 logits 一致|
|RESUME_PASS|PASS|五种方案、三条轨迹、每条 4 步|

示例阈值仅作测试，gate 退出 2。没有晋级、发布或替换原模型。原始数据见证据包。73 份 CLI 审计日志和 4 份 KD 日志均记录 IP_ATTEMPTS 0，15 次独立副本子进程也为零。范围为 Python 审计钩子捕获的 IPv4/IPv6 connect、sendto，不含系统级抓包。未变更宿主网络。

## 逐项范围

PASS 限下表明确实测的路径，PARTIAL 表示覆盖受限。代码简称默认指 nanochat/quantization 同名模块，mx_quant、fp8 位于 nanochat，stage_train 位于 scripts。证据短名为 tests/test_quantization_native.py 中的 test_ 后缀或 metrics 下的 JSON 文件名。

|编号|功能|修改前|修改后|代码位置|测试证据|验收状态|
|---|---|---|---|---|---|---|
| Q01 | 统一量化配置 | 无此统一入口 | 版本与互斥校验 | __init__ | bad_config | PASS |
| Q02 | 量化方法注册 | 无此统一入口 | 方法/格式/后端分离 | __init__ | current_inspect | PASS |
| Q03 | 硬件能力检测 | 无此统一入口 | CUDA 探针与约束 | __init__ | current_inspect | PASS |
| Q04 | 精度组合兼容性 | 无此统一入口 | 单机 SDPA 门控 | qat | qat_protected | PARTIAL |
| Q05 | Scale 计算 | 无此统一入口 | 动态与冻结比例 | codec | groups_and_frozen | PASS |
| Q06 | Zero Point | 无此统一入口 | 整数仿射零点 | codec | affine | PASS |
| Q07 | 对称量化 | 无此统一入口 | 有符号窄范围 | codec | reference | PASS |
| Q08 | 非对称量化 | 无此统一入口 | 仿射编码恢复 | codec | affine | PASS |
| Q09 | Per-Tensor 量化 | 无此统一入口 | 全张量共享 | codec | reference | PASS |
| Q10 | Per-Channel 量化 | 无此统一入口 | 逐行比例 | codec | reference | PASS |
| Q11 | Per-Group 量化 | 无此统一入口 | 32/64/128/256 | codec | groups_and_frozen | PASS |
| Q12 | Per-Token 激活量化 | 无此统一入口 | 逐 token A8 | codec | codes | PASS |
| Q13 | Block Quantization | 无此统一入口 | 32 元素块 | codec | reference | PASS |
| Q14 | 数值稳定性 | 无此统一入口 | 非有限拒绝和极值 | codec | nonfinite、reference | PASS |
| Q15 | 量化与反量化 | 无此统一入口 | 按原始宽度还原 | codec | codes | PASS |
| Q16 | INT8 Weight Only | 无此统一入口 | W8A16 | linear | xw8a16 | PASS |
| Q17 | INT4 Weight Only | 无此统一入口 | W4A16 | linear | xw4a16 | PASS |
| Q18 | FP8 权重量化 | 无此统一入口 | 两种 FP8 编码 | codec | xfp8_reference、reference | PARTIAL |
| Q19 | FP4 权重量化 | MX 模拟 | MX E2M1 | linear | xmxtrained | PASS |
| Q20 | NF4 | 无此统一入口 | 16 级非均匀查表 | codec | xnf4 | PASS |
| Q21 | Embedding | 无此统一入口 | 显式选择输入嵌入 | linear | artifact | PASS |
| Q22 | Attention 权重 | 无此统一入口 | 独立 Q/K/V/O | linear | cache | PASS |
| Q23 | FFN 权重 | 无此统一入口 | SwiGLU 与 relu2 | linear | ptq、cw4a16 | PASS |
| Q24 | LM Head | 无此统一入口 | 显式选择输出头 | linear | artifact | PASS |
| Q25 | 混合精度量化 | 无此统一入口 | 层覆盖和排除 | linear | xmixed_precision | PASS |
| Q26 | RTN | 无此统一入口 | 最近舍入 | codec | reference | PASS |
| Q27 | Calibration | 无此统一入口 | 抽样、指纹与逐层重放 | ptq | cal | PASS |
| Q28 | Min-Max Calibration | 无此统一入口 | 组极值 | codec | affine | PASS |
| Q29 | Percentile Calibration | 无此统一入口 | p99.9 | codec | affine | PASS |
| Q30 | MSE Calibration | 无此统一入口 | 六档搜索 | codec | affine | PASS |
| Q31 | Outlier Detection | 无此统一入口 | 异常通道统计 | ptq | cal | PASS |
| Q32 | GPTQ | 无此统一入口 | 阻尼与误差传播 | ptq | xgptq_int4 | PASS |
| Q33 | AWQ | 无此统一入口 | 激活缩放搜索 | ptq | xawq_int4 | PASS |
| Q34 | SmoothQuant | 无此统一入口 | 输入/权重等价变换 | ptq | xsmoothquant_int8 | PASS |
| Q35 | 层敏感性分析 | 无此统一入口 | 开发集逐层探针 | scripts/quantize | sens | PASS |
| Q36 | Fake Quantization | 原阶段训练 | 动态模拟前向 | qat | fake | PASS |
| Q37 | STE | 原阶段训练 | 裁剪梯度 | qat | fake | PASS |
| Q38 | INT8 QAT | 原阶段训练 | W8 主权重更新 | qat | retest/int8_qat.log | PASS |
| Q39 | INT4 QAT | 原阶段训练 | W4 主权重更新 | qat | retest/int4_qat.log | PASS |
| Q40 | FP8 Training | 原生 FP8 | 原算子接入 CPT | qat | retest/fp8_training.log | PARTIAL |
| Q41 | FP4 QAT | MX 模拟 | MX 训练和打包 | mx_quant | xmxtrained | PASS |
| Q42 | Scale 管理 | 原阶段训练 | EMA 与冻结 | qat | observer_restore | PASS |
| Q43 | 渐进式量化 | 原阶段训练 | 观察、模拟、冻结 | qat | retest/int4_qat.log | PASS |
| Q44 | 量化蒸馏 | 原阶段训练 | CE 混合三种软目标 | stage_train | kd_*.log | PASS |
| Q45 | QAT 断点续训 | 原阶段训练 | 逐更新跨进程精确对照 | scripts/quant_resume | retest | PASS |
| Q46 | INT8 KV Cache | 浮点缓存 | 按位置存储 | cache | current_kv、cache | PARTIAL |
| Q47 | INT4 KV Cache | 浮点缓存 | 半字节缓存 | cache | cache | PARTIAL |
| Q48 | FP8 KV Cache | 浮点缓存 | 两种 FP8 字节缓存 | cache | cache | PARTIAL |
| Q49 | KV Scale 管理 | 浮点缓存 | 逐头、逐块、独立 K/V | cache | cache | PASS |
| Q50 | 低精度 GEMM | 无此统一入口 | INT8 与 FP8 实际算子 | linear、fp8 | cuda、fp8_numerics | PASS |
| Q51 | 融合反量化 | MX 完整解包 | W4 融合与 MX 分块 | kernel、mx_quant | cuda、mx_tile_current | PARTIAL |
| Q52 | 后端兼容与回退 | 无此统一入口 | 严格后端与可选降级 | linear | backend | PASS |
| Q53 | 分层量化转换 | 无此统一入口 | 逐层替换与重放 | linear | cal、cawq_int4 | PARTIAL |
| Q54 | 独立量化模型保存 | 无此统一入口 | 原子发布和文件摘要 | artifact | artifact、c*.json | PASS |
| Q55 | 独立量化模型加载 | 无此统一入口 | 独立进程直接装载 | scripts/quant_verify | x*.json | PASS |
| Q56 | 数值误差评测 | 已有通用评测 | 分层及端到端误差 | validation | sens、q*.json | PARTIAL |
| Q57 | 模型能力评测 | 已有通用评测 | 17 例与长检索 | validation | q*、extra_* | PARTIAL |
| Q58 | 性能 A/B 测试 | 已有通用评测 | 快速测试与长度矩阵 | validation | b*、extra_* | PARTIAL |
| Q59 | 自动量化策略搜索 | 已有通用评测 | 开发集 Pareto | scripts/quantize | search | PARTIAL |
| Q60 | 自动量化晋级门禁 | 已有通用评测 | 示例门禁拒绝上线 | validation | gate | PARTIAL |

## 执行命令和限制

```bash
NANOCHAT_RUN_PRECISION_MATRIX=1 python -m pytest -q tests/test_mx_quant.py tests/test_inference_weights.py tests/test_fp8_alignment.py tests/test_fp8_numerics.py tests/test_fp8_preflight.py tests/test_precision_matrix.py tests/test_precision_policy.py tests/test_quantization_native.py tests/test_inference_qkv.py tests/test_stage_exact_restore.py tests/test_stage_training.py tests/test_chat_protocol.py tests/test_checkpoint_manager.py tests/test_conditional_kd.py tests/test_kd_chunking.py tests/test_kd_topk_projection.py tests/test_engine.py tests/test_kv_cache_gpt.py --tb=short -rs
# E 为解压后的证据根目录，先在项目根目录设置 PYTHONPATH
PYTHONPATH="$PWD:$PYTHONPATH" python "$E/offline.py" scripts.quantize inspect --device cuda
```

转换、独立加载、搜索与性能命令见 QUANTIZATION_IMPLEMENTATION.md，断点命令见 QUANTIZATION_QAT_RESUME_REPORT.md。详细结果另见 AUDIT、FORMAT_SPEC、CALIBRATION_REPORT、NUMERICAL_REPORT、BENCHMARK、CAPABILITY_REPORT。

- NOT_VERIFIED 包括 3090、A800、多卡 NCCL、真实大模型、正式重复基准、生产门禁、完整预训练数据独立性、工具执行成功率和大模型峰值。未接入正式自动晋级。
- UNSUPPORTED 包括新增 QAT 的图捕获、完整编译图、分片或多卡，以及独立 KV 的连续动态批次、异长位置、自动扩容。普通 compile 的假量化层退出编译并在 eager 执行。仅支持当前原生稠密架构，未转换外部 HF/GGUF。
- 分层转换仍需先能装载源模型。激活重放随层数增加，GPTQ 需要二次空间。MX 块宽固定 32。新量化训练仅接 CPT/蒸馏。未将快速测试当作生产质量证明。
