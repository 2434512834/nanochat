# nanochat 与官方 Qwen4 文字模型同权重数值验收

## 结论

截至 2026-12-20，**未通过官方同权重数值等价验收**。本地计算图公式测试与整段／分块／逐 token 路径测试已通过；官方参考环境已固定并通过离线 CPU/CUDA 烟测，官方 checkpoint 全部权重值、完整参数映射、同权重前向和反向对照仍未完成。`UNVERIFIED` 不计入 `PASS`。

官方基准为 [Qwen4-35B-A3B 配置和模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)及 [Transformers Qwen4 MoE 源码](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)。发布的[权重索引](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/model.safetensors.index.json)声明总大小 `113646523896` 字节，分为 33 个 safetensors 分片。本文仅评价文字 LLM；不会用随机权重或本地自洽结果替代官方权重验收。

## 现有成果核查

| 项目 | 当前证据 | 状态 |
| --- | --- | --- |
| 四流 Hyper-Connections、embedding／输出归一化顺序、原始 logits | `tests/test_qwen4_residual_parity.py`；`nanochat/gpt.py` | 本地公式与执行顺序测试通过；未做官方同权重比较 |
| GDN 递推及 QSA 索引／输出 | `tests/test_qwen4_attention_formula.py` | 对公开公式的 FP32 小形状测试通过；未做官方 checkpoint 比较 |
| PLE 卷积初值与 3 个整数 buffer | `tests/test_qwen4_ple_init.py`；`outputs/qwen4_official_parity/ple_constant_mapping.json` | 本地零初始化和官方小范围真实值核对通过；PLE 哈希表的完整权重映射未验收 |
| 整段、分块、逐 token 解码 | `tests/test_qwen4_local_path_gate.py` | 同一本地模型三路径通过；非官方对照 |
| 正式训练与参考图区别 | `nanochat/attention/qsa.py` 的 `qsa_reference_graph` | 默认训练保留索引器代理梯度；参考图使用离散 Top-K、不向索引器回传主损失梯度。两者不能互换 |
| checkpoint 加载 | `nanochat/checkpoint_manager.py` | 当前为 nanochat 自有 checkpoint 格式；没有官方 safetensors 的完整严格导入映射 |

前轮 WSL 集成测试为 `20 passed`，只证明上表的本地和公开公式范围。[详细记录](qwen4_text_graph_alignment.md)。

## 六项正式门禁

| 门禁 | 当前状态 | 达到 PASS 所需证据 |
| --- | --- | --- |
| `qwen4_weight_mapping_gate` | UNVERIFIED | 全部官方文字参数和 buffer 的唯一映射；真实权重的 shape、dtype、数值核查；遗漏与重复均为零 |
| `qwen4_layer_parity_gate` | UNVERIFIED | 官方与本地同权重、同 token 的逐层比较；包含 MoE、PLE、门控和首次差异定位 |
| `qwen4_logits_parity_gate` | UNVERIFIED | 最终 logits 的 shape、dtype、绝对／相对误差及 NaN／Inf 统计 |
| `qwen4_loss_parity_gate` | UNVERIFIED | 相同标签、mask 和 reduction；FP32 与 BF16 分开报告 |
| `qwen4_gradient_parity_gate` | UNVERIFIED | Embedding、GDN、QSA、Router、Experts、PLE、Norm、LM Head 的同权重梯度比较 |
| `qwen4_qsa_training_gate` | UNVERIFIED | Qwen4 官方索引器训练目标、权重映射、选组与梯度的独立实测 |

本地 FP32 容差在 [计算图对齐记录](qwen4_text_graph_alignment.md)中预先给定。BF16 的 Hidden/Logits、Loss、梯度容差分别预设为 `atol/rtol = 0.005/0.01`、`0.005/0.01`、`0.02/0.05`，与 FP32 分开执行、记录原始误差和舍入行为；未运行前不会宣称通过。

## 资源与参考环境

当前 WSL 正式训练环境为 Python 3.10、PyTorch 2.9.1+cu128。隔离的参考环境已固定 Python 3.12.3、Transformers 5.26.0（Git `29794f6f32e02c53c7ef47e0435fe51e5dd569cb`）、PyTorch 2.11.0+cu126；Torch/CUDA 运行文件已复制到参考 venv，不再依赖外部 `.pth`。它在 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` 下重复运行官方及本地的小模型 CPU/CUDA 烟测均通过，因此**参考环境门禁 PASS**。烟测使用随机小配置，仅验证环境，不算同权重验收。断网从空目录重建因未保存完整 wheelhouse 仍为 `UNVERIFIED`，不影响已安装环境的断网复跑。版本、源码 SHA256 与离线状态以 [环境报告](/D:/Python/nanochat/outputs/qwen4_official_parity/reference_environment.json)为准。

当前 WSL 内存约 15 GiB、swap 4 GiB，RTX 4060 Ti 显存约 16 GiB；官方 BF16 权重单份超过这些内存之和，PLE 表一个张量就需 `40,960,917,504` 字节。完整 FP32/BF16 前向及梯度验收需要经过验证的流式／磁盘卸载方案，不能假设常规 `from_pretrained` 能在本机完成。固定 revision 的 16 MiB 权重范围请求实测约 2.39 MB/s；单流推算传输 113.65 GB 约需 13.2 小时，尚未计入并发、重试或服务限速。首轮下载在约 9.4 GiB 时遭遇临时 DNS 故障，0/33 个完整分片通过 SHA256；恢复后已启动重试。当前 HF 客户端对不完整大文件的续传效果未经本轮验证，不能保证重试复用全部字节。下载状态以 `checkpoint_download.json` 和完整分片 SHA256 为准；启动下载不等于取得权重或数值验收。

## 未完成的参数映射与数值对照

必须覆盖 token embedding、每层 GDN、QSA 的投影／索引器、MoE router／专家／共享专家、PLE、四流门控／norm、LM head、MTP 及影响前向的 buffer。官方与本地存在融合投影、规范化权重表示及专家打包方式差异。映射程序必须逐项记录变换及逆变换，禁止 `strict=False` 静默跳过或随机初始化缺失项。尚未取得完整官方权重值，因此逐层、logits、loss、梯度的误差表均为**未测**，没有“首次差异模块”的实测结论。

官方 safetensors 索引共列出 1,466 个参数键；其中主文字模型及 LM head 为 1,102 个，视觉模块 333 个，MTP 草稿头 31 个，其他 0 个。已通过只读取 33 个分片头部获取真实张量元数据，未读取完整权重值。官方打包专家参数需按非重叠切片映射到本地逐专家参数；MTP 草稿模块及训练路径单列 `UNVERIFIED`，视觉模块排除于本文的文字 LLM 范围。形状与 dtype 元数据核查可以先于完整权重下载，但**数值检查不能**。

映射覆盖 1,102 个主文字源键和 31,602 个本地目标键；分片头部的 shape/dtype 对照无错误。3 个 PLE 整数 buffer 已通过固定 revision 的真实字节范围核对；其余权重值未核查。[映射报告](/D:/Python/nanochat/outputs/qwen4_official_parity/weight_mapping.json)和[逐项目录](/D:/Python/nanochat/outputs/qwen4_official_parity/weight_mapping_manifest.jsonl)保留每个目标的来源与变换，不能把这一步当作完整权重数值检查。

后续核查已确认 100 处打包参数的非重叠切片覆盖且无遗漏。官方 meta 模型与 checkpoint 的主文字键形状相合；checkpoint 的 128 个 PLE 表分片需要拼为一个本地表，另有 31 个独立 MTP 键。[meta 审计](/D:/Python/nanochat/outputs/qwen4_official_parity/official_meta_model_check.json)与[预检报告](/D:/Python/nanochat/outputs/qwen4_official_parity/real_weight_preflight.json)分别记录结构对应和完整分片状态。预检现在是 0/33 个完整分片通过 SHA256，不能执行整模型同权重比较。

### 真实权重局部探针与 Norm 精度

官方 Qwen4 的零中心 RMSNorm 在 FP32 中计算 `1 + weight.float()`；直接把该和存入 BF16 本地 scale 会提前舍入。真实官方 layer 3 QSA q_norm 权重与确定性 BF16 输入的原语对照显示：本地专用 FP32 scale 路径对官方输出 1,024 个元素全相同；提前舍入 BF16 则 290/1,024 个元素不同，最大绝对误差 `0.015625`。[Norm 前向探针](/D:/Python/nanochat/outputs/qwen4_official_parity/norm_forward_probe.json)与[量化误差探针](/D:/Python/nanochat/outputs/qwen4_official_parity/norm_precision_probe.json)保存了官方字节范围和误差。映射器为 124 个 Norm scale 定义了仅在专用参考加载时使用的 FP32 转换；正式训练默认图未改动。此原语通过不等于逐层通过。

固定 revision 的 layer 0 四流门控另读取了 Norm、down、up、inject 共 4 个真实官方 BF16 张量小范围，装入官方 `Qwen4MoeTextGatedResidual` 和本地 `StreamGate`。相同 BF16 输入下，读取与注入门控输出均逐元素相同，最大误差 `0`。[官方四流范围探针](/D:/Python/nanochat/outputs/qwen4_official_parity/official_streamgate_range_probe.json)记录字节范围和 SHA256。这是模块级证据；分片未全部完成 SHA256，不能提升整模型门禁。

### 本机 INT8/Q4 文件

用户提供的 Strata `Compact.strata`、`PLE-Q4.gguf` 和 Vision sidecar 已只读核对 SHA256。[量化资产审计](/D:/Python/nanochat/outputs/qwen4_official_parity/quantized_asset_audit.json)确认前两者与第三方 [Strata 模型仓库](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)公布的文件一致。转换目录 403 个条目中，322 个 `Q8_0 → BF16` 与 1 个 `F32 → F16` 明确有损；它们可以用于单独的量化推理检查，不能替代官方 BF16 参数完成同权重 FP32/BF16 前向或梯度验收。

新增[本地量化架构核对](qwen4_local_int8_architecture.md)：从 Compact GGUF 和 PLE-Q4 实际文件头读取结构信息，与固定官方配置及按该配置构造的 nanochat 主文字模型完成 **94/94** 项检查，包括全部 40 层的张量名称和形状。该结构检查为 `PASS`，官方同权重六项门禁保持 `UNVERIFIED`。参考模型构造时补入官方 PLE EOS ID 248044；正式训练默认配置未修改。

第一轮本地转换检查读取 `Compact.gguf` 的四流投影、门控与 QSA 索引器 Q/K 共 4 个真实张量，按 Strata 解码规则生成 BF16，再与 `pack/dense.bin` 对应区间逐字节比较：**4/4 一致**，源字节 SHA256 也与 `conversions.json` 一致。[转换探针](/D:/Python/nanochat/outputs/qwen4_official_parity/local_quant_conversion_probe.json)记录每个张量的类型、长度和两端 SHA256。这仅证明第三方量化文件到本地 pack 的转换可复现。

已进一步把同一组 Strata 解码的 layer 0 四流门控权重装入官方 `Qwen4MoeTextGatedResidual` 与本地 `StreamGate`，用相同 BF16 输入比较：读取输出和注入门控输出均逐元素相同，最大绝对误差 `0`。相同平方均值损失的反向梯度中，down/up/inject 最大误差 `0`，输入最大误差 `1.53e-5`、Norm 最大误差 `1.04e-5`。[四流模块报告](/D:/Python/nanochat/outputs/qwen4_official_parity/local_quant_streamgate_probe.json)仅覆盖该模块的量化派生权重；其余模块和官方原始 BF16 模型仍未通过。

## QSA 独立训练目标

[Qwen3.8-Next 官方架构论文](https://arxiv.org/html/2608.30320v1)的 §2.1.2、式 (17)、(18)、(20) 公开了先以稠密注意力教师做块级 KL 蒸馏，再在所选块上做 KL 并与 LM loss 联训的两阶段流程。这是前代模型的公开依据；尚不能证明 Qwen4-35B-A3B 的训练目标及系数完全相同。当前 nanochat 正式训练使用索引分数代理梯度，`qsa_reference_graph=True` 则遵循公开 Transformers 的离散 Top-K 前向，主 LM loss 不向索引器传梯度。[独立诊断](/D:/Python/nanochat/outputs/qwen4_official_parity/qsa_training_report.json)确认两路径输出在所测 FP32 输入上接近、梯度来源不同。官方权重索引结果与训练梯度仍未完成同权重验收，因此 QSA 门禁保持 `UNVERIFIED`。

## 输出工件

| 最终结论维度 | 状态 | 依据 |
| --- | --- | --- |
| 计算图对齐 | 已完成本地公式与执行路径测试；官方整模型未验证 | WSL 32 项 Qwen4 相关测试通过，局部官方 Norm 原语通过 |
| 权重映射通过 | **UNVERIFIED** | 主文字结构／shape／dtype 已核查；全部值、MTP 路径未核查 |
| 前向数值等价 | **UNVERIFIED** | 逐层 Hidden States、Logits 与官方同权重对照未运行 |
| Loss 数值等价 | **UNVERIFIED** | FP32/BF16 同标签、mask、reduction 比较未运行 |
| 梯度数值等价 | **UNVERIFIED** | 各模块的官方同权重反向未运行 |
| 正式训练路径通过 | **UNVERIFIED** | QSA 官方独立目标／系数未公布且本地代理梯度未完成官方对照；默认 tokenizer 的 BOS ID 与官方配置不一致（独立门禁 `FAIL`） |

机器可读工件位于 [outputs/qwen4_official_parity](/D:/Python/nanochat/outputs/qwen4_official_parity)。每个门禁分别输出 `PASS`、`FAIL` 或 `UNVERIFIED`；缺少运行证据时维持 `UNVERIFIED`。逐层、Logits、Loss、梯度报告均将 FP32/BF16 记为未测、误差数组为空，并保留首次差异层 `null`，不会伪造零误差。文件指纹见 [SHA256 清单](/D:/Python/nanochat/outputs/qwen4_official_parity/file_fingerprints.json)。

