# A19–A22 独立媒体模块开发与验收

## 修改前登记

- 基线为 WSL Linux 的 `/mnt/d/Python/nanochat`，main 与 github/main 同为
  `969605f505095606950f5ed4fa35be52d92606be`。工作树已有大量修改和未跟踪实验，含
  `scripts/vision_chat.py`、`nanochat/gpt.py`、`pyproject.toml`。四个新包、配置和本文原先均不存在。
  保留全部原文件、权重及实验结果，排除 Agent 与通信测试。
- 已读仓库规范和历史审计。已确认原调用链为 `scripts.vision_chat` → `nanochat.vision.load_image`
  和 `image_prompt` → `GPT.vision` → `VisionEncoder` → `Engine`。原实现可以将有序图片作为
  视觉前缀，但独立分类、序列识别、音视频解码与时间对齐缺少对应训练入口。未发现旧接口有待修复
  的已证实错误，不调整旧路径或历史模型格式。
- 计划新增 `nanochat/multimodal/{image,vision,audio,video}/` 内的 `data.py`、`processor.py`、
  `model.py`、`train.py`、`infer.py`、`evaluate.py`、包和命令入口及中文说明，公共训练与验证写入
  `nanochat/multimodal/`，配置写入各自 `configs/multimodal/<模态>/`，测试写入
  `tests/test_multimodal_<模态>.py`。四包独立 CLI → 严格配置与 JSONL → 媒体校验与解码 →
  模态 encoder → 分类或转录 → loss → AdamW → 独立检查点；推理与评估按原配置严格恢复。
  模态特征 [batch, time, width] 可送到 A23 投影，纯文本不导入解码依赖。
- 依赖基线为 WSL Python 3.12.3、torch 2.9.1+cu128、numpy 1.26.4、pytest 8.4.2，RTX 4060 Ti。
  该环境初查缺 Pillow 和 PyAV，优先使用隔离的临时依赖目录。声音处理优先用标准库 PCM 和 torch。

## 风险和验收计划

| 历史类别 | 影响与检查 |
|---|---|
| CUDA 生命周期、数值、训练 | 单流 FP32，小批量 CPU 与单卡验证。检查有限 loss、梯度范数、非零参数更新及优化器状态，拒绝空监督、坏输入与非有限数。 |
| 上下文、KV、推理 | 不修改原文本、KV、采样、SDPA 的选择逻辑。检查序列上限、时序反转、旧图像训练和增量生成回归。 |
| 保存与恢复、数据 | 检查配置、数据与解码媒体身份、断点续训、重复发布、损坏文件、无效清单、转录可行性及时间边界。 |
| 分布式 | 独立入口无进程组和多卡路径，禁止启动通信。 |
| 性能与维护 | 延迟导入额外依赖，复用原视觉编码器和预处理，控制短样本尺寸，记录单卡峰值。不替换旧热路径，不宣称性能提升。 |

验收采用本地可解码的 PNG、PCM WAV、短视频等夹具，正式泛化、真实 OCR/ASR 字错率和开放问答能力需独立数据集。

## 最终开发和实测

- A19 的 `image.Encoder` 复用旧视觉编码器，提供分类表征。A20 的 `vision.Encoder` 用问题条件化图块特征，
  支持图像分类、CTC 字符识别、封闭式图文和图表问答。A21 的 `audio.Encoder` 处理重采样频谱，
  支持声音分类和非流式 CTC。A22 的 `video.Encoder` 处理 PTS 有序帧和外部 PCM 音轨，
  支持时序分类与插值对齐。四包各有独立入口、README、测试和配置，详见各目录。
- 共享 `records.py` 复用训练数据严格 JSON 解析，哈希按原始 JSONL 与每次实际解码的媒体字节顺序计算。
  `objectives.py` 计算交叉熵、CTC 及编辑距离。`runner.py` 按清单逐例更新，使用固定初始化、
  不打乱、无随机增强或 dropout，无需在续训时恢复随机流。归档经同目录硬链接原子发布，已存在路径禁止覆盖。
  读取时验证 ZIP CRC、结构、模型参数，训练恢复另验数据、进度和 AdamW 参数映射及矩状态。
  仅支持完整轮次续训。推理和评估读同一份配置，评估另报训练媒体重叠。
- 单卡验证环境在隔离目录装入 Pillow 13.0.0 和 PyAV 19.1.0。WSL 复现命令如下。

```bash
export PATH=$HOME/.venvs/nanochat-fa2-cu128/bin:$PATH PYTHONPATH=/tmp/nanochat_a19_a22_969605f:$PWD
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
python -m pytest -q -s tests/test_multimodal_{image,vision,audio,video}.py tests/test_vision_chat.py
NANOCHAT_MEDIA_DEVICE=cuda python -m pytest -q -s tests/test_multimodal_{image,vision,audio,video}.py
```

CPU 16 通过，0 失败，0 跳过，26.69 s。第二条 15 通过，0 失败，0 跳过，23.31 s。其中九个参数化入口
通过 runpy 调用实际命令解析、短训、读回、评估、去标签推理，使用 RTX 4060 Ti。其余为 CPU 边界检查和参考测试。
单卡每项 2 个样本、1 轮、每步 AdamW 学习率 0.001，末步指标如下。显存为 PyTorch 分配峰值。

|模块与任务|loss|裁剪前梯度范数|参数更新范数|峰值字节|
|---|---:|---:|---:|---:|
|A19 分类|0.788861|6.45467|0.079621|18378240|
|A20 OCR|10.068845|46.23743|0.078358|18619392|
|A20 VQA|0.864676|7.16319|0.090806|27381760|
|A20 图表|1.025499|4.80870|0.061381|27380224|
|A20 分类|0.788861|6.45467|0.079621|19140096|
|A21 ASR|56.376194|112.54955|0.068545|35951104|
|A21 声音|0.469896|1.50098|0.058674|35950592|
|A22 时序|0.674164|1.02530|0.079792|27661312|
|A22 对齐|0.931534|1.86286|0.083338|27331584|

验证涵盖拒绝坏输入、损坏存档、重复发布、数据漂移与缺失优化器状态，CPU 图片模型续训等于连续两轮
（模型和 AdamW 逐位），CPU RNG 保持不变。CTC 最短可行重复标签与独立路径公式的 loss 和梯度一致。
实际解码 PNG、短 MP4、波形 WAV，检验频率、时间关系、重叠标记。旧 `test_vision_chat` 的视觉前缀、
两步生成、帧反转及纯文本严格一致性通过。初次测试发现 PyAV 旧属性弃用警告（P3），切到 codec_context 后复跑无警告。

**PASS WITH LIMITATIONS**。当前是小样本训练链路验收。图表和时序两步短训仍有错答，OCR 会输出空串，
音频转录只用音调夹具，所有评估样本复用训练媒体，不作泛化或真实能力结论。未验证混合精度、
多流或图捕获、跨平台恢复、大数据、长程性能、多人并发和多卡。新训练入口没有替换旧训练热路径，未测性能 A/B。
