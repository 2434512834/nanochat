# 多模态路径与文本隔离

**PARTIAL**。能力 91 至 100 对应的入口目前是可选视觉编码和图文问答。真实任务质量为 **NOT VERIFIED**，视觉训练中间步精确恢复为 **BLOCKED**。保留文本优先顺序，本轮无视觉训练、分布式验证或新增模型参数。

## 代码与容量

* `nanochat.model_config` 中 vision_image_size 默认 0。`nanochat.gpt.GPT` 只有在其非零时实例化 `VisionEncoder`。现有文本检查点无需图像。代码分支存在且未实测性能，不能断言额外耗时恰好为零。
* `scripts.vision_chat.main → build_model → train → training_pair / read_visual`。原生 GPT 可从纯文本父模型单独创建视觉分支。入口默认 64×64 输入和 16×16 patch。已有视觉检查点禁止静默改几何。Pillow 纠正 EXIF 方向，将 RGB 图等比例填充到固定方形并归一化。训练集每行含 prompt、response 和 image 或有序 frames 列表，二选一。只使用已审核的本地路径，预先检查越界、链接、解码大小及数据授权。
* `nanochat.vision.VisionEncoder.forward` 展开不重叠 patch，经线性嵌入、学习位置、归一化、自注意力、残差和投影进入文本宽度。`image_prompt` 在 BOS 后插入占位符。训练标签对视觉位置和用户提示屏蔽，右移后只保留助手监督。使用 AdamW、逐样本更新、非有限损失拒绝和梯度裁剪。`--freeze-text` 仅更新视觉参数，联合更新须独立对照。
* `GPT.forward` 接受 4 或 5 维输入，按帧独立编码再顺序拼接。每帧占用 `(image_size / patch_size)^2` 个位置，默认 16。总上下文须同时容纳视觉位置、完整提示和预留输出。视觉自注意力成本随每帧 patch 数平方增长，文本主干还要负担扩展序列。不同原图尺寸统一缩放，尚无动态分辨率混批证据。
* `generate → Engine.generate_steps` 仅在无文档打包的首轮预填充传入图像。图像条件不能和分块预填充、前缀缓存域或推测解码并用。支持有序帧列表，不能据此声称视频解码、显式时间建模、独立多图引用、PDF 渲染、OCR 或界面操作已经通过。

## 未来命令

仅用于授权的小规模 Linux 验证。以只含一条样本的图文 JSONL 进行一步隔离检查，其他数据量须按实际完成更新数填入 `VISION_STEP`。

```bash
python -m pytest -q tests/test_vision_chat.py
python -m scripts.vision_chat --source-dir "$TEXT" --source-step "$TEXT_STEP" --device cuda \
    train --data "$IMAGE_JSONL" --output-dir "$VISION_OUT" --freeze-text --epochs 1
vision=(python -m scripts.vision_chat --source-dir "$VISION_OUT" --source-step "$VISION_STEP" \
    --device cuda generate)
"${vision[@]}" --image "$IMAGE" --prompt "$QUESTION"
"${vision[@]}" --frame "$FIRST" --frame "$SECOND" --max-video-frames 2 --prompt "$QUESTION"
```

## 验收与恢复

| 验收面 | 最低独立证据 |
|---|---|
| 冻结与前缀 | 视觉参数确实更新且有限，冻结文本张量逐位不变。固定文本输入输出与原父模型一致。交换图像、交换帧序、空帧、超帧和上下文边界需正反向用例。缓存生成与完整前缀重算对照 |
| 图文与 OCR | 按来源文档和模板隔离训练、开发、封存。比较有图、无图、错图和随机文字先验。报告问答准确率、字符错误率与遗漏率 |
| 表格、图表、PDF、多图 | 独立保留页码和图号，验证单元格、数值单位、跨页证据及换图反事实。图像编码器本身不提供文档解析 |
| 视频、定位、界面 | 顺序反转应改变时间关系题答案，定位按坐标和区域交并比评估。电脑操作还需获批隔离环境中的终态验证 |
| 文本回归 | 相同文本配置、数据、随机流和设备对照参数量、峰值显存、前反向及整步吞吐。纯文本吞吐变化不能由分支是否实例化推定 |

`tests/test_vision_chat.py` 有 CPU 小模型单步保存、加载、红蓝图敏感性、两帧顺序、前两次生成及纯文本输出逐位一致的断言。缺 Pillow 时会使用合成张量，不能覆盖真实图像解码。测试存在不等于本轮已执行。

`save_checkpoint` 只在全部 epoch 结束后保存权重、Tokenizer、视觉父检查点、首轮数据与像素摘要、冻结标志及帧上限，优化器参数传入 None。没有合法的中断续训命令。可在新目录以已完成的视觉模型作为下一阶段源，优化器从头建立。要精确恢复还需每次发布保存优化器、随机状态、迭代位置、预处理参数与全部文件指纹，并验证连续和分段更新一致。回滚恢复纯文本父模型与原始配置，视觉产物独立保存。
