# 时序分类和音画对齐

使用 PyAV 解码短视频并按展示次序等间隔采样，保留真实时间戳。原始视频需 2–512 帧、单帧最多 4096×2160 像素，采样上限默认 16。每帧经图像编码器提取 patch 后交给时序 GRU。`Encoder()(x, audio)` 输入 [B,F,3,32,32] 及可选的对齐频谱 [B,F,64]。配置 `alignment.json` 要求每行另有外部 16 位 PCM WAV 路径 audio，可加 offset_ms。首帧归零后在「帧时间 + 偏移量」处线性插值 10 ms 间隔的频谱。超出音频范围直接报错。例如 `{"video":"clip.mp4","audio":"clip.wav","offset_ms":50,"label":"错位"}`。训练需正负样本，默认不会提取内置音轨，也不自动修复同步。

## 数据和命令

在仓库根目录用 WSL Linux 的项目 Python 运行。额外依赖 Pillow 和 PyAV，验证版本为 Pillow 13.0.0、av 19.1.0。清单为 UTF-8 JSONL，路径相对于清单所在目录，媒体必须位于该目录内。示例需自备对应文件。

```jsonl
{"video":"rise.mp4","label":"变亮"}
{"video":"fall.mp4","label":"变暗"}
```

```bash
python -m nanochat.multimodal.video train --config configs/multimodal/video/temporal.json --data train.jsonl --out video.pt --device cuda
python -m nanochat.multimodal.video infer --checkpoint video.pt --data predict.jsonl --device cuda
python -m nanochat.multimodal.video evaluate --checkpoint video.pt --data heldout.jsonl --device cuda
python -m nanochat.multimodal.video train --config configs/multimodal/video/temporal.json --data train.jsonl --resume video.pt --out video-next.pt --device cuda
```

默认 CPU。也可调用独立的 `nanochat.multimodal.video.train`、`.infer`、`.evaluate`。推理时可省略 label。训练按行顺序每条更新一次，分类训练至少需要两个不同类别。单文件不超过 64 MiB，解码后整组张量合计不超过 512 MiB。适合本地短训。用 `--epochs` 指定新训练的轮数，默认 1。续训须保留相同配置、清单、媒体和学习率，另选尚不存在的输出路径。评估的 `train_media_overlap` 统计与训练媒体字节相同的样本数，非零时须单独说明重叠情况，零值也不能排除近重复。

## 接入语言模型

```python
from nanochat.multimodal.video.data import SPEC
from nanochat.multimodal.runner import restore

model, state = restore(SPEC, "video.pt")
encoder = model.encoder
```

特征格式为 [batch, time, width]。当前为小型 FP32 监督模型，短训验证不代表真实任务泛化效果。
